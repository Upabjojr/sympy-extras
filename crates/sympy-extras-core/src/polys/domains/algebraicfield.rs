//! Port of `sympy_extras/polys/domains/algebraicfield.py`: algebraic number
//! fields `QQ(alpha)` as coefficient domains. The elements are polynomials
//! in `alpha` with rational coefficients of degree below that of the
//! minimal polynomial (dense, highest degree first), reduced after every
//! product; inverses come from the extended Euclidean algorithm against the
//! minimal polynomial.
//!
//! A product and an inverse are computed over the integers, the elements
//! taken over a common denominator and the minimal polynomial with integer
//! coefficients: the product by pseudo-division, the inverse by the
//! subresultant remainder sequence (Cohen, Section 3.3) with the cofactor
//! of the element. Only the coefficients of the result are reduced to
//! lowest terms: `n` greatest common divisors for a field of degree `n`,
//! not the `n**2` of a product of polynomials with fractions.
//!
//! `alpha_expr` is the root as a node of the typed core; the conversions
//! `to_expr`/`from_expr` (and so the conversion between fields with
//! different minimal polynomials) wait for its evaluating functions.
//!
//! References
//! ==========
//!
//! 1. H. Cohen, *A Course in Computational Algebraic Number Theory*,
//!    Springer, 1993, Section 4.2.

use dashu_base::UnsignedAbs;
use dashu_int::UBig;

use crate::core::basic::Basic;
use crate::error::{value_error, zero_division, PolyResult};
use crate::numbers::*;

use super::super::densearith::{dup_add, dup_mul, dup_neg, dup_rem, dup_sub};
use super::super::densebasic::{dup_degree, dup_strip};
use super::super::densetools::dup_monic;
use super::super::euclidtools::{dup_euclid, dup_qq_gcd, dup_resultant};
use super::super::sqfreetools::dup_sqf_part;
use super::domain::{ConvertFrom, Domain};
use super::integerring::{IntegerRing, ZZ};
use super::polynomialring::PolynomialRing;
use super::rationalfield::{RationalField, QQ};

/// An element of `QQ(alpha)`: a polynomial in `alpha` of degree below that
/// of the minimal polynomial.
pub type AlgebraicElement = Vec<Rat>;

/// `a` as integers over a common denominator.
fn cleared(a: &[Rat]) -> (Vec<Int>, Int) {
    let mut denominator: Int = Int::ONE;
    for c in a {
        denominator = lcm(&denominator, &denom(c));
    }
    let values: Vec<Int> = a.iter().map(|c| numer(c) * (&denominator / denom(c))).collect();
    (values, denominator)
}

fn stripped(mut f: Vec<Int>) -> Vec<Int> {
    let zeros: usize = f.iter().take_while(|c| c.is_zero()).count();
    f.drain(..zeros);
    f
}

/// `q`, `r` and `e` with `lc(m)**e f = q m + r`, `deg r < deg m` and `e =
/// max(deg f - deg m + 1, 0)`.
fn divided(f: &[Int], m: &[Int]) -> (Vec<Int>, Vec<Int>, usize) {
    if f.len() < m.len() {
        return (Vec::new(), f.to_vec(), 0);
    }
    let steps: usize = f.len() - m.len() + 1;
    let lead: &Int = &m[0];
    let monic: bool = lead.is_one();
    let mut quotient: Vec<Int> = Vec::with_capacity(steps);
    let mut rest: Vec<Int> = f.to_vec();
    for i in 0..steps {
        let c: Int = rest[i].clone();
        if !monic {
            for v in quotient.iter_mut() {
                *v *= lead;
            }
            for v in rest.iter_mut().skip(i + 1) {
                *v *= lead;
            }
        }
        if !c.is_zero() {
            for (j, v) in m.iter().enumerate().skip(1) {
                rest[i + j] -= &c * v;
            }
        }
        quotient.push(c);
    }
    (stripped(quotient), stripped(rest.split_off(steps)), steps)
}

/// The integer `sum_(j, i) c_(j,i) 2**(8 s (j w + i))` of
/// the integer coordinates `c_(j,i)` of `alpha**i` (each coordinate list
/// highest degree first) in the coefficient at position `j` of `f`: `s` =
/// `size` bytes per slot, `w` = `width` slots per position (`_packed`).
fn packed(f: &[Vec<Int>], width: usize, size: usize) -> Int {
    let mut positive: Vec<u8> = vec![0; size * width * f.len()];
    let mut negative: Vec<u8> = vec![0; size * width * f.len()];
    for (j, c) in f.iter().enumerate() {
        let base: usize = j * width;
        for (i, v) in c.iter().rev().enumerate() {
            if v.is_zero() {
                continue;
            }
            let offset: usize = (base + i) * size;
            let bytes = v.clone().unsigned_abs().to_le_bytes();
            let target: &mut Vec<u8> = if is_negative(v) { &mut negative } else { &mut positive };
            target[offset..offset + bytes.len()].copy_from_slice(&bytes);
        }
    }
    Int::from(UBig::from_le_bytes(&positive)) - Int::from(UBig::from_le_bytes(&negative))
}

/// The first `count` coefficients of the product of two polynomials over
/// `ZZ[alpha]`, `alpha` of degree `k`, unreduced: each coefficient the list
/// of its integer coordinates (highest degree first, at most `k` of them in
/// the factors, `2k - 1` in the product), the positions of the polynomials
/// in any order shared by both.
///
/// Kronecker's substitution: both polynomials packed into integers, slots
/// of `8 s` bits for the positions and the powers of `alpha` (`2k - 1`
/// slots per position, so that no product of coordinates overlaps the next
/// position), one product of integers, the sums read back slot by slot,
/// each shifted by half the range of a slot so that no carry crosses one (a
/// sum is bounded by the number of products times the largest coordinates).
pub fn kronecker_product(f: &[Vec<Int>], g: &[Vec<Int>], k: usize, count: usize) -> Vec<Vec<Int>> {
    if f.is_empty() || g.is_empty() {
        return Vec::new();
    }
    let width: usize = 2 * k - 1;
    let largest = |h: &[Vec<Int>]| -> Int { h.iter().flatten().map(abs).max().unwrap_or(Int::ZERO) };
    let bound: Int = largest(f) * largest(g) * Int::from(f.len().min(g.len()) * k);
    let size: usize = (bits(&bound) as usize + 2).div_ceil(8);
    let slots: usize = (f.len() + g.len() - 1) * width;
    let product: Int = packed(f, width, size) * packed(g, width, size);
    let half: Int = Int::ONE << (8 * size - 1);
    let mut offset: Vec<u8> = vec![0; size * slots];
    for slot in 0..slots {
        offset[(slot + 1) * size - 1] = 0x80;
    }
    let shifted: Int = product + Int::from(UBig::from_le_bytes(&offset));
    let mut data: Vec<u8> = shifted.unsigned_abs().to_le_bytes().to_vec();
    data.resize(size * slots, 0);
    (0..count.min(f.len() + g.len() - 1))
        .map(|j| {
            let base: usize = j * width * size;
            (0..width)
                .rev()
                .map(|i| Int::from(UBig::from_le_bytes(&data[base + i * size..base + (i + 1) * size])) - &half)
                .collect()
        })
        .collect()
}

/// The coefficients of a polynomial over the field as integer coordinates
/// over one common denominator (`_cleared_polynomial`).
fn cleared_polynomial(f: &[AlgebraicElement]) -> (Vec<Vec<Int>>, Int) {
    let mut denominator: Int = Int::ONE;
    for c in f.iter().flatten() {
        denominator = lcm(&denominator, &denom(c));
    }
    let values: Vec<Vec<Int>> = f
        .iter()
        .map(|a| a.iter().map(|c| numer(c) * (&denominator / denom(c))).collect())
        .collect();
    (values, denominator)
}

/// `s` and the integer `c` with `s a = c` modulo `m`, for `0 <= deg a < deg
/// m`: the subresultant remainder sequence of `m` and `a` with the
/// cofactors of `a`, whose divisions are exact too. `Value` when `a` and
/// `m` are not coprime.
fn inverse_modulo(a: &[Int], m: &[Int]) -> PolyResult<(Vec<Int>, Int)> {
    let (mut f, mut g): (Vec<Int>, Vec<Int>) = (m.to_vec(), a.to_vec());
    let (mut u, mut v): (Vec<Int>, Vec<Int>) = (Vec::new(), vec![Int::ONE]);
    let (mut leading, mut height): (Int, Int) = (Int::ONE, Int::ONE);
    while g.len() > 1 {
        let drop: usize = f.len() - g.len();
        let (quotient, rest, _) = divided(&f, &g);
        let scale: Int = g[0].pow(drop + 1);
        let product: Vec<Int> = ZZ.dense_mul(&quotient, &v);
        // scale*u - quotient*v
        let size: usize = u.len().max(product.len());
        let mut w: Vec<Int> = vec![Int::ZERO; size - u.len()];
        w.extend(u.iter().map(|c| &scale * c));
        for (i, c) in product.iter().enumerate() {
            w[size - product.len() + i] -= c;
        }
        let divisor: Int = &leading * height.pow(drop);
        if rest.is_empty() {
            return Err(value_error("the element and the modulus are not coprime".to_string()));
        }
        // (the divisions are exact)
        f = std::mem::replace(&mut g, rest.iter().map(|c| c / &divisor).collect());
        u = std::mem::replace(&mut v, stripped(w.iter().map(|c| c / &divisor).collect()));
        leading = f[0].clone();
        height = match drop {
            0 => height,
            1 => leading.clone(),
            _ => leading.pow(drop) / height.pow(drop - 1),
        };
    }
    let c: Int = g[0].clone();
    Ok((v, c))
}

/// The field `QQ(alpha)` with `alpha` a root of the monic irreducible
/// `minpoly` (highest degree first).
#[derive(Debug, Clone, PartialEq)]
pub struct AlgebraicField {
    pub minpoly: Vec<Rat>,
    pub degree: usize,
    pub alpha_expr: Basic,
    /// Every element counts as nonnegative (`is_negative` is `false`), for
    /// the sparse rings over the field (`trager._UnorderedField`).
    pub unordered: bool,
    /// The minimal polynomial with integer coefficients.
    integral: Vec<Int>,
}

impl AlgebraicField {
    /// `Value` unless the minimal polynomial is monic of positive degree.
    pub fn new(minpoly: Vec<Rat>, alpha_expr: Basic) -> PolyResult<AlgebraicField> {
        if dup_degree(&minpoly) < 1 || !minpoly[0].is_one() {
            return Err(value_error(
                "the minimal polynomial must be monic of positive degree".to_string(),
            ));
        }
        let degree: usize = dup_degree(&minpoly) as usize;
        let integral: Vec<Int> = cleared(&minpoly).0;
        Ok(AlgebraicField {
            minpoly,
            degree,
            alpha_expr,
            unordered: false,
            integral,
        })
    }

    /// The field whose `is_negative` is always `false`
    /// (`trager._UnorderedField`).
    pub fn unordered(minpoly: Vec<Rat>, alpha_expr: Basic) -> PolyResult<AlgebraicField> {
        let mut field: AlgebraicField = AlgebraicField::new(minpoly, alpha_expr)?;
        field.unordered = true;
        Ok(field)
    }

    /// The generator itself.
    pub fn alpha(&self) -> AlgebraicElement {
        let x: Vec<Rat> = vec![Rat::ONE, Rat::ZERO];
        if self.degree > 1 {
            x
        } else {
            self.reduce(x)
        }
    }

    /// A list of coefficients as an element: leading zeros removed, reduced
    /// modulo the minimal polynomial.
    pub fn reduce(&self, a: Vec<Rat>) -> AlgebraicElement {
        let a: Vec<Rat> = dup_strip(&a, &QQ);
        if dup_degree(&a) < self.degree as isize {
            return a;
        }
        dup_rem(&a, &self.minpoly, &QQ).expect("a monic modulus")
    }

    /// The coordinates of `a` as integers over a positive common
    /// denominator (`([], 1)` for zero), for sums of products accumulated
    /// over the integers ([`AlgebraicField::from_cleared`]).
    pub fn cleared(&self, a: &[Rat]) -> (Vec<Int>, Int) {
        cleared(a)
    }

    /// The element `f(alpha)/denominator` for integer coefficients `f`
    /// (highest degree first) of any degree: reduced modulo the minimal
    /// polynomial once, so that a sum of products of elements over common
    /// denominators costs one reduction.
    pub fn from_cleared(&self, f: &[Int], denominator: &Int) -> AlgebraicElement {
        let mut f: Vec<Int> = stripped(f.to_vec());
        let mut denominator: Int = denominator.clone();
        if f.len() > self.degree {
            let (_, rest, steps) = divided(&f, &self.integral);
            f = rest;
            denominator *= self.integral[0].pow(steps);
        }
        f.into_iter().map(|c| rat_from_parts(c, denominator.clone())).collect()
    }

    pub fn from_rational(&self, q: &Rat) -> AlgebraicElement {
        if q.is_zero() {
            Vec::new()
        } else {
            vec![q.clone()]
        }
    }

    /// The norm `N(a)`, the product of the conjugates: the resultant of the
    /// minimal polynomial and `a` as a polynomial in `alpha`.
    pub fn norm(&self, a: &AlgebraicElement) -> Rat {
        if a.is_empty() {
            return Rat::ZERO;
        }
        dup_resultant(&self.minpoly, a, &QQ)
    }

    /// The characteristic polynomial of `a` (in a new variable `t`): the
    /// resultant in `alpha` of the minimal polynomial and `t - a(alpha)`, of
    /// degree `[K : QQ]`.
    pub fn characteristic_polynomial(&self, a: &AlgebraicElement) -> Vec<Rat> {
        let r: PolynomialRing<RationalField> = PolynomialRing::new(QQ, "t");
        // t - a(alpha) as a polynomial in alpha with coefficients in QQ[t]
        let t: Vec<Rat> = vec![Rat::ONE, Rat::ZERO];
        let mut coefficients: Vec<Vec<Rat>> = a
            .iter()
            .map(|c| if c.is_zero() { Vec::new() } else { vec![-c.clone()] })
            .collect();
        match coefficients.last_mut() {
            Some(last) => *last = dup_add(last, &t, &QQ),
            None => coefficients = vec![t],
        }
        let m_t: Vec<Vec<Rat>> = self
            .minpoly
            .iter()
            .map(|c| if c.is_zero() { Vec::new() } else { vec![c.clone()] })
            .collect();
        let result: Vec<Rat> = dup_resultant(&m_t, &dup_strip(&coefficients, &r), &r);
        dup_monic(&result, &QQ).expect("a nonzero resultant")
    }

    /// The minimal polynomial of `a` over `QQ`: the square-free part of its
    /// characteristic polynomial.
    pub fn minimal_polynomial(&self, a: &AlgebraicElement) -> Vec<Rat> {
        dup_sqf_part(&self.characteristic_polynomial(a), &QQ)
    }
}

impl AlgebraicField {
    /// The element `a` of the number field `k` in this field: its polynomial
    /// in the generator of `k` evaluated at the image of that generator, read
    /// from `k.alpha_expr` by `from_expr`.
    ///
    /// The image must be a root of the minimal polynomial of `k`, otherwise
    /// the map is no homomorphism and `ValueError` is raised (a rational number
    /// converts whatever the generator). So two fields whose generators are
    /// the same symbol with different minimal polynomials are not identified
    /// (SymPy's `FiniteExtension.unify` identified them, so that the generator
    /// of `QQ[x]/(x**2 - 3)` squared to 2 in the unified domain,
    /// sympy/sympy#32185 GA3) (`from_field`).
    pub fn from_field(&self, a: &AlgebraicElement, k: &AlgebraicField) -> PolyResult<AlgebraicElement> {
        if a.len() <= 1 {
            // a rational number
            return Ok(a.clone());
        }
        let image: AlgebraicElement = self.from_expr(&k.alpha_expr)?;
        let evaluated = |f: &[Rat]| -> AlgebraicElement {
            let mut value: AlgebraicElement = self.zero();
            for c in f {
                value = self.add(&self.mul(&value, &image), &self.from_rational(c));
            }
            value
        };
        if !self.is_zero(&evaluated(&k.minpoly)) {
            let variable: Basic = if k.alpha_expr.is_symbol() {
                k.alpha_expr.clone()
            } else {
                crate::core::symbol::Symbol::new("x", &[]).0
            };
            return Err(value_error(format!(
                "{} is not a root of {} in {}",
                k.alpha_expr,
                polynomial_expr(&k.minpoly, &variable)?,
                self.name()
            )));
        }
        Ok(evaluated(a))
    }
}

/// (`_polynomial_expr`)
fn polynomial_expr(f: &[Rat], variable: &Basic) -> PolyResult<Basic> {
    let n: usize = f.len() - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in f.iter().enumerate() {
        if !c.is_zero() {
            let power: Basic = crate::core::power::pow(variable, &Basic::integer((n - i).into()))?;
            terms.push(crate::core::mul::mul(&[Basic::from_rational(c.clone()), power])?);
        }
    }
    crate::core::add::add(&terms)
}

impl Domain for AlgebraicField {
    type Elem = AlgebraicElement;

    /// `QQ<alpha>` (`QQ` for the rationals as the field of degree one, the
    /// name `puiseux.RATIONALS` is given).
    fn name(&self) -> String {
        if self.degree == 1 && self.alpha_expr == Basic::zero() {
            return "QQ".to_string();
        }
        format!("QQ<{}>", self.alpha_expr)
    }

    /// A core expression built from rationals and `alpha_expr` (and, when
    /// `alpha_expr` is a radical `b**(1/n)`, the powers `b**(k/n)`) by
    /// sums, products and integer powers (`from_expr`).
    fn from_expr(&self, e: &Basic) -> PolyResult<AlgebraicElement> {
        use crate::core::basic::Head;
        let alpha: &Basic = &self.alpha_expr;
        let mut radical: Option<(Basic, Int)> = None;
        if alpha.is_pow() {
            if let Some(r) = alpha.args()[1].as_rational() {
                if r.numerator().is_one() && *r.denominator() > dashu_int::UBig::ONE {
                    radical = Some((alpha.args()[0].clone(), Int::from(r.denominator().clone())));
                }
            }
        }
        if e == alpha {
            return Ok(self.alpha());
        }
        if let (Head::Rational { .. }, Some(v)) = (e.head(), e.as_rational()) {
            return Ok(self.from_rational(v));
        }
        if let Some((base, index)) = &radical {
            if e.is_pow() && e.args()[0] == *base {
                if let Some(r) = e.args()[1].as_rational() {
                    if Int::from(r.denominator().clone()) == *index {
                        let k: i64 = i64::try_from(r.numerator()).map_err(|_| value_error("too large".to_string()))?;
                        return self.pow_signed(&self.alpha(), k);
                    }
                }
            }
        }
        if e.is_add() {
            let mut total: AlgebraicElement = self.zero();
            for a in e.args() {
                total = self.add(&total, &self.from_expr(a)?);
            }
            return Ok(total);
        }
        if e.is_mul() {
            let mut product: AlgebraicElement = self.one();
            for a in e.args() {
                product = self.mul(&product, &self.from_expr(a)?);
            }
            return Ok(product);
        }
        if e.is_pow()
            && matches!(
                e.args()[1].head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            )
        {
            let base: AlgebraicElement = self.from_expr(&e.args()[0])?;
            let n: i64 = e.args()[1]
                .as_rational()
                .and_then(|r| i64::try_from(r.numerator()).ok())
                .ok_or_else(|| value_error("too large".to_string()))?;
            return self.pow_signed(&base, n);
        }
        Err(value_error(format!("{} is not an element of {}", e, self.name())))
    }

    /// The element as an expression in `alpha_expr` (`to_expr`).
    fn to_expr(&self, a: &AlgebraicElement) -> PolyResult<Basic> {
        use crate::core::add::add;
        use crate::core::mul::mul;
        use crate::core::power::pow;
        let n: usize = a.len().saturating_sub(1);
        let mut parts: Vec<Basic> = Vec::new();
        for (i, c) in a.iter().enumerate() {
            if !c.is_zero() {
                let k: usize = n - i;
                let value: Basic = Basic::from_rational(c.clone());
                if k == 0 {
                    parts.push(value);
                } else {
                    let power: Basic = if k == 1 {
                        self.alpha_expr.clone()
                    } else {
                        pow(&self.alpha_expr, &Basic::integer(k.into()))?
                    };
                    parts.push(mul(&[value, power])?);
                }
            }
        }
        if parts.is_empty() {
            return Ok(Basic::zero());
        }
        add(&parts)
    }

    fn is_field(&self) -> bool {
        true
    }

    fn is_ordered(&self) -> bool {
        false
    }

    fn is_negative(&self, _a: &AlgebraicElement) -> bool {
        if self.unordered {
            return false;
        }
        panic!("{} is not ordered", self.name())
    }

    fn characteristic(&self) -> Int {
        Int::ZERO
    }

    fn zero(&self) -> AlgebraicElement {
        Vec::new()
    }

    fn one(&self) -> AlgebraicElement {
        vec![Rat::ONE]
    }

    fn is_zero(&self, a: &AlgebraicElement) -> bool {
        a.is_empty()
    }

    fn is_one(&self, a: &AlgebraicElement) -> bool {
        a.len() == 1 && a[0].is_one()
    }

    fn is_unit(&self, a: &AlgebraicElement) -> bool {
        !a.is_empty()
    }

    fn add(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> AlgebraicElement {
        dup_add(a, b, &QQ)
    }

    fn sub(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> AlgebraicElement {
        dup_sub(a, b, &QQ)
    }

    fn neg(&self, a: &AlgebraicElement) -> AlgebraicElement {
        dup_neg(a, &QQ)
    }

    fn mul(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> AlgebraicElement {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        if a.len() == 1 || b.len() == 1 {
            let (c, element): (&Rat, &AlgebraicElement) = if a.len() == 1 { (&a[0], b) } else { (&b[0], a) };
            if !c.is_zero() && !element[0].is_zero() && element.len() <= self.degree {
                // a nonzero rational times a reduced element: reduced
                return if c.is_one() {
                    element.clone()
                } else {
                    element.iter().map(|v| c * v).collect()
                };
            }
            return self.reduce(dup_mul(a, b, &QQ));
        }
        let (f, denominator) = cleared(a);
        let (g, other) = cleared(b);
        let (_, rest, steps) = divided(&ZZ.dense_mul(&f, &g), &self.integral);
        let denominator: Int = denominator * other * self.integral[0].pow(steps);
        rest.into_iter()
            .map(|c| rat_from_parts(c, denominator.clone()))
            .collect()
    }

    fn exquo(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> PolyResult<AlgebraicElement> {
        Ok(self.mul(a, &self.invert(b)?))
    }

    fn quo(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> PolyResult<AlgebraicElement> {
        self.exquo(a, b)
    }

    fn rem(&self, _a: &AlgebraicElement, b: &AlgebraicElement) -> PolyResult<AlgebraicElement> {
        if b.is_empty() {
            return Err(zero_division(&format!("division by zero in {}", self.name())));
        }
        Ok(Vec::new())
    }

    fn invert(&self, a: &AlgebraicElement) -> PolyResult<AlgebraicElement> {
        if a.is_empty() {
            return Err(zero_division("0 has no inverse"));
        }
        if a.len() == 1 {
            return Ok(vec![recip(&a[0])]);
        }
        let (f, denominator) = if a.len() > self.degree {
            cleared(&dup_rem(a, &self.minpoly, &QQ)?)
        } else {
            cleared(a)
        };
        let mut content: Int = Int::ZERO;
        for c in &f {
            content = gcd(&content, c);
        }
        if content.is_zero() {
            return Err(zero_division("0 has no inverse"));
        }
        let primitive: Vec<Int> = f.iter().map(|c| c / &content).collect();
        let (s, c) = inverse_modulo(&primitive, &self.integral)?;
        let c: Int = c * content;
        Ok(s.into_iter()
            .map(|v| rat_from_parts(v * &denominator, c.clone()))
            .collect())
    }

    fn divides_by_inverse(&self) -> bool {
        true
    }

    fn has_dense_kernels(&self) -> bool {
        true
    }

    /// The product of dense polynomials over the field: a scalar multiple
    /// coefficient by coefficient, otherwise both polynomials over common
    /// denominators multiplied over the integers at once
    /// ([`kronecker_product`]) and each coefficient of the product reduced
    /// once (the same canonical coefficients as the schoolbook product).
    fn dense_mul(&self, f: &[AlgebraicElement], g: &[AlgebraicElement]) -> Vec<AlgebraicElement> {
        if f.is_empty() || g.is_empty() {
            return Vec::new();
        }
        if f.len() == 1 || g.len() == 1 {
            let (c, h) = if f.len() == 1 { (&f[0], g) } else { (&g[0], f) };
            return h.iter().map(|a| self.mul(c, a)).collect();
        }
        let (big_f, a) = cleared_polynomial(f);
        let (big_g, b) = cleared_polynomial(g);
        let denominator: Int = a * b;
        let count: usize = f.len() + g.len() - 1;
        kronecker_product(&big_f, &big_g, self.degree, count)
            .iter()
            .map(|c| self.from_cleared(c, &denominator))
            .collect()
    }

    /// The quotient and the remainder of dense polynomials over the field
    /// (the division of [`super::super::densearith::dup_div`], one inversion
    /// of the leading coefficient).
    fn dense_div(
        &self,
        f: &[AlgebraicElement],
        g: &[AlgebraicElement],
    ) -> PolyResult<(Vec<AlgebraicElement>, Vec<AlgebraicElement>)> {
        if g.is_empty() {
            return Err(zero_division("polynomial division by zero"));
        }
        if f.len() < g.len() {
            return Ok((Vec::new(), f.to_vec()));
        }
        let steps: usize = f.len() - g.len() + 1;
        let inverse: AlgebraicElement = self.invert(&g[0])?;
        let mut quotient: Vec<AlgebraicElement> = vec![Vec::new(); steps];
        let mut remainder: Vec<AlgebraicElement> = f.to_vec();
        for i in 0..steps {
            if remainder[i].is_empty() {
                continue;
            }
            let q: AlgebraicElement = self.mul(&remainder[i], &inverse);
            for (j, c) in g.iter().enumerate().skip(1) {
                if !c.is_empty() {
                    remainder[i + j] = self.sub(&remainder[i + j], &self.mul(&q, c));
                }
            }
            quotient[i] = q;
        }
        Ok((dup_strip(&quotient, self), dup_strip(&remainder[steps..], self)))
    }

    fn has_dense_gcd(&self) -> bool {
        true
    }

    /// The monic gcd of two polynomials over the field: modular
    /// ([`crate::polys::numberfields::modgcd::dup_algebraic_gcd`]), the same
    /// polynomial as the Euclidean algorithm gives.
    fn gcd_dense(&self, f: &[AlgebraicElement], g: &[AlgebraicElement]) -> Vec<AlgebraicElement> {
        if !f.is_empty() && !g.is_empty() {
            if f.len() == 1 || g.len() == 1 {
                return vec![self.one()];
            }
            if self.degree == 1 {
                // the rationals: over QQ itself, by the subresultants over ZZ
                // beyond the smallest degrees
                let rational = |h: &[AlgebraicElement]| -> Vec<Rat> {
                    h.iter().map(|c| c.first().cloned().unwrap_or(Rat::ZERO)).collect()
                };
                let (f_q, g_q) = (rational(f), rational(g));
                let h: Vec<Rat> = if f.len().min(g.len()) > 3 {
                    dup_qq_gcd(&f_q, &g_q)
                } else {
                    dup_euclid(&f_q, &g_q, &QQ).expect("the Euclidean algorithm does not fail over a field")
                };
                return h.iter().map(|c| self.from_rational(c)).collect();
            }
        }
        crate::polys::numberfields::modgcd::dup_algebraic_gcd(f, g, self)
            .expect("the Euclidean algorithm does not fail over a field")
    }

    fn gcd(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> AlgebraicElement {
        if a.is_empty() && b.is_empty() {
            Vec::new()
        } else {
            self.one()
        }
    }

    fn lcm(&self, a: &AlgebraicElement, b: &AlgebraicElement) -> AlgebraicElement {
        if a.is_empty() || b.is_empty() {
            Vec::new()
        } else {
            self.one()
        }
    }

    #[allow(clippy::type_complexity)]
    fn gcdex(
        &self,
        a: &AlgebraicElement,
        b: &AlgebraicElement,
    ) -> PolyResult<(AlgebraicElement, AlgebraicElement, AlgebraicElement)> {
        if !a.is_empty() {
            return Ok((self.invert(a)?, Vec::new(), self.one()));
        }
        if !b.is_empty() {
            return Ok((Vec::new(), self.invert(b)?, self.one()));
        }
        Ok((Vec::new(), Vec::new(), Vec::new()))
    }

    fn canonical_unit(&self, a: &AlgebraicElement) -> AlgebraicElement {
        if a.is_empty() {
            self.one()
        } else {
            self.invert(a).expect("a nonzero element")
        }
    }

    fn factor_dense(
        &self,
        f: &[AlgebraicElement],
    ) -> PolyResult<(AlgebraicElement, Vec<(Vec<AlgebraicElement>, usize)>)> {
        super::super::factortools::dup_ext_factor(f, self)
    }

    fn from_int(&self, n: i64) -> AlgebraicElement {
        self.from_rational(&Rat::from(n))
    }

    fn from_integer(&self, n: &Int) -> AlgebraicElement {
        self.from_rational(&rat_from_int(n))
    }
}

impl ConvertFrom<AlgebraicField> for AlgebraicField {
    /// The same element when the minimal polynomials and the generators
    /// agree (`sqrt(2)` and `-sqrt(2)` have the same minimal polynomial);
    /// otherwise through the image of the generator, which must be a root of
    /// the other field's minimal polynomial ([`AlgebraicField::from_field`]).
    fn convert(&self, a: &AlgebraicElement, k0: &AlgebraicField) -> PolyResult<AlgebraicElement> {
        if k0.minpoly == self.minpoly && k0.alpha_expr == self.alpha_expr {
            return Ok(a.clone());
        }
        self.from_field(a, k0)
    }
}

impl ConvertFrom<RationalField> for AlgebraicField {
    fn convert(&self, a: &Rat, _k0: &RationalField) -> PolyResult<AlgebraicElement> {
        Ok(self.from_rational(a))
    }
}

impl ConvertFrom<IntegerRing> for AlgebraicField {
    fn convert(&self, a: &Int, _k0: &IntegerRing) -> PolyResult<AlgebraicElement> {
        Ok(self.from_integer(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::basic::Head;

    pub(crate) fn sqrt2() -> AlgebraicField {
        let alpha: Basic = Basic::new(Head::Pow, vec![Basic::int(2), Basic::half()]);
        AlgebraicField::new(vec![rat(1, 1), rat(0, 1), rat(-2, 1)], alpha).unwrap()
    }

    /// (the bug: `sqrt(2)` and `-sqrt(2)`, of the same minimal polynomial,
    /// were identified)
    #[test]
    fn the_conversion_knows_the_generators() {
        let k = sqrt2();
        let minus: Basic = crate::core::mul::neg(&k.alpha_expr).unwrap();
        let k_minus = AlgebraicField::new(k.minpoly.clone(), minus).unwrap();
        assert_eq!(k.convert(&k.alpha(), &sqrt2()).unwrap(), k.alpha());
        match k.convert(&k_minus.alpha(), &k_minus) {
            Ok(value) => assert_eq!(value, k.neg(&k.alpha())),
            Err(error) => assert!(matches!(error, crate::error::PolyError::Value(_))),
        }
    }

    /// Computed over the integers: against the arithmetic of the
    /// polynomials over `QQ` modulo the minimal polynomial.
    #[test]
    fn products_and_inverses_over_a_common_denominator() {
        use crate::polys::euclidtools::dup_invert;
        // irreducible by Eisenstein's criterion at 2, the leading coefficient odd
        for m in [
            vec![rat(1, 1), rat(6, 7)],
            vec![rat(1, 1), rat(4, 9), rat(-2, 3)],
            vec![rat(1, 1), rat(-8, 5), rat(0, 1), rat(6, 5)],
            vec![rat(1, 1), rat(2, 3), rat(0, 1), rat(0, 1), rat(4, 3), rat(10, 3)],
        ] {
            let k = AlgebraicField::new(m.clone(), Basic::one()).unwrap();
            let samples: Vec<Vec<Rat>> = (0..12i64)
                .map(|s| {
                    let n: i64 = 1 + s % (k.degree as i64);
                    dup_strip(
                        &(0..n)
                            .map(|i| rat((7 * s + 5 * i * i + 3) % 11 - 5, 1 + (s + 2 * i) % 6))
                            .collect::<Vec<Rat>>(),
                        &QQ,
                    )
                })
                .collect();
            for a in &samples {
                for b in &samples {
                    assert_eq!(k.mul(a, b), dup_rem(&dup_mul(a, b, &QQ), &m, &QQ).unwrap());
                }
                if !a.is_empty() {
                    let inverse = k.invert(a).unwrap();
                    assert_eq!(inverse, dup_invert(a, &m, &QQ).unwrap());
                    assert_eq!(
                        dup_monic(&[a.clone(), k.alpha()], &k).unwrap(),
                        vec![k.one(), k.mul(&k.alpha(), &inverse)]
                    );
                }
            }
        }
    }

    #[test]
    fn doctests() {
        let k = sqrt2();
        let a: AlgebraicElement = vec![rat(1, 1), rat(1, 1)]; // 1 + sqrt(2)
        assert_eq!(k.mul(&a, &a), vec![rat(2, 1), rat(3, 1)]);
        assert_eq!(k.invert(&a).unwrap(), vec![rat(1, 1), rat(-1, 1)]);
        assert_eq!(k.norm(&a), rat(-1, 1));
        assert_eq!(k.minimal_polynomial(&a), vec![rat(1, 1), rat(-2, 1), rat(-1, 1)]);
        assert_eq!(k.mul(&k.alpha(), &k.alpha()), vec![rat(2, 1)]);
        assert!(k.invert(&Vec::new()).is_err());
        assert!(AlgebraicField::new(vec![rat(2, 1), rat(0, 1)], Basic::one()).is_err());
        // a polynomial which is not irreducible: a zero divisor has no inverse
        let ring = AlgebraicField::new(vec![rat(1, 1), rat(0, 1), rat(0, 1), rat(-1, 1)], Basic::one()).unwrap();
        assert!(ring.invert(&vec![rat(1, 1), rat(-1, 1)]).is_err());
        // degree one: alpha is the rational root
        let q = AlgebraicField::new(vec![rat(1, 1), rat(-3, 1)], Basic::int(3)).unwrap();
        assert_eq!(q.alpha(), vec![rat(3, 1)]);
        assert_eq!(
            k.characteristic_polynomial(&vec![rat(3, 1)]),
            vec![rat(1, 1), rat(-6, 1), rat(9, 1)]
        );
    }
}
