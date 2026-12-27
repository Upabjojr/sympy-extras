//! Port of `sympy_extras/polys/numberfields/cyclotomic.py`: the minimal
//! polynomials of the numbers of a cyclotomic field.
//!
//! An expression built by sums, products and integer powers from the
//! rationals, `I`, the square roots of rationals, the golden ratio and the
//! trigonometric functions (`cos`, `sin`, `tan`, `sec`, `csc`, `cot`) and
//! `exp(I*pi*c)` at rational multiples of `pi` lies in a cyclotomic field
//! `Q(zeta_N)`: `exp(I*pi*p/q) = zeta_N**(p*N/(2*q))` when `2*q | N`, `cos`
//! and `sin` are `(z + 1/z)/2` and `(z - 1/z)/(2*I)`, `I = zeta_N**(N/4)`,
//! and the square root of a prime `p` is a Gauss sum [1]: `sum((a/p)
//! zeta_p**a)` is `sqrt(p)` for `p = 1 mod 4` and `I*sqrt(p)` for `p = 3 mod
//! 4`, and `sqrt(2) = zeta_8 + 1/zeta_8`.
//!
//! The number is computed exactly as a polynomial in `zeta_N` of degree
//! below `phi(N)`, reduced modulo the cyclotomic polynomial `Phi_N` (an
//! exact zero test: sympy/sympy#31643, where composing the minimal
//! polynomials of the terms by resultants took minutes on sums of five
//! terms). Its conjugates are the images under `zeta_N -> zeta_N**k`,
//! `gcd(k, N) = 1`; their product `prod_k (x - sigma_k(alpha))`, the
//! characteristic polynomial of `alpha`, is a power of the minimal
//! polynomial [2]. It is computed numerically for the algebraic integer
//! `D*alpha` (`D` the common denominator of the coefficients) and its
//! integer coefficients are rounded, at a precision above the bound
//! `(1 + B)**phi(N)` of the coefficients (`B` the sum of the absolute values
//! of the coefficients of `D*alpha`); the minimal polynomial is its
//! square-free part. The result is checked numerically against the value of
//! the expression.
//!
//! [1] K. Ireland, M. Rosen, *A Classical Introduction to Modern Number
//! Theory*, 2nd ed., Springer, 1990, Chapter 6 (Gauss sums).
//! [2] H. Cohen, *A Course in Computational Algebraic Number Theory*,
//! Springer, 1993, Section 4.3 (the characteristic polynomial of an element
//! of a number field).

use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, numeric_value, parts, real_int, Complex, Real};
use crate::core::mul::mul;
use crate::error::PolyResult;
use crate::numbers::*;

use super::super::densearith::{dup_mul, dup_quo};
use super::super::densetools::dup_primitive;
use super::super::domains::{QQ, ZZ};
use super::super::euclidtools::dup_invert;
use super::super::sqfreetools::dup_sqf_part;

/// The largest degree `phi(N)` of the fields used.
const MAX_DEGREE: u64 = 400;

/// The largest trial divisor of [`factor`].
const MAX_TRIAL: u64 = 1_000_000;

/// The bits of the products beyond the working precision of the Python,
/// where every value is rounded once: the powers of `zeta` are products.
const GUARD: usize = 32;

/// The functions of an angle; the exponential is apart.
const ANGLES: [Function; 6] = [
    Function::Cos,
    Function::Sin,
    Function::Tan,
    Function::Sec,
    Function::Csc,
    Function::Cot,
];

/// The function of an angle at the root of `e`, `None` for another node.
fn angle_function(e: &Basic) -> Option<Function> {
    ANGLES.into_iter().find(|f| e.is_function(*f))
}

/// `c` with the argument `c*pi` (`c*I*pi` when `imaginary`)
/// (`_rational_multiple_of_pi`).
fn rational_multiple_of_pi(argument: &Basic, imaginary: bool) -> PolyResult<Option<Rat>> {
    let (c, rest) = crate::core::expr::as_coeff_mul(argument);
    let want: Basic = if imaginary {
        mul(&[Basic::imaginary_unit(), Basic::pi()])?
    } else {
        Basic::pi()
    };
    Ok(c.as_rational().filter(|_| rest == want).cloned())
}

/// The prime factors of `n > 0`, increasing, by trial division up to
/// 10**6; `None` when a larger prime factor is left (`_factor`).
fn factor(n: &Int) -> Option<Vec<(Int, u32)>> {
    let mut n: Int = n.clone();
    let mut factors: Vec<(Int, u32)> = Vec::new();
    let mut d: u64 = 2;
    loop {
        let divisor: Int = Int::from(d);
        if &divisor * &divisor > n {
            break;
        }
        let mut k: u32 = 0;
        while (&n % &divisor).is_zero() {
            k += 1;
            n = &n / &divisor;
        }
        if k > 0 {
            factors.push((divisor, k));
        }
        d += if d == 2 { 1 } else { 2 };
        if d > MAX_TRIAL {
            return None;
        }
    }
    if n > Int::ONE {
        factors.push((n, 1));
    }
    Some(factors)
}

/// `(primes, s)` with `sqrt(|r|) = s*sqrt(prod(primes))`, `s` rational
/// (`_squarefree_primes`).
fn squarefree_primes(r: &Rat) -> Option<(Vec<Int>, Rat)> {
    let n: Int = abs(&numer(r)) * denom(r);
    if n.is_zero() {
        // sqrt(0) is evaluated by the constructors
        return None;
    }
    let factors: Vec<(Int, u32)> = factor(&n)?;
    let primes: Vec<Int> = factors
        .iter()
        .filter(|(_, k)| k % 2 == 1)
        .map(|(p, _)| p.clone())
        .collect();
    let mut square: Int = Int::ONE;
    for (p, k) in &factors {
        square *= p.pow((k / 2) as usize);
    }
    Some((primes, rat_from_parts(square, denom(r))))
}

/// The exponent of a square root to an integer power, `n` of `n/2`.
fn half_integer(exponent: &Basic) -> Option<Int> {
    let r: &Rat = exponent.as_rational()?;
    (denom(r) == Int::from(2u8)).then(|| numer(r))
}

/// The `N` of a cyclotomic field containing `e`; `None` for an expression
/// of another shape (`_level`).
fn level(e: &Basic) -> PolyResult<Option<Int>> {
    if e.as_rational().is_some() {
        return Ok(Some(Int::ONE));
    }
    match e.head() {
        Head::ImaginaryUnit => return Ok(Some(Int::from(4u8))),
        Head::GoldenRatio => return Ok(Some(Int::from(5u8))),
        Head::Add | Head::Mul => {
            let mut total: Int = Int::ONE;
            for a in e.args() {
                let Some(n) = level(a)? else {
                    return Ok(None);
                };
                total = lcm(&total, &n);
            }
            return Ok(Some(total));
        }
        Head::Pow => {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            if exponent.as_rational().is_some_and(rat_is_integer) {
                return level(base);
            }
            let (Some(_), Some(b)) = (half_integer(exponent), base.as_rational()) else {
                return Ok(None);
            };
            let Some((primes, _)) = squarefree_primes(b) else {
                return Ok(None);
            };
            let mut total: Int = Int::from(if rat_is_negative(b) { 4u8 } else { 1u8 });
            for p in &primes {
                let n: Int = if *p == Int::from(2u8) {
                    Int::from(8u8)
                } else if mod_floor(p, &Int::from(4u8)) == Int::ONE {
                    p.clone()
                } else {
                    Int::from(4u8) * p
                };
                total = lcm(&total, &n);
            }
            return Ok(Some(total));
        }
        _ => {}
    }
    if let Some(f) = angle_function(e) {
        let Some(c) = rational_multiple_of_pi(&e.args()[0], false)? else {
            return Ok(None);
        };
        let n: Int = Int::from(2u8) * denom(&c);
        return Ok(Some(if matches!(f, Function::Cos | Function::Sec) {
            n
        } else {
            lcm(&n, &Int::from(4u8))
        }));
    }
    if e.is_function(Function::Exp) {
        let found: Option<Rat> = rational_multiple_of_pi(&e.args()[0], true)?;
        return Ok(found.map(|c| Int::from(2u8) * denom(&c)));
    }
    Ok(None)
}

/// Whether `e` has a trigonometric or an exponential function
/// (`_has_angle`).
fn has_angle(e: &Basic) -> bool {
    angle_function(e).is_some() || e.is_function(Function::Exp) || e.args().iter().any(has_angle)
}

/// `Phi_N`, highest degree first: the product of `(x**d - 1)**mu(N/d)` over
/// the divisors `d` of `N` (`_cyclotomic_polynomial`).
fn cyclotomic_polynomial(n: usize) -> PolyResult<Vec<Int>> {
    let mut numerator: Vec<Int> = vec![Int::ONE];
    let mut denominator: Vec<Int> = vec![Int::ONE];
    for d in (1..=n).filter(|d| n % d == 0) {
        let factors: Vec<(Int, u32)> = factor(&Int::from(n / d)).unwrap_or_default();
        if factors.iter().any(|(_, k)| *k > 1) {
            continue;
        }
        let mut binomial: Vec<Int> = vec![Int::ZERO; d + 1];
        binomial[0] = Int::ONE;
        binomial[d] = -Int::ONE;
        if factors.len() % 2 == 0 {
            numerator = dup_mul(&numerator, &binomial, &ZZ);
        } else {
            denominator = dup_mul(&denominator, &binomial, &ZZ);
        }
    }
    dup_quo(&numerator, &denominator, &ZZ)
}

/// `Q(zeta_N)`: the elements are the coefficients of a polynomial in
/// `zeta_N` of degree below `phi(N)`, lowest degree first (`_Field`).
struct Field {
    n: usize,
    modulus: Vec<Int>,
    degree: usize,
    /// `zeta**j` reduced, for `0 <= j < N`
    powers: Vec<Vec<Int>>,
}

type Element = Vec<Rat>;

impl Field {
    fn new(n: usize) -> PolyResult<Field> {
        let modulus: Vec<Int> = cyclotomic_polynomial(n)?;
        let phi: Vec<Int> = modulus.iter().rev().cloned().collect();
        let degree: usize = phi.len() - 1;
        let mut powers: Vec<Vec<Int>> = Vec::new();
        let mut current: Vec<Int> = vec![Int::ZERO; degree];
        current[0] = Int::ONE;
        for _ in 0..n {
            // times zeta: shift, and reduce zeta**n = -sum(phi_k zeta**k)
            let top: Int = current[degree - 1].clone();
            let mut shifted: Vec<Int> = vec![Int::ZERO];
            shifted.extend(current[..degree - 1].iter().cloned());
            if !top.is_zero() {
                for (s, c) in shifted.iter_mut().zip(&phi) {
                    *s -= &top * c;
                }
            }
            powers.push(std::mem::replace(&mut current, shifted));
        }
        Ok(Field {
            n,
            modulus,
            degree,
            powers,
        })
    }

    fn constant(&self, c: Rat) -> Element {
        let mut out: Element = vec![Rat::ZERO; self.degree];
        out[0] = c;
        out
    }

    /// `zeta**k`.
    fn zeta(&self, k: &Int) -> Element {
        let j: Int = mod_floor(k, &Int::from(self.n));
        let j: usize = usize::try_from(&j).unwrap_or(0);
        self.powers[j].iter().map(rat_from_int).collect()
    }

    /// `zeta**k` for a small exponent.
    fn zeta_at(&self, k: i64) -> Element {
        self.zeta(&Int::from(k))
    }

    /// `zeta**(-N/4)`, that is `-I`.
    fn minus_i(&self) -> Element {
        self.zeta_at(-((self.n / 4) as i64))
    }

    fn add(&self, a: &[Rat], b: &[Rat]) -> Element {
        a.iter().zip(b).map(|(u, v)| u + v).collect()
    }

    fn scale(&self, a: &[Rat], c: &Rat) -> Element {
        a.iter().map(|u| u * c).collect()
    }

    fn mul(&self, a: &[Rat], b: &[Rat]) -> Element {
        let mut product: Vec<Rat> = vec![Rat::ZERO; 2 * self.degree - 1];
        for (i, u) in a.iter().enumerate() {
            if u.is_zero() {
                continue;
            }
            for (j, v) in b.iter().enumerate() {
                if !v.is_zero() {
                    product[i + j] = &product[i + j] + u * v;
                }
            }
        }
        let mut result: Element = vec![Rat::ZERO; self.degree];
        for (j, c) in product.iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            for (r, w) in result.iter_mut().zip(&self.powers[j % self.n]) {
                if !w.is_zero() {
                    *r = &*r + c * rat_from_int(w);
                }
            }
        }
        result
    }

    /// The inverse, by the extended Euclidean algorithm with `Phi_N`;
    /// `None` for zero.
    fn inverse(&self, a: &[Rat]) -> PolyResult<Option<Element>> {
        let f: Vec<Rat> = a.iter().rev().skip_while(|c| c.is_zero()).cloned().collect();
        if f.is_empty() {
            return Ok(None);
        }
        let modulus: Vec<Rat> = self.modulus.iter().map(rat_from_int).collect();
        let mut inverse: Element = dup_invert(&f, &modulus, &QQ)?;
        inverse.reverse();
        inverse.resize(self.degree, Rat::ZERO);
        Ok(Some(inverse))
    }

    fn power(&self, a: &[Rat], k: &Int) -> PolyResult<Option<Element>> {
        let (mut base, mut k): (Element, Int) = (a.to_vec(), k.clone());
        if is_negative(&k) {
            let Some(inverse) = self.inverse(a)? else {
                return Ok(None);
            };
            base = inverse;
            k = -k;
        }
        let mut result: Element = self.constant(Rat::ONE);
        while !k.is_zero() {
            crate::timeout::check()?;
            if bit(&k, 0) {
                result = self.mul(&result, &base);
            }
            k >>= 1;
            if !k.is_zero() {
                base = self.mul(&base, &base);
            }
        }
        Ok(Some(result))
    }

    /// The positive square root of the prime `p` (`4*p`, `p` or 8 divides
    /// `N`: [`level`]).
    fn sqrt_prime(&self, p: &Int) -> Element {
        let p: usize = usize::try_from(p).unwrap_or(2);
        if p == 2 {
            let k: i64 = (self.n / 8) as i64;
            return self.add(&self.zeta_at(k), &self.zeta_at(-k));
        }
        let squares: std::collections::BTreeSet<usize> = (1..p).map(|a| a * a % p).collect();
        let mut g: Element = vec![Rat::ZERO; self.degree];
        for a in 1..p {
            let legendre: Rat = if squares.contains(&a) { Rat::ONE } else { -Rat::ONE };
            g = self.add(&g, &self.scale(&self.zeta_at((a * (self.n / p)) as i64), &legendre));
        }
        if p % 4 == 1 {
            return g;
        }
        // g = i sqrt(p)
        self.mul(&g, &self.minus_i())
    }

    /// The exponent of `zeta_N` of `exp(I*pi*c)`.
    fn exponent(&self, c: &Rat) -> Int {
        numer(c) * (Int::from(self.n) / (Int::from(2u8) * denom(c)))
    }

    /// The element of an expression accepted by [`level`]; `None` for
    /// another one and at a pole.
    fn element(&self, e: &Basic) -> PolyResult<Option<Element>> {
        crate::timeout::check()?;
        if let Some(r) = e.as_rational() {
            return Ok(Some(self.constant(r.clone())));
        }
        match e.head() {
            Head::ImaginaryUnit => return Ok(Some(self.zeta_at((self.n / 4) as i64))),
            Head::GoldenRatio => {
                // (1 + sqrt(5))/2
                let twice: Element = self.add(&self.constant(Rat::ONE), &self.sqrt_prime(&Int::from(5u8)));
                return Ok(Some(self.scale(&twice, &rat(1, 2))));
            }
            Head::Add | Head::Mul => {
                let is_sum: bool = matches!(e.head(), Head::Add);
                let mut result: Option<Element> = None;
                for a in e.args() {
                    let Some(v) = self.element(a)? else {
                        return Ok(None);
                    };
                    result = Some(match result {
                        None => v,
                        Some(r) if is_sum => self.add(&r, &v),
                        Some(r) => self.mul(&r, &v),
                    });
                }
                return Ok(result);
            }
            Head::Pow => {
                let (base, exponent) = (&e.args()[0], &e.args()[1]);
                if let Some(k) = exponent.as_rational().filter(|r| rat_is_integer(r)) {
                    return match self.element(base)? {
                        Some(b) => self.power(&b, &numer(k)),
                        None => Ok(None),
                    };
                }
                let (Some(k), Some(b)) = (half_integer(exponent), base.as_rational()) else {
                    return Ok(None);
                };
                let Some((primes, s)) = squarefree_primes(b) else {
                    return Ok(None);
                };
                let mut root: Element = self.constant(s);
                for p in &primes {
                    root = self.mul(&root, &self.sqrt_prime(p));
                }
                if rat_is_negative(b) {
                    root = self.mul(&root, &self.zeta_at((self.n / 4) as i64));
                }
                return self.power(&root, &k);
            }
            _ => {}
        }
        if let Some(f) = angle_function(e) {
            let Some(c) = rational_multiple_of_pi(&e.args()[0], false)? else {
                return Ok(None);
            };
            let k: Int = self.exponent(&c);
            let (z, w): (Element, Element) = (self.zeta(&k), self.zeta(&-k));
            let half: Rat = rat(1, 2);
            let cos: Element = self.scale(&self.add(&z, &w), &half);
            // (needs I in the field: only for the functions which use it)
            let sin = || -> Element {
                let difference: Element = self.add(&z, &self.scale(&w, &-Rat::ONE));
                self.mul(&self.scale(&difference, &half), &self.minus_i())
            };
            let quotient = |a: &Element, b: &Element| -> PolyResult<Option<Element>> {
                Ok(self.inverse(b)?.map(|inverse| self.mul(a, &inverse)))
            };
            return match f {
                Function::Cos => Ok(Some(cos)),
                Function::Sin => Ok(Some(sin())),
                Function::Sec => self.inverse(&cos),
                Function::Csc => self.inverse(&sin()),
                Function::Tan => quotient(&sin(), &cos),
                _ => quotient(&cos, &sin()),
            };
        }
        if e.is_function(Function::Exp) {
            let found: Option<Rat> = rational_multiple_of_pi(&e.args()[0], true)?;
            return Ok(found.map(|c| self.zeta(&self.exponent(&c))));
        }
        Ok(None)
    }
}

/// `|x| <= 2**(-k)` for a float.
fn below(x: &Real, k: usize, prec: usize) -> bool {
    let bound: Real = real_int(&Int::ONE, prec) / real_int(&(Int::ONE << k), prec);
    *x <= bound && *x >= -bound
}

/// `prod_k (x - a(zeta**k))` over the units `k` modulo `N`, for integer
/// coefficients `a`: numerically, at a precision above the bound of its
/// coefficients, then rounded; `None` when a rounding is not clean
/// (`_characteristic_polynomial`).
fn characteristic_polynomial(field: &Field, a: &[Int]) -> PolyResult<Option<Vec<Int>>> {
    let (modulus, degree): (usize, usize) = (field.n, field.degree);
    let bound: Int = a.iter().fold(Int::ONE, |total, c| total + abs(c));
    let bits_needed: usize = degree * bits(&bound) as usize + 4 * bits(&Int::from(degree)) as usize + 64;
    for prec in [bits_needed, 2 * bits_needed] {
        let wp: usize = prec + GUARD;
        let zero: Real = real_int(&Int::ZERO, wp);
        let angle: Real = Real::pi(wp) * real_int(&Int::from(2u8), wp) / real_int(&Int::from(modulus), wp);
        let first: Complex = complex(zero, angle).exp();
        let mut omega: Vec<Complex> = vec![complex_real(real_int(&Int::ONE, wp), wp)];
        for j in 1..modulus {
            let next: Complex = &omega[j - 1] * &first;
            omega.push(next);
        }
        let null: Complex = complex_real(real_int(&Int::ZERO, wp), wp);
        let mut coefficients: Vec<Complex> = vec![omega[0].clone()];
        for k in (1..modulus).filter(|k| gcd(&Int::from(*k), &Int::from(modulus)) == Int::ONE) {
            crate::timeout::check()?;
            let mut value: Complex = null.clone();
            for (j, c) in a.iter().enumerate() {
                if !c.is_zero() {
                    value = &value + &(&complex_real(real_int(c, wp), wp) * &omega[(j * k) % modulus]);
                }
            }
            // times (x - value), highest degree first
            let mut shifted: Vec<Complex> = coefficients.clone();
            shifted.push(null.clone());
            for (s, c) in shifted.iter_mut().skip(1).zip(&coefficients) {
                *s = &*s - &(&value * c);
            }
            coefficients = shifted;
        }
        let rounded: Option<Vec<Int>> = coefficients
            .iter()
            .map(|c| {
                let (re, im) = parts(c);
                let r: Int = re.to_int().value();
                let rest: Real = re - real_int(&r, wp);
                (below(&rest, 20, wp) && below(&im, 20, wp)).then_some(r)
            })
            .collect();
        if rounded.is_some() {
            return Ok(rounded);
        }
    }
    Ok(None)
}

/// The minimal polynomial (primitive, positive leading coefficient, highest
/// degree first) of a number of a cyclotomic field built from angles (see
/// the module); `None` when `e` has no trigonometric or exponential atom,
/// another shape, a field of degree above `MAX_DEGREE`, or when a step fails
/// (the composition by resultants is then used)
/// (`cyclotomic_minimal_polynomial`). `cos(pi/5)` is already a radical: no
/// angle.
///
/// The Python stops on an assertion when `N` has a prime factor above 10**6
/// after another one; here `None`, the field being far too large.
pub fn cyclotomic_minimal_polynomial(e: &Basic) -> PolyResult<Option<Vec<Int>>> {
    if !has_angle(e) {
        return Ok(None);
    }
    let Some(mut n) = level(e)? else {
        return Ok(None);
    };
    if bit(&n, 0) {
        n *= Int::from(2u8);
    }
    let Some(factors) = factor(&n) else {
        return Ok(None);
    };
    let mut totient: Int = n.clone();
    for (p, _) in &factors {
        totient = totient / p * (p - Int::ONE);
    }
    if totient > Int::from(MAX_DEGREE) {
        return Ok(None);
    }
    let Ok(n) = usize::try_from(&n) else {
        return Ok(None);
    };
    let field: Field = Field::new(n)?;
    let Some(value) = field.element(e)? else {
        return Ok(None);
    };
    if value.iter().all(|c| c.is_zero()) {
        return Ok(Some(vec![Int::ONE, Int::ZERO]));
    }
    if value[1..].iter().all(|c| c.is_zero()) {
        return Ok(Some(sign(vec![denom(&value[0]), -numer(&value[0])])));
    }
    let common: Int = value.iter().fold(Int::ONE, |d, c| lcm(&d, &denom(c)));
    let integral: Vec<Int> = value.iter().map(|c| numer(c) * (&common / denom(c))).collect();
    let Some(charpoly) = characteristic_polynomial(&field, &integral)? else {
        return Ok(None);
    };
    let m: Vec<Int> = dup_sqf_part(&charpoly, &ZZ);
    // the minimal polynomial of alpha = (D alpha)/D: m(D x)
    let d: usize = m.len() - 1;
    let scaled: Vec<Int> = m.iter().enumerate().map(|(i, c)| c * common.pow(d - i)).collect();
    let result: Vec<Int> = sign(dup_primitive(&scaled, &ZZ).1);
    Ok(vanishes(&result, e).then_some(result))
}

fn sign(f: Vec<Int>) -> Vec<Int> {
    if f.first().is_some_and(is_negative) {
        return f.into_iter().map(|c| -c).collect();
    }
    f
}

/// Whether `f` is numerically zero at `e` next to the sizes of its terms (a
/// check of the exact computation) (`_vanishes`).
fn vanishes(f: &[Int], e: &Basic) -> bool {
    let prec: usize = 256;
    let Some(value) = numeric_value(e, prec) else {
        return false;
    };
    let modulus = |z: &Complex| -> Real {
        let (a, b) = parts(z);
        (&a * &a + &b * &b).sqrt()
    };
    let size: Real = modulus(&value);
    let mut s: Complex = complex_real(real_int(&Int::ZERO, prec), prec);
    let mut scale: Real = real_int(&Int::ZERO, prec);
    for c in f {
        s = &(&s * &value) + &complex_real(real_int(c, prec), prec);
        scale = &scale * &size + real_int(&abs(c), prec);
    }
    modulus(&s) * real_int(&(Int::ONE << 200usize), prec) <= scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyclotomic_polynomials() {
        let ints = |v: &[i64]| -> Vec<Int> { v.iter().map(|c| Int::from(*c)).collect() };
        assert_eq!(cyclotomic_polynomial(1).unwrap(), ints(&[1, -1]));
        assert_eq!(cyclotomic_polynomial(12).unwrap(), ints(&[1, 0, -1, 0, 1]));
        assert_eq!(cyclotomic_polynomial(105).unwrap().len(), 49);
        assert!(cyclotomic_polynomial(105).unwrap().contains(&Int::from(-2)));
    }

    #[test]
    fn square_roots_in_the_field() {
        // N = 840 holds the square roots of 2, 3, 5, 7
        let field: Field = Field::new(840).unwrap();
        for p in [2i64, 3, 5, 7] {
            let root: Element = field.sqrt_prime(&Int::from(p));
            assert_eq!(field.mul(&root, &root), field.constant(rat(p, 1)));
        }
    }

    #[test]
    fn sums_of_angles() {
        let ints = |v: &[i64]| -> Vec<Int> { v.iter().map(|c| Int::from(*c)).collect() };
        let angle = |p: i64, q: i64| mul(&[Basic::from_rational(rat(p, q)), Basic::pi()]).unwrap();
        let cos = crate::functions::elementary::trigonometric::cos(&angle(1, 7)).unwrap();
        let root = crate::core::power::pow(&Basic::int(3), &Basic::half()).unwrap();
        let e: Basic = crate::core::add::add(&[cos, root.clone()]).unwrap();
        assert_eq!(
            cyclotomic_minimal_polynomial(&e).unwrap(),
            Some(ints(&[64, -64, -624, 432, 1640, -536, -1079]))
        );
        assert_eq!(cyclotomic_minimal_polynomial(&root).unwrap(), None);
    }
}
