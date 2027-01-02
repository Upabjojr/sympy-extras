//! Port of `sympy_extras/integrals/risch/rationaltools.py` (SymPy's
//! `rationaltools` in the version of Aaron Meurer's pull requests):
//! integration of rational functions by Hermite's reduction
//! (Horowitz–Ostrogradsky) and the logarithmic part of Lazard, Rioboo and
//! Trager, with Rioboo's conversion of the complex logarithms to real
//! arctangents (where the parts of the roots have no form without `I`, with
//! the real parts as `CRootOf` and Rioboo's algorithm over `QQ(u, v)`:
//! [`real_parts_form`]). The coefficients are rational (`QQ`) or expressions of the
//! core (`EX`, or `EXR` when they have square roots of numbers); rational
//! functions of parameters have the arithmetic of the field `QQ(a, ...)`
//! and the forms of `EX` ([`ParameterField`]). The algorithms are generic
//! over the domain.
//!
//! References: M. Bronstein, Symbolic Integration I, 2nd ed., Springer
//! 2005, pp. 35-70.

#![allow(clippy::type_complexity, clippy::needless_range_loop, clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_numer_denom, is, is_true};
use crate::core::symbol::Dummy;
use crate::error::{value_error, zero_division, PolyError, PolyResult};
use crate::numbers::*;
use crate::polys::densearith::{dup_add, dup_div, dup_exquo, dup_mul, dup_neg, dup_rem, dup_sub};
use crate::polys::densebasic::{dup_LC, dup_degree, dup_strip};
use crate::polys::densetools::{dup_clear_denoms, dup_diff, dup_integrate, dup_monic};
use crate::polys::domains::expressiondomain::{ex_normal, ExpressionDomain, EX, EXR};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;
use crate::polys::domains::{Domain, PolynomialRing, RationalField, QQ, ZZ};
use crate::polys::euclidtools::{dup_gcd, dup_gcdex, dup_inner_subresultants, dup_invert};
use crate::polys::rings::Terms;
use crate::polys::rootoftools::{expr_of_coefficients, has_radical_number, polynomial_coefficients, root_sum};
use crate::polys::sqfreetools::{dup_sqf_list, dup_sqf_part};

type R = PolyResult<Basic>;

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn inv(e: &Basic) -> R {
    crate::core::power::pow(e, &Basic::negative_one())
}
fn cancel(e: &Basic, gens: &[Basic]) -> R {
    crate::polys::polytools::cancel(e, gens)
}

fn is_rational(cs: &[Basic]) -> bool {
    cs.iter().all(|c| c.is_rational_class())
}

fn qq(cs: &[Basic]) -> PolyResult<Vec<Rat>> {
    let values: Vec<Rat> = cs.iter().map(|c| QQ.from_expr(c)).collect::<PolyResult<_>>()?;
    Ok(dup_strip(&values, &QQ))
}

fn ex(cs: &[Basic], k: &ExpressionDomain) -> Vec<Basic> {
    dup_strip(cs, k)
}

/// An element of [`ParameterField`].
type Fraction = SparseFracElement<RationalField>;

/// The numerators and the denominators of the elements which were written,
/// with their expressions.
type Written = HashMap<(Terms<Rat>, Terms<Rat>), Basic>;

/// `QQ(a, ...)` with the expressions of `EX`: the arithmetic on the sparse
/// polynomials (each operation of `EX` cancels expressions, a hundred times
/// slower), the elements written in the normal form which `EX` gives them
/// (`_ParameterField`).
#[derive(Clone, Debug, PartialEq)]
struct ParameterField {
    field: SparseFractionField<RationalField>,
    parameters: Vec<Basic>,
    written: Rc<RefCell<Written>>,
}

impl ParameterField {
    fn new(parameters: Vec<Basic>) -> ParameterField {
        let names: Vec<String> = (0..parameters.len()).map(|i| format!("y{}", i)).collect();
        ParameterField {
            field: SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names)),
            parameters,
            written: Rc::new(RefCell::new(HashMap::new())),
        }
    }

    fn polynomial_expr(&self, terms: &Terms<Rat>) -> R {
        let mut parts: Vec<Basic> = Vec::new();
        for (m, c) in terms {
            let mut factors: Vec<Basic> = vec![Basic::from_rational(c.clone())];
            for (y, k) in self.parameters.iter().zip(m) {
                if *k > 0 {
                    factors.push(crate::core::power::pow(y, &Basic::int(i64::from(*k)))?);
                }
            }
            parts.push(mul(&factors)?);
        }
        add(&parts)
    }

    fn polynomial(&self, coefficients: &[Basic]) -> PolyResult<Vec<Fraction>> {
        let found: Vec<Fraction> = coefficients
            .iter()
            .map(|c| self.from_expr(c))
            .collect::<PolyResult<_>>()?;
        Ok(dup_strip(&found, self))
    }
}

impl Domain for ParameterField {
    type Elem = Fraction;

    fn to_expr(&self, a: &Fraction) -> R {
        let key: (Terms<Rat>, Terms<Rat>) = (a.numer.terms.clone(), a.denom.terms.clone());
        let known: Option<Basic> = self.written.borrow().get(&key).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let mut found: Basic = self.polynomial_expr(&a.numer.terms)?;
        if !self.field.ring.is_one(&a.denom) {
            found = ex_normal(&mul(&[found, inv(&self.polynomial_expr(&a.denom.terms)?)?])?)?;
        }
        self.written.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn from_expr(&self, e: &Basic) -> PolyResult<Fraction> {
        if let Some(q) = e.as_rational().filter(|_| e.is_rational_class()) {
            return Ok(if q.is_zero() {
                self.field.zero()
            } else {
                self.field.from_ring(&self.field.ring.ring.ground(q.clone()))
            });
        }
        if let Some(i) = self.parameters.iter().position(|p| p == e) {
            return Ok(self.field.gens()[i].clone());
        }
        if e.is_pow() && e.args()[1].is_integer_value() {
            let exponent: Option<i64> = e.args()[1].as_rational().and_then(|v| i64::try_from(&numer(v)).ok());
            let Some(n) = exponent else {
                return Err(value_error(format!("the exponent of {} is too large", e)));
            };
            return self.field.pow_signed(&self.from_expr(&e.args()[0])?, n);
        }
        if !e.is_add() && !e.is_mul() {
            return Err(value_error(format!("{} is not a rational function", e)));
        }
        let mut result: Fraction = if e.is_add() { self.zero() } else { self.one() };
        for part in e.args() {
            let value: Fraction = self.from_expr(part)?;
            result = if e.is_add() {
                self.add(&result, &value)
            } else {
                self.mul(&result, &value)
            };
        }
        Ok(result)
    }

    fn is_negative(&self, a: &Fraction) -> bool {
        self.to_expr(a)
            .is_ok_and(|e| crate::core::printing::could_extract_minus_sign(&e))
    }

    // -- the arithmetic of the field of fractions

    fn name(&self) -> String {
        self.field.name()
    }
    fn is_field(&self) -> bool {
        true
    }
    fn is_ordered(&self) -> bool {
        self.field.is_ordered()
    }
    fn characteristic(&self) -> Int {
        self.field.characteristic()
    }
    fn zero(&self) -> Fraction {
        self.field.zero()
    }
    fn one(&self) -> Fraction {
        self.field.one()
    }
    fn is_zero(&self, a: &Fraction) -> bool {
        self.field.is_zero(a)
    }
    fn is_one(&self, a: &Fraction) -> bool {
        self.field.is_one(a)
    }
    fn is_unit(&self, a: &Fraction) -> bool {
        self.field.is_unit(a)
    }
    fn add(&self, a: &Fraction, b: &Fraction) -> Fraction {
        self.field.add(a, b)
    }
    fn sub(&self, a: &Fraction, b: &Fraction) -> Fraction {
        self.field.sub(a, b)
    }
    fn neg(&self, a: &Fraction) -> Fraction {
        self.field.neg(a)
    }
    fn mul(&self, a: &Fraction, b: &Fraction) -> Fraction {
        self.field.mul(a, b)
    }
    fn pow(&self, a: &Fraction, n: u64) -> Fraction {
        self.field.pow(a, n)
    }
    fn pow_signed(&self, a: &Fraction, n: i64) -> PolyResult<Fraction> {
        self.field.pow_signed(a, n)
    }
    fn exquo(&self, a: &Fraction, b: &Fraction) -> PolyResult<Fraction> {
        self.field.exquo(a, b)
    }
    fn quo(&self, a: &Fraction, b: &Fraction) -> PolyResult<Fraction> {
        self.field.quo(a, b)
    }
    fn rem(&self, a: &Fraction, b: &Fraction) -> PolyResult<Fraction> {
        self.field.rem(a, b)
    }
    fn invert(&self, a: &Fraction) -> PolyResult<Fraction> {
        self.field.invert(a)
    }
    fn gcd(&self, a: &Fraction, b: &Fraction) -> Fraction {
        self.field.gcd(a, b)
    }
    fn lcm(&self, a: &Fraction, b: &Fraction) -> Fraction {
        self.field.lcm(a, b)
    }
    fn gcdex(&self, a: &Fraction, b: &Fraction) -> PolyResult<(Fraction, Fraction, Fraction)> {
        self.field.gcdex(a, b)
    }
    fn canonical_unit(&self, a: &Fraction) -> Fraction {
        self.field.canonical_unit(a)
    }
    fn size(&self, a: &Fraction) -> u64 {
        self.field.size(a)
    }
    fn from_int(&self, n: i64) -> Fraction {
        self.field.from_int(n)
    }
    fn from_integer(&self, n: &Int) -> Fraction {
        self.field.from_integer(n)
    }
    fn to_str(&self, a: &Fraction) -> String {
        self.field.to_str(a)
    }
}

/// The field of the coefficients when they are rational functions of
/// symbols with rational coefficients, `None` otherwise
/// (`_parameter_field`).
fn parameter_field(coefficients: &[Basic]) -> Option<ParameterField> {
    let mut symbols: Vec<Basic> = Vec::new();
    let mut stack: Vec<Basic> = coefficients.to_vec();
    while let Some(e) = stack.pop() {
        if e.is_symbol() {
            if !symbols.contains(&e) {
                symbols.push(e);
            }
        } else if e.is_pow() && e.args()[1].is_integer_value() {
            stack.push(e.args()[0].clone());
        } else if e.is_add() || e.is_mul() {
            stack.extend(e.args().iter().cloned());
        } else if !e.is_rational_class() {
            return None;
        }
    }
    if symbols.is_empty() {
        return None;
    }
    Some(ParameterField::new(crate::core::sorting::ordered(symbols)))
}

fn has_square_root(c: &Basic) -> bool {
    c.preorder().iter().any(|n| {
        n.is_pow()
            && n.args()[1].is_rational_class()
            && n.args()[1].as_rational().is_some_and(|v| denom(v) == Int::from(2))
            && n.args()[0].free_symbols().is_empty()
    })
}

fn expression_domain(cs: &[Basic]) -> ExpressionDomain {
    if cs.iter().any(has_square_root) {
        EXR
    } else {
        EX
    }
}

fn exprs<K: Domain>(f: &[K::Elem], k: &K) -> PolyResult<Vec<Basic>> {
    f.iter().map(|c| k.to_expr(c)).collect()
}

fn as_expr<K: Domain>(f: &[K::Elem], k: &K, x: &Basic) -> R {
    expr_of_coefficients(&exprs(f, k)?, x)
}

fn lift<K: Domain>(f: &[K::Elem], k: &K) -> Vec<Vec<K::Elem>> {
    f.iter()
        .map(|c| if k.is_zero(c) { vec![] } else { vec![c.clone()] })
        .collect()
}

fn bivariate_expr<K: Domain>(h: &[Vec<K::Elem>], k: &K, x: &Basic, t: &Basic) -> R {
    let cs: Vec<Basic> = h.iter().map(|c| as_expr(c, k, t)).collect::<PolyResult<_>>()?;
    sympy_expr(&cs, x, false)
}

// -- SymPy's normalisations of QQ and EX

fn cancel_qq(f: &[Rat], g: &[Rat]) -> PolyResult<(Vec<Rat>, Vec<Rat>, Int, Int)> {
    let (cq, big_f) = dup_clear_denoms(f, &QQ);
    let (cp, big_g) = dup_clear_denoms(g, &QQ);
    let fz: Vec<Int> = big_f.iter().map(numer).collect();
    let gz: Vec<Int> = big_g.iter().map(numer).collect();
    let h: Vec<Int> = dup_gcd(&fz, &gz, &ZZ);
    let mut pz: Vec<Int> = if h.is_empty() {
        fz.clone()
    } else {
        dup_exquo(&fz, &h, &ZZ)?
    };
    let mut qz: Vec<Int> = if h.is_empty() {
        gz.clone()
    } else {
        dup_exquo(&gz, &h, &ZZ)?
    };
    let common: Int = gcd(&cp, &cq);
    let (mut cp, cq) = (&cp / &common, &cq / &common);
    let p_neg: bool = pz.first().is_some_and(|c| *c < Int::ZERO);
    let q_neg: bool = qz.first().is_some_and(|c| *c < Int::ZERO);
    if p_neg && q_neg {
        pz = pz.iter().map(|c| -c.clone()).collect();
        qz = qz.iter().map(|c| -c.clone()).collect();
    } else if p_neg {
        cp = -cp;
        pz = pz.iter().map(|c| -c.clone()).collect();
    } else if q_neg {
        cp = -cp;
        qz = qz.iter().map(|c| -c.clone()).collect();
    }
    Ok((
        pz.into_iter().map(Rat::from).collect(),
        qz.into_iter().map(Rat::from).collect(),
        cp,
        cq,
    ))
}

/// SymPy's `Poly.cancel(include=False)` (`_cancel`).
fn cancel_poly<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K) -> PolyResult<(Basic, Vec<K::Elem>, Vec<K::Elem>)> {
    if k.name() == "QQ" {
        let big_f: Vec<Rat> = exprs(f, k)?
            .iter()
            .map(|c| QQ.from_expr(c))
            .collect::<PolyResult<_>>()?;
        let big_g: Vec<Rat> = exprs(g, k)?
            .iter()
            .map(|c| QQ.from_expr(c))
            .collect::<PolyResult<_>>()?;
        let (p, q, cp, cq) = cancel_qq(&big_f, &big_g)?;
        let back = |v: &[Rat]| -> PolyResult<Vec<K::Elem>> {
            v.iter()
                .map(|c| k.from_expr(&Basic::from_rational(c.clone())))
                .collect()
        };
        return Ok((Basic::from_rational(rat_from_parts(cp, cq)), back(&p)?, back(&q)?));
    }
    let h: Vec<K::Elem> = if !f.is_empty() && !g.is_empty() {
        dup_monic(&dup_gcd(f, g, k), k)?
    } else if !f.is_empty() || !g.is_empty() {
        vec![k.one()]
    } else {
        vec![]
    };
    let mut p: Vec<K::Elem> = if h.is_empty() { f.to_vec() } else { dup_div(f, &h, k)?.0 };
    let mut q: Vec<K::Elem> = if h.is_empty() { g.to_vec() } else { dup_div(g, &h, k)?.0 };
    let mut sign: i64 = 1;
    let p_neg: bool = !p.is_empty() && k.is_negative(&dup_LC(&p, k));
    let q_neg: bool = !q.is_empty() && k.is_negative(&dup_LC(&q, k));
    if p_neg && q_neg {
        p = dup_neg(&p, k);
        q = dup_neg(&q, k);
    } else if p_neg {
        sign = -sign;
        p = dup_neg(&p, k);
    } else if q_neg {
        sign = -sign;
        q = dup_neg(&q, k);
    }
    Ok((Basic::int(sign), p, q))
}

fn integer_primitive<K: Domain>(f: &[K::Elem], k: &K) -> PolyResult<Vec<K::Elem>> {
    let values: Vec<Rat> = exprs(f, k)?
        .iter()
        .map(|c| QQ.from_expr(c))
        .collect::<PolyResult<_>>()?;
    let mut denominator: Int = Int::ONE;
    for v in &values {
        let d: Int = denom(v);
        let g: Int = gcd(&denominator, &d);
        denominator = &denominator * &d / g;
    }
    let numerators: Vec<Int> = values
        .iter()
        .map(|v| numer(&(v * Rat::from(denominator.clone()))))
        .collect();
    let mut content: Int = Int::ZERO;
    for n in &numerators {
        content = gcd(&content, n);
    }
    if content.is_zero() {
        content = Int::ONE;
    }
    let result: Vec<K::Elem> = numerators
        .iter()
        .map(|n| k.from_expr(&Basic::integer(div_floor(n, &content))))
        .collect::<PolyResult<_>>()?;
    Ok(dup_strip(&result, k))
}

fn is_negative_real(c: &Basic) -> bool {
    if let Some(v) = c.as_rational().filter(|_| c.is_rational_class()) {
        return rat_is_negative(v);
    }
    if !is_true(c, Predicate::extended_real) {
        return false;
    }
    let mut negative: Option<bool> = is(c, Predicate::extended_negative);
    if negative.is_none() && c.free_symbols().is_empty() {
        negative = crate::numeric::reliable_complex(c, 30, &[]).map(|(re, _)| re < 0.0);
    }
    negative == Some(true)
}

fn has_symbolic_denominator(c: &Basic) -> PolyResult<bool> {
    Ok(!as_numer_denom(c)?.1.is_rational_class())
}

/// The coefficients as SymPy's `Poly(...).as_expr()` writes them over the
/// domain `construct_domain` gives them (`sympy_form`).
pub fn sympy_form(cs: &[Basic], field: bool) -> PolyResult<Vec<Basic>> {
    let nonzero: Vec<&Basic> = cs.iter().filter(|c| **c != Basic::zero()).collect();
    if nonzero.iter().all(|c| c.is_rational_class()) || nonzero.iter().any(|c| has_radical_number(c)) {
        return Ok(cs.to_vec());
    }
    let mut symbolic: bool = field;
    for c in &nonzero {
        if has_symbolic_denominator(c)? {
            symbolic = true;
        }
    }
    if symbolic {
        return cs
            .iter()
            .map(|c| {
                if *c != Basic::zero() {
                    cancel(c, &[])
                } else {
                    Ok(c.clone())
                }
            })
            .collect();
    }
    Ok(cs.to_vec())
}

fn sympy_expr(cs: &[Basic], x: &Basic, field: bool) -> R {
    expr_of_coefficients(&sympy_form(cs, field)?, x)
}

fn primitive_expr(cs: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    let nonzero: Vec<Basic> = cs.iter().filter(|c| **c != Basic::zero()).cloned().collect();
    if nonzero.is_empty() {
        return Ok(cs);
    }
    if is_rational(&nonzero) {
        return exprs(&integer_primitive(&qq(&cs)?, &QQ)?, &QQ);
    }
    if nonzero.iter().any(has_radical_number) {
        return Ok(cs);
    }
    for c in &nonzero {
        if !as_numer_denom(c)?.1.free_symbols().is_empty() {
            return Ok(cs);
        }
    }
    let content: Basic = match crate::polys::polytools::gcd_list(&nonzero, &[]) {
        Ok(c) => c,
        Err(e) if crate::polys::rootoftools::is_failure(&e) => return Ok(cs),
        Err(e) => return Err(e),
    };
    if content == Basic::one() || content == Basic::zero() {
        return Ok(cs);
    }
    let ic: Basic = inv(&content)?;
    cs.iter()
        .map(|c| cancel(&mul(&[c.clone(), ic.clone()])?, &[]))
        .collect()
}

// -- Horowitz–Ostrogradsky

fn solve<K: Domain>(rows: &[Vec<K::Elem>], rhs: &[K::Elem], k: &K) -> PolyResult<Vec<K::Elem>> {
    let n: usize = rows.len();
    let mut m: Vec<Vec<K::Elem>> = rows
        .iter()
        .zip(rhs)
        .map(|(r, b)| r.iter().cloned().chain(std::iter::once(b.clone())).collect())
        .collect();
    for col in 0..n {
        let Some(pivot) = (col..n).find(|i| !k.is_zero(&m[*i][col])) else {
            return Err(value_error(
                "the system of Horowitz and Ostrogradsky is singular".to_string(),
            ));
        };
        m.swap(col, pivot);
        let inverse: K::Elem = k.invert(&m[col][col])?;
        m[col] = m[col].iter().map(|c| k.mul(&inverse, c)).collect();
        for i in 0..n {
            if i != col && !k.is_zero(&m[i][col]) {
                let factor: K::Elem = m[i][col].clone();
                let pivot_row: Vec<K::Elem> = m[col].clone();
                m[i] = m[i]
                    .iter()
                    .zip(&pivot_row)
                    .map(|(a, b)| k.sub(a, &k.mul(&factor, b)))
                    .collect();
            }
        }
    }
    Ok((0..n).map(|i| m[i][n].clone()).collect())
}

fn coefficient<K: Domain>(f: &[K::Elem], kk: usize, k: &K) -> K::Elem {
    let n: isize = dup_degree(f);
    if (kk as isize) <= n {
        f[(n - kk as isize) as usize].clone()
    } else {
        k.zero()
    }
}

/// `(A, u, B, v)` with `f/g = (A/u)' + B/v`, `v` square-free (`_ratpart`).
fn ratpart<K: Domain>(
    f: &[K::Elem],
    g: &[K::Elem],
    k: &K,
) -> PolyResult<(Vec<K::Elem>, Vec<K::Elem>, Vec<K::Elem>, Vec<K::Elem>)> {
    let u: Vec<K::Elem> = dup_monic(&dup_gcd(g, &dup_diff(g, 1, k), k), k)?;
    let v: Vec<K::Elem> = dup_div(g, &u, k)?.0;
    let (n, m) = (dup_degree(&u).max(0) as usize, dup_degree(&v).max(0) as usize);
    let w: Vec<K::Elem> = dup_div(&dup_mul(&dup_diff(&u, 1, k), &v, k), &u, k)?.0;
    let size: usize = n + m;
    let mut columns: Vec<Vec<K::Elem>> = Vec::new();
    for i in 0..n {
        let mut power: Vec<K::Elem> = vec![k.one()];
        power.extend(std::iter::repeat(k.zero()).take(i));
        let derivative: Vec<K::Elem> = dup_diff(&power, 1, k);
        columns.push(dup_sub(&dup_mul(&derivative, &v, k), &dup_mul(&power, &w, k), k));
    }
    for j in 0..m {
        let mut power: Vec<K::Elem> = vec![k.one()];
        power.extend(std::iter::repeat(k.zero()).take(j));
        columns.push(dup_mul(&power, &u, k));
    }
    let rows: Vec<Vec<K::Elem>> = (0..size)
        .map(|kk| columns.iter().map(|c| coefficient(c, kk, k)).collect())
        .collect();
    let rhs: Vec<K::Elem> = (0..size).map(|kk| coefficient(f, kk, k)).collect();
    let solution: Vec<K::Elem> = if size > 0 { solve(&rows, &rhs, k)? } else { vec![] };
    let a: Vec<K::Elem> = dup_strip(&solution[..n].iter().rev().cloned().collect::<Vec<_>>(), k);
    let b: Vec<K::Elem> = dup_strip(&solution[n..].iter().rev().cloned().collect::<Vec<_>>(), k);
    Ok((a, u, b, v))
}

fn ratpart_exprs<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let (a, u, b, v) = ratpart(f, g, k)?;
    let rat_part: Basic = cancel_in(&mul(&[as_expr(&a, k, x)?, inv(&as_expr(&u, k, x)?)?])?, x)?;
    let log_part: Basic = cancel_in(&mul(&[as_expr(&b, k, x)?, inv(&as_expr(&v, k, x)?)?])?, x)?;
    Ok((rat_part, log_part))
}

/// SymPy's `cancel(e, x)`, over `EX` for algebraic numbers (`_cancel_in`).
fn cancel_in(e: &Basic, x: &Basic) -> R {
    if !has_radical_number(e) {
        return cancel(e, std::slice::from_ref(x));
    }
    let domain: ExpressionDomain = expression_domain(std::slice::from_ref(e));
    let factored: Basic =
        crate::core::exprtools::factor_terms(&crate::simplify::signsimp::signsimp(e, true)?, true, false, false, true)?;
    let (p, q) = as_numer_denom(&factored)?;
    let (Ok(pc), Ok(qc)) = (polynomial_coefficients(&p, x), polynomial_coefficients(&q, x)) else {
        return cancel(e, std::slice::from_ref(x));
    };
    let (big_p, big_q) = (ex(&pc, &domain), ex(&qc, &domain));
    let (sign, big_p, big_q) = cancel_poly(&big_p, &big_q, &domain)?;
    mul(&[
        sign,
        mul(&[as_expr(&big_p, &domain, x)?, inv(&as_expr(&big_q, &domain, x)?)?])?,
    ])
}

// -- the logarithmic part

type Bivariate<T> = Vec<Vec<T>>;

/// Lazard–Rioboo–Trager on `f/g` (`_logpart`).
fn logpart<K: Domain>(
    f: &[K::Elem],
    g: &[K::Elem],
    k: &K,
    t: &Basic,
) -> PolyResult<Vec<(Bivariate<K::Elem>, Vec<K::Elem>)>> {
    let name: String = match t.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => t.to_string(),
    };
    let ring: PolynomialRing<K> = PolynomialRing::new(k.clone(), &name);
    let a: Bivariate<K::Elem> = lift(g, k);
    let derivative: Vec<K::Elem> = dup_diff(g, 1, k);
    let size: usize = f.len().max(derivative.len());
    let pad = |v: &[K::Elem]| -> Vec<K::Elem> {
        std::iter::repeat(k.zero())
            .take(size - v.len())
            .chain(v.iter().cloned())
            .collect()
    };
    let (pf, pd) = (pad(f), pad(&derivative));
    let b_raw: Bivariate<K::Elem> = pf
        .iter()
        .zip(&pd)
        .map(|(c, d)| dup_strip(&[k.neg(d), c.clone()], k))
        .collect();
    let b: Bivariate<K::Elem> = dup_strip(&b_raw, &ring);
    let (sequence, scalars) = dup_inner_subresultants(&a, &b, &ring);
    let res: Vec<K::Elem> = if sequence.is_empty() || dup_degree(sequence.last().expect("a remainder")) > 0 {
        vec![]
    } else {
        scalars.last().cloned().unwrap_or_default()
    };
    if res.is_empty() {
        return Err(value_error("BUG: the resultant is zero".to_string()));
    }
    let mut by_degree: Vec<(isize, Bivariate<K::Elem>)> = Vec::new();
    for r in &sequence {
        let d: isize = dup_degree(r);
        match by_degree.iter().position(|(k2, _)| *k2 == d) {
            Some(i) => by_degree[i].1 = r.clone(),
            None => by_degree.push((d, r.clone())),
        }
    }
    let rational: bool = is_rational(&exprs(&res, k)?);
    let (big_c, factors) = dup_sqf_list(&res, k);
    let c_negative: bool = is_negative_real(&k.to_expr(&big_c)?);
    let mut normalised: Vec<(Vec<K::Elem>, usize)> = Vec::new();
    for (idx, (q, i)) in factors.into_iter().enumerate() {
        let q: Vec<K::Elem> = if rational {
            let p: Vec<K::Elem> = integer_primitive(&q, k)?;
            if idx == 0 && c_negative {
                dup_neg(&p, k)
            } else {
                p
            }
        } else if idx == 0 && c_negative {
            q.iter().map(|c| k.mul(c, &big_c)).collect()
        } else {
            q
        };
        normalised.push((q, i));
    }
    let mut result: Vec<(Bivariate<K::Elem>, Vec<K::Elem>)> = Vec::new();
    for (q, i) in normalised {
        if dup_degree(g) == i as isize {
            result.push((a.clone(), q));
            continue;
        }
        let mut h: Bivariate<K::Elem> = by_degree
            .iter()
            .find(|(d, _)| *d == i as isize)
            .map(|(_, r)| r.clone())
            .ok_or_else(|| value_error(format!("no subresultant of degree {}", i)))?;
        let h_lc: Vec<K::Elem> = h[0].clone();
        let (_, lc_factors) = dup_sqf_list(&h_lc, k);
        for (factor, j) in lc_factors {
            let common: Vec<K::Elem> = dup_gcd(&factor, &q, k);
            if dup_degree(&common) > 0 {
                let divisor: Vec<K::Elem> = ring.pow(&common, j as u64);
                h = h.iter().map(|c| ring.exquo(c, &divisor)).collect::<PolyResult<_>>()?;
            }
        }
        let inverse: Vec<K::Elem> = dup_invert(&h_lc, &q, k)?;
        let mut coefficients: Bivariate<K::Elem> = Vec::new();
        let mut first: bool = true;
        for c in &h {
            if c.is_empty() {
                coefficients.push(vec![]);
            } else if first {
                coefficients.push(vec![k.one()]);
                first = false;
            } else {
                coefficients.push(dup_rem(&dup_mul(&inverse, c, k), &q, k)?);
            }
        }
        result.push((coefficients, q));
    }
    Ok(result)
}

// -- the public functions

fn dummy_of(symbol: &Basic) -> Basic {
    match symbol.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => Dummy::new(&d.name, &d.given).0,
        _ => Dummy::new(&symbol.to_string(), &[]).0,
    }
}

/// The rational function to integrate: `numerator/denominator`, and the
/// expression whose atoms decide `real` by default.
pub struct Integrand<'a> {
    pub numerator: Basic,
    pub denominator: Basic,
    pub atoms_of: Vec<&'a Basic>,
}

impl<'a> Integrand<'a> {
    /// `f` as `p/q` (`as_numer_denom`).
    pub fn of(f: &'a Basic) -> PolyResult<Integrand<'a>> {
        let (numerator, denominator) = as_numer_denom(f)?;
        Ok(Integrand {
            numerator,
            denominator,
            atoms_of: vec![f],
        })
    }
    /// The pair `(p, q)`.
    pub fn pair(p: &'a Basic, q: &'a Basic) -> Integrand<'a> {
        Integrand {
            numerator: p.clone(),
            denominator: q.clone(),
            atoms_of: vec![p, q],
        }
    }
}

/// An antiderivative of a rational function in `x`: the polynomial and
/// rational parts and the logarithmic part with the roots written out
/// where they are found (real arctangents when `real`, by default when
/// every atom but `x` is real), a `RootSum` in a dummy named after
/// `symbol` elsewhere (`ratint`).
///
/// With `real`, the conjugate of a root which prints differently from `conjugate()` of
/// it (the radicals of the roots of a quartic) is found by the values of the roots where
/// the argument of the logarithm has degree two or more in `x` (that of a linear one does
/// not meet the cut on the real line), and the pair is written with arctangents; where
/// the real and imaginary parts of the roots have no form without `I` (a quartic whose
/// resolvent cubic is a casus irreducibilis, roots not found in radicals), the pairs are
/// written through their real parts as real algebraic numbers ([`real_parts_form`]),
/// real and continuous on the real line (see "Conjugate roots in the logarithms of
/// rational integrals" in `docs/conventions.md`).
pub fn ratint(f: &Integrand, x: &Basic, symbol: &Basic, real: Option<bool>) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let nc: Vec<Basic> = polynomial_coefficients(&f.numerator, x)?;
    let dc: Vec<Basic> = polynomial_coefficients(&f.denominator, x)?;
    let all: Vec<Basic> = nc.iter().chain(&dc).cloned().collect();
    if is_rational(&all) {
        return ratint_in(&qq(&nc)?, &qq(&dc)?, &QQ, f, x, symbol, real);
    }
    if let Some(k) = parameter_field(&all) {
        return ratint_in(&k.polynomial(&nc)?, &k.polynomial(&dc)?, &k, f, x, symbol, real);
    }
    let e: ExpressionDomain = expression_domain(&all);
    ratint_in(&ex(&nc, &e), &ex(&dc, &e), &e, f, x, symbol, real)
}

fn ratint_in<K: Domain>(
    p0: &[K::Elem],
    q0: &[K::Elem],
    k: &K,
    f: &Integrand,
    x: &Basic,
    symbol: &Basic,
    real: Option<bool>,
) -> R {
    if q0.is_empty() {
        return Err(zero_division("the denominator of the integrand is zero"));
    }
    let (coeff, p, q) = cancel_poly(p0, q0, k)?;
    let (poly, p) = dup_div(&p, &q, k)?;
    let mut result: Basic = as_expr(&dup_integrate(&poly, 1, k)?, k, x)?;
    if p.is_empty() {
        return mul(&[coeff, result]);
    }
    let (g, h) = ratpart_exprs(&p, &q, k, x)?;
    let (pe, qe) = as_numer_denom(&h)?;
    let pc: Vec<Basic> = polynomial_coefficients(&pe, x)?;
    let qc: Vec<Basic> = polynomial_coefficients(&qe, x)?;
    let all: Vec<Basic> = pc.iter().chain(&qc).cloned().collect();
    let (quotient, eps) = if k.name() == "QQ" && is_rational(&all) {
        logarithmic_terms(&qq(&pc)?, &qq(&qc)?, &QQ, f, x, symbol, real)?
    } else if let Some(k) = parameter_field(&all) {
        logarithmic_terms(&k.polynomial(&pc)?, &k.polynomial(&qc)?, &k, f, x, symbol, real)?
    } else {
        let e: ExpressionDomain = expression_domain(&all);
        logarithmic_terms(&ex(&pc, &e), &ex(&qc, &e), &e, f, x, symbol, real)?
    };
    result = add(&[result, g, quotient])?;
    if let Some(eps) = eps {
        result = add(&[result, eps])?;
    }
    mul(&[coeff, result])
}

fn atoms_real(f: &Integrand, x: &Basic) -> bool {
    let mut atoms: Vec<Basic> = Vec::new();
    for e in &f.atoms_of {
        for a in e.atoms(None) {
            if !atoms.contains(&a) {
                atoms.push(a);
            }
        }
    }
    atoms
        .iter()
        .filter(|a| *a != x)
        .all(|a| !crate::core::logic::is_boolean(a) && is_true(a, Predicate::extended_real))
}

fn logarithmic_terms<K: Domain>(
    p: &[K::Elem],
    q: &[K::Elem],
    k: &K,
    f: &Integrand,
    x: &Basic,
    symbol: &Basic,
    real: Option<bool>,
) -> PolyResult<(Basic, Option<Basic>)> {
    let (quotient, r) = dup_div(p, q, k)?;
    let integral: Basic = sympy_expr(&exprs(&dup_integrate(&quotient, 1, k)?, k)?, x, true)?;
    if r.is_empty() {
        return Ok((integral, None));
    }
    let t: Basic = dummy_of(symbol);
    let parts = logpart(&r, q, k, &t)?;
    let real: bool = real.unwrap_or_else(|| atoms_real(f, x));
    let mut eps: Basic = Basic::zero();
    for (h, qq_) in parts {
        let q_expr: Basic = as_expr(&qq_, k, &t)?;
        let mut h_coefficients: Vec<Basic> = h.iter().map(|c| as_expr(c, k, &t)).collect::<PolyResult<_>>()?;
        if !h_coefficients.iter().any(|c| c.has(&t)) {
            h_coefficients = primitive_expr(h_coefficients)?;
        }
        let h_expr: Basic = sympy_expr(&h_coefficients, x, false)?;
        if real {
            if let Some(r) = log_to_real(&h_expr, &q_expr, x, &t, false)? {
                eps = add(&[eps, r])?;
                continue;
            }
        }
        let body: Basic = mul(&[t.clone(), crate::functions::elementary::exponential::log(&h_expr)?])?;
        let sum: Basic = root_sum(&q_expr, Some((&t, &body)), Some(&t), true, true)?;
        eps = add(&[eps, reduced_logarithms(&sum, x)?])?;
    }
    Ok((integral, Some(eps)))
}

/// `e`, a sum over the roots written out, with the coefficients of the
/// arguments of its logarithms in lowest terms: a root put into a
/// coefficient leaves denominators which divide out (the bug, of SymPy too:
/// the antiderivative of `1/((x - a)*(x - 1)*(x + 2))` was `nan` at `a = 4`,
/// a zero of `2*a**3 + 3*a**2 - 39*a - 20`; sympy/sympy#31287;
/// `_reduced_logarithms`).
fn reduced_logarithms(e: &Basic, x: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Log))) {
        let argument: &Basic = &node.args()[0];
        if argument.free_symbols().iter().all(|s| s == x)
            || argument.preorder().iter().any(|n| matches!(n.head(), Head::RootSum))
        {
            continue;
        }
        let coefficients: Vec<Basic> = polynomial_coefficients(argument, x)?;
        if coefficients.len() < 2 {
            continue;
        }
        let reduced: Vec<Basic> = coefficients.iter().map(lowest_terms).collect::<PolyResult<_>>()?;
        if reduced != coefficients {
            let value: Basic = crate::functions::elementary::exponential::log(&sympy_expr(&reduced, x, false)?)?;
            rule.insert(node, value);
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    replaced(e, &rule)
}

/// `c` in lowest terms, the powers of its square roots reduced; itself when
/// it cannot be reduced (`_lowest_terms`).
fn lowest_terms(c: &Basic) -> R {
    if c.free_symbols().is_empty() {
        return Ok(c.clone());
    }
    if let Some(k) = parameter_field(std::slice::from_ref(c)) {
        return k.to_expr(&k.from_expr(c)?);
    }
    // (twice: the first multiplies the powers of the roots out)
    match cancel(c, &[]).and_then(|once| cancel(&once, &[])) {
        Ok(v) => Ok(v),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::NotImplemented(_)
            | PolyError::ZeroDivision(_),
        ) => Ok(c.clone()),
        Err(e) => Err(e),
    }
}

/// Horowitz–Ostrogradsky: `A` and `B` with `f/g = A' + B`, `B` of
/// square-free denominator (`ratint_ratpart`).
pub fn ratint_ratpart(f: &Basic, g: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let fc: Vec<Basic> = polynomial_coefficients(f, x)?;
    let gc: Vec<Basic> = polynomial_coefficients(g, x)?;
    let all: Vec<Basic> = fc.iter().chain(&gc).cloned().collect();
    if is_rational(&all) {
        return ratpart_exprs(&qq(&fc)?, &qq(&gc)?, &QQ, x);
    }
    if let Some(k) = parameter_field(&all) {
        return ratpart_exprs(&k.polynomial(&fc)?, &k.polynomial(&gc)?, &k, x);
    }
    let e: ExpressionDomain = expression_domain(&all);
    ratpart_exprs(&ex(&fc, &e), &ex(&gc, &e), &e, x)
}

/// The antiderivative of the quotient of `f` by `g` and the remainder
/// (`polynomial_part`).
pub fn polynomial_part(f: &Basic, g: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    fn part<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K, x: &Basic) -> PolyResult<(Basic, Basic)> {
        let (quotient, remainder) = dup_div(f, g, k)?;
        Ok((
            as_expr(&dup_integrate(&quotient, 1, k)?, k, x)?,
            as_expr(&remainder, k, x)?,
        ))
    }
    let fc: Vec<Basic> = polynomial_coefficients(f, x)?;
    let gc: Vec<Basic> = polynomial_coefficients(g, x)?;
    let all: Vec<Basic> = fc.iter().chain(&gc).cloned().collect();
    if is_rational(&all) {
        return part(&qq(&fc)?, &qq(&gc)?, &QQ, x);
    }
    let e: ExpressionDomain = expression_domain(&all);
    part(&ex(&fc, &e), &ex(&gc, &e), &e, x)
}

/// Lazard–Rioboo–Trager: the pairs `(S_i, q_i)` (`ratint_logpart`).
pub fn ratint_logpart(f: &Basic, g: &Basic, x: &Basic, t: Option<&Basic>) -> PolyResult<Vec<(Basic, Basic)>> {
    let variable: Basic = match t {
        Some(t) => t.clone(),
        None => Dummy::new("t", &[]).0,
    };
    fn pairs<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K, x: &Basic, t: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
        logpart(f, g, k, t)?
            .iter()
            .map(|(h, q)| Ok((bivariate_expr(h, k, x, t)?, as_expr(q, k, t)?)))
            .collect()
    }
    let fc: Vec<Basic> = polynomial_coefficients(f, x)?;
    let gc: Vec<Basic> = polynomial_coefficients(g, x)?;
    let all: Vec<Basic> = fc.iter().chain(&gc).cloned().collect();
    if is_rational(&all) {
        return pairs(&qq(&fc)?, &qq(&gc)?, &QQ, x, &variable);
    }
    if let Some(k) = parameter_field(&all) {
        return pairs(&k.polynomial(&fc)?, &k.polynomial(&gc)?, &k, x, &variable);
    }
    let e: ExpressionDomain = expression_domain(&all);
    pairs(&ex(&fc, &e), &ex(&gc, &e), &e, x, &variable)
}

// -- real forms

/// Rioboo's conversion: a sum of arctangents `h` with
/// `h' = (I log((f + I g)/(f - I g)))'` (`log_to_atan`).
pub fn log_to_atan(f: &Basic, g: &Basic, x: &Basic) -> R {
    let fc: Vec<Basic> = polynomial_coefficients(f, x)?;
    let gc: Vec<Basic> = polynomial_coefficients(g, x)?;
    let all: Vec<Basic> = fc.iter().chain(&gc).cloned().collect();
    if is_rational(&all) {
        return log_to_atan_in(&qq(&fc)?, &qq(&gc)?, &QQ, x);
    }
    if let Some(k) = parameter_field(&all) {
        return log_to_atan_in(&k.polynomial(&fc)?, &k.polynomial(&gc)?, &k, x);
    }
    log_to_atan_in(&ex(&fc, &EX), &ex(&gc, &EX), &EX, x)
}

fn log_to_atan_in<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K, x: &Basic) -> R {
    let atan = crate::functions::elementary::inverse::atan;
    let (f, g): (Vec<K::Elem>, Vec<K::Elem>) = if dup_degree(f) < dup_degree(g) {
        (dup_neg(g, k), f.to_vec())
    } else {
        (f.to_vec(), g.to_vec())
    };
    let (p, q) = dup_div(&f, &g, k)?;
    if q.is_empty() {
        return mul(&[Basic::int(2), atan(&sympy_expr(&exprs(&p, k)?, x, true)?)?]);
    }
    let (s, t, h) = dup_gcdex(&g, &dup_neg(&f, k), k)?;
    let u: Vec<K::Elem> = dup_div(&dup_add(&dup_mul(&f, &s, k), &dup_mul(&g, &t, k), k), &h, k)?.0;
    let a: Basic = mul(&[Basic::int(2), atan(&sympy_expr(&exprs(&u, k)?, x, true)?)?])?;
    add(&[a, log_to_atan_in(&s, &t, k, x)?])
}

fn replaced(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    crate::core::function::xreplace_evaluated(e, rule)
}

fn generic_roots(q: &Basic, t: &Basic, radicals: bool) -> PolyResult<Option<Vec<(Basic, usize)>>> {
    let (generic, back) = crate::polys::rootoftools::generic_constants(q, radicals)?;
    if back.is_empty() {
        return Ok(None);
    }
    let result = match crate::polys::polyroots::roots(&generic, std::slice::from_ref(t), true, true, None) {
        Ok(r) => r,
        Err(e) if crate::polys::rootoftools::is_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut found: Vec<(Basic, usize)> = Vec::new();
    for (r, k) in result.iter() {
        let value: Basic = replaced(r, &back)?;
        match found.iter().position(|(v, _)| *v == value) {
            Some(i) => found[i].1 += *k,
            None => found.push((value, *k)),
        }
    }
    Ok(Some(found))
}

fn roots_of(q: &Basic, t: &Basic) -> PolyResult<Option<Vec<(Basic, usize)>>> {
    use crate::polys::rootoftools::{linear_root, quadratic_roots, Polynomial};
    let degree: usize = polynomial_coefficients(q, t)?.len().saturating_sub(1);
    let numerator: Basic = as_numer_denom(&cancel(q, std::slice::from_ref(t))?)?.0;
    let found: Vec<(Basic, usize)> =
        match crate::polys::polyroots::roots(&numerator, std::slice::from_ref(t), true, true, None) {
            Ok(result) => result.iter().map(|(r, k)| (r.clone(), *k)).collect(),
            Err(e) if crate::polys::rootoftools::is_failure(&e) => {
                let cleared: Vec<Basic> = polynomial_coefficients(&numerator, t)?;
                let radical: bool = has_radical_number(&numerator);
                if radical && degree == 1 {
                    vec![(linear_root(&Polynomial::new(None, cleared, t, HashMap::new())?)?, 1)]
                } else if radical && degree == 2 {
                    let mut found: Vec<(Basic, usize)> = Vec::new();
                    for r in quadratic_roots(&Polynomial::new(None, cleared, t, HashMap::new())?)? {
                        match found.iter().position(|(v, _)| *v == r) {
                            Some(i) => found[i].1 += 1,
                            None => found.push((r, 1)),
                        }
                    }
                    found
                } else {
                    match generic_roots(&numerator, t, radical)? {
                        Some(g) => g,
                        None => return Ok(None),
                    }
                }
            }
            Err(e) => return Err(e),
        };
    if found.iter().map(|(_, k)| *k).sum::<usize>() != degree {
        return Ok(None);
    }
    Ok(Some(found))
}

/// `as_real_imag` of a number, `re` and `im` of it when it has no such form.
fn real_imag_parts(r: &Basic) -> PolyResult<(Basic, Basic)> {
    use crate::functions::elementary::complexes::{as_real_imag, im, re};
    Ok(match as_real_imag(r, true, None)? {
        Some(parts) => parts,
        None => (re(r)?, im(r)?),
    })
}

/// The first of `r_im` and `-r_im` in the order of the expressions.
fn first_sign(r_im: &Basic) -> R {
    Ok(crate::core::sorting::ordered(vec![r_im.clone(), crate::core::mul::neg(r_im)?]).remove(0))
}

/// `entries[key] = k` in an insertion-ordered table.
fn set_entry<K: PartialEq>(entries: &mut Vec<(K, usize)>, key: K, k: usize) {
    match entries.iter().position(|(c, _)| *c == key) {
        Some(i) => entries[i].1 = k,
        None => entries.push((key, k)),
    }
}

/// The digits of the values of the roots which pair the conjugates (`_PAIRING_DIGITS`).
const PAIRING_DIGITS: usize = 30;

/// The roots `roots` of a polynomial with real coefficients whose conjugates are not
/// found among them syntactically, split into those taken as real and the pairs `(r,
/// conjugate of r, (re(r), im(r)))` found by their values.
///
/// The conjugate of a root of a real polynomial is a root, printed differently where it
/// is written with radicals (the conjugate of `sqrt(5)/10 - sqrt(-1/20 - sqrt(5)/50)`,
/// a root of `125*t**4 + 5*t + 1`, is `sqrt(5)/10 + sqrt(-1/20 - sqrt(5)/50)`, which
/// `conjugate()` leaves as `sqrt(5)/10 - conjugate(sqrt(-1/20 - sqrt(5)/50))`): it is
/// the root nearest to the conjugate of the value, all of them numbers and distinct. A
/// root taken as real without its conjugate gave a complex logarithm whose
/// antiderivative jumped on the real line where its argument has degree two or more in
/// `x` (sympy/sympy#32193 RT1). A pair is formed when the values are reliable
/// ([`crate::numeric::reliable_complex`]) and well apart, and the real and imaginary
/// parts of the root are written without `I` and have the values of the parts of the
/// root; other roots stay as they were, taken as real (their logarithms may jump: the
/// parts of a root of a quartic whose resolvent cubic is a casus irreducibilis are
/// written with complex cube roots, and Rioboo's conversion over such coefficients does
/// not end in reasonable time) (`_paired_by_value`).
fn paired_by_value(roots: &[Basic]) -> PolyResult<(Vec<Basic>, Vec<(Basic, Basic, (Basic, Basic))>)> {
    if roots.len() < 2 || roots.iter().any(|r| !r.free_symbols().is_empty()) {
        return Ok((roots.to_vec(), Vec::new()));
    }
    let values: Vec<Option<(f64, f64)>> = roots
        .iter()
        .map(|r| crate::numeric::reliable_complex(r, PAIRING_DIGITS, &[]))
        .collect();
    crate::timeout::check()?;
    let known: Vec<(f64, f64)> = values.iter().flatten().copied().collect();
    let distance = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);
    let scale: f64 = known.iter().map(|z| z.0.hypot(z.1)).fold(1.0, f64::max);
    // the values are good to about 15 digits (Python floats) and the
    // roots are distinct: a conjugate is within the tolerance of exactly
    // one root, every other root well outside it
    let tolerance: f64 = 1e-12 * scale;
    for (i, zi) in known.iter().enumerate() {
        if known[i + 1..].iter().any(|zj| distance(*zi, *zj) <= 1e3 * tolerance) {
            return Ok((roots.to_vec(), Vec::new()));
        }
    }
    let mut reals: Vec<Basic> = Vec::new();
    let mut pairs: Vec<(Basic, Basic, (Basic, Basic))> = Vec::new();
    let mut done: Vec<bool> = vec![false; roots.len()];
    for (i, r) in roots.iter().enumerate() {
        if done[i] {
            continue;
        }
        done[i] = true;
        let Some(z) = values[i].filter(|z| z.1 != 0.0) else {
            reals.push(r.clone());
            continue;
        };
        let near: Vec<usize> = (0..roots.len())
            .filter(|&j| !done[j] && values[j].is_some_and(|w| distance(w, (z.0, -z.1)) <= tolerance))
            .collect();
        let parts: Option<(Basic, Basic)> = if near.len() == 1 {
            real_imaginary_parts(r, z, tolerance)?
        } else {
            None
        };
        match parts {
            Some(parts) => {
                done[near[0]] = true;
                pairs.push((r.clone(), roots[near[0]].clone(), parts));
            }
            None => reals.push(r.clone()),
        }
    }
    Ok((reals, pairs))
}

/// The real and imaginary parts of the number `r` of value `z`, written without `I`,
/// with the values of the parts of `z`; `None` when they are not found so
/// (`_real_imaginary_parts`).
fn real_imaginary_parts(r: &Basic, z: (f64, f64), tolerance: f64) -> PolyResult<Option<(Basic, Basic)>> {
    let (r_re, r_im) = real_imag_parts(r)?;
    for (part, value) in [(&r_re, z.0), (&r_im, z.1)] {
        if !part.free_symbols().is_empty() || part.has(&Basic::imaginary_unit()) {
            return Ok(None);
        }
        let found = crate::numeric::reliable_complex(part, PAIRING_DIGITS, &[]);
        crate::timeout::check()?;
        if !found.is_some_and(|w| w.1 == 0.0 && (w.0 - value).abs() <= tolerance) {
            return Ok(None);
        }
    }
    Ok(Some((r_re, r_im)))
}

/// The real roots and the pairs `(re, im)` of conjugate complex ones, with multiplicities.
type RealComplex = (Vec<(Basic, usize)>, Vec<((Basic, Basic), usize)>);

/// The roots of `q` separated into real ones and pairs `(re, im)` of conjugate complex
/// ones; `None` when not all are found. The pairs are those which `conjugate()` finds,
/// and with `by_value` those which the values of the roots find ([`paired_by_value`])
/// (`_roots_real_complex`).
fn roots_real_complex(q: &Basic, t: &Basic, by_value: bool) -> PolyResult<Option<RealComplex>> {
    let Some(rs) = roots_of(q, t)? else { return Ok(None) };
    let get = |r: &Basic| rs.iter().find(|(v, _)| v == r).map(|(_, k)| *k);
    let mut reals: Vec<(Basic, usize)> = Vec::new();
    let mut complexes: Vec<((Basic, Basic), usize)> = Vec::new();
    let mut remaining: Vec<Basic> = rs.iter().map(|(r, _)| r.clone()).collect();
    let mut unpaired: Vec<Basic> = Vec::new();
    while let Some(r) = remaining.pop() {
        let r_c: Basic = crate::functions::elementary::complexes::conjugate(&r)?;
        if r != r_c && get(&r_c).is_some() {
            if get(&r_c) != get(&r) {
                return Err(value_error("conjugate roots of different multiplicities".to_string()));
            }
            if let Some(i) = remaining.iter().position(|v| *v == r_c) {
                remaining.remove(i);
            }
            let (r_re, r_im) = real_imag_parts(&r)?;
            let k: usize = get(&r).expect("a root");
            set_entry(&mut complexes, (r_re, first_sign(&r_im)?), k);
        } else {
            unpaired.push(r);
        }
    }
    let (paired_reals, pairs) = if by_value {
        paired_by_value(&unpaired)?
    } else {
        (unpaired, Vec::new())
    };
    for r in paired_reals {
        // without its conjugate the root is taken as real
        let k: usize = get(&r).expect("a root");
        set_entry(&mut reals, r, k);
    }
    for (r, r_c, (r_re, r_im)) in pairs {
        if get(&r_c) != get(&r) {
            return Err(value_error("conjugate roots of different multiplicities".to_string()));
        }
        let k: usize = get(&r).expect("a root");
        set_entry(&mut complexes, (r_re, first_sign(&r_im)?), k);
    }
    Ok(Some((reals, complexes)))
}

/// Rioboo's conversion of a sum of logarithms to real functions; `None`
/// when the roots of `q` are not all found, and, with `complex_only`,
/// when none comes in a conjugate pair (`log_to_real`).
pub fn log_to_real(h: &Basic, q: &Basic, x: &Basic, t: &Basic, complex_only: bool) -> PolyResult<Option<Basic>> {
    // a logarithm of a linear polynomial x - c with c not real does not
    // cross its cut for real x, one of a higher degree may: there the
    // conjugate roots which conjugate() does not find are paired by their
    // values, so that the arctangents are continuous on the real line
    // (sympy/sympy#32193 RT1; a linear one keeps the shorter complex form)
    let nonlinear: bool = match polynomial_coefficients(h, x) {
        Ok(coefficients) => coefficients.len() > 2,
        Err(PolyError::Value(_)) => true,
        Err(e) => return Err(e),
    };
    let rs: Option<RealComplex> = roots_real_complex(q, t, nonlinear)?;
    if nonlinear && unpaired(rs.as_ref(), q, t)? {
        // conjugate roots without parts written without I (a casus
        // irreducibilis), or roots not found in radicals: the real parts of
        // the roots as real algebraic numbers (sympy/sympy#32193 RT1)
        if let Some(by_parts) = real_parts_form(h, q, x, t)? {
            return Ok(Some(by_parts));
        }
    }
    let Some((reals, complexes)) = rs else {
        return Ok(None);
    };
    if complex_only && complexes.is_empty() {
        return Ok(None);
    }
    let u: Basic = Dummy::new("u", &[]).0;
    let v: Basic = Dummy::new("v", &[]).0;
    let i: Basic = Basic::imaginary_unit();
    let shifted: Basic = replaced(
        h,
        &HashMap::from([(t.clone(), add(&[u.clone(), mul(&[i.clone(), v.clone()])?])?)]),
    )?;
    let big_h: Basic = crate::core::function::expand_default(&shifted)?;
    let h_map: Vec<(Basic, Basic)> =
        crate::simplify::radsimp::collect_dict(&big_h, std::slice::from_ref(&i), None, Some(false))?;
    let get = |k: &Basic| {
        h_map
            .iter()
            .find(|(a, _)| a == k)
            .map(|(_, b)| b.clone())
            .unwrap_or_else(Basic::zero)
    };
    let (a, b) = (get(&Basic::one()), get(&i));
    let mut result: Basic = Basic::zero();
    for ((r_u, r_v), _) in &complexes {
        let rule: HashMap<Basic, Basic> = HashMap::from([(u.clone(), r_u.clone()), (v.clone(), r_v.clone())]);
        let (a_expr, b_expr) = (replaced(&a, &rule)?, replaced(&b, &rule)?);
        let ac: Vec<Basic> = polynomial_coefficients(&a_expr, x)?;
        let bc: Vec<Basic> = polynomial_coefficients(&b_expr, x)?;
        let all: Vec<Basic> = ac.iter().chain(&bc).cloned().collect();
        let term: Basic = if is_rational(&all) {
            complex_pair(&qq(&ac)?, &qq(&bc)?, &QQ, x, r_u, r_v)?
        } else if let Some(k) = parameter_field(&all) {
            complex_pair(&k.polynomial(&ac)?, &k.polynomial(&bc)?, &k, x, r_u, r_v)?
        } else {
            complex_pair(&ex(&ac, &EX), &ex(&bc, &EX), &EX, x, r_u, r_v)?
        };
        result = add(&[result, term])?;
    }
    for (r, _) in &reals {
        let at: Basic = crate::core::subs::subs(h, t, r)?;
        result = add(&[
            result,
            mul(&[r.clone(), crate::functions::elementary::exponential::log(&at)?])?,
        ])?;
    }
    Ok(Some(result))
}

fn complex_pair<K: Domain>(a: &[K::Elem], b: &[K::Elem], k: &K, x: &Basic, r_u: &Basic, r_v: &Basic) -> R {
    let mut field: bool = false;
    for c in a.iter().chain(b) {
        if has_symbolic_denominator(&k.to_expr(c)?)? {
            field = true;
        }
    }
    let ab: Basic = sympy_expr(&exprs(&dup_add(&dup_mul(a, a, k), &dup_mul(b, b, k), k), k)?, x, field)?;
    let mut result: Basic = mul(&[r_u.clone(), crate::functions::elementary::exponential::log(&ab)?])?;
    if !a.is_empty() && !b.is_empty() {
        result = add(&[result, mul(&[r_v.clone(), log_to_atan_in(a, b, k, x)?])?])?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------
// real forms from the real parts of the roots (gaps round, task IC)

/// What the polynomial routines raise on coefficients they cannot take (`_FAILURES`);
/// a gap of the port and a time limit pass.
fn is_caught(e: &PolyError) -> bool {
    match e {
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::Polys(..)
        | PolyError::HeuristicGCDFailed(_)
        | PolyError::Value(_)
        | PolyError::Type(_)
        | PolyError::ZeroDivision(_) => true,
        _ => false,
    }
}

/// `Ok(None)` for the failures which Python catches with `_FAILURES`.
fn caught<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(v) => Ok(Some(v)),
        Err(e) if is_caught(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The value of the polynomial with the rational coefficients `f` at `u`.
fn rational_expr(f: &[Rat], u: &Basic) -> R {
    let coefficients: Vec<Basic> = f.iter().map(|c| Basic::from_rational(c.clone())).collect();
    expr_of_coefficients(&coefficients, u)
}

/// Whether the split `rs` of the roots of `q` (rational coefficients) takes a complex
/// root as real, or is missing: more roots taken as real than `q` has real roots
/// (`_unpaired`).
fn unpaired(rs: Option<&RealComplex>, q: &Basic, t: &Basic) -> PolyResult<bool> {
    let coefficients: Vec<Basic> = match polynomial_coefficients(q, t) {
        Ok(coefficients) => coefficients,
        Err(PolyError::Value(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    if coefficients.len() < 3 || !is_rational(&coefficients) {
        return Ok(false);
    }
    let Some((reals, _)) = rs else {
        return Ok(true);
    };
    let Some((real_count, _)) = caught(crate::polys::complexrootof::root_count(q, Some(t)))? else {
        return Ok(false);
    };
    Ok(reals.iter().map(|(_, k)| *k).sum::<usize>() > real_count)
}

/// `(P, Q)`, polynomials in `w` over `QQ[u]`, with `q(u + I*v) = P(u, v**2) + I*v*Q(u,
/// v**2)` for the real `u` and `v`: by Taylor's formula `q(u + I*v) = sum_k q^(k)(u)
/// (I*v)**k/k!`, the terms of even order are real, those of odd order `I*v` times a real
/// number, and `I**k = (-1)**(k//2)` times `1` or `I` (`_taylor_parts`).
fn taylor_parts(q: &[Rat]) -> (Vec<Vec<Rat>>, Vec<Vec<Rat>>) {
    let mut even: Vec<Vec<Rat>> = Vec::new();
    let mut odd: Vec<Vec<Rat>> = Vec::new();
    let mut derivative: Vec<Rat> = q.to_vec();
    let mut factorial: Int = Int::ONE;
    for k in 0..q.len() {
        if k > 0 {
            derivative = dup_diff(&derivative, 1, &QQ);
            factorial *= Int::from(k);
        }
        let sign: Rat = Rat::from(int(if (k / 2) % 2 == 1 { -1 } else { 1 }));
        let scale: Rat = sign / Rat::from(factorial.clone());
        let scaled: Vec<Rat> = derivative.iter().map(|c| &scale * c).collect();
        let term: Vec<Rat> = dup_strip(&scaled, &QQ);
        if k % 2 == 0 {
            even.push(term);
        } else {
            odd.push(term);
        }
    }
    let ring: PolynomialRing<RationalField> = PolynomialRing::new(QQ, "u");
    even.reverse();
    odd.reverse();
    (dup_strip(&even, &ring), dup_strip(&odd, &ring))
}

/// A conjugate pair `u +- I*v` of roots: `u` (an expression, a real algebraic number),
/// its minimal polynomial over `QQ` and `v**2 = W(u)`, `W` (`square`) reduced modulo it
/// (`_RealPart`).
struct RealPart {
    u: Basic,
    v: Basic,
    minimal: Vec<Rat>,
    square: Vec<Rat>,
}

/// The conjugate pairs of roots of the square-free `q` with rational coefficients as
/// `(u, v**2)`: the real solutions with `v**2 > 0` of `P(u, w) = Q(u, w) = 0`
/// ([`taylor_parts`]). `u` is a real root of `Res_w(P, Q)` (radicals where `real_roots`
/// finds them, else a `CRootOf`), `w = -s0(u)/s1(u)` from the subresultant `s1 w + s0` of
/// degree one (the subresultant theorem: one of `P` and `Q` has the constant leading
/// coefficient `+-lc(q)`, so the specialisation at `u` is exact, and `s1(u) != 0` means
/// one `w` only); a real root `u` with `w < 0` comes from two real roots `u +- sqrt(-w)`
/// of `q`. `None` when two pairs share a real part (`s1` vanishes at a root), a sign is
/// undecided, or the number of pairs is not that of the complex roots (`_real_parts`).
fn real_parts(q: &[Rat]) -> PolyResult<Option<Vec<RealPart>>> {
    use crate::polys::complexrootof::{real_roots, root_count};
    let u: Basic = Dummy::new("u", &[]).0;
    let (even, odd) = taylor_parts(q);
    let ring: PolynomialRing<RationalField> = PolynomialRing::new(QQ, "u");
    let (sequence, scalars) = dup_inner_subresultants(&even, &odd, &ring);
    if sequence.last().map_or(true, |last| dup_degree(last) > 0) {
        return Ok(None);
    }
    let (Some(linear), Some(last)) = (sequence.iter().rfind(|s| dup_degree(s) == 1), scalars.last()) else {
        return Ok(None);
    };
    let (s1, s0): (&Vec<Rat>, &Vec<Rat>) = (&linear[0], &linear[1]);
    let resultant: Vec<Rat> = dup_sqf_part(last, &QQ);
    let (real_count, total) = root_count(&rational_expr(q, &u)?, Some(&u))?;
    let mut pairs: Vec<RealPart> = Vec::new();
    for (minimal, _) in crate::polys::factortools::dup_qq_factor(&resultant, &QQ)?.1 {
        if dup_degree(&minimal) < 1 {
            continue;
        }
        let w_of_u = || -> PolyResult<Vec<Rat>> {
            let inverse: Vec<Rat> = dup_invert(&dup_rem(s1, &minimal, &QQ)?, &minimal, &QQ)?;
            dup_rem(&dup_mul(&dup_neg(s0, &QQ), &inverse, &QQ), &minimal, &QQ)
        };
        let Some(square) = caught(w_of_u())? else {
            return Ok(None);
        };
        for root in real_roots(&rational_expr(&minimal, &u)?, Some(&u), true)? {
            let w: Basic = rational_expr(&square, &root)?;
            let value: Option<(f64, f64)> = crate::numeric::reliable_complex(&w, PAIRING_DIGITS, &[]);
            crate::timeout::check()?;
            let Some((real, _)) = value.filter(|z| z.1 == 0.0 && z.0.abs() >= 1e-20) else {
                return Ok(None);
            };
            if real > 0.0 {
                pairs.push(RealPart {
                    u: root,
                    v: crate::core::power::pow(&w, &Basic::from_rational(rat(1, 2)))?,
                    minimal: minimal.clone(),
                    square: square.clone(),
                });
            }
        }
    }
    if 2 * pairs.len() + real_count != total {
        return Ok(None);
    }
    Ok(Some(pairs))
}

/// The elements of `QQ(U, V)` at `U = u`, `V = v` of a pair ([`RealPart`]), written
/// `c0(u) + v c1(u)` with `c0` and `c1` reduced modulo the minimal polynomial of `u`
/// (`V**2` is `W(u)`) (`_Reducer`).
struct Reducer<'a> {
    pair: &'a RealPart,
    powers: Vec<Vec<Rat>>,
}

impl<'a> Reducer<'a> {
    fn new(pair: &'a RealPart) -> Reducer<'a> {
        Reducer {
            pair,
            powers: vec![vec![Rat::ONE]],
        }
    }

    /// `f*g` modulo the minimal polynomial.
    fn product(&self, f: &[Rat], g: &[Rat]) -> PolyResult<Vec<Rat>> {
        dup_rem(&dup_mul(f, g, &QQ), &self.pair.minimal, &QQ)
    }

    fn w_power(&mut self, k: usize) -> PolyResult<Vec<Rat>> {
        while self.powers.len() <= k {
            let next: Vec<Rat> = self.product(&self.powers[self.powers.len() - 1], &self.pair.square)?;
            self.powers.push(next);
        }
        Ok(self.powers[k].clone())
    }

    /// `N(u, V) = N0(u) + V N1(u)` modulo the minimal polynomial and `V**2 = W(u)`.
    fn split(&mut self, terms: &Terms<Rat>) -> PolyResult<(Vec<Rat>, Vec<Rat>)> {
        let mut parts: [Vec<Rat>; 2] = [Vec::new(), Vec::new()];
        for (m, c) in terms {
            let (i, j): (usize, usize) = (m[0] as usize, m[1] as usize);
            let mut monomial: Vec<Rat> = vec![Rat::ZERO; i + 1];
            monomial[0] = c.clone();
            let power: Vec<Rat> = self.w_power(j / 2)?;
            let term: Vec<Rat> = self.product(&monomial, &power)?;
            parts[j % 2] = dup_add(&parts[j % 2], &term, &QQ);
        }
        let [even, odd] = parts;
        Ok((even, odd))
    }

    /// `a` at the pair; an error when the norm of its denominator vanishes at `u` (no
    /// reduced form).
    fn expr(&mut self, a: &Fraction) -> R {
        let (n0, n1) = self.split(&a.numer.terms)?;
        let (d0, d1) = self.split(&a.denom.terms)?;
        let (m, w): (&[Rat], &[Rat]) = (&self.pair.minimal, &self.pair.square);
        let times = |f: &[Rat], g: &[Rat]| dup_mul(f, g, &QQ);
        let norm: Vec<Rat> = dup_rem(&dup_sub(&times(&d0, &d0), &times(w, &times(&d1, &d1)), &QQ), m, &QQ)?;
        let inverse: Vec<Rat> = dup_invert(&norm, m, &QQ)?;
        let c0: Vec<Rat> = dup_sub(&times(&n0, &d0), &times(w, &times(&n1, &d1)), &QQ);
        let c1: Vec<Rat> = dup_sub(&times(&n1, &d0), &times(&n0, &d1), &QQ);
        let c0: Vec<Rat> = self.product(&c0, &inverse)?;
        let c1: Vec<Rat> = self.product(&c1, &inverse)?;
        let u: &Basic = &self.pair.u;
        add(&[
            rational_expr(&c0, u)?,
            mul(&[self.pair.v.clone(), rational_expr(&c1, u)?])?,
        ])
    }

    fn polynomial(&mut self, f: &[Fraction], x: &Basic) -> R {
        let coefficients: Vec<Basic> = f.iter().map(|c| self.expr(c)).collect::<PolyResult<_>>()?;
        sympy_expr(&coefficients, x, false)
    }
}

/// The polynomials `u_k` of Rioboo's conversion `sum_k 2 atan(u_k)` ([`log_to_atan`])
/// (`_atan_arguments`).
fn atan_arguments<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K) -> PolyResult<Vec<Vec<K::Elem>>> {
    let (mut f, mut g): (Vec<K::Elem>, Vec<K::Elem>) = (f.to_vec(), g.to_vec());
    let mut found: Vec<Vec<K::Elem>> = Vec::new();
    loop {
        crate::timeout::check()?;
        if dup_degree(&f) < dup_degree(&g) {
            (f, g) = (dup_neg(&g, k), f);
        }
        let (p, r) = dup_div(&f, &g, k)?;
        if r.is_empty() {
            found.push(p);
            return Ok(found);
        }
        let (s, t, h) = dup_gcdex(&g, &dup_neg(&f, k), k)?;
        let sum: Vec<K::Elem> = dup_add(&dup_mul(&f, &s, k), &dup_mul(&g, &t, k), k);
        found.push(dup_div(&sum, &h, k)?.0);
        (f, g) = (s, t);
    }
}

/// The coefficients of `e`, a polynomial in `t` with rational coefficients, else `None`
/// (`_rational_in`).
fn rational_in(e: &Basic, t: &Basic) -> PolyResult<Option<Vec<Rat>>> {
    match polynomial_coefficients(e, t) {
        Ok(coefficients) if is_rational(&coefficients) => Ok(Some(qq(&coefficients)?)),
        Ok(_) | Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// A real antiderivative form of `sum_{q(a) = 0} a log(h(a, x))` for `q` in `QQ[t]`
/// square-free and `h` in `QQ[t][x]`, continuous on the real line wherever `h(a, x)` has
/// no real zero, with the roots of `q` known only as real algebraic numbers (Bronstein's
/// LogToReal, 2.8, with the real solutions of the system of the real and imaginary
/// parts): a real root `r` of `q` gives `r log(h(r, x))`, a conjugate pair `u +- I v`
/// ([`real_parts`]) gives `u log(A**2 + B**2) + v sum_k 2 atan(u_k)` with `A + I B = h(u +
/// I v, x)` and Rioboo's arctangents of polynomials `u_k` (continuous), computed once
/// over `QQ(U, V)` and specialised at `(u, v)`: the identity `d/dx sum_k 2 atan(u_k) = -2
/// (A B' - B A')/(A**2 + B**2)` holds in `QQ(U, V)(x)` and so at every point where the
/// denominators of the `u_k` do not vanish, which the reduction modulo the minimal
/// polynomial of `u` proves (it inverts their norms). `None` when the data are not
/// rational, or a step fails.
///
/// This is the form which [`log_to_real`] takes where the roots of `q` have no parts
/// written without `I` (a quartic whose resolvent cubic is a casus irreducibilis,
/// sympy/sympy#32193) or are not found in radicals, and the logarithms have arguments of
/// degree two or more in `x` (whose complex forms jump on the real line)
/// (`real_parts_form`).
pub fn real_parts_form(h: &Basic, q: &Basic, x: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    let Some(qc) = rational_in(q, t)?.filter(|qc| dup_degree(qc) >= 2) else {
        return Ok(None);
    };
    let hc: Vec<Basic> = match polynomial_coefficients(h, x) {
        Ok(coefficients) => coefficients,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut rows: Vec<Vec<Rat>> = Vec::new();
    for c in &hc {
        let Some(row) = rational_in(c, t)? else {
            return Ok(None);
        };
        rows.push(row);
    }
    let Some(pairs) = caught(real_parts(&qc))?.flatten() else {
        return Ok(None);
    };
    let (u, v): (Basic, Basic) = (Dummy::new("U", &[]).0, Dummy::new("V", &[]).0);
    let i: Basic = Basic::imaginary_unit();
    let field: ParameterField = ParameterField::new(vec![u.clone(), v.clone()]);
    let point: Basic = add(&[u, mul(&[i.clone(), v])?])?;
    let mut a: Vec<Fraction> = Vec::new();
    let mut b: Vec<Fraction> = Vec::new();
    for row in &rows {
        let value: Basic = crate::core::function::expand_default(&rational_expr(row, &point)?)?;
        let split: Vec<(Basic, Basic)> =
            crate::simplify::radsimp::collect_dict(&value, std::slice::from_ref(&i), None, Some(false))?;
        let part = |key: &Basic| -> PolyResult<Fraction> {
            match split.iter().find(|(k, _)| k == key) {
                Some((_, c)) => field.from_expr(c),
                None => Ok(field.zero()),
            }
        };
        a.push(part(&Basic::one())?);
        b.push(part(&i)?);
    }
    let (a, b) = (dup_strip(&a, &field), dup_strip(&b, &field));
    let norm: Vec<Fraction> = dup_add(&dup_mul(&a, &a, &field), &dup_mul(&b, &b, &field), &field);
    let arguments: Vec<Vec<Fraction>> = if a.is_empty() || b.is_empty() {
        Vec::new()
    } else {
        atan_arguments(&a, &b, &field)?
    };
    let log = crate::functions::elementary::exponential::log;
    let atan = crate::functions::elementary::inverse::atan;
    let of_pairs = || -> R {
        let mut result: Basic = Basic::zero();
        for pair in &pairs {
            crate::timeout::check()?;
            let mut reducer: Reducer = Reducer::new(pair);
            let term: Basic = mul(&[pair.u.clone(), log(&reducer.polynomial(&norm, x)?)?])?;
            result = add(&[result, term])?;
            for argument in &arguments {
                let angle: Basic = atan(&reducer.polynomial(argument, x)?)?;
                result = add(&[result, mul(&[Basic::int(2), pair.v.clone(), angle])?])?;
            }
        }
        Ok(result)
    };
    let Some(mut result) = caught(of_pairs())? else {
        return Ok(None);
    };
    let s: Basic = Dummy::new("s", &[]).0;
    for (factor, _) in crate::polys::factortools::dup_qq_factor(&qc, &QQ)?.1 {
        for r in crate::polys::complexrootof::real_roots(&rational_expr(&factor, &s)?, Some(&s), true)? {
            let values: Vec<Basic> = rows
                .iter()
                .map(|row| rational_expr(&dup_rem(row, &factor, &QQ)?, &r))
                .collect::<PolyResult<_>>()?;
            result = add(&[result, mul(&[r, log(&sympy_expr(&values, x, false)?)?])?])?;
        }
    }
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    fn read(text: &str) -> Basic {
        parse(text, true).expect("an expression")
    }

    #[test]
    fn taylor_parts_of_a_square() {
        // (u + I*v)**2 + 1 = (u**2 + 1 - v**2) + I*v*(2*u)
        let (even, odd) = taylor_parts(&[rat(1, 1), rat(0, 1), rat(1, 1)]);
        assert_eq!(even, vec![vec![rat(-1, 1)], vec![rat(1, 1), rat(0, 1), rat(1, 1)]]);
        assert_eq!(odd, vec![vec![rat(2, 1), rat(0, 1)]]);
    }

    #[test]
    fn forms_of_the_python() {
        let (x, t) = (read("x"), read("t"));
        let form = |h: &str, q: &str| real_parts_form(&read(h), &read(q), &x, &t).expect("a form");
        assert_eq!(form("x**2 + t", "t**2 + 1"), Some(read("2*atan(x**2)")));
        assert_eq!(
            form("x**2 + t", "(t - 1)*(t**2 + 1)"),
            Some(read("log(x**2 + 1) + 2*atan(x**2)"))
        );
        // not rational data: refused
        assert_eq!(form("x**2 + t*c", "t**2 + 1"), None);
    }
}
