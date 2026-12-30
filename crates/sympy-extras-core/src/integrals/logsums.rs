//! Logarithmic parts written as sums over the roots of a polynomial,
//! ported from `sympy_extras.integrals.logsums`.
//!
//! The logarithmic part of an integral (rational, or algebraic by Trager's
//! algorithm) is a sum `sum_rho rho log v_rho` over the residues `rho` of
//! the integrand. When the residues are the roots of an irreducible
//! polynomial `R(z)` of degree three or more, writing each root in closed
//! form gives an answer of many lines, or none at all when the roots have
//! no radicals; the form of the algorithms of Lazard, Rioboo and Trager is
//! instead `sum_{R(alpha) = 0} alpha log v(alpha, x, y)`, `v(z, x, y)` a
//! function whose coefficients are polynomials in `z` with rational
//! coefficients, computed once over the field `QQ(alpha) = QQ[z]/(R)` of a
//! generic root: the conjugates of `alpha` give the conjugate functions,
//! because the integrand is defined over the rationals. This module holds
//! what the integrators share for that form:
//!
//! - the choice of the form ([`written_explicitly`], the option `rootsum`
//!   of [`rootsum_form`]);
//! - the number field of a generic root ([`root_field`]) written in the
//!   variable of the sum;
//! - the trace of a rational function of `x` over `QQ(alpha)`
//!   ([`trace_of_fraction`]), the sum of its conjugates, by the norm of the
//!   denominator (a resultant) and Newton's power sums: the exact sum of the
//!   logarithmic derivatives of the terms, which the integrators compare
//!   with the integrand;
//! - the sum itself ([`logarithm_sum`]), a `RootSum` node of
//!   `scale z log(argument)`.
//!
//! The sum is an antiderivative wherever none of its logarithms crosses its
//! branch cut; like the explicit form, it may differ from a continuous
//! antiderivative by a piecewise constant (docs/conventions.md).

// References: M. Bronstein, Symbolic Integration I, 2nd ed., Springer, 2005, sections 2.5 and 2.6;
// Symbolic integration tutorial, ISSAC 1998, section 2.4; B. M. Trager, Integration of algebraic
// functions, PhD thesis, MIT, 1984.

#![allow(clippy::mutable_key_type)]

use std::cell::{Cell, OnceCell};
use std::collections::{BTreeMap, HashMap};

use super::evalf::value_at;
use crate::core::add::add;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, parts, real_int, real_rat, Complex, Real};
use crate::core::expr::{factors_of, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::{expand_default, expand_mul, xreplace_evaluated};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::Symbol;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::functions::elementary::argument::argument_value;
use crate::functions::elementary::complexes::real_imag_parts;
use crate::functions::elementary::exponential::log;
use crate::functions::elementary::inverse::atan;
use crate::ntheory::factor_::factorint;
use crate::numbers::{denom, gcd, is_negative, isqrt, lcm, numer, rat, rat_is_negative, Int, Rat};
use crate::numeric::{dps_to_prec, reliable_complex};
use crate::polys::densebasic::dup_strip;
use crate::polys::domains::{AlgebraicField, Domain, PolynomialRing, RationalField, QQ};
use crate::polys::euclidtools::dup_resultant;
use crate::polys::polyclasses::DensePoly;
use crate::polys::polytools::{factor, factor_list};

/// An element of a number field: its coordinates in the powers of the
/// generator, highest first (`Number`).
pub type Number = Vec<Rat>;

thread_local! {
    /// The form of the logarithmic parts asked for: `Some(true)` a sum over
    /// the roots of every factor of degree two or more, `Some(false)`
    /// explicit logarithms always, `None` the rule of
    /// [`written_explicitly`] (`_CHOICE`).
    static CHOICE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The guard of [`rootsum_form`]: the previous form comes back when it is
/// dropped.
#[must_use = "the form holds until the guard is dropped"]
pub struct RootsumForm {
    previous: Option<bool>,
}

impl Drop for RootsumForm {
    fn drop(&mut self) {
        CHOICE.with(|c| c.set(self.previous));
    }
}

/// Until the guard is dropped, the logarithmic parts of the algebraic
/// integrators are written as sums over the roots (`Some(true)`),
/// explicitly (`Some(false)`) or by the rule of [`written_explicitly`]
/// (`None`, the default) (`rootsum_form`).
pub fn rootsum_form(choice: Option<bool>) -> RootsumForm {
    RootsumForm {
        previous: CHOICE.with(|c| c.replace(choice)),
    }
}

/// The form asked for by the enclosing [`rootsum_form`]
/// (`rootsum_choice`).
pub fn rootsum_choice() -> Option<bool> {
    CHOICE.with(|c| c.get())
}

/// Whether the rational `q` is the square of a rational (`_is_square`).
fn is_square(q: &Rat) -> bool {
    if rat_is_negative(q) {
        return false;
    }
    let square = |n: &Int| -> bool {
        let r: Int = isqrt(n);
        &r * &r == *n
    };
    square(&numer(q)) && square(&denom(q))
}

/// Whether the roots of the irreducible polynomial `t` (rational
/// coefficients, highest degree first) are written explicitly in a
/// logarithmic part rather than summed over: always for a linear `t` or with
/// `choice` `Some(false)`; never with `choice` `Some(true)`; otherwise
/// (`None`) when the roots have short closed forms: degree at most two, a
/// binomial `a z^d + c`, or an even quartic `a z^4 + b z^2 + c` whose roots
/// generate a field of degree four (`a c` or `a c (b^2 - 4 a c)` a square:
/// the Galois groups `V4` and `C4`, the roots written with two square roots)
/// (`written_explicitly`).
pub fn written_explicitly(t: &[Rat], choice: Option<bool>) -> bool {
    let d: usize = t.len().saturating_sub(1);
    if d <= 1 || choice == Some(false) {
        return true;
    }
    if choice == Some(true) {
        return false;
    }
    if d == 2 || t[1..d].iter().all(|c| c.is_zero()) {
        return true;
    }
    if d == 4 && t[1].is_zero() && t[3].is_zero() {
        let (a, b, c) = (&t[0], &t[2], &t[4]);
        let ac: Rat = a * c;
        let discriminant: Rat = b * b - Rat::from(Int::from(4)) * &ac;
        return is_square(&ac) || is_square(&(&ac * discriminant));
    }
    false
}

/// The field `QQ[t]/(T)` of a generic root of the irreducible `coefficients`
/// (rational, highest first, degree at least two), its generator written as
/// the variable `t` of the sum, so that its elements are written as
/// polynomials in `t` (`root_field`).
pub fn root_field(coefficients: &[Rat], t: &Basic) -> PolyResult<AlgebraicField> {
    let lc: &Rat = &coefficients[0];
    AlgebraicField::new(coefficients.iter().map(|c| c / lc).collect(), t.clone())
}

/// Newton's power sums `p_0, ..., p_{d-1}` of the roots of the minimal
/// polynomial of the generator of `k` (`d = [K : QQ]`) (`power_sums`).
pub fn power_sums(k: &AlgebraicField) -> Vec<Rat> {
    // monic, highest first: t^d + e[1] t^(d-1) + ... + e[d]
    let e: &[Rat] = &k.minpoly;
    let d: usize = k.degree;
    let mut sums: Vec<Rat> = vec![Rat::from(Int::from(d))];
    for j in 1..d {
        let mut total: Rat = Rat::from(Int::from(j)) * &e[j];
        for i in 1..j {
            total += &e[i] * &sums[j - i];
        }
        sums.push(-total);
    }
    sums
}

/// The trace of the element `c` of a number field over the rationals, the
/// sum of its conjugates (`sums` from [`power_sums`]) (`trace`).
pub fn trace(c: &Number, sums: &[Rat]) -> Rat {
    let mut total: Rat = Rat::ZERO;
    for (a, s) in c.iter().rev().zip(sums) {
        if !a.is_zero() {
            total += a * s;
        }
    }
    total
}

/// The polynomial `p` in `x` over `k` as a polynomial in the generator over
/// `QQ[x]` (dense, highest degree first) (`_bivariate`).
fn bivariate(p: &DensePoly<AlgebraicField>, k: &AlgebraicField, r: &PolynomialRing<RationalField>) -> Vec<Vec<Rat>> {
    let mut columns: Vec<Vec<Rat>> = vec![vec![Rat::ZERO; p.rep.len()]; k.degree];
    for (i, c) in p.rep.iter().enumerate() {
        for (j, a) in c.iter().rev().enumerate() {
            // the coefficient of generator^j x^(n - i)
            columns[j][i] = a.clone();
        }
    }
    let stripped: Vec<Vec<Rat>> = columns.iter().rev().map(|column| dup_strip(column, &QQ)).collect();
    dup_strip(&stripped, r)
}

/// The norm of the polynomial `p` in `x` over `k`, the product of its
/// conjugates: the resultant in the generator of its minimal polynomial and
/// `p`, a polynomial in `x` over the rationals (`norm`).
pub fn norm(p: &DensePoly<AlgebraicField>, k: &AlgebraicField) -> DensePoly<RationalField> {
    let r: PolynomialRing<RationalField> = PolynomialRing::new(QQ, p.gen.name());
    let minpoly: Vec<Vec<Rat>> = k
        .minpoly
        .iter()
        .map(|c| if c.is_zero() { Vec::new() } else { vec![c.clone()] })
        .collect();
    let value: Vec<Rat> = dup_resultant(&minpoly, &bivariate(p, k, &r), &r);
    DensePoly::new(&value, QQ, p.gen.clone())
}

/// A polynomial over the rationals as one over `k` (`lifted`).
pub fn lifted(p: &DensePoly<RationalField>, k: &AlgebraicField) -> DensePoly<AlgebraicField> {
    let rep: Vec<Number> = p.rep.iter().map(|c| k.from_rational(c)).collect();
    DensePoly::new(&rep, k.clone(), p.gen.clone())
}

/// The trace over `QQ(x)` of the rational function `a/b` of `QQ(alpha)(x)`
/// (`k = QQ(alpha)`): `(numerator, denominator)` with `a/b` summed over the
/// conjugates of `alpha`, as `Tr(a N(b)/b)/N(b)`, `N(b)` the norm of `b`
/// (`trace_of_fraction`).
pub fn trace_of_fraction(
    a: &DensePoly<AlgebraicField>,
    b: &DensePoly<AlgebraicField>,
    k: &AlgebraicField,
) -> PolyResult<(DensePoly<RationalField>, DensePoly<RationalField>)> {
    let n: DensePoly<RationalField> = norm(b, k);
    let cofactor: DensePoly<AlgebraicField> = lifted(&n, k).exquo(b)?;
    let product: DensePoly<AlgebraicField> = a.mul(&cofactor)?;
    let sums: Vec<Rat> = power_sums(k);
    let numerator: Vec<Rat> = product.rep.iter().map(|c| trace(c, &sums)).collect();
    Ok((DensePoly::new(&numerator, QQ, a.gen.clone()), n))
}

/// The element `c` of a number field as a polynomial in `t`
/// (`element_expr`).
pub fn element_expr(c: &Number, t: &Basic) -> PolyResult<Basic> {
    let mut parts: Vec<Basic> = Vec::new();
    for (i, a) in c.iter().enumerate() {
        if !a.is_zero() {
            let q: Basic = Basic::from_rational(a.clone());
            parts.push(times_power(q, t, c.len() - 1 - i)?);
        }
    }
    add(&parts)
}

/// `value x^k`.
fn times_power(value: Basic, x: &Basic, k: usize) -> PolyResult<Basic> {
    match k {
        0 => Ok(value),
        1 => mul(&[value, x.clone()]),
        _ => mul(&[value, pow(x, &Basic::int(k as i64))?]),
    }
}

/// The polynomial `p` in its generator over a number field, the
/// coefficients as polynomials in `t` (`poly_expr`).
pub fn poly_expr(p: &DensePoly<AlgebraicField>, t: &Basic) -> PolyResult<Basic> {
    let mut parts: Vec<Basic> = Vec::new();
    for (i, c) in p.rep.iter().enumerate() {
        if !c.is_empty() {
            parts.push(times_power(element_expr(c, t)?, &p.gen.0, p.rep.len() - 1 - i)?);
        }
    }
    add(&parts)
}

/// The number of digits of the coefficients (a measure of how long the
/// printed polynomials are) (`_size`).
fn size(polys: &[DensePoly<AlgebraicField>]) -> usize {
    let mut total: usize = 0;
    for a in polys.iter().flat_map(|p| p.rep.iter().flatten()) {
        if !a.is_zero() {
            total += a.numerator().to_string().len() + a.denominator().to_string().len() + 1;
        }
    }
    total
}

/// `polys` multiplied by the constant of `k` among one and the inverses of
/// their leading coefficients which gives the shortest coefficients (the
/// argument of a logarithm is defined up to a constant factor)
/// (`smallest_scaling`).
pub fn smallest_scaling(
    polys: Vec<DensePoly<AlgebraicField>>,
    k: &AlgebraicField,
) -> PolyResult<Vec<DensePoly<AlgebraicField>>> {
    let mut best_size: usize = size(&polys);
    let mut best: Option<Vec<DensePoly<AlgebraicField>>> = None;
    for p in &polys {
        if p.is_zero() || k.is_one(&p.LC()) {
            continue;
        }
        let inverse: Number = k.invert(&p.LC())?;
        let candidate: Vec<DensePoly<AlgebraicField>> = polys.iter().map(|q| q.mul_ground(&inverse)).collect();
        let candidate_size: usize = size(&candidate);
        if candidate_size < best_size {
            best_size = candidate_size;
            best = Some(candidate);
        }
    }
    Ok(best.unwrap_or(polys))
}

/// `RootSum(T(t), Lambda(t, body))`, the sum of `body` over the roots `t` of
/// the polynomial `coefficients` (rational, highest first), written with
/// integer coprime coefficients and a positive leading one
/// (`expression_sum`).
pub fn expression_sum(coefficients: &[Rat], t: &Basic, body: &Basic) -> PolyResult<Basic> {
    let mut common: Int = Int::ONE;
    for c in coefficients {
        common = lcm(&common, &denom(c));
    }
    let scale: Rat = Rat::from(common);
    let integers: Vec<Int> = coefficients.iter().map(|c| numer(&(c * &scale))).collect();
    let mut content: Int = Int::ZERO;
    for a in &integers {
        content = gcd(&content, a);
    }
    if is_negative(&integers[0]) {
        content = -content;
    }
    let n: usize = integers.len() - 1;
    let mut parts: Vec<Basic> = Vec::new();
    for (i, a) in integers.iter().enumerate() {
        if !a.is_zero() {
            let power: Basic = pow(t, &Basic::int((n - i) as i64))?;
            parts.push(mul(&[Basic::integer(a / &content), power])?);
        }
    }
    Ok(crate::polys::rootoftools::node(&add(&parts)?, t, body, t))
}

/// `RootSum(T(t), Lambda(t, scale t log(argument)))`, the sum of
/// `scale t log(argument)` over the roots `t` of the polynomial
/// `coefficients` (rational, highest first) (`logarithm_sum`).
pub fn logarithm_sum(coefficients: &[Rat], t: &Basic, scale: &Rat, argument: &Basic) -> PolyResult<Basic> {
    let logarithm: Basic = crate::functions::elementary::exponential::log(argument)?;
    let body: Basic = mul(&[Basic::from_rational(scale.clone()), t.clone(), logarithm])?;
    expression_sum(coefficients, t, &body)
}

/// The polynomial over `k` with these coefficients (highest first) in the
/// symbol `x`, the argument of [`trace_of_fraction`].
pub fn poly_over(coefficients: &[Number], k: &AlgebraicField, x: &Symbol) -> DensePoly<AlgebraicField> {
    DensePoly::new(coefficients, k.clone(), x.clone())
}

// ---------------------------------------------------------------------
// The real form of logarithms with complex coefficients

/// `Ok(None)` for `ValueError`, `TypeError`, `NotImplementedError` and
/// `ArithmeticError` (not for the polynomial errors, nor for a part not
/// ported).
fn unless_failure<T>(result: PolyResult<T>) -> PolyResult<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(NOT_PORTED_PREFIX) => Ok(None),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Arithmetic(_) | PolyError::ZeroDivision(_)) => {
            Ok(None)
        }
        Err(other) => Err(other),
    }
}

/// `e` with every power of an integer with two prime factors or more to a
/// fractional exponent written as the product of the powers of its primes
/// (`12**(1/3)` as `2**(2/3)*3**(1/3)`), so that the terms of the same number
/// written differently (`18**(1/3)` and `2**(1/3)*3**(2/3)`) are collected
/// (`normal_radicals`).
pub fn normal_radicals(e: &Basic) -> PolyResult<Basic> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_pow())) {
        let (Some(base), Some(exponent)) = (node.args()[0].as_rational(), node.args()[1].as_rational()) else {
            continue;
        };
        if !base.is_int() || *base <= Rat::ONE || exponent.is_int() {
            continue;
        }
        let primes: BTreeMap<Int, u64> = factorint(&numer(base), None);
        if primes.len() < 2 {
            continue;
        }
        let mut powers: Vec<Basic> = Vec::new();
        for (p, k) in &primes {
            powers.push(pow(
                &Basic::from_rational(Rat::from(p.clone())),
                &Basic::from_rational(Rat::from(Int::from(*k)) * exponent),
            )?);
        }
        rule.insert(node.clone(), mul(&powers)?);
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, &rule)
}

/// The rational points at which a real domain of the radicals is sought
/// (`_SAMPLE_POINTS`).
const SAMPLE_POINTS: [(i64, i64); 18] = [
    (1, 2),
    (2, 1),
    (3, 1),
    (5, 1),
    (10, 1),
    (1, 3),
    (-1, 2),
    (-2, 1),
    (-3, 1),
    (-5, 1),
    (-10, 1),
    (3, 2),
    (7, 10),
    (100, 1),
    (1, 10),
    (-1, 10),
    (-3, 2),
    (-100, 1),
];

/// A radical `g = b^(1/q)` of a real integrand as a real symbol.
#[derive(Debug, Clone)]
pub struct RealRadical {
    /// The real symbol `W`.
    pub symbol: Basic,
    /// `b`, written in the real symbol of the variable and the symbols of the
    /// radicals before (nested radicals).
    pub base: Basic,
    pub q: u32,
    /// The radical as an expression in the variable.
    pub original: Basic,
}

/// Values `[N, D]` (or of any number of expressions) at the points of a run.
type Run = Vec<Vec<Real>>;

/// The variable `x` and the radicals `g_k = b_k^(1/q_k)` of a real integrand
/// as real symbols: `real_x` for `x` and `radicals` the others. On an
/// interval of `x` where every `b_k` is positive, the principal radicals are
/// real, so that the real part of a logarithm written in these symbols, taken
/// as if they were real ([`real_logarithm`]), is a real function whose
/// derivative is the real part of the derivative of the logarithm
/// (`RealRadicals`).
#[derive(Debug, Clone)]
pub struct RealRadicals {
    pub x: Basic,
    pub real_x: Basic,
    pub radicals: Vec<RealRadical>,
    back: HashMap<Basic, Basic>,
    point: OnceCell<Option<Rat>>,
}

impl RealRadicals {
    pub fn new(x: Basic, real_x: Basic, radicals: Vec<RealRadical>) -> RealRadicals {
        let mut back: HashMap<Basic, Basic> = HashMap::new();
        back.insert(real_x.clone(), x.clone());
        for radical in &radicals {
            back.insert(radical.symbol.clone(), radical.original.clone());
        }
        RealRadicals {
            x,
            real_x,
            radicals,
            back,
            point: OnceCell::new(),
        }
    }

    /// `e` in `x` and the radicals themselves (`back`).
    pub fn back(&self, e: &Basic) -> PolyResult<Basic> {
        xreplace_evaluated(e, &self.back)
    }

    /// The real symbols of the variable and of the radicals.
    fn symbols(&self) -> Vec<Basic> {
        std::iter::once(self.real_x.clone())
            .chain(self.radicals.iter().map(|r| r.symbol.clone()))
            .collect()
    }

    /// A rational `x` at which every radical is a positive real number (so
    /// that they are on an interval around it), or `None` when none of a few
    /// sample points is one (`real_point`).
    pub fn real_point(&self) -> Option<Rat> {
        self.point
            .get_or_init(|| {
                SAMPLE_POINTS.iter().map(|(p, q)| rat(*p, *q)).find(|point| {
                    let values = [(self.x.clone(), Basic::from_rational(point.clone()))];
                    self.radicals.iter().all(|radical| {
                        reliable_complex(&radical.original, 20, &values)
                            .is_some_and(|(re, im)| im.abs() <= 1e-15 && re > 1e-15)
                    })
                })
            })
            .clone()
    }

    /// The polynomial `p` in the symbols with every power `W_k^j`, `j >=
    /// q_k`, reduced by `W_k^(q_k) = b_k` when `b_k` is a polynomial (the last
    /// radicals first, whose bases hold the earlier ones) (`_reduced`).
    fn reduced(&self, p: &Basic) -> PolyResult<Basic> {
        let others: Vec<Basic> = self.symbols();
        let mut p: Basic = p.clone();
        for radical in self.radicals.iter().rev() {
            if polynomial_like(&radical.base, &others, PolynomialKind::Polynomial) != Some(true) {
                continue;
            }
            let mut collected: BTreeMap<u64, Vec<Basic>> = BTreeMap::new();
            for term in terms_of(&expand_default(&p)?) {
                let mut k: u64 = 0;
                let mut rest: Vec<Basic> = Vec::new();
                for factor_ in factors_of(&term) {
                    let power: Option<u64> = if factor_ == radical.symbol {
                        Some(1)
                    } else if factor_.is_pow() && factor_.args()[0] == radical.symbol {
                        factor_.args()[1]
                            .as_rational()
                            .filter(|n| n.is_int())
                            .and_then(|n| u64::try_from(n.numerator()).ok())
                    } else {
                        None
                    };
                    if let Some(power) = power {
                        k += power;
                    } else if factor_.has(&radical.symbol) {
                        return Ok(p);
                    } else {
                        rest.push(factor_);
                    }
                }
                collected.entry(k).or_default().push(mul(&rest)?);
            }
            let q: u64 = u64::from(radical.q);
            if collected.keys().all(|k| *k < q) {
                continue;
            }
            let mut total: Vec<Basic> = Vec::new();
            for (k, terms) in &collected {
                total.push(mul(&[
                    add(terms)?,
                    pow(&radical.symbol, &Basic::int((k % q) as i64))?,
                    pow(&radical.base, &Basic::int((k / q) as i64))?,
                ])?);
            }
            p = expand_default(&add(&total)?)?;
        }
        Ok(p)
    }

    /// `log(p)` for the polynomial `p` in the symbols, as the sum of the
    /// logarithms of its irreducible factors once reduced modulo the
    /// relations of the radicals (the constant factor, a constant of
    /// integration, dropped) (`log_of_factors`).
    pub fn log_of_factors(&self, p: &Basic) -> PolyResult<Basic> {
        let reduced: Basic = self.reduced(&expand_default(p)?)?;
        let symbols: Vec<Basic> = self.symbols();
        if !has_any(&reduced, &symbols) {
            return Ok(Basic::zero());
        }
        if reduced
            .preorder()
            .iter()
            .any(|n| n.is_pow() && n.free_symbols().is_empty())
        {
            // algebraic coefficients: not factored
            return log(&reduced);
        }
        let Some((coefficient, factors)) = unless_failure(factor_list(&reduced, &symbols))? else {
            return log(&reduced);
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (factor_, multiplicity) in &factors {
            terms.push(mul(&[multiplicity.clone(), log(factor_)?])?);
        }
        let total: Basic = add(&terms)?;
        if has_any(&coefficient, &symbols) {
            // a polynomial with algebraic coefficients is not factored
            return add(&[total, log(&coefficient)?]);
        }
        Ok(total)
    }

    /// The values of `expressions` (real, in the symbols) at the points of
    /// [`sign_points`] inside the real domain (where every radical is a
    /// positive real number), by runs of neighbouring points; `None` when one
    /// has no numerical value there or is not real (`runs`).
    fn runs(&self, expressions: &[&Basic]) -> PolyResult<Option<Vec<Run>>> {
        let prec: usize = dps_to_prec(30);
        let mut functions: Vec<Basic> = Vec::new();
        for e in expressions {
            functions.push(self.back(e)?);
        }
        let mut runs: Vec<Run> = Vec::new();
        let mut run: Run = Vec::new();
        for point in sign_points(prec) {
            crate::timeout::check()?;
            let at = |e: &Basic| -> Option<Complex> { value_at(e, &self.x, complex_real(point.clone(), prec), prec) };
            let mut inside: bool = true;
            for radical in &self.radicals {
                let Some(value) = at(&radical.original) else {
                    return Ok(None);
                };
                if !positive(&value) {
                    inside = false;
                    break;
                }
            }
            if !inside {
                if !run.is_empty() {
                    runs.push(std::mem::take(&mut run));
                }
                continue;
            }
            let mut values: Vec<Real> = Vec::new();
            for f in &functions {
                let Some(value) = at(f) else {
                    return Ok(None);
                };
                let (re, im) = parts(&value);
                if absolute(&im) > small(15, prec) * largest(&[&absolute(&re), &absolute(&im)], prec) {
                    return Ok(None);
                }
                values.push(re);
            }
            run.push(values);
        }
        if !run.is_empty() {
            runs.push(run);
        }
        Ok(Some(runs))
    }

    /// An argument of `denominator + I*numerator` up to a piecewise constant:
    /// `atan(N'/D')` with `D' = D + t*N` and `N' = N - t*D` (the argument of
    /// `(D + I*N)*(1 - I*t)`) for the first `t` of [`ROTATIONS`] (`t`
    /// infinite: `-atan(D/N)`) with the fewest changes of sign of `D'` at the
    /// points of the real domain of `runs`, away from the zeros and poles of
    /// `D + I*N` ([`through_zero`]), so that the arctangent jumps the fewest
    /// times there; `atan(N/D)` first. The choice of the form only: all are
    /// antiderivatives of the same function wherever they are defined (a zero
    /// of `D'` between two neighbouring points, or beyond the last one, is not
    /// seen) (`arctangent`).
    pub fn arctangent(&self, numerator: &Basic, denominator: &Basic) -> PolyResult<Basic> {
        let written = |a: &Basic, b: &Basic| -> PolyResult<Basic> {
            let factored =
                || -> PolyResult<Basic> { atan(&div(&factor(a, &[], false, true)?, &factor(b, &[], false, true)?)?) };
            match unless_failure(factored())? {
                Some(value) => Ok(value),
                None => atan(&div(a, b)?),
            }
        };
        let Some(found) = self.runs(&[numerator, denominator])? else {
            return written(numerator, denominator);
        };
        let runs: Vec<Run> = found.into_iter().flat_map(through_zero).collect();
        let mut best: Option<(i64, i64)> = Some((0, 1));
        let mut fewest: usize = runs.iter().map(|run| sign_changes(run, best)).sum();
        for t in ROTATIONS {
            if fewest == 0 {
                break;
            }
            let changes: usize = runs.iter().map(|run| sign_changes(run, t)).sum();
            if changes < fewest {
                (best, fewest) = (t, changes);
            }
        }
        match best {
            None => neg(&written(denominator, numerator)?),
            Some((0, _)) => written(numerator, denominator),
            Some((p, q)) => {
                let scaled =
                    |k: i64, e: &Basic| -> PolyResult<Basic> { mul(&[Basic::from_rational(rat(k, q)), e.clone()]) };
                written(
                    &expand_default(&add(&[numerator.clone(), scaled(-p, denominator)?])?)?,
                    &expand_default(&add(&[denominator.clone(), scaled(p, numerator)?])?)?,
                )
            }
        }
    }
}

/// Whether `e` contains one of `symbols`.
fn has_any(e: &Basic, symbols: &[Basic]) -> bool {
    e.preorder().iter().any(|n| symbols.contains(n))
}

fn absolute(x: &Real) -> Real {
    if *x < Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

/// `10^(-digits)`.
fn small(digits: usize, prec: usize) -> Real {
    real_int(&Int::ONE, prec) / real_int(&Int::from(10).pow(digits), prec)
}

/// The largest of one and `values`.
fn largest(values: &[&Real], prec: usize) -> Real {
    let mut found: Real = real_int(&Int::ONE, prec);
    for v in values {
        if **v > found {
            found = (*v).clone();
        }
    }
    found
}

/// The run of values `[N, D]` cut where `D + I*N` turns by more than `2.5`
/// radians between two neighbouring points (it passes near zero: a zero or a
/// pole of the function, where every argument jumps) (`_through_zero`).
fn through_zero(run: Run) -> Vec<Run> {
    let mut pieces: Vec<Run> = Vec::new();
    let mut piece: Run = Vec::new();
    let mut before: Option<f64> = None;
    for values in run {
        let pair = [
            complex(values[0].clone(), Real::ZERO),
            complex(values[1].clone(), Real::ZERO),
        ];
        // atan2(0, 0) is 0 for mpmath
        let angle: f64 =
            argument_value(Function::Atan2, &pair, dps_to_prec(30)).map_or(0.0, |a| parts(&a).0.to_f64().value());
        if let Some(before) = before {
            let pi: f64 = std::f64::consts::PI;
            let mut turn: f64 = angle - before;
            while turn > pi {
                turn -= 2.0 * pi;
            }
            while turn <= -pi {
                turn += 2.0 * pi;
            }
            if turn.abs() > 2.5 {
                pieces.push(std::mem::take(&mut piece));
            }
        }
        piece.push(values);
        before = Some(angle);
    }
    if !piece.is_empty() {
        pieces.push(piece);
    }
    pieces
}

/// How many times `D + t*N` (`N` when `t` is `None`) changes sign along the
/// values `[N, D]` of a run (`_sign_changes`).
fn sign_changes(run: &Run, t: Option<(i64, i64)>) -> usize {
    let prec: usize = dps_to_prec(30);
    let mut previous: Option<bool> = None;
    let mut changes: usize = 0;
    for values in run {
        let (n, d) = (&values[0], &values[1]);
        let value: Real = match t {
            None => n.clone(),
            Some((p, q)) => d + n * real_rat(&rat(p, q), prec),
        };
        if absolute(&value) < small(20, prec) * largest(&[&absolute(n), &absolute(d)], prec) {
            continue;
        }
        let sign: bool = value > Real::ZERO;
        if previous.is_some_and(|before| before != sign) {
            changes += 1;
        }
        previous = Some(sign);
    }
    changes
}

/// The slopes `t` of the rotations tried for an arctangent (`None`
/// infinite), the simplest first (`_ROTATIONS`).
const ROTATIONS: [Option<(i64, i64)>; 12] = [
    Some((0, 1)),
    None,
    Some((1, 1)),
    Some((-1, 1)),
    Some((2, 1)),
    Some((-2, 1)),
    Some((1, 2)),
    Some((-1, 2)),
    Some((3, 1)),
    Some((-3, 1)),
    Some((1, 3)),
    Some((-1, 3)),
];

/// Whether the number is a positive real number (`_positive`).
fn positive(value: &Complex) -> bool {
    let (re, im) = parts(value);
    // |im| <= 1e-15 |z| for re > 0: |im| <= 1e-15 re up to 1e-30
    re > Real::ZERO && absolute(&im) <= small(15, dps_to_prec(30)) * &re
}

/// The points at which the sign of the arguments of an arctangent is read:
/// `tan` of a grid of the angles in `(-pi/2, pi/2)`, which covers the real
/// line (denser near the origin), and `+-10^k` beyond it (`_SIGN_GRID`).
const SIGN_GRID: i64 = 600;

/// The points of the real line at which the signs are read, in increasing
/// order (`_sign_points`).
fn sign_points(prec: usize) -> Vec<Real> {
    let working: usize = prec + 20;
    let pi: Real = Real::pi(working);
    let tail: Vec<Real> = (3..13).map(|k| real_int(&Int::from(10).pow(k), prec)).collect();
    let mut points: Vec<Real> = tail.iter().rev().map(|p| -p.clone()).collect();
    for j in 0..SIGN_GRID {
        // pi (j + 1/2)/SIGN_GRID - pi/2, never zero (the grid is even)
        let angle: Real = &pi * real_rat(&rat(2 * j + 1 - SIGN_GRID, 2 * SIGN_GRID), working);
        let tangent: Real = match crate::core::fixed_point::sin_cos(&angle, working) {
            Some((sine, cosine)) => sine / cosine,
            None => angle.sin() / angle.cos(),
        };
        points.push(tangent.with_precision(prec).value());
    }
    points.extend(tail);
    points
}

/// The real part of `c*log(U/V)` where `x` and the radicals of `real` are
/// real, written in `x` and the radicals: with `c = c_r + i c_i`, `U = U_r + i
/// U_i` and `V = V_r + i V_i` (polynomials in the real symbols of `real` with
/// algebraic coefficients),
///
/// `c_r/2 (log(U_r^2 + U_i^2) - log(V_r^2 + V_i^2)) - c_i (arg U - arg V)`,
///
/// the logarithms of the moduli split into the factors of the norms
/// ([`RealRadicals::log_of_factors`]), the arguments as arctangents
/// ([`RealRadicals::arctangent`]), a constant argument (`U_r` or `U_i` zero)
/// dropped. When the derivative of a sum of logarithms is real on an interval
/// of the real domain (a real integrand), the sum of their real parts is an
/// antiderivative there, hence everywhere: its derivative and the integrand
/// are algebraic functions of `x` and the radicals which agree on an
/// interval. `None` when no real domain is found or a real and an imaginary
/// part are not separated (`real_logarithm`).
pub fn real_logarithm(c: &Basic, u: &Basic, v: &Basic, real: &RealRadicals) -> PolyResult<Option<Basic>> {
    if real.real_point().is_none() {
        return Ok(None);
    }
    let expanded = |e: &Basic| -> PolyResult<(Basic, Basic)> {
        let (re, im) = real_imag_parts(&expand_default(e)?)?;
        Ok((expand_default(&re)?, expand_default(&im)?))
    };
    let (c_r, c_i) = real_imag_parts(c)?;
    let (u_r, u_i) = expanded(u)?;
    let (v_r, v_i) = expanded(v)?;
    let unit: Basic = Basic::imaginary_unit();
    let not_separated = |e: &&Basic| -> bool {
        e.preorder()
            .iter()
            .any(|n| *n == unit || matches!(n.head(), Head::Function(Function::Re | Function::Im)))
    };
    if [&c_r, &c_i, &u_r, &u_i, &v_r, &v_i].iter().any(not_separated) {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let two: Basic = Basic::int(2);
    let mut contribution: Basic = zero.clone();
    if c_r != zero {
        let modulus = |re: &Basic, im: &Basic| -> PolyResult<Basic> {
            real.log_of_factors(&add(&[pow(re, &two)?, pow(im, &two)?])?)
        };
        contribution = mul(&[
            c_r,
            Basic::half(),
            add(&[
                modulus(&u_r, &u_i)?,
                mul(&[Basic::negative_one(), modulus(&v_r, &v_i)?])?,
            ])?,
        ])?;
    }
    if c_i != zero {
        for (numerator, denominator, sign) in [(&u_i, &u_r, -1), (&v_i, &v_r, 1)] {
            if *numerator != zero && *denominator != zero {
                contribution = add(&[
                    contribution,
                    mul(&[Basic::int(sign), c_i.clone(), real.arctangent(numerator, denominator)?])?,
                ])?;
            }
        }
    }
    let mut total: Vec<Basic> = Vec::new();
    for part in terms_of(&contribution) {
        total.push(expand_mul(&part, false)?);
    }
    Ok(Some(real.back(&add(&total)?)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn q(values: &[i64]) -> Vec<Rat> {
        values.iter().map(|v| rat(*v, 1)).collect()
    }

    fn symbol(name: &str) -> Symbol {
        Symbol::new(name, &[])
    }

    #[test]
    fn the_choice_of_the_form() {
        for explicit in [
            &[1, -3][..],
            &[1, 0, 2],
            &[9, 0, 3, 0, 1],
            &[1, 0, 4, 0, 2],
            &[1, 0, 0, 0, 0, 0, 3],
        ] {
            assert!(written_explicitly(&q(explicit), None));
        }
        for summed in [
            &[961, 0, -279, 0, 28, 0, -1][..],
            &[448, 0, -48, 0, 1],
            &[1, 0, 1, 1],
            &[1, 0, -2, 0, -1],
        ] {
            assert!(!written_explicitly(&q(summed), None));
        }
        assert!(!written_explicitly(&q(&[1, 0, 2]), Some(true)));
        assert!(written_explicitly(&q(&[1, -3]), Some(true)));
        assert!(written_explicitly(&q(&[1, 0, 1, 1]), Some(false)));
        assert_eq!(rootsum_choice(), None);
        {
            let _outer = rootsum_form(Some(true));
            assert_eq!(rootsum_choice(), Some(true));
            {
                let _inner = rootsum_form(Some(false));
                assert_eq!(rootsum_choice(), Some(false));
            }
            assert_eq!(rootsum_choice(), Some(true));
        }
        assert_eq!(rootsum_choice(), None);
    }

    #[test]
    fn docstring_examples() -> PolyResult<()> {
        let (t, x) = (symbol("t"), symbol("x"));
        let k = root_field(&q(&[2, 0, 1, 1]), &t.0)?;
        let alpha = k.alpha();
        let cube = k.mul(&alpha, &k.mul(&alpha, &alpha));
        assert_eq!(element_expr(&cube, &t.0)?.to_string(), "-t/2 - 1/2");
        let k = root_field(&q(&[1, 0, -1, -1]), &t.0)?;
        assert_eq!(trace(&k.mul(&k.alpha(), &k.alpha()), &power_sums(&k)), rat(2, 1));
        let k = root_field(&q(&[1, 0, -2]), &t.0)?;
        let b = poly_over(&[k.one(), k.alpha()], &k, &x);
        assert_eq!(norm(&b, &k).to_expr()?.to_string(), "x**2 - 2");
        let (n, d) = trace_of_fraction(&poly_over(&[k.one()], &k, &x), &b, &k)?;
        assert_eq!(n.to_expr()?.to_string(), "2*x");
        assert_eq!(d.to_expr()?.to_string(), "x**2 - 2");
        let argument = add(&[x.0.clone(), mul(&[Basic::int(-1), t.0.clone()])?])?;
        let sum = logarithm_sum(
            &[rat(1, 2), rat(0, 1), rat(1, 3), rat(1, 1)],
            &t.0,
            &Rat::ONE,
            &argument,
        )?;
        assert_eq!(sum.to_string(), "RootSum(3*t**3 + 2*t + 6, Lambda(t, t*log(-t + x)))");
        Ok(())
    }

    #[test]
    fn real_forms() -> PolyResult<()> {
        use crate::core::assumptions::Predicate;
        use crate::core::symbol::Dummy;
        let x: Basic = Symbol::new("x", &[]).0;
        let real = |name: &str| -> Basic { Dummy::new(name, &[(Predicate::real, true)]).0 };
        let (real_x, w) = (real("x"), real("w"));
        let two: Basic = Basic::int(2);
        let base: Basic = add(&[pow(&real_x, &two)?, two.clone()])?;
        let original: Basic = pow(&add(&[pow(&x, &two)?, two.clone()])?, &Basic::half())?;
        let radicals = RealRadicals::new(
            x.clone(),
            real_x.clone(),
            vec![RealRadical {
                symbol: w.clone(),
                base,
                q: 2,
                original,
            }],
        );
        assert_eq!(radicals.real_point(), Some(rat(1, 2)));
        let unit: Basic = Basic::imaginary_unit();
        let c: Basic = mul(&[Basic::half(), unit.clone()])?;
        let u: Basic = add(&[Basic::one(), mul(&[Basic::negative_one(), unit, real_x.clone(), w])?])?;
        let v: Basic = add(&[pow(&real_x, &two)?, Basic::one()])?;
        let found: Basic = real_logarithm(&c, &u, &v, &radicals)?.expect("a real form");
        assert_eq!(found.to_string(), "atan(x*sqrt(x**2 + 2))/2");
        Ok(())
    }

    #[test]
    fn radicals_by_their_primes() -> PolyResult<()> {
        let x: Basic = Symbol::new("x", &[]).0;
        let power = |b: i64, p: i64, q: i64| pow(&Basic::int(b), &Basic::from_rational(rat(p, q)));
        let e: Basic = add(&[
            mul(&[power(18, 1, 3)?, x.clone(), Basic::from_rational(rat(1, 6))])?,
            mul(&[power(2, 1, 3)?, power(3, 2, 3)?, x, Basic::from_rational(rat(1, 3))])?,
        ])?;
        assert_eq!(normal_radicals(&e)?.to_string(), "2**(1/3)*3**(2/3)*x/2");
        Ok(())
    }
}
