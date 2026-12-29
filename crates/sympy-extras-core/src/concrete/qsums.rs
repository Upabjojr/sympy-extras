//! Port of `sympy_extras/concrete/qsums.py`: sums of q-hypergeometric terms
//! in closed form, the method of [`eval_sum`](super::summations::eval_sum)
//! for them (not in SymPy, which has no q-series).
//!
//! A term `t(k)` is *q-hypergeometric* when `t(k+1)/t(k)` is a rational
//! function of `q**k` ([`qhyper`](super::qhyper)). The method [`q_sum`],
//! tried by `Sum.doit` when SymPy's methods find nothing, reads the base `q`
//! off the shape of the term (a cheap test: a q-Pochhammer symbol whose
//! arguments have the index, a power `q**e(k)` with `e` of degree two or
//! more, or a power `q**(c k + d)` inside a sum, `1 - q**k`) and then:
//!
//! * for a finite sum, the q-Gosper algorithm, which proves its
//!   antidifference; otherwise, when the upper limit is `s n + c` with `n` a
//!   symbol of the term, the q-Zeilberger algorithm for a recurrence of
//!   order one in `n`: the boundary terms of the telescoping are computed
//!   and must cancel, and the solution is the product of the ratio, written
//!   with q-Pochhammer symbols ([`q_product`]) \[Koornwinder\] and then with
//!   fewer of them (`(q; q)_{2n}` for `(q; q**2)_n (q**2; q**2)_n`, the
//!   q-binomial coefficient `(q; q)_{m + n}/((q; q)_N (q; q)_{m + n - N})`
//!   for a symbol `(q**(-m - n); q)_N`). This gives the finite q-binomial
//!   theorem, the q-Chu–Vandermonde and q-Pfaff–Saalschütz sums and the sums
//!   of the q-binomial coefficients which have a closed form. When no
//!   recurrence is found and the term at the reflected index `lo + hi - k` is
//!   the term times a rational function of `q**k`, the half sum of the two (a
//!   q-hypergeometric term with the same sum) is tried: Paule's creative
//!   symmetrizing \[Paule\], which gives the q-Dixon sum (no recurrence of
//!   order 1 or 2 for its term, one of order 1 for the symmetrized term). A
//!   lower limit `-n` (`lo` an integer minus a multiple of `n`) is moved to 0
//!   first;
//! * for a sum from an integer to infinity, the term is written as a basic
//!   hypergeometric series `r phi s` (its ratio factored into `(1 - alpha
//!   q**k)` factors and a power of `q**k`) and the classical summation
//!   theorems are applied \[GasperRahman\], each with its condition of
//!   convergence: the q-binomial theorem, Euler's second identity, the
//!   q-Gauss sum (Heine), the q-Kummer sum (Bailey–Daum), the sum of `1phi1(a;
//!   c; q, c/a)` and the Rogers–Ramanujan identities. The value is
//!   `Piecewise((closed form, condition), (Sum(...), True))`.
//!
//! Every closed form is checked before it is returned: a finite one against
//! the sums of its terms at six values of the upper limit (exactly, at two
//! rational points of `q` and the other parameters), an infinite one against
//! the partial sums at a sample point of the parameters inside the region of
//! convergence. The cases of the isolated values of the parameters (`q =
//! 1`) are added by `eval_sum` afterwards, as for the other methods.
//!
//! References
//! ==========
//!
//! 1. \[GasperRahman\] G. Gasper, M. Rahman, *Basic Hypergeometric Series*,
//!    second edition, Cambridge University Press (2004): the q-binomial
//!    theorem (1.3.2), Euler's identities (1.3.15), (1.3.16), the
//!    q-Chu–Vandermonde sums (1.5.2), (1.5.3), the q-Gauss sum (1.5.1), the
//!    q-Pfaff–Saalschütz sum (1.7.2), the q-Kummer (Bailey–Daum) sum
//!    (1.8.1), the sum (II.5) of Appendix II, the Rogers–Ramanujan identities
//!    (section 2.7).
//! 2. \[Koornwinder\] T. H. Koornwinder, *On Zeilberger's algorithm and its
//!    q-analogue*, Journal of Computational and Applied Mathematics 48
//!    (1993).
//! 3. \[Paule\] P. Paule, *Short and easy computer proofs of the
//!    Rogers-Ramanujan identities and of identities of similar type*,
//!    Electronic Journal of Combinatorics 1 (1994), R10.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use super::gosper::UPoly;
use super::qhyper::{
    arguments, cancel, dummy, evaluated, expanded_powers, has_nan_or_zoo, integer_class, is_polynomial_error,
    is_qpochhammer, k_ratio, modulus, qgosper_sum, qpochhammer, qzeilberger, ratio_in_q, rational_in,
    symbols as symbols_of, through_a_base, Powers,
};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex_real, numeric_value, real_int, real_rat, Complex, Real};
use crate::core::expr::{as_numer_denom, factors_of};
use crate::core::function::{derivative as diff, expand_default as expand};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{rat, rat_from_parts, Int};
use crate::orderedmap::OrderedMap;
use crate::polys::polytools::factor_list;
use crate::simplify::powsimp::powsimp_default as powsimp;

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

/// The seconds of the q-Gosper and q-Zeilberger algorithms in [`q_sum`]
/// (`_SECONDS`).
const SECONDS: f64 = 20.0;
/// The values of the upper limit at which a finite closed form is checked
/// (`_CHECKS`).
const CHECKS: i64 = 6;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn powi(b: &Basic, e: i64) -> R {
    pow(b, &int(e))
}
fn one_minus(e: &Basic) -> R {
    sub(&Basic::one(), e)
}
fn plus(e: &Basic, n: i64) -> R {
    add(&[e.clone(), int(n)])
}
fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

/// The errors of the native algebra on input it does not handle
/// (`_Failures`); a part of the port which is missing goes through.
fn is_failure(e: &PolyError) -> bool {
    match e {
        PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        other => is_polynomial_error(other),
    }
}

// ---------------------------------------------------------------------
// the shape of the term

/// The symbols `q` in which the term `f` may be q-hypergeometric in `k`,
/// read off its shape (cheaply): the base of a q-Pochhammer symbol whose
/// arguments have `k` (`q` for `(a; q**2)_k` too), of a power `q**e` whose
/// exponent has `k` with degree two or more, and of a power `q**(c*k + d)`
/// inside a sum (`1 - q**k`); a term which is a product of powers `x**k` and
/// polynomials has none (SymPy's methods sum it) (`q_bases`).
pub fn q_bases(f: &Basic, k: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    let mut add_base = |b: &Basic| {
        let mut b: &Basic = b;
        if b.is_pow() && crate::core::expr::is_integer_class(&b.args()[1]) {
            b = &b.args()[0];
        }
        if b.is_symbol() && b != k && !found.contains(b) {
            found.push(b.clone());
        }
    };
    for symbol in symbols_of(f) {
        if symbol.has(k) {
            add_base(&symbol.args()[1]);
        }
    }
    let is_power = |p: &Basic| p.is_pow() && p.args()[0].is_symbol() && p.args()[1].has(k);
    let mut powers: Vec<Basic> = f.atoms(Some(&is_power));
    powers.sort_by_key(crate::core::sorting::sort_key);
    for p in &powers {
        if diff(&p.args()[1], k)?.has(k) {
            add_base(&p.args()[0]);
        }
    }
    if !powers.is_empty() {
        let sums: Vec<Basic> = f.atoms(Some(&Basic::is_add));
        for p in &powers {
            if sums.iter().any(|s| s.has(p)) {
                add_base(&p.args()[0]);
            }
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------
// normal forms and products

/// `e` with the q-Pochhammer symbols of each family written through one of
/// them (`(a q**j; q)_{m + s}` through `(a; q)_m`, `j` and `s` integers) and
/// the powers combined (those whose exponents are integers at the integer
/// values of the symbols `integers` split over the factors of their bases):
/// a cancelled rational function of those symbols, the powers and the
/// parameters, which is zero when `e` is (`q_normal`).
pub fn q_normal(e: &Basic, q: &Basic, integers: &[Basic]) -> R {
    let expression: Basic = expanded_powers(e, integers)?;
    let mut representatives: Vec<Basic> = Vec::new();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for symbol in symbols_of(&expression) {
        match through_a_base(&symbol, &representatives)? {
            Some((_, rewritten)) => rule.push((symbol, rewritten)),
            None => representatives.push(symbol),
        }
    }
    let rewritten: Basic = evaluated(&expression, &rule)?;
    let opaque: Vec<(Basic, Basic)> = representatives.into_iter().map(|r| (r, dummy("P"))).collect();
    let powers = Powers::new(q, &[], true);
    let value: Basic = cancel(&powers.rational(&evaluated(&rewritten, &opaque)?)?)?;
    let back: Vec<(Basic, Basic)> = opaque.into_iter().map(|(r, d)| (d, r)).collect();
    powers.back(&evaluated(&value, &back)?, &[])
}

/// Whether `e` is zero by [`q_normal`] (`_is_zero`).
fn is_zero(e: &Basic, q: &Basic, integers: &[Basic]) -> PolyResult<bool> {
    if *e == Basic::zero() {
        return Ok(true);
    }
    if has_nan_or_zoo(e) {
        return Ok(false);
    }
    match q_normal(e, q, integers) {
        Ok(value) => Ok(value == Basic::zero()),
        Err(error) if is_failure(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

/// The nonzero terms `(i, c_i)` of the polynomial `f` in `N`, `None` for
/// another expression (`_terms`).
fn terms(f: &Basic, n: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    let poly: UPoly = match UPoly::of(f, n) {
        Ok(poly) => poly,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok(Some(
        poly.c
            .into_iter()
            .enumerate()
            .filter(|(_, c)| *c != Basic::zero())
            .map(|(i, c)| (i as i64, c))
            .collect(),
    ))
}

/// `(c0, r, d, m)` with the polynomial of the `terms` `(i, c_i)` equal to
/// `c0*(1 + r*N**d + ... + (r*N**d)**(m - 1))`, `m >= 3`, or `None`
/// (`_geometric`).
fn geometric(terms: &[(i64, Basic)]) -> PolyResult<Option<(Basic, Basic, i64, i64)>> {
    let [(0, c0), (d, c1), _, ..] = terms else {
        return Ok(None);
    };
    let r: Basic = cancel(&div(c1, c0)?)?;
    for (j, (i, c)) in (0i64..).zip(terms) {
        if *i != j * d || cancel(&sub(c, &mul(&[c0.clone(), powi(&r, j)?])?)?)? != Basic::zero() {
            return Ok(None);
        }
    }
    Ok(Some((c0.clone(), r, *d, terms.len() as i64)))
}

/// `prod_{j=start}^{n-1} ratio(j)` for `ratio` a rational function of `q**n`
/// whose irreducible factors are binomials `c0 + c1*q**(d*n)`, geometric sums
/// `c0*(1 + r*q**(d*n) + ... + (r*q**(d*n))**(m - 1))` (the quotients of two
/// binomials) or powers of `q**n`: a constant to the power `n - start`, a power of `q` with the
/// exponent `s*(n - start)*(n + start - 1)/2` and q-Pochhammer symbols
/// `(alpha*q**(d*start); q**d)_{n - start}`; `None` for another ratio
/// (`q_product`).
pub fn q_product(ratio: &Basic, n: &Basic, q: &Basic, start: i64) -> R2 {
    let big_n: Basic = dummy("N");
    let powers = Powers::new(q, &[(n.clone(), big_n.clone())], false);
    let r: Basic = cancel(&powers.rational(ratio)?)?;
    if r.has(n) || !rational_in(&r, &big_n) {
        return Ok(None);
    }
    let (numerator, denominator) = as_numer_denom(&r)?;
    let mut constant: Basic = Basic::one();
    let mut power: i64 = 0;
    let mut symbols: Vec<(Basic, i64, i64)> = Vec::new();
    for (part, sign) in [(numerator, 1i64), (denominator, -1)] {
        let (c, items) = factor_list(&part, &[])?;
        constant = mul(&[constant, powi(&c, sign)?])?;
        for (f, multiplicity) in items {
            let Some(multiplicity) = integer_class(&multiplicity) else {
                return Ok(None);
            };
            let e: i64 = sign * multiplicity;
            if !f.has(&big_n) {
                constant = mul(&[constant, powi(&f, e)?])?;
                continue;
            }
            let Some(found) = terms(&f, &big_n)? else {
                return Ok(None);
            };
            match found.as_slice() {
                [(i, ci)] => {
                    power += e * i;
                    constant = mul(&[constant, powi(ci, e)?])?;
                }
                [(0, c0), (d, cd)] => {
                    constant = mul(&[constant, powi(c0, e)?])?;
                    symbols.push((cancel(&div(&neg(cd)?, c0)?)?, *d, e));
                }
                found => {
                    let Some((c0, r, d, m)) = geometric(found)? else {
                        return Ok(None);
                    };
                    // c0*(1 - (r*N**d)**m)/(1 - r*N**d) (known bugs, batch 30: the q-Dixon sum has the factor
                    // 1 + q*q**n + q**2*q**(2*n))
                    constant = mul(&[constant, powi(&c0, e)?])?;
                    symbols.push((cancel(&powi(&r, m)?)?, d * m, e));
                    symbols.push((r, d, -e));
                }
            }
        }
    }
    let length: Basic = plus(n, -start)?;
    let mut factors: Vec<Basic> = Vec::new();
    constant = cancel(&constant)?;
    if constant != Basic::one() {
        factors.push(pow(&constant, &length)?);
    }
    if power != 0 {
        // (step by step: the number is distributed over the length, as in Python)
        let scaled: Basic = mul(&[int(power), length.clone()])?;
        let exponent: Basic = div(&mul(&[scaled, plus(n, start - 1)?])?, &int(2))?;
        factors.push(pow(q, &exponent)?);
    }
    for (alpha, d, e) in &symbols {
        let first: Basic = mul(&[alpha.clone(), powi(q, d * start)?])?;
        factors.push(powi(&qpochhammer(&first, &powi(q, *d)?, &length)?, *e)?);
    }
    powers.back(&mul(&factors)?, &[]).map(Some)
}

// ---------------------------------------------------------------------
// finite sums

/// The sum of `f` from `lo` to `hi` term by term (a number of terms from 0 to
/// 40), `None` where a term is undefined (`_sum_of_terms`).
fn sum_of_terms(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic) -> R2 {
    let count: Option<i64> = integer_class(&expand(&plus(&sub(hi, lo)?, 1)?)?);
    let Some(count) = count.filter(|c| (0..=40).contains(c)) else {
        return Ok(None);
    };
    let mut parts: Vec<Basic> = Vec::new();
    for j in 0..count {
        crate::timeout::check()?;
        parts.push(crate::core::subs::subs(f, k, &plus(lo, j)?)?);
    }
    if parts.iter().any(has_nan_or_zoo) {
        return Ok(None);
    }
    add(&parts).map(Some)
}

/// `(s, c)` with `hi == s*n + c`, `s >= 1` and `c` integers
/// (`_linear_limit`).
fn linear_limit(hi: &Basic, n: &Basic) -> PolyResult<Option<(i64, i64)>> {
    let Some(s) = integer_class(&diff(hi, n)?).filter(|s| *s >= 1) else {
        return Ok(None);
    };
    let c: Basic = expand(&sub(hi, &mul(&[int(s), n.clone()])?)?)?;
    Ok(integer_class(&c).map(|c| (s, c)))
}

/// The values of the parameters at the points where a finite closed form is
/// checked: rationals (the first for `q`) (`_RATIONALS`).
const RATIONALS: [[(i64, i64); 6]; 3] = [
    [(2, 7), (5, 11), (-7, 13), (11, 17), (13, 3), (-17, 5)],
    [(-3, 11), (-3, 19), (23, 9), (-29, 11), (7, 31), (37, 13)],
    [(5, 13), (43, 7), (-5, 47), (53, 11), (-59, 13), (3, 61)],
];
/// The integers for the symbols in an exponent or in the index of a
/// q-Pochhammer symbol (`_INTEGERS`).
const INTEGERS: [[i64; 6]; 3] = [[3, 5, 2, 4, 6, 7], [4, 2, 6, 3, 5, 8], [5, 7, 3, 6, 2, 9]];

/// Points of `q` and the `symbols`: rationals, integers for the symbols in
/// an exponent or in the index of a q-Pochhammer symbol of `f`
/// (`_sample_points`).
fn sample_points(f: &Basic, q: &Basic, symbols: &[Basic]) -> PolyResult<Vec<Vec<(Basic, Basic)>>> {
    let mut discrete: BTreeSet<Basic> = BTreeSet::new();
    for p in f.atoms(Some(&Basic::is_pow)) {
        discrete.extend(p.args()[1].free_symbols());
    }
    for symbol in symbols_of(f) {
        discrete.extend(symbol.args()[2].free_symbols());
    }
    let mut points: Vec<Vec<(Basic, Basic)>> = Vec::new();
    for (rationals, integers) in RATIONALS.iter().zip(&INTEGERS) {
        let value = |(a, b): (i64, i64)| Basic::rational(a.into(), b.into());
        let mut point: Vec<(Basic, Basic)> = vec![(q.clone(), value(rationals[0])?)];
        for (i, s) in symbols.iter().enumerate() {
            let at: Basic = if discrete.contains(s) {
                int(integers[i % integers.len()])
            } else {
                value(rationals[1 + i % (rationals.len() - 1)])?
            };
            point.push((s.clone(), at));
        }
        points.push(point);
    }
    Ok(points)
}

/// `symbols` without those of `known`, by their names.
fn by_name(symbols: BTreeSet<Basic>, known: &[&Basic]) -> Vec<Basic> {
    let mut parameters: Vec<Basic> = symbols.into_iter().filter(|s| !known.contains(&s)).collect();
    parameters.sort_by_key(|s| crate::core::symbol::Symbol(s.clone()).name().to_string());
    parameters
}

/// A finite sum: `f` for `k` from `lo` to `hi`, a function of `n`, with the
/// base `q`.
struct FiniteSum<'a> {
    f: &'a Basic,
    k: &'a Basic,
    lo: &'a Basic,
    hi: &'a Basic,
    n: &'a Basic,
    q: &'a Basic,
}

impl FiniteSum<'_> {
    /// The sum of the terms at `n = m` (`_sum_of_terms` at a value).
    fn direct(&self, m: i64) -> R2 {
        let at: [(Basic, Basic); 1] = [(self.n.clone(), int(m))];
        sum_of_terms(&evaluated(self.f, &at)?, self.k, self.lo, &evaluated(self.hi, &at)?)
    }

    /// Whether `value` is the sum at the first [`CHECKS`] values of `n` from
    /// `first`, exactly at two sample points of `q` and the other parameters
    /// where both sides are defined ([`sample_points`]; the cancellation of
    /// the rational functions of the parameters took minutes for the
    /// q-Chu-Vandermonde sum) (`_checked`).
    fn checked(&self, value: &Basic, first: i64) -> PolyResult<bool> {
        let mut free: BTreeSet<Basic> = self.f.free_symbols();
        free.extend(value.free_symbols());
        let parameters: Vec<Basic> = by_name(free, &[self.k, self.n, self.q]);
        let mut compared: usize = 0;
        for point in sample_points(self.f, self.q, &parameters)? {
            let (f_at, value_at) = (evaluated(self.f, &point)?, evaluated(value, &point)?);
            let mut defined: bool = true;
            for v in first..first + CHECKS {
                crate::timeout::check()?;
                let at: [(Basic, Basic); 1] = [(self.n.clone(), int(v))];
                let direct: Option<Basic> = sum_of_terms(
                    &evaluated(&f_at, &at)?,
                    self.k,
                    &evaluated(self.lo, &at)?,
                    &evaluated(self.hi, &at)?,
                )?;
                let closed: Basic = evaluated(&value_at, &at)?;
                let Some(direct) = direct.filter(|_| !has_nan_or_zoo(&closed)) else {
                    // (a pole at the point: another one)
                    defined = false;
                    break;
                };
                if !is_zero(&sub(&closed, &direct)?, self.q, &[])? {
                    return Ok(false);
                }
            }
            if defined {
                compared += 1;
                if compared == 2 {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// `value`, a closed form of the sum for `n >= start` (`first` the first
    /// `n` of a range not empty), written with fewer factors ([`tidy`], after
    /// [`q_normal`] too: the q-Gosper sum of `q**k*qbinomial(k + 3, k, q)` is
    /// a sum of q-Pochhammer symbols), the shortest form checked from `start`
    /// or one of the next two values of `n` (a certificate with a pole there:
    /// the sum of `(-1)**k*qbinomial(n, k, q)*q**(k*(k - 1)/2)` is 0 from `n
    /// = 1`), with cases for the values of `n` before; `None` when no check
    /// passes (`_verified`).
    fn verified(&self, value: &Basic, first: i64, start: i64) -> R2 {
        // q_normal of the value, the value when it fails (_normal)
        let normal: Basic = match q_normal(value, self.q, std::slice::from_ref(self.n)) {
            Ok(normal) => normal,
            Err(error) if is_failure(&error) => value.clone(),
            Err(error) => return Err(error),
        };
        let mut candidates: Vec<Basic> = Vec::new();
        for form in [tidy(value, self.q)?, tidy(&normal, self.q)?, value.clone()] {
            if !candidates.contains(&form) {
                candidates.push(form);
            }
        }
        // the shortest first
        candidates.sort_by_key(|e| e.to_string().chars().count());
        for candidate in &candidates {
            for begin in start..start + 3 {
                if self.checked(candidate, begin)? {
                    return self.with_first_values(candidate, first, begin).map(Some);
                }
            }
        }
        Ok(None)
    }

    /// `value`, the sum for `n >= start`, with a case `Eq(n, m)` for each
    /// `first <= m < start` at which it is not the sum
    /// (`_with_first_values`).
    fn with_first_values(&self, value: &Basic, first: i64, start: i64) -> R {
        let mut cases: Vec<(Basic, Basic)> = Vec::new();
        for m in first..start {
            let Some(direct) = self.direct(m)? else { continue };
            let closed: Basic = evaluated(value, &[(self.n.clone(), int(m))])?;
            if has_nan_or_zoo(&closed) || !is_zero(&sub(&closed, &direct)?, self.q, &[])? {
                cases.push((direct, crate::core::relational::eq(self.n, &int(m))?));
            }
        }
        if cases.is_empty() {
            return Ok(value.clone());
        }
        cases.push((value.clone(), crate::core::logic::true_()));
        crate::functions::elementary::piecewise::piecewise(&cases)
    }

    /// `sum_j a_j S(n + j)` for `S(n)` the sum, from the telescoping identity
    /// `sum_j a_j F(n + j, k) = G(n, k + 1) - G(n, k)` at `lo <= k < hi(n)`:
    /// `G(n, hi(n)) - G(n, lo) + sum_j a_j sum_{k=hi(n)}^{hi(n+j)} F(n + j,
    /// k)`, every term taken at a point where it is defined (`None`
    /// otherwise) (`_boundary_terms`).
    fn boundary_terms(&self, coefficients: &[Basic], g: &Basic) -> R2 {
        let (at_top, at_bottom) = (value_at(g, self.k, self.hi)?, value_at(g, self.k, self.lo)?);
        let (Some(at_top), Some(at_bottom)) = (at_top, at_bottom) else {
            return Ok(None);
        };
        let mut total: Basic = sub(&at_top, &at_bottom)?;
        for (j, a) in coefficients.iter().enumerate() {
            let rule: [(Basic, Basic); 1] = [(self.n.clone(), plus(self.n, j as i64)?)];
            let shifted: Basic = evaluated(self.f, &rule)?;
            let count: Basic = expand(&sub(&evaluated(self.hi, &rule)?, self.hi)?)?;
            let Some(count) = integer_class(&count).filter(|c| *c >= 0) else {
                return Ok(None);
            };
            for i in 0..=count {
                let Some(term) = value_at(&shifted, self.k, &plus(self.hi, i)?)? else {
                    return Ok(None);
                };
                total = add(&[total, mul(&[a.clone(), term])?])?;
            }
        }
        Ok(Some(total))
    }
}

/// The least integer `n` at which the range `lo <= k <= hi` has one term or
/// more, `lo` free of `n` (`_first_value`).
fn first_value(lo: &Basic, hi: &Basic, n: &Basic) -> PolyResult<Option<i64>> {
    let Some(lo) = integer_class(lo) else { return Ok(None) };
    // s*n + c >= lo
    Ok(linear_limit(hi, n)?.map(|(s, c)| -(c - lo).div_euclid(s)))
}

/// The symbol `n` of the upper limit `s*n + c`, the lower one an integer
/// (`_limit_variable`).
fn limit_variable(lo: &Basic, hi: &Basic) -> R2 {
    if !crate::core::expr::is_integer_class(lo) {
        return Ok(None);
    }
    let candidates: Vec<Basic> = hi.free_symbols().into_iter().collect();
    let [n] = candidates.as_slice() else { return Ok(None) };
    Ok(linear_limit(hi, n)?.map(|_| n.clone()))
}

/// The symbol `n` of the upper limit `s*n + c` (the lower one an integer)
/// when the term has it, for the q-Zeilberger algorithm
/// (`_recurrence_variable`).
fn recurrence_variable(f: &Basic, lo: &Basic, hi: &Basic) -> R2 {
    Ok(limit_variable(lo, hi)?.filter(|n| f.free_symbols().contains(n)))
}

/// The sum by the q-Gosper algorithm, checked at a few values of the upper
/// limit when it has a symbol (`_gosper`).
fn gosper(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic, q: &Basic) -> R2 {
    let value: Basic = match qgosper_sum(f, (k, lo, hi), q, false) {
        Ok(Some(value)) => value,
        Ok(None) | Err(PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(n) = limit_variable(lo, hi)? else {
        return Ok(Some(value));
    };
    let Some(first) = first_value(lo, hi, &n)? else {
        return Ok(Some(value));
    };
    FiniteSum { f, k, lo, hi, n: &n, q }.verified(&value, first, first)
}

/// `e` at `k = point`, `None` where it is undefined (`_value_at`).
fn value_at(e: &Basic, k: &Basic, point: &Basic) -> R2 {
    let value: Basic = evaluated(e, &[(k.clone(), point.clone())])?;
    Ok(Some(value).filter(|v| !has_nan_or_zoo(v)))
}

/// The integers `lowest <= m <= highest` at which the rational function `e`
/// of `q**n` vanishes for every value of the parameters (`_integer_zeros`).
fn integer_zeros(e: &Basic, n: &Basic, q: &Basic, lowest: i64, highest: i64) -> PolyResult<Vec<i64>> {
    let mut found: Vec<i64> = Vec::new();
    for m in lowest..=highest {
        crate::timeout::check()?;
        let value: Basic = evaluated(e, &[(n.clone(), int(m))])?;
        if has_nan_or_zoo(&value) || is_zero(&value, q, &[])? {
            found.push(m);
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------
// the closed forms written with fewer symbols

/// A q-Pochhammer symbol `(a; b)_L` by its arguments (`_Key`).
type Key = (Basic, Basic, Basic);

/// The exponents of the q-Pochhammer symbols of a product.
type SymbolPowers = OrderedMap<Key, i64>;

/// A factor of a closed form with its multiplicity, in the numerator
/// (`upper`) or the denominator (`_Factor`).
#[derive(Clone, Debug)]
struct Factor {
    base: Basic,
    multiplicity: i64,
    upper: bool,
}

/// `symbols.get(key, 0)`.
fn power_of(symbols: &SymbolPowers, key: &Key) -> i64 {
    symbols.get(key).copied().unwrap_or(0)
}

/// `symbols[key] = symbols.get(key, 0) + e`.
fn raise(symbols: &mut SymbolPowers, key: Key, e: i64) {
    let before: i64 = power_of(symbols, &key);
    symbols.insert(key, before + e);
}

/// The entries of the dict at this moment (`list(symbols.items())`).
fn entries(symbols: &SymbolPowers) -> Vec<(Key, i64)> {
    symbols.iter().map(|(key, e)| (key.clone(), *e)).collect()
}

/// `M` with `a == q**(-M)`, `M` a positive integer or a sum of symbols with
/// positive integer coefficients and an integer (`q**(-5)`, `q**(-n)`,
/// `q**(-m - n)`) (`_negative_power`).
fn negative_power(a: &Basic, q: &Basic) -> R2 {
    let a: Basic = powsimp(a)?;
    if !a.is_pow() || a.args()[0] != *q {
        return Ok(None);
    }
    let m: Basic = expand(&neg(&a.args()[1])?)?;
    if crate::core::expr::is_integer_class(&m) {
        return Ok(if m.number_sign() > 0 { Some(m) } else { None });
    }
    let symbols: Vec<Basic> = m.free_symbols().into_iter().collect();
    if symbols.is_empty() || !symbols.iter().all(Basic::is_symbol) {
        return Ok(None);
    }
    let mut linear: Vec<Basic> = Vec::new();
    for s in &symbols {
        let slope: Basic = diff(&m, s)?;
        if !crate::core::expr::is_integer_class(&slope) || slope.number_sign() <= 0 {
            return Ok(None);
        }
        linear.push(mul(&[slope, s.clone()])?);
    }
    let rest: Basic = expand(&sub(&m, &add(&linear)?)?)?;
    Ok(if crate::core::expr::is_integer_class(&rest) {
        Some(m)
    } else {
        None
    })
}

/// `(q**(-M); q)_L` as `(-1)**L q**(L*(L - 1)/2 - M*L) (q; q)_M/(q; q)_{M -
/// L}` (the q-Chu-Vandermonde sum in the q-binomial coefficients is `[m + n,
/// N]`) (`_reflected`).
fn reflect(symbols: &mut SymbolPowers, rest: &mut Vec<Basic>, q: &Basic) -> PolyResult<()> {
    for ((a, b, length), e) in entries(symbols) {
        if b != *q || e == 0 || length.free_symbols().is_empty() {
            continue;
        }
        let Some(m) = negative_power(&a, q)? else { continue };
        symbols.remove(&(a, b, length.clone()));
        raise(symbols, (q.clone(), q.clone(), m.clone()), e);
        raise(symbols, (q.clone(), q.clone(), sub(&m, &length)?), -e);
        let triangle: Basic = div(&mul(&[length.clone(), plus(&length, -1)?])?, &int(2))?;
        let exponent: Basic = sub(&triangle, &mul(&[m, length.clone()])?)?;
        let factor: Basic = mul(&[pow(&int(-1), &length)?, pow(q, &exponent)?])?;
        rest.push(powi(&factor, e)?);
    }
    Ok(())
}

/// `(-a; q)_L/(a; q)_L` as `(a**2; q**2)_L/(a; q)_L**2` where it completes a
/// pair `(c; q**2)_L (c q; q**2)_L`, which is `(c; q)_{2L}` (`[2n, n]`, the
/// sum of the squares of the q-binomial coefficients times `q**(k**2)`), and
/// the triples `(c; q**3)_L (c q; q**3)_L (c q**2; q**3)_L` as `(c; q)_{3L}`
/// (`_duplicated`).
fn duplicate(symbols: &mut SymbolPowers, q: &Basic) -> PolyResult<()> {
    let square: Basic = powi(q, 2)?;
    for ((beta, b, length), e) in entries(symbols) {
        if b != *q || e <= 0 {
            continue;
        }
        let alpha: Basic = cancel(&neg(&beta)?)?;
        let opposite: Key = (alpha.clone(), q.clone(), length.clone());
        if power_of(symbols, &opposite) >= 0 {
            continue;
        }
        let c: Basic = cancel(&powi(&alpha, 2)?)?;
        let mut completes: bool = false;
        for j in [1, -1] {
            let neighbour: Basic = cancel(&mul(&[c.clone(), powi(q, j)?])?)?;
            if power_of(symbols, &(neighbour, square.clone(), length.clone())) > 0 {
                completes = true;
                break;
            }
        }
        if !completes {
            continue;
        }
        raise(symbols, (beta, q.clone(), length.clone()), -1);
        raise(symbols, opposite, -1);
        raise(symbols, (c, square.clone(), length), 1);
    }
    // (c; q**m)_L (c q; q**m)_L ... (c q**(m - 1); q**m)_L is (c; q)_{m L} (m = 3: the q-Dixon sum, known bugs,
    // batch 30)
    for m in [2, 3] {
        let base: Basic = powi(q, m)?;
        for ((c, b, length), e) in entries(symbols) {
            if b != base || e <= 0 {
                continue;
            }
            let members: Vec<Key> = (0..m)
                .map(|j| {
                    let first: Basic = cancel(&mul(&[c.clone(), powi(q, j)?])?)?;
                    Ok((first, base.clone(), length.clone()))
                })
                .collect::<PolyResult<_>>()?;
            let count: i64 = members
                .iter()
                .map(|member| power_of(symbols, member))
                .min()
                .unwrap_or(0);
            if count > 0 {
                for member in members {
                    raise(symbols, member, -count);
                }
                raise(symbols, (c, q.clone(), mul(&[int(m), length])?), count);
            }
        }
    }
    Ok(())
}

/// One factor `1 - a b**L` (or `1 - a b**(L - 1)`) of `factors` taken into a
/// symbol `(a; b)_L` next to it: `(a; b)_L (1 - a b**L) = (a; b)_{L + 1}`;
/// whether one was (`_absorbed`).
fn absorb(symbols: &mut SymbolPowers, factors: &mut Vec<Factor>, powers: &Powers) -> PolyResult<bool> {
    for ((a, b, length), e) in entries(symbols) {
        if e == 0 {
            continue;
        }
        for (j, grows) in [(0, true), (-1, false)] {
            let factor: Basic = one_minus(&mul(&[a.clone(), pow(&b, &plus(&length, j)?)?])?)?;
            let candidate: Basic = cancel(&powers.rational(&factor)?)?;
            for position in 0..factors.len() {
                crate::timeout::check()?;
                let Factor {
                    base,
                    multiplicity,
                    upper,
                } = factors[position].clone();
                if multiplicity <= 0 {
                    continue;
                }
                let ratio: Basic = cancel(&div(&base, &candidate)?)?;
                if !crate::core::assumptions::is_number(&ratio) || ratio == Basic::zero() {
                    continue;
                }
                // in the numerator with a symbol in the numerator it lengthens it, in the denominator shortens it
                if (upper == (e > 0)) != grows {
                    continue;
                }
                let step: i64 = if grows { 1 } else { -1 };
                let sign: i64 = if e > 0 { 1 } else { -1 };
                raise(symbols, (a.clone(), b.clone(), length.clone()), -sign);
                raise(symbols, (a, b, plus(&length, step)?), sign);
                factors[position].multiplicity -= 1;
                factors.push(Factor {
                    base: ratio,
                    multiplicity: 1,
                    upper,
                });
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `value`, a product of q-Pochhammer symbols and a rational function of the
/// powers, written with fewer factors: the symbols with a first argument
/// `q**(-M)` reflected, pairs of base `q**2` joined, the factors `1 - a
/// q**L` taken into the symbols `(a; q)_L` next to them (`(1 - q**(n +
/// 1))/(q; q)_{n + 1}` is `1/(q; q)_n`); `value` when it is no such product.
/// The caller checks the result (`_tidy`).
fn tidy(value: &Basic, q: &Basic) -> R {
    match tidied(value, q) {
        Err(error) if is_failure(&error) => Ok(value.clone()),
        other => other,
    }
}

/// [`tidy`], which may fail (`_tidied`).
fn tidied(value: &Basic, q: &Basic) -> R {
    let mut symbols: SymbolPowers = OrderedMap::new();
    let mut rest: Vec<Basic> = Vec::new();
    for f in factors_of(value) {
        let (base, e): (Basic, Basic) = if f.is_pow() {
            (f.args()[0].clone(), f.args()[1].clone())
        } else {
            (f.clone(), Basic::one())
        };
        match integer_class(&e).filter(|_| is_qpochhammer(&base)) {
            Some(e) => raise(&mut symbols, arguments(&base), e),
            None => rest.push(f),
        }
    }
    reflect(&mut symbols, &mut rest, q)?;
    duplicate(&mut symbols, q)?;
    // (the lengths of the symbols are integers: (-q**m*q**n)**N*(-1)**N*q**(-N*(m + n)) is 1)
    let mut lengths: BTreeSet<Basic> = BTreeSet::new();
    for (_, _, length) in symbols.keys() {
        lengths.extend(length.free_symbols());
    }
    let integers: Vec<Basic> = by_name(lengths, &[]);
    let powers = Powers::new(q, &[], true);
    let combined: Basic = powsimp(&expanded_powers(&mul(&rest)?, &integers)?)?;
    let (numerator, denominator) = as_numer_denom(&cancel(&powers.rational(&combined)?)?)?;
    let mut factors: Vec<Factor> = Vec::new();
    let mut constant: Basic = Basic::one();
    for (part, upper) in [(numerator, true), (denominator, false)] {
        let (c, items) = factor_list(&part, &[])?;
        constant = if upper {
            mul(&[constant, c])?
        } else {
            div(&constant, &c)?
        };
        for (base, multiplicity) in items {
            match integer_class(&multiplicity) {
                Some(multiplicity) => factors.push(Factor {
                    base,
                    multiplicity,
                    upper,
                }),
                None => {
                    let exponent: Basic = if upper { multiplicity } else { neg(&multiplicity)? };
                    constant = mul(&[constant, pow(&base, &exponent)?])?;
                }
            }
        }
    }
    for _ in 0..40 {
        if !absorb(&mut symbols, &mut factors, &powers)? {
            break;
        }
    }
    let mut parts: Vec<Basic> = vec![constant];
    for f in &factors {
        parts.push(powi(&f.base, if f.upper { f.multiplicity } else { -f.multiplicity })?);
    }
    for ((a, b, length), exponent) in symbols.iter() {
        if *exponent != 0 {
            parts.push(powi(&qpochhammer(a, b, length)?, *exponent)?);
        }
    }
    powers.back(&mul(&parts)?, &[])
}

/// A closed form of the definite sum `sum_{k=lo}^{hi} term` with `lo` an
/// integer and `hi = s*n + c` (`s >= 1`, `c` an integer), from a recurrence
/// of order one in `n` found by the q-Zeilberger algorithm, or `None`. The
/// boundary terms of the telescoping must cancel, the solution is the product
/// of the ratio of the recurrence ([`q_product`]) from the first `n` after
/// the integer zeros of its leading coefficient, with the sum computed there;
/// the closed form is checked against the sums of the terms at six values of
/// `n`, from the first at which the range is not empty (values of `n` below
/// the start of the recurrence get cases `Eq(n, m)` of their own). Without
/// cases for the parameters (`Sum.doit` adds them) (`qzeilberger_sum`).
pub fn qzeilberger_sum(term: &Basic, limits: (&Basic, &Basic, &Basic), q: &Basic, n: Option<&Basic>) -> R2 {
    let (k, lo, hi) = limits;
    if !k.is_symbol() {
        return Err(PolyError::Value(format!("the index of a sum is a symbol, not {}", k)));
    }
    let n: Basic = match n {
        Some(n) => n.clone(),
        None => match recurrence_variable(term, lo, hi)? {
            Some(n) => n,
            None => return Ok(None),
        },
    };
    let Some(first) = first_value(lo, hi, &n)? else {
        return Ok(None);
    };
    let z = match qzeilberger(term, &n, k, q, 1) {
        Ok(Some(z)) => z,
        Ok(None) | Err(PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let sum = FiniteSum {
        f: term,
        k,
        lo,
        hi,
        n: &n,
        q,
    };
    let mut coefficients: Vec<Basic> = z.coefficients.clone();
    while coefficients.len() > 1 && coefficients.last().is_some_and(|c| *c == Basic::zero()) {
        coefficients.pop();
    }
    let g: Basic = mul(&[z.certificate.clone(), term.clone()])?;
    let Some(rhs) = sum.boundary_terms(&coefficients, &g)? else {
        return Ok(None);
    };
    let integers: &[Basic] = std::slice::from_ref(&n);
    let mut start: i64 = first;
    let value: Basic = if let [a0, a1] = coefficients.as_slice() {
        if !is_zero(&rhs, q, integers)? {
            return Ok(None);
        }
        if let Some(last) = integer_zeros(a1, &n, q, first, first + 30)?.last() {
            start = last + 1;
        }
        let initial: Option<Basic> = sum.direct(start)?;
        let product: Option<Basic> = q_product(&div(&neg(a0)?, a1)?, &n, q, start)?;
        let (Some(initial), Some(product)) = (initial, product) else {
            return Ok(None);
        };
        if initial == Basic::one() {
            product
        } else {
            mul(&[initial, product])?
        }
    } else {
        // an antidifference: a_0 S(n) = G(n, hi + 1) - G(n, lo)
        q_normal(&div(&rhs, &coefficients[0])?, q, integers)?
    };
    sum.verified(&value, first, start)
}

// ---------------------------------------------------------------------
// infinite sums

/// A series `t0 * sum_{k>=0} prod (alpha; q)_k/prod (beta; q)_k ((q;
/// q)_k)^(-1) C**k q**(s*k*(k-1)/2)`: the numerator parameters `tops`, the
/// denominator ones `bottoms` (`q` of `(q; q)_k` left out)
/// (`_BasicSeries`).
#[derive(Clone, Debug)]
struct BasicSeries {
    constant: Basic,
    power: i64,
    tops: Vec<Basic>,
    bottoms: Vec<Basic>,
    q: Basic,
}

/// The series of the ratio `t(k+1)/t(k)`, a rational function of `Q = q**k`
/// whose factors are linear in `Q` or powers of it (`_basic_series`).
fn basic_series(ratio: &Basic, big_q: &Basic, q: &Basic) -> PolyResult<Option<BasicSeries>> {
    let (numerator, denominator) = as_numer_denom(&cancel(ratio)?)?;
    let mut constant: Basic = Basic::one();
    let mut power: i64 = 0;
    let mut tops: Vec<Basic> = Vec::new();
    let mut bottoms: Vec<Basic> = Vec::new();
    for (part, sign) in [(numerator, 1i64), (denominator, -1)] {
        let (c, items) = factor_list(&part, &[])?;
        constant = mul(&[constant, powi(&c, sign)?])?;
        for (f, multiplicity) in items {
            let Some(e) = integer_class(&multiplicity) else {
                return Ok(None);
            };
            if !f.has(big_q) {
                constant = mul(&[constant, powi(&f, sign * e)?])?;
                continue;
            }
            let Some(found) = terms(&f, big_q)? else {
                return Ok(None);
            };
            match found.as_slice() {
                [(1, c1)] => {
                    power += sign * e;
                    constant = mul(&[constant, powi(c1, sign * e)?])?;
                }
                [(0, c0), (1, c1)] => {
                    constant = mul(&[constant, powi(c0, sign * e)?])?;
                    let parameter: Basic = cancel(&div(&neg(c1)?, c0)?)?;
                    let side: &mut Vec<Basic> = if sign > 0 { &mut tops } else { &mut bottoms };
                    for _ in 0..e {
                        side.push(parameter.clone());
                    }
                }
                _ => return Ok(None),
            }
        }
    }
    match bottoms.iter().position(|b| b == q) {
        Some(i) => {
            bottoms.remove(i);
        }
        None => tops.push(q.clone()),
    }
    Ok(Some(BasicSeries {
        constant: cancel(&constant)?,
        power,
        tops,
        bottoms,
        q: q.clone(),
    }))
}

/// `Abs(e) < 1`, the node of the absolute value (`_abs_lt_one`).
fn abs_lt_one(e: &Basic) -> R {
    let size: Basic = Basic::new(Head::Function(Function::Abs), vec![e.clone()]);
    crate::core::relational::lt(&size, &Basic::one())
}

/// `(a; q)_oo` (`_qp`).
fn qp(a: &Basic, q: &Basic) -> R {
    qpochhammer(a, q, &Basic::oo())
}

/// Whether `a == b` by cancellation.
fn same(a: &Basic, b: &Basic) -> PolyResult<bool> {
    Ok(cancel(&sub(a, b)?)? == Basic::zero())
}

/// The value of a series and the condition of its convergence.
type Summed = PolyResult<Option<(Basic, Basic)>>;

/// A summation theorem: the series to its value and the condition of
/// convergence (`_Theorem`).
type Theorem = fn(&BasicSeries) -> Summed;

/// `1phi0(a; -; q, z) = (a z; q)_oo/(z; q)_oo` for `|q| < 1, |z| < 1`
/// (Euler's first identity at `a = 0`) (`_q_binomial_theorem`).
fn q_binomial_theorem(s: &BasicSeries) -> Summed {
    if s.power != 0 || !s.bottoms.is_empty() || s.tops.len() > 1 {
        return Ok(None);
    }
    let a: Basic = s.tops.first().cloned().unwrap_or_else(Basic::zero);
    let (z, q) = (&s.constant, &s.q);
    let value: Basic = div(&qp(&mul(&[a, z.clone()])?, q)?, &qp(z, q)?)?;
    let condition: Basic = crate::core::logic::and_(&[abs_lt_one(q)?, abs_lt_one(z)?]);
    Ok(Some((value, condition)))
}

/// `sum q**(k*(k-1)/2) z**k/(q; q)_k = (-z; q)_oo` for `|q| < 1`
/// (`_euler_second`).
fn euler_second(s: &BasicSeries) -> Summed {
    if s.power != 1 || !s.bottoms.is_empty() || !s.tops.is_empty() {
        return Ok(None);
    }
    Ok(Some((qp(&neg(&s.constant)?, &s.q)?, abs_lt_one(&s.q)?)))
}

/// `2phi1(a, b; c; q, c/(a b)) = (c/a, c/b; q)_oo/(c, c/(a b); q)_oo` for
/// `|q| < 1, |c/(a b)| < 1` (Heine) (`_q_gauss`).
fn q_gauss(s: &BasicSeries) -> Summed {
    let ([a, b], [c]) = (s.tops.as_slice(), s.bottoms.as_slice()) else {
        return Ok(None);
    };
    let (z, q) = (&s.constant, &s.q);
    if s.power != 0 || *a == Basic::zero() || *b == Basic::zero() || !same(z, &div(c, &mul(&[a.clone(), b.clone()])?)?)?
    {
        return Ok(None);
    }
    let value: Basic = div(
        &mul(&[qp(&div(c, a)?, q)?, qp(&div(c, b)?, q)?])?,
        &mul(&[qp(c, q)?, qp(z, q)?])?,
    )?;
    let condition: Basic = crate::core::logic::and_(&[abs_lt_one(q)?, abs_lt_one(z)?]);
    Ok(Some((value, condition)))
}

/// `2phi1(a, b; a q/b; q, -q/b) = (-q; q)_oo (a q, a q**2/b**2; q**2)_oo/(a
/// q/b, -q/b; q)_oo` for `|q| < 1, |q/b| < 1` (Bailey–Daum) (`_q_kummer`).
fn q_kummer(s: &BasicSeries) -> Summed {
    let ([first, second], [c]) = (s.tops.as_slice(), s.bottoms.as_slice()) else {
        return Ok(None);
    };
    if s.power != 0 {
        return Ok(None);
    }
    let (z, q) = (&s.constant, &s.q);
    for (a, b) in [(first, second), (second, first)] {
        if *b == Basic::zero() {
            continue;
        }
        let aq: Basic = mul(&[a.clone(), q.clone()])?;
        let (aq_b, q_b): (Basic, Basic) = (div(&aq, b)?, div(q, b)?);
        let minus_q_b: Basic = div(&neg(q)?, b)?;
        if !same(c, &aq_b)? || cancel(&add(&[z.clone(), q_b.clone()])?)? != Basic::zero() {
            continue;
        }
        let square: Basic = powi(q, 2)?;
        let last: Basic = div(&mul(&[a.clone(), square.clone()])?, &powi(b, 2)?)?;
        let value: Basic = div(
            &mul(&[qp(&neg(q)?, q)?, qp(&aq, &square)?, qp(&last, &square)?])?,
            &mul(&[qp(&aq_b, q)?, qp(&minus_q_b, q)?])?,
        )?;
        let condition: Basic = crate::core::logic::and_(&[abs_lt_one(q)?, abs_lt_one(&q_b)?]);
        return Ok(Some((value, condition)));
    }
    Ok(None)
}

/// `1phi1(a; c; q, c/a) = (c/a; q)_oo/(c; q)_oo` for `|q| < 1`: `sum (a;
/// q)_k/((q; q)_k (c; q)_k) (-1)**k q**(k*(k-1)/2) (c/a)**k`
/// (`_one_phi_one`).
fn one_phi_one(s: &BasicSeries) -> Summed {
    let ([a], [c]) = (s.tops.as_slice(), s.bottoms.as_slice()) else {
        return Ok(None);
    };
    if s.power != 1 || *a == Basic::zero() {
        return Ok(None);
    }
    let quotient: Basic = div(c, a)?;
    if cancel(&add(&[s.constant.clone(), quotient.clone()])?)? != Basic::zero() {
        return Ok(None);
    }
    let value: Basic = div(&qp(&quotient, &s.q)?, &qp(c, &s.q)?)?;
    Ok(Some((value, abs_lt_one(&s.q)?)))
}

/// `sum q**(k**2)/(q; q)_k = 1/((q; q**5)_oo (q**4; q**5)_oo)` and `sum
/// q**(k**2 + k)/(q; q)_k = 1/((q**2; q**5)_oo (q**3; q**5)_oo)` for `|q| <
/// 1` (`_rogers_ramanujan`).
fn rogers_ramanujan(s: &BasicSeries) -> Summed {
    if s.power != 2 || !s.tops.is_empty() || !s.bottoms.is_empty() {
        return Ok(None);
    }
    let q: &Basic = &s.q;
    let fifth: Basic = powi(q, 5)?;
    for (z, u, v) in [(1, 1, 4), (2, 2, 3)] {
        if same(&s.constant, &powi(q, z)?)? {
            let product: Basic = mul(&[qp(&powi(q, u)?, &fifth)?, qp(&powi(q, v)?, &fifth)?])?;
            return Ok(Some((div(&Basic::one(), &product)?, abs_lt_one(q)?)));
        }
    }
    Ok(None)
}

/// The summation theorems tried, in this order (`_THEOREMS`).
const THEOREMS: [Theorem; 6] = [
    q_binomial_theorem,
    euler_second,
    q_gauss,
    q_kummer,
    one_phi_one,
    rogers_ramanujan,
];

/// The sum of an infinite series by a theorem: its value, the condition of
/// convergence and the limit of the ratio of the terms.
struct ClosedForm {
    value: Basic,
    condition: Basic,
    rate: Basic,
}

/// The sum of `t` from `lo` to `oo` by the summation theorems, with its
/// condition (unchecked) and the limit of the ratio of the terms as `k` grows
/// (for `|q| < 1`) (`_closed_infinite`).
fn closed_infinite(t: &Basic, k: &Basic, lo: i64, q: &Basic) -> PolyResult<Option<ClosedForm>> {
    let big_q: Basic = dummy("Q");
    let powers = Powers::new(q, &[(k.clone(), big_q.clone())], false);
    let Some(ratio) = k_ratio(t, k, &powers)? else {
        return Ok(None);
    };
    let Some(first) = value_at(t, k, &int(lo))?.filter(|v| *v != Basic::zero()) else {
        return Ok(None);
    };
    // the ratio of t(k + lo)
    let shifted: Basic = mul(&[big_q.clone(), powi(q, lo)?])?;
    let Some(series) = basic_series(&evaluated(&ratio, &[(big_q.clone(), shifted)])?, &big_q, q)? else {
        return Ok(None);
    };
    let rate: Basic = if series.power == 0 {
        powers.back(&series.constant, &[])?
    } else {
        Basic::zero()
    };
    for theorem in THEOREMS {
        if let Some((value, condition)) = theorem(&series)? {
            let mut rule: Vec<(Basic, Basic)> = Vec::new();
            for (s, v) in powers.own_symbols() {
                rule.push((v, pow(q, &s)?));
            }
            return Ok(Some(ClosedForm {
                value: powers.back(&mul(&[first, value])?, &[])?,
                // (_evaluated_condition)
                condition: evaluated(&condition, &rule)?,
                rate,
            }));
        }
    }
    Ok(None)
}

/// The value of `q` at which an infinite sum is checked (`_Q_SAMPLE`).
const Q_SAMPLE: (i64, i64) = (3, 10);
/// The values of the other parameters: each takes them in turn, the next
/// parameter five places further on (`|c/(a*b)| < 1` of the q-Gauss sum
/// holds at some of the points, `|z| < 1` at others) (`_SAMPLES`).
const SAMPLES: [(i64, i64); 12] = [
    (1, 3),
    (-2, 7),
    (5, 2),
    (3, 11),
    (-7, 3),
    (2, 9),
    (4, 1),
    (-1, 5),
    (11, 5),
    (4, 13),
    (-13, 4),
    (5, 19),
];

/// `10**(-n)` as a float.
fn ten_to_minus(n: usize, prec: usize) -> Real {
    real_rat(&rat_from_parts(Int::ONE, Int::from(10).pow(n)), prec)
}

/// Whether `value` agrees with the partial sums of `t` at a sample point of
/// the parameters where `condition` holds and the terms decrease fast (the
/// limit `rate` of their ratio at most `1/2` in absolute value): the first
/// such point of [`SAMPLES`], `q` at `3/10`; false when there is none or the
/// sums disagree there (`_numerically_checked`).
fn numerically_checked(t: &Basic, k: &Basic, lo: i64, q: &Basic, closed: &ClosedForm) -> PolyResult<bool> {
    const PREC: usize = 120;
    let parameters: Vec<Basic> = by_name(t.free_symbols(), &[k, q]);
    let small_term: Real = ten_to_minus(40, PREC);
    for trial in 0..SAMPLES.len() {
        let mut point: Vec<(Basic, Basic)> = vec![(q.clone(), Basic::rational(Q_SAMPLE.0.into(), Q_SAMPLE.1.into())?)];
        for (index, s) in parameters.iter().enumerate() {
            let (a, b) = SAMPLES[(trial + 5 * index) % SAMPLES.len()];
            point.push((s.clone(), Basic::rational(a.into(), b.into())?));
        }
        if evaluated(&closed.condition, &point)? != crate::core::logic::true_() {
            continue;
        }
        let speed: Option<Complex> = numeric_value(&evaluated(&closed.rate, &point)?, 60);
        let expected: Option<Complex> = numeric_value(&evaluated(&closed.value, &point)?, PREC);
        let (Some(speed), Some(expected)) = (speed, expected) else {
            continue;
        };
        if modulus(&speed) > real_rat(&rat(1, 2), 60) {
            continue;
        }
        let term_at: Basic = evaluated(t, &point)?;
        let mut total: Complex = complex_real(real_int(&Int::ZERO, PREC + 20), PREC + 20);
        let mut small: usize = 0;
        for j in lo..lo + 400 {
            crate::timeout::check()?;
            let Some(number) = numeric_value(&evaluated(&term_at, &[(k.clone(), int(j))])?, PREC) else {
                break;
            };
            total = &total + &number;
            small = if modulus(&number) < small_term { small + 1 } else { 0 };
            if small >= 3 {
                break;
            }
        }
        if small < 3 {
            // (a pole among the terms, or a slow convergence: another point)
            continue;
        }
        let mut scale: Real = modulus(&expected);
        let one: Real = real_int(&Int::ONE, PREC);
        if scale < one {
            scale = one;
        }
        return Ok(modulus(&(&total - &expected)) <= ten_to_minus(25, PREC) * scale);
    }
    Ok(false)
}

/// The sum `sum_{k=lo}^{oo} term` (`lo` an integer) of a q-hypergeometric
/// term by the summation theorems of basic hypergeometric series (see the
/// module), as `Piecewise((value, condition), (Sum(...), True))`, the
/// condition that of the convergence of the series which the theorem needs;
/// `None` when no theorem applies. The value is checked against the partial
/// sums at a sample point where the condition holds (`q_infinite_sum`).
pub fn q_infinite_sum(t: &Basic, limits: (&Basic, &Basic, &Basic), q: &Basic) -> R2 {
    let (k, lo_, hi) = limits;
    if !k.is_symbol() {
        return Err(PolyError::Value(format!("the index of a sum is a symbol, not {}", k)));
    }
    let Some(lo) = integer_class(lo_).filter(|_| is_infinity(hi)) else {
        return Ok(None);
    };
    let mut found: Option<ClosedForm> = closed_infinite(t, k, lo, q)?;
    if found.is_none() && lo > 0 {
        // from 0, less the first terms
        if let Some(below) = sum_of_terms(t, k, &Basic::zero(), &int(lo - 1))? {
            if let Some(whole) = closed_infinite(t, k, 0, q)? {
                found = Some(ClosedForm {
                    value: sub(&whole.value, &below)?,
                    ..whole
                });
            }
        }
    }
    let Some(closed) = found else { return Ok(None) };
    if !numerically_checked(t, k, lo, q, &closed)? {
        return Ok(None);
    }
    let unevaluated: Basic = super::expr_with_limits::node(Head::Sum, t, &[(k.clone(), lo_.clone(), hi.clone())])?;
    crate::functions::elementary::piecewise::piecewise(&[
        (closed.value, closed.condition),
        (unevaluated, crate::core::logic::true_()),
    ])
    .map(Some)
}

// ---------------------------------------------------------------------
// the method of eval_sum

/// The sum for one base `q` (`_q_sum`).
fn q_sum_in(f: &Basic, k: &Basic, a: &Basic, b: &Basic, q: &Basic) -> R2 {
    if is_infinity(b) {
        return q_infinite_sum(f, (k, a, b), q);
    }
    let infinite = |e: &Basic| e.has(&Basic::oo()) || e.has(&Basic::negative_oo());
    if infinite(a) || infinite(b) {
        return Ok(None);
    }
    let value: Option<Basic> = gosper(f, k, a, b, q)?;
    if value.is_some() {
        return Ok(value);
    }
    let (mut f, mut a, mut b): (Basic, Basic, Basic) = (f.clone(), a.clone(), b.clone());
    if !crate::core::expr::is_integer_class(&a) {
        // (the sum from -n to n from 0 to 2*n)
        f = evaluated(&f, &[(k.clone(), add(&[k.clone(), a.clone()])?)])?;
        b = expand(&sub(&b, &a)?)?;
        a = Basic::zero();
    }
    let Some(n) = recurrence_variable(&f, &a, &b)? else {
        return Ok(None);
    };
    let value: Option<Basic> = qzeilberger_sum(&f, (k, &a, &b), q, Some(&n))?;
    if value.is_some() {
        return Ok(value);
    }
    symmetrized_sum(&f, k, &a, &b, q, &n)
}

/// The sum of `f` from `lo` to `hi` as that of `F = (f(k) + f(lo + hi -
/// k))/2` (Paule's creative symmetrizing), a q-hypergeometric term when `f(lo +
/// hi - k)/f(k)` is a rational function of `q**k`, by [`qzeilberger_sum`]; the
/// closed form is checked against the sums of `f` itself. `None` when `f` is
/// symmetric already, the ratio is no rational function or no closed form is
/// found (known bugs, batch 30: the q-Dixon sum `sum_k (-1)**k*q**(k*(3*k +
/// 1)/2)*[2n, n + k]**3` had none; its symmetrized term has a recurrence of
/// order 1) (`_symmetrized_sum`).
fn symmetrized_sum(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic, q: &Basic, n: &Basic) -> R2 {
    let powers = Powers::new(q, &[(k.clone(), dummy("Q")), (n.clone(), dummy("N"))], false);
    let quotient = || -> R2 {
        let reflected: Basic = sub(&add(&[lo.clone(), hi.clone()])?, k)?;
        ratio_in_q(&evaluated(f, &[(k.clone(), reflected)])?, f, k, &powers)
    };
    let ratio: Basic = match quotient() {
        Ok(Some(ratio)) if ratio != Basic::one() => ratio,
        Ok(_) => return Ok(None),
        Err(error) if is_failure(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    let both: Basic = add(&[Basic::one(), powers.back(&ratio, &[])?])?;
    let half: Basic = div(&mul(&[f.clone(), both])?, &int(2))?;
    let value: Option<Basic> = qzeilberger_sum(&half, (k, lo, hi), q, Some(n))?;
    let (Some(value), Some(first)) = (value, first_value(lo, hi, n)?) else {
        return Ok(None);
    };
    let sum = FiniteSum { f, k, lo, hi, n, q };
    Ok(if sum.checked(&value, first)? { Some(value) } else { None })
}

/// The sum of `f` from `a` to `b` when `f` is q-hypergeometric in `k` (the
/// method of [`sum_methods`](super::sum_methods)): see the module; `None`
/// when the term has no base `q` ([`q_bases`]), is not q-hypergeometric, or
/// no closed form is found (within [`SECONDS`] for each base) (`q_sum`).
pub fn q_sum(f: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R2 {
    for q in q_bases(f, k)? {
        // (a base in the limits is no constant base: Sum(q**(k**2), (k, 0, q)))
        if a.has(&q) || b.has(&q) {
            continue;
        }
        let value: Option<Basic> =
            crate::timeout::attempt_within(Some(SECONDS), || q_sum_in(f, k, a, b, &q))?.flatten();
        if value.is_some() {
            return Ok(value);
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn bases_of_a_term() {
        let (q, k, x) = (symbol("q"), symbol("k"), symbol("x"));
        let power: Basic = pow(&q, &k).expect("a power");
        let term: Basic = div(&power, &one_minus(&power).expect("a sum")).expect("a quotient");
        assert_eq!(q_bases(&term, &k).expect("bases"), vec![q]);
        let other: Basic = mul(&[k.clone(), pow(&x, &k).expect("a power")]).expect("a product");
        assert!(q_bases(&other, &k).expect("bases").is_empty());
    }

    /// The sums of the docstrings and of the Python tests, by [`q_sum`].
    #[test]
    fn sums_of_the_docstrings() {
        use crate::core::assumptions::Predicate;
        use crate::core::symbol::Symbol;
        let k: Basic = Symbol::new("k", &[(Predicate::integer, true)]).0;
        let assumptions = [(Predicate::integer, true), (Predicate::nonnegative, true)];
        let of = |name: &str| (symbol(name), Symbol::new(name, &assumptions).0);
        let rule: Vec<(Basic, Basic)> = vec![(symbol("k"), k.clone()), of("n"), of("m"), of("N")];
        let n: Basic = rule[1].1.clone();
        let big_n: Basic = rule[3].1.clone();
        let p = |a: &str, l: &str| format!("QPochhammer({}, q, {})", a, l);
        let binomial = |n: &str, k: &str| {
            format!(
                "QPochhammer(q, q, {})/(QPochhammer(q, q, {})*QPochhammer(q, q, {} - ({})))",
                n, k, n, k
            )
        };
        let vandermonde: String = format!(
            "{}*{}/({}*{})",
            p("q**(-n)", "k"),
            p("b", "k"),
            p("q", "k"),
            p("c", "k")
        );
        let cases: Vec<(String, Basic, &str)> = vec![
            (
                format!("{}*q**(k*(k - 1)/2)*x**k", binomial("n", "k")),
                n.clone(),
                "QPochhammer(-x, q, n)",
            ),
            (
                format!("({})**2*q**(k**2)", binomial("n", "k")),
                n.clone(),
                "QPochhammer(q, q, 2*n)/QPochhammer(q, q, n)**2",
            ),
            (
                format!("{}*q**k", vandermonde),
                n.clone(),
                "b**n*QPochhammer(c/b, q, n)/QPochhammer(c, q, n)",
            ),
            (
                format!("{}*(c*q**n/b)**k", vandermonde),
                n.clone(),
                "QPochhammer(c/b, q, n)/QPochhammer(c, q, n)",
            ),
            (
                format!("{}*{}*q**((m - k)*(N - k))", binomial("m", "k"), binomial("n", "N - k")),
                big_n,
                "QPochhammer(q, q, m + n)/(QPochhammer(q, q, N)*QPochhammer(q, q, -N + m + n))",
            ),
            (
                format!("(-1)**k*{}*q**(k*(k - 1)/2)", binomial("n", "k")),
                n.clone(),
                "Piecewise((1, Eq(n, 0)), (0, True))",
            ),
            // (the q-Dixon sum, the range moved to 0 and symmetrized)
            (
                format!("(-1)**(k - n)*q**((k - n)*(3*(k - n) + 1)/2)*({})**3", binomial("2*n", "k")),
                mul(&[int(2), n.clone()]).expect("a product"),
                "QPochhammer(q, q, 3*n)/QPochhammer(q, q, n)**3",
            ),
            (binomial("n", "k"), n, "None"),
            (
                "z**k/QPochhammer(q, q, k)".to_string(),
                Basic::oo(),
                "Piecewise((1/QPochhammer(z, q, oo), (Abs(q) < 1) & (Abs(z) < 1)), (Sum(z**k/QPochhammer(q, q, k), (k, 0, oo)), True))",
            ),
            (
                "q**(k*(k - 1)/2)*z**k/QPochhammer(q, q, k)".to_string(),
                Basic::oo(),
                "Piecewise((QPochhammer(-z, q, oo), Abs(q) < 1), (Sum(q**(k*(k - 1)/2)*z**k/QPochhammer(q, q, k), (k, 0, oo)), True))",
            ),
        ];
        for (term, hi, expected) in cases {
            let parsed: Basic = crate::core::parsing::parse(&term, true).expect("an expression");
            // (the parser reads QPochhammer as an undefined function)
            let is_symbol = |e: &Basic| matches!(e.head(), Head::Undefined(_));
            let nodes = |e: &Basic| qpochhammer(&e.args()[0], &e.args()[1], &e.args()[2]);
            let term_: Basic = crate::core::function::replace_where(&parsed, &is_symbol, &nodes).expect("a term");
            let f: Basic = evaluated(&term_, &rule).expect("a substitution");
            let found: Option<Basic> = q_sum(&f, &k, &int(0), &hi).expect("no error");
            assert_eq!(
                found.map_or("None".to_string(), |e| e.to_string()),
                expected,
                "{}",
                term
            );
        }
    }

    #[test]
    fn product_of_a_binomial() {
        let (q, n, x) = (symbol("q"), symbol("n"), symbol("x"));
        let power: Basic = mul(&[x, pow(&q, &n).expect("a power")]).expect("a product");
        let ratio: Basic = plus(&power, 1).expect("a sum");
        let found: Option<Basic> = q_product(&ratio, &n, &q, 0).expect("no error");
        assert_eq!(found.map(|e| e.to_string()).as_deref(), Some("QPochhammer(-x, q, n)"));
        // 1 + y + y**2 = (1 - y**3)/(1 - y), y = q**(n + 1)
        let y: Basic = pow(&q, &plus(&n, 1).expect("a sum")).expect("a power");
        let square: Basic = mul(&[y.clone(), y.clone()]).expect("a product");
        let geometric: Basic = plus(&add(&[y, square]).expect("a sum"), 1).expect("a sum");
        let found: Option<Basic> = q_product(&geometric, &n, &q, 0).expect("no error");
        assert_eq!(
            found.map(|e| e.to_string()).as_deref(),
            Some("QPochhammer(q**3, q**3, n)/QPochhammer(q, q, n)")
        );
    }

    #[test]
    fn first_values_of_a_range() {
        let n: Basic = symbol("n");
        // 2*n - 3 >= 0 from n = 2
        let hi: Basic = plus(&mul(&[int(2), n.clone()]).expect("a product"), -3).expect("a sum");
        assert_eq!(first_value(&int(0), &hi, &n).expect("no error"), Some(2));
    }
}
