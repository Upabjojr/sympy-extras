//! Port of `sympy_extras/integrals/meijer_series.py`: integrals over `(0,
//! oo)` of integrands which are not finite sums of products of G-functions:
//! series of exponentials integrated term by term.
//!
//! The Meijer G-function method ([`crate::integrals::meijerint`]) integrates
//! finite sums of products of at most two G-functions. Factors such as
//! `1/cosh(x)`, `1/(exp(x) +- 1)`, `x/sinh(x)`, `tanh(x) - 1` or `log(1 -
//! exp(-x))` are not G-functions, but on `(0, oo)` they are convergent series of
//! exponentials, which are:
//!
//! ```text
//! 1/(e**(c x) - 1) = sum_{k >= 1} e**(-k c x),
//! 1/cosh(c x) = 2 sum_{k >= 0} (-1)**k e**(-(2 k + 1) c x),
//! log(1 - e**(-c x)) = - sum_{k >= 1} e**(-k c x)/k.
//! ```
//!
//! The integral of the product of such a factor with the rest `h` of the
//! integrand is then the series of the Laplace transforms of `h` at the rates of
//! the exponentials, summed in closed form ([GR] 3.411, 3.523, 3.551, 4.231;
//! [DLMF] 25.5.1, 25.5.2, 25.11.25, 25.14.5):
//!
//! ```text
//! int_0^oo x**(s - 1)/(e**x - 1) dx = Gamma(s) zeta(s),
//! int_0^oo x**(s - 1)/(e**x + 1) dx = Gamma(s) eta(s),
//! int_0^oo x**(s - 1)/cosh(x) dx = 2 Gamma(s) beta(s).
//! ```
//!
//! The steps of [`meijerint_series`]:
//!
//! 1. **The variable of the series.** The hyperbolic functions are written as
//!    exponentials. The exponentials `e**(c x + d)` whose rates `c` are rational
//!    multiples of one another form a class; for a class, `c0 > 0` is the
//!    greatest common divisor of the rates (`c = n c0`, `n` an integer), and `y =
//!    e**(-c0 x)`, which runs over `(0, 1)`. The integrand must be `h(x) R(y)`,
//!    the rest `h` free of the exponentials of the class, with `R` one of
//!
//!    * a rational function `y**v N(y)/D(y**d)` whose denominator has its roots
//!      `p` (in `Y = y**d`) in closed form and outside the open unit disc, `|p|
//!      >= 1`. It is expanded by partial fractions: for each residue class `r`
//!      of the exponents of `N` modulo `d`, a polynomial part (finitely many
//!      exponentials) and `sum_k C_p(k) p**(-k) y**(v + r + d k)` for each root,
//!      with `C_p` a polynomial in `k` (from the binomial series of
//!      `(1 - Y/p)**(-i)`);
//!    * a monomial times `log(kappa y**a (1 - w Y))` (`kappa > 0`, `|w| <= 1`):
//!      `log(kappa) - a c0 x - sum_{k >= 1} w**k Y**k/k`;
//!    * a monomial times `Li_n(w Y)` (`|w| <= 1`): `sum_{k >= 1} w**k Y**k/k**n`.
//!
//! 2. **The terms.** The rest is written as `h = sum_i e**(beta_i x) h_i(x)`
//!    (real `beta_i`; the exponentials of other rates), and the Laplace
//!    transform `M_i(mu) = int_0^oo e**(-mu x) h_i(x) dx` is computed once, for a
//!    symbolic `mu > 0`, by [`meijerint_definite`], with the condition under
//!    which it holds. The term of index `k` of the series with the exponential
//!    `y**e(k)` is `C(k) w**k sum_i M_i(c0 e(k) - beta_i)`. The exponentials with
//!    `e(k) <= 0` (finitely many) are integrated one by one.
//!
//! 3. **The sum** ([`series_sum`]). A term which is a rational function of `k` is
//!    decomposed into partial fractions over the roots of its denominator: the
//!    multiple poles give Hurwitz zeta values, the simple poles digamma values
//!    (their coefficients must add up to zero when `w = 1`), and with a factor
//!    `w**k != 1` both give Lerch's transcendent. A term `P(k) (k + a)**(-sigma)`
//!    with a symbolic or non-integral exponent gives `sum_j c_j Phi(w, sigma - j,
//!    a)` ([`lerch_sum`]). Lerch's transcendent is written with the named
//!    functions where it is one: `zeta(sigma)`, `zeta(sigma, a)`, the Dirichlet
//!    eta function, the Dirichlet beta function `beta(sigma) = 4**(-sigma)
//!    (zeta(sigma, 1/4) - zeta(sigma, 3/4))` (`pi/4`, Catalan's constant and the
//!    Euler numbers at the integers), digamma values (reflected in pairs into
//!    cotangents), polylogarithms and the Hurwitz zeta values of the roots of
//!    unity [DLMF] 25.14. For a symbolic exponent, a difference of Hurwitz zeta
//!    values whose poles at `sigma = 1` cancel is left as Lerch's transcendent,
//!    which is entire in `sigma` (the closed form would be undefined at that
//!    isolated value): `beta(s) = 2**(-s) Phi(-1, s, 1/2)`.
//!
//! 4. **The interchange of the sum and the integral** is proved, not checked:
//!
//!    * the pieces of `R` with a pole at `Y = 1` (of order at most `m`) have
//!      coefficients of one sign from some index on, and Fubini's theorem applies
//!      when `int_0^oo x**(-m) e**(-a x) |h(x)| dx < oo`, `a = c0 e_min` the
//!      smallest rate of the series, that is when the integral converges
//!      absolutely: near 0 this is `Re rho > m - 1` for the leading term `x**rho`
//!      of `h` there (a condition of the result), near infinity it is the
//!      condition of the first term;
//!    * the other pieces (poles `|p| > 1`, or `|p| = 1` and `p != 1`, and the
//!      logarithm and polylogarithm with `w != 1`) are bounded on `0 <= Y < 1`:
//!      for `0 < r < 1` the series of `R(r Y)` converges absolutely and uniformly
//!      and the interchange holds; as `r -> 1-` the integrals converge to that of
//!      `R(Y)` by dominated convergence (the bound times `e**(-a x) |h|`), and
//!      the closed forms, analytic in `w` off `[1, oo)`, converge to their values
//!      at `w`: the sum is Abel's sum of the series, which is its sum when the
//!      series converges (alternating series such as that of `1/cosh(x)**2`
//!      against `1` diverge, and Abel's sum is the integral).
//!
//!    Absolute convergence is read off the conditions of [`meijerint_definite`]
//!    for the first term, which is why the rest must be *regular*: its functions
//!    have polynomial arguments with real coefficients (no `sin(1/x)`, whose
//!    integral converges without converging absolutely), its exponentials real
//!    rates. The conditions are sufficient, not necessary: for the pieces with a
//!    pole at `Y = 1` and a symbolic exponent `sigma` of the Lerch terms,
//!    `Re(sigma) > 1 + j` is required of each power `(k + a)**(j - sigma)`
//!    separately (so that `s = 1`, where two Hurwitz zeta functions have poles
//!    which cancel, is not claimed), and integrals which converge only
//!    conditionally are not claimed.
//!
//! References
//! ==========
//!
//! - [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
//!   Products*, 7th ed., Academic Press, 2007.
//! - [DLMF] *NIST Digital Library of Mathematical Functions*,
//!   https://dlmf.nist.gov, chapter 25 (zeta and related functions).
//! - [Hardy] G. H. Hardy, *Divergent Series*, Oxford, 1949, section 1.3 (Abel's
//!   sums) and Theorem 7 (Abel's theorem).

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::expression::{ex, E};
use super::meijerint::*;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, as_numer_denom, polynomial_like, PolynomialKind};
use crate::core::function::{derivative, diff, expand_with, Hints};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::special::gamma_functions::polygamma;
use crate::functions::special::zeta_functions::{dirichlet_eta, lerchphi, polylog, zeta};
use crate::numbers::{denom, numer, rat, rat_floor, Rat};
use crate::polys::polytools::Poly;
use std::collections::HashMap;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// The largest order of the roots of unity whose Lerch values are written with
/// Hurwitz zeta values (`_ROOT_OF_UNITY_ORDERS`, from 3).
const LAST_ROOT_OF_UNITY_ORDER: i64 = 12;

/// A dummy with a name of its own (`_fresh`).
fn fresh(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    let n: usize = COUNTER.fetch_add(1, Ordering::Relaxed);
    Dummy::new(&format!("{}{}", name, n), assumptions).0
}

/// The value of `f` within the time limit of the settings, `None` when it
/// gives up (`attempt(f, settings.timeout, native=True)`).
fn attempted<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(crate::settings::settings().timeout, f)
}

fn asked(query: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(crate::assumptions::ask::ask(query, assumptions, None)? == Some(true))
}

/// `_is_true`.
fn holds(query: &Basic) -> PolyResult<bool> {
    if is_true(query) {
        return Ok(true);
    }
    if is_false(query) {
        return Ok(false);
    }
    asked(query, &[])
}

fn is_polynomial(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true)
}

fn is_rational_function(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true)
}

/// `diff(e, x, order)`, `e` itself for the order 0.
fn differentiated(e: &Basic, x: &Basic, order: i64) -> R {
    if order == 0 {
        return Ok(e.clone());
    }
    diff(e, &[(x.clone(), order as u64)])
}

fn factorial(n: i64) -> R {
    crate::functions::combinatorial::factorials::factorial(&int(n))
}

fn rational_node(q: &Rat) -> R {
    d2(&Basic::integer(numer(q)), &Basic::integer(denom(q)))
}

/// The integer part of a positive rational number.
fn whole_part(q: &Rat) -> PolyResult<i64> {
    i64::try_from(rat_floor(q)).map_err(|_| value_error("a shift beyond 64 bits"))
}

// ---------------------------------------------------------------------
// Lerch's transcendent and its named special cases

fn euler_number(n: i64) -> R {
    crate::functions::combinatorial::numbers::euler(&int(n), None)
}

/// Dirichlet's beta function `beta(s) = sum_{k >= 0} (-1)**k (2k + 1)**(-s)`
/// (its analytic continuation, Abel's sum for `Re s <= 0`): `pi/4` at 1,
/// Catalan's constant at 2, `(-1)**m E_{2m} pi**(2m+1)/(4**(m+1) (2m)!)` at the
/// odd integers `2m + 1` and `E_n/2` at `-n` ([DLMF] 25.11.35 with the Euler
/// numbers of 24.2.6, 24.7), `4**(-s) (zeta(s, 1/4) - zeta(s, 3/4))` at the other
/// numbers and `2**(-s) Phi(-1, s, 1/2)` for a symbolic `s` (the package has no
/// function node for it; Lerch's transcendent is entire in `s` where the Hurwitz
/// zeta values have poles at `s = 1`, which cancel) (`dirichlet_beta_value`).
pub fn dirichlet_beta_value(s: &Basic) -> R {
    if let Some(n) = int_value(s) {
        if n == 1 {
            return d2(&pi(), &int(4));
        }
        if n == 2 {
            return Ok(Basic::new(Head::Catalan, vec![]));
        }
        if n > 0 && n % 2 == 1 {
            let m: i64 = (n - 1) / 2;
            let below: E = ex(4).pow(m + 1) * factorial(2 * m);
            return (ex(-1).pow(m) * euler_number(2 * m) * ex(pi()).pow(n) / below.get()).get();
        }
        if n <= 0 {
            return d2(&euler_number(-n)?, &int(2));
        }
    }
    if !is_number(s) {
        return (ex(lerchphi(&int(-1), s, &half())) / ex(2).pow(s).get()).get();
    }
    let difference: E = ex(zeta(s, Some(&rational(1, 4)))) - zeta(s, Some(&rational(3, 4)));
    (difference / ex(4).pow(s).get()).get()
}

/// `zeta(sigma, a) = sum_{k >= 0} (k + a)**(-sigma)` (`sigma != 1`) with the
/// Riemann zeta function for the integers and half-integers `a` and the
/// Bernoulli polynomials at the non-positive integers `sigma` ([DLMF] 25.11.11,
/// 25.11.13) (`_hurwitz`).
fn hurwitz(sigma: &Basic, a: &Basic) -> R {
    if let Some(n) = int_value(sigma).filter(|n| *n <= 0) {
        let value: Basic = crate::functions::combinatorial::numbers::bernoulli(&int(1 - n), Some(a))?;
        return d2(&ng(&value)?, &int(1 - n));
    }
    let minus_sigma: Basic = ng(sigma)?;
    let powers = |start: &Basic, count: i64| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for j in 0..count {
            terms.push(p2(&a2(start, &int(j))?, &minus_sigma)?);
        }
        add_n(&terms)
    };
    let Some(q) = rat_of(a).filter(|q| *q > Rat::ZERO) else {
        return zeta(sigma, Some(a));
    };
    let below = denom(&q);
    let (is_whole, is_half) = (below == crate::numbers::int(1), below == crate::numbers::int(2));
    if q > Rat::ONE && !is_whole && !is_half {
        // zeta(sigma, a) = zeta(sigma, a - n) - sum((a - n + j)**(-sigma), j < n)
        let n: i64 = whole_part(&q)?;
        let low: Basic = s2(a, &int(n))?;
        return s2(&zeta(sigma, Some(&low))?, &powers(&low, n)?);
    }
    if is_whole || is_half {
        let (head, start): (Basic, Rat) = if is_whole {
            (zeta(sigma, None)?, Rat::ONE)
        } else {
            (((ex(2).pow(sigma) - 1) * zeta(sigma, None)).get()?, rat(1, 2))
        };
        let count: i64 = if q > start {
            whole_part(&(q - start.clone()))?
        } else {
            0
        };
        return s2(&head, &powers(&rational_node(&start)?, count)?);
    }
    zeta(sigma, Some(a))
}

/// Dirichlet's eta function, with `zeta` at the odd integers (`_eta`).
fn eta(sigma: &Basic) -> R {
    match int_value(sigma) {
        Some(1) => log(&int(2)),
        Some(n) => ((ex(1) - ex(2).pow(1 - n).get()) * zeta(sigma, None)).get(),
        None => dirichlet_eta(sigma, None),
    }
}

/// `_root_of_unity_order`.
fn root_of_unity_order(w: &Basic) -> PolyResult<Option<i64>> {
    for order in 3..=LAST_ROOT_OF_UNITY_ORDER {
        if expand(&p2(w, &int(order))?)? == one() {
            return Ok(Some(order));
        }
    }
    Ok(None)
}

fn binomial(n: i64, j: i64) -> i64 {
    let mut value: i64 = 1;
    for i in 0..j {
        value = value * (n - i) / (i + 1);
    }
    value
}

/// `Sum(w**k*(k + a)**n, (k, 0, oo))` for an integer `n >= 0` and `w != 1`: a
/// rational function of `w` (Abel's sum on the unit circle), from `(W d/dW)**j
/// 1/(1 - W)` (`_power_sum`).
fn power_sum(w: &Basic, n: i64, a: &Basic) -> R {
    let big_w: Basic = fresh("W", &[]);
    let mut total: Basic = zero();
    let mut g: Basic = (ex(1) / (ex(1) - &big_w).get()).get()?;
    for j in 0..=n {
        if j > 0 {
            g = cancel(&m2(&big_w, &derivative(&g, &big_w)?)?)?;
        }
        total = (ex(total) + (ex(binomial(n, j)) * ex(a).pow(n - j).get() * &g).get()).get()?;
    }
    cancel(&subs(&total, &big_w, w)?)
}

/// `Phi(w, sigma, a) = sum_{k >= 0} w**k (k + a)**(-sigma)` with the named
/// functions where it is one, for `|w| <= 1` and `a` not a non-positive integer;
/// `None` for `w = 1`, `sigma = 1` (divergent) (`lerch_sum`).
///
/// For `w = 1` the value is that of the convergent series only when `Re sigma >
/// 1` (the analytic continuation otherwise); for `|w| = 1 != w` it is Abel's sum,
/// which is the sum whenever the series converges, and the value at `w` of the
/// analytic continuation for every `sigma` ([DLMF] 25.14.1, 25.14.2, 25.11.1).
///
/// * `w = 1`: `zeta(sigma, a)`, `zeta(sigma)` and `(2**sigma - 1) zeta(sigma)` at
///   the integers and half-integers;
/// * `w = -1`: `eta(sigma)` at `a = 1`, `2**sigma beta(sigma)` at `a = 1/2`
///   ([`dirichlet_beta_value`]), `2**(-sigma) (zeta(sigma, a/2) - zeta(sigma, (a
///   + 1)/2))` otherwise for a number `sigma`, digamma values for `sigma = 1`,
///   `lerchphi` for a symbolic `sigma`;
/// * a root of unity `w` of order `N <= 12`: `N**(-sigma) sum_r w**r zeta(sigma,
///   (a + r)/N)` for a number `sigma`;
/// * otherwise `Li_sigma(w)/w` at `a = 1`, `lerchphi`.
pub fn lerch_sum(w: &Basic, sigma: &Basic, a: &Basic) -> OptR {
    let n: Option<i64> = int_value(sigma);
    if *w == one() {
        if n == Some(1) {
            return Ok(None);
        }
        return hurwitz(sigma, a).map(Some);
    }
    if let Some(n) = n.filter(|n| *n <= 0) {
        return power_sum(w, -n, a).map(Some);
    }
    if *w == int(-1) {
        return alternating(sigma, a).map(Some);
    }
    if let Some(order) = root_of_unity_order(w)? {
        let place = |r: i64| -> R { d2(&a2(a, &int(r))?, &int(order)) };
        let mut terms: Vec<Basic> = Vec::new();
        if n == Some(1) {
            for r in 0..order {
                terms.push(m2(&p2(w, &int(r))?, &polygamma(&zero(), &place(r)?)?)?);
            }
            return d2(&ng(&add_n(&terms)?)?, &int(order)).map(Some);
        }
        if !is_number(sigma) {
            return lerchphi(w, sigma, a).map(Some);
        }
        for r in 0..order {
            terms.push(m2(&p2(w, &int(r))?, &hurwitz(sigma, &place(r)?)?)?);
        }
        return d2(&add_n(&terms)?, &p2(&int(order), sigma)?).map(Some);
    }
    if n == Some(1) && *a == half() {
        // sum(w**k/(k + 1/2)) = 2*atanh(sqrt(w))/sqrt(w)
        if holds(&gt(&zero(), w)?)? {
            let root: Basic = sqrt(&ng(w)?)?;
            return (ex(2) * f1(Function::Atan, &root) / &root).get().map(Some);
        }
        if holds(&gt(w, &zero())?)? {
            let root: Basic = sqrt(w)?;
            return (ex(2) * f1(Function::Atanh, &root) / &root).get().map(Some);
        }
    }
    if let Some(shift) = int_value(a).filter(|s| *s >= 1) {
        let head: Basic = if n == Some(1) {
            ng(&log(&s2(&one(), w)?)?)?
        } else {
            polylog(sigma, w)?
        };
        let mut terms: Vec<Basic> = Vec::new();
        for j in 1..shift {
            terms.push(d2(&p2(w, &int(j))?, &p2(&int(j), sigma)?)?);
        }
        return d2(&s2(&head, &add_n(&terms)?)?, &p2(w, &int(shift))?).map(Some);
    }
    lerchphi(w, sigma, a).map(Some)
}

/// `Sum((-1)**k*(k + a)**(-sigma), (k, 0, oo))` (`_alternating`).
fn alternating(sigma: &Basic, a: &Basic) -> R {
    let sign_of = |j: i64| p2(&int(-1), &int(j));
    if let Some(q) = rat_of(a).filter(|q| *q > Rat::ZERO) {
        if denom(&q) == crate::numbers::int(1) {
            let shift: i64 = whole_part(&q)?;
            let mut terms: Vec<Basic> = Vec::new();
            for j in 1..shift {
                terms.push(d2(&sign_of(j - 1)?, &p2(&int(j), sigma)?)?);
            }
            return m2(&sign_of(shift - 1)?, &s2(&eta(sigma)?, &add_n(&terms)?)?);
        }
        if denom(&q) == crate::numbers::int(2) {
            let shift: i64 = whole_part(&q)?;
            let mut terms: Vec<Basic> = Vec::new();
            for j in 0..shift {
                terms.push(d2(&sign_of(j)?, &p2(&int(2 * j + 1), sigma)?)?);
            }
            let difference: Basic = s2(&dirichlet_beta_value(sigma)?, &add_n(&terms)?)?;
            return (ex(2).pow(sigma) * sign_of(shift) * difference).get();
        }
    }
    let upper: Basic = ((ex(a) + 1) / 2).get()?;
    let lower: Basic = d2(a, &int(2))?;
    if int_value(sigma) == Some(1) {
        return ((ex(polygamma(&zero(), &upper)) - polygamma(&zero(), &lower)) / 2).get();
    }
    if !is_number(sigma) {
        // entire in sigma (the Hurwitz zeta values of the difference have
        // poles at sigma = 1)
        return lerchphi(&int(-1), sigma, a);
    }
    d2(
        &s2(&hurwitz(sigma, &lower)?, &hurwitz(sigma, &upper)?)?,
        &p2(&int(2), sigma)?,
    )
}

// ---------------------------------------------------------------------
// Sums of the termwise integrals

/// The roots of `p` in its generator `y` with their multiplicities, all of them
/// (`_all_roots`).
fn all_roots(p: &Poly, y: &Basic) -> PolyResult<Option<Vec<(Basic, i64)>>> {
    let e: Basic = p.as_expr()?;
    let found = attempted(|| crate::polys::polyroots::roots(&e, std::slice::from_ref(y), true, true, None))?;
    let Some(found) = found else { return Ok(None) };
    let all: Vec<(Basic, i64)> = found.iter().map(|(r, m)| (r.clone(), *m as i64)).collect();
    if all.iter().map(|(_, m)| *m).sum::<i64>() != p.degree(0)? {
        return Ok(None);
    }
    Ok(Some(all))
}

/// Whether the error is one of `BasePolynomialError`, `ValueError`, `TypeError`,
/// `NotImplementedError`.
fn is_refusal(e: &PolyError) -> bool {
    is_polynomial_error(e) || is_type_or_value_error(e) || (matches!(e, PolyError::NotImplemented(_)) && !not_ported(e))
}

/// `Poly(e, k)`, over `EX` when the coefficients are in a domain which the typed
/// polynomials do not have (`QQ<sqrt(3)*I>`) (`_poly`).
fn poly(e: &Basic, k: &Basic) -> PolyResult<Option<Poly>> {
    let gens: &[Basic] = std::slice::from_ref(k);
    match Poly::new(e, gens) {
        Ok(p) => return Ok(Some(p)),
        Err(e) if is_refusal(&e) || not_ported(&e) => {}
        Err(e) => return Err(e),
    }
    match Poly::with_domain(e, gens, "EX") {
        Ok(p) => Ok(Some(p)),
        Err(e) if is_refusal(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The quotient and the remainder, `None` when the division is refused.
fn divided(a: &Poly, b: &Poly) -> PolyResult<Option<(Poly, Poly)>> {
    match a.div(b) {
        Ok(found) => Ok(Some(found)),
        Err(e) if is_refusal(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The terms `(degree, coefficient)` of a polynomial in one variable.
fn terms_of(p: &Poly) -> PolyResult<Vec<(i64, Basic)>> {
    Ok(p.terms()?.into_iter().map(|(m, c)| (i64::from(m[0]), c)).collect())
}

/// `leading*prod((v - q)**n)` over the roots `q` other than `r`.
fn other_factors(leading: &Basic, v: &Basic, all: &[(Basic, i64)], r: &Basic) -> R {
    let mut factors: Vec<Basic> = vec![leading.clone()];
    for (q, n) in all {
        if q != r {
            factors.push(p2(&s2(v, q)?, &int(*n))?);
        }
    }
    mul_n(&factors)
}

/// The polynomial part of a rational function and its partial fractions `(c, r,
/// m)`, the terms `c/(k - r)**m`.
type PartialFractions = (Basic, Vec<(Basic, Basic, i64)>);

/// The polynomial part and the partial fractions of a rational function of `k`
/// over the roots of its denominator in closed form (`_partial_fractions`).
fn partial_fractions(term: &Basic, k: &Basic) -> PolyResult<Option<PartialFractions>> {
    let (constant_, variable) = as_independent(term, k, false)?;
    let (numerator, denominator) = as_numer_denom(&cancel(&variable)?)?;
    let (Some(p_num), Some(p_den)) = (poly(&numerator, k)?, poly(&denominator, k)?) else {
        return Ok(None);
    };
    let Some((quotient, remainder)) = divided(&p_num, &p_den)? else {
        return Ok(None);
    };
    let polynomial: Basic = m2(&constant_, &quotient.as_expr()?)?;
    if p_den.degree(0)? == 0 {
        return Ok(Some((polynomial, Vec::new())));
    }
    let Some(found) = all_roots(&p_den, k)? else {
        return Ok(None);
    };
    let leading: Basic = p_den.LC()?;
    let rest: Basic = m2(&constant_, &remainder.as_expr()?)?;
    let mut terms: Vec<(Basic, Basic, i64)> = Vec::new();
    for (r, m) in &found {
        let g: Basic = d2(&rest, &other_factors(&leading, k, &found, r)?)?;
        for i in (1..=*m).rev() {
            let order: i64 = m - i;
            let slope: Basic = differentiated(&g, k, order)?;
            let c: Basic = cancel(&d2(&subs(&slope, k, r)?, &factorial(order)?)?)?;
            if c != zero() {
                terms.push((c, r.clone(), i));
            }
        }
    }
    Ok(Some((polynomial, terms)))
}

/// `Sum(w**k*term, (k, start, oo))` for a rational function `term` of `k`:
/// partial fractions, Hurwitz zeta and digamma values for `w = 1` (`None` when
/// the series diverges), Lerch values otherwise (`_rational_series`).
fn rational_series(term: &Basic, w: &Basic, k: &Basic, start: i64) -> OptR {
    let Some((polynomial, fractions)) = partial_fractions(term, k)? else {
        return Ok(None);
    };
    let unit: bool = *w == one();
    let w_start: Basic = p2(w, &int(start))?;
    let mut total: Basic = zero();
    let mut simple: Basic = zero();
    for (c, r, m) in &fractions {
        let a: Basic = expand(&s2(&int(start), r)?)?;
        if is_integer_node(&a) && !yes(&a, Predicate::positive) {
            return Ok(None);
        }
        if unit {
            if *m == 1 {
                simple = a2(&simple, c)?;
                total = s2(&total, &m2(c, &polygamma(&zero(), &a)?)?)?;
            } else {
                total = a2(&total, &m2(c, &hurwitz(&int(*m), &a)?)?)?;
            }
            continue;
        }
        let Some(value) = lerch_sum(w, &int(*m), &a)? else {
            return Ok(None);
        };
        total = a2(&total, &(ex(c) * &w_start * value).get()?)?;
    }
    if polynomial != zero() {
        if unit {
            return Ok(None);
        }
        let Some(p) = poly(&polynomial, k)? else {
            return Ok(None);
        };
        for (degree, c) in terms_of(&p)? {
            let value: Basic = power_sum(w, degree, &int(start))?;
            total = a2(&total, &(ex(c) * &w_start * value).get()?)?;
        }
    }
    if unit && cancel(&simple)? != zero() {
        return Ok(None);
    }
    Ok(Some(total))
}

/// `(p, q)` with `base = p*k + q`, `None` when it is not linear (`_linear`).
fn linear(base: &Basic, k: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if !base.has(k) {
        return Ok(None);
    }
    let p: Basic = derivative(base, k)?;
    if p.has(k) {
        return Ok(None);
    }
    let q: Basic = expand(&s2(base, &m2(&p, k)?)?)?;
    Ok(Some((p, q)))
}

/// `piece` as `sum(c*(k + a)**(-sigma))`, `(c, sigma, a)`, when it is a
/// polynomial in `k` times one power of a linear function of `k` with a
/// non-integral exponent (`(p*k + q)**e = p**e*(k + q/p)**e` for `p > 0`); `None`
/// otherwise (`_lerch_form`).
fn lerch_form(piece: &Basic, k: &Basic) -> PolyResult<Option<Vec<(Basic, Basic, Basic)>>> {
    let mut constant_: Basic = one();
    let mut polynomial: Basic = one();
    let mut powers: Vec<(Basic, Basic)> = Vec::new();
    for factor_ in mul_args(piece) {
        if !factor_.has(k) {
            constant_ = m2(&constant_, &factor_)?;
            continue;
        }
        let (base, e) = if factor_.is_pow() {
            (factor_.args()[0].clone(), factor_.args()[1].clone())
        } else {
            (factor_.clone(), one())
        };
        if e.has(k) {
            return Ok(None);
        }
        let Some((p, q)) = linear(&base, k)? else {
            if int_value(&e).filter(|n| *n >= 0).is_none() || !is_polynomial(&base, k) {
                return Ok(None);
            }
            polynomial = m2(&polynomial, &factor_)?;
            continue;
        };
        if int_value(&e).is_none() && !holds(&gt(&p, &zero())?)? {
            return Ok(None);
        }
        let a: Basic = cancel(&d2(&q, &p)?)?;
        constant_ = m2(&constant_, &p2(&p, &e)?)?;
        match powers.iter_mut().find(|(b, _)| *b == a) {
            Some(entry) => entry.1 = a2(&entry.1, &e)?,
            None => powers.push((a, e)),
        }
    }
    let mut lerch: Vec<(Basic, Basic)> = Vec::new();
    for (a, e) in &powers {
        if int_value(&expand(e)?).is_none() {
            lerch.push((a.clone(), e.clone()));
        }
    }
    let [(a_, e_)] = lerch.as_slice() else {
        return Ok(None);
    };
    for (a, e) in &powers {
        if a != a_ {
            let Some(n) = int_value(&expand(e)?).filter(|n| *n >= 0) else {
                return Ok(None);
            };
            polynomial = m2(&polynomial, &p2(&a2(k, a)?, &int(n))?)?;
        }
    }
    let sigma: Basic = expand(&ng(e_)?)?;
    let u: Basic = fresh("u", &[]);
    let Some(p_u) = poly(&expand(&subs(&polynomial, k, &s2(&u, a_)?)?)?, &u)? else {
        return Ok(None);
    };
    let mut found: Vec<(Basic, Basic, Basic)> = Vec::new();
    for (degree, c) in terms_of(&p_u)? {
        found.push((m2(&constant_, &c)?, s2(&sigma, &int(degree))?, a_.clone()));
    }
    Ok(Some(found))
}

/// `Sum(w**k*term, (k, start, oo))` in closed form with the condition of its
/// convergence for `w = 1` (`|w| <= 1`; for `|w| = 1 != w` the value is Abel's
/// sum, see the module documentation): a rational function of `k` by partial
/// fractions, a polynomial times a power of a linear function with a symbolic
/// exponent by Lerch's transcendent ([`lerch_sum`]); other terms by the summation
/// of [`crate::integrals::series`] when the series is proved to converge. `None`
/// when no closed form is found (`series_sum`).
///
/// For `w = 1` a term `(k + a)**(j - sigma)` requires `re(sigma) > 1 + j` (a
/// sufficient condition when two such terms cancel).
pub fn series_sum(term: &Basic, w: &Basic, k: &Basic, start: i64) -> PolyResult<Option<ConditionalExpr>> {
    if *term == zero() {
        return Ok(Some((zero(), true_())));
    }
    if is_rational_function(term, k) {
        return Ok(rational_series(term, w, k, start)?.map(|value| (value, true_())));
    }
    // the factors exp(alpha*k), c**k of the terms join the ratio
    let mut groups: Vec<(Basic, Vec<Basic>)> = Vec::new();
    let Some(found) = geometric_pieces(term, k)? else {
        return fallback_sum(term, w, k, start);
    };
    for (q, rest) in found {
        let ratio: Basic = expand(&m2(w, &q)?)?;
        let pieces: Vec<Basic> = add_args(&expand_mul(&rest)?);
        match groups.iter_mut().find(|(r, _)| *r == ratio) {
            Some(entry) => entry.1.extend(pieces),
            None => groups.push((ratio, pieces)),
        }
    }
    let mut total: Basic = zero();
    let mut conditions: Vec<Basic> = Vec::new();
    for (ratio, pieces) in groups {
        if ratio != *w && !holds(&ge(&one(), &abs_(&ratio)?)?)? {
            return Ok(None);
        }
        let mut rational_: Vec<Basic> = Vec::new();
        let mut powers: Vec<(Basic, Basic, Basic)> = Vec::new();
        for piece in pieces {
            if is_rational_function(&piece, k) {
                rational_.push(piece);
                continue;
            }
            let Some(form) = lerch_form(&piece, k)? else {
                return fallback_sum(term, w, k, start);
            };
            powers.extend(form);
        }
        if !rational_.is_empty() {
            let Some(value) = rational_series(&add_n(&rational_)?, &ratio, k, start)? else {
                return fallback_sum(term, w, k, start);
            };
            total = a2(&total, &value)?;
        }
        for (c, sigma, a) in powers {
            let shift: Basic = expand(&a2(&a, &int(start))?)?;
            if is_integer_node(&shift) && !yes(&shift, Predicate::positive) {
                return Ok(None);
            }
            let Some(value) = lerch_sum(&ratio, &sigma, &shift)? else {
                return Ok(None);
            };
            total = (ex(total) + (ex(c) * p2(&ratio, &int(start)) * value).get()).get()?;
            if ratio == one() {
                conditions.push(gt(&re(&sigma)?, &one())?);
            }
        }
    }
    Ok(Some((total, and_(&conditions))))
}

/// The additive pieces `q**k*rest` of `term` as `(q, rest)`, the factors
/// `exp(alpha*k + beta)`, `exp(alpha*k + beta)**n` and `c**(alpha*k + beta)` of
/// the numerators and denominators gathered in `q` (the numerators expanded, the
/// denominators kept as products) (`_geometric_pieces`).
fn geometric_pieces(term: &Basic, k: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for summand in add_args(term) {
        let (numerator, denominator) = as_numer_denom(&summand)?;
        let below: Vec<Basic> = mul_args(&denominator);
        for part in add_args(&expand_mul(&numerator)?) {
            let mut q: Basic = one();
            let mut rest: Vec<Basic> = Vec::new();
            let signed = mul_args(&part)
                .into_iter()
                .map(|f| (f, 1_i64))
                .chain(below.iter().map(|f| (f.clone(), -1_i64)));
            for (factor_, sign_) in signed {
                let (base, power) = if factor_.is_pow() && !factor_.args()[1].has(k) {
                    (factor_.args()[0].clone(), factor_.args()[1].clone())
                } else {
                    (factor_.clone(), one())
                };
                let n: Option<i64> = int_value(&power);
                if let (true, Some(n)) = (is_fn(&base, &[Function::Exp]) && base.has(k), n) {
                    let Some((slope, constant_)) = linear(&base.args()[0], k)? else {
                        return Ok(None);
                    };
                    let times: Basic = int(sign_ * n);
                    q = m2(&q, &exp(&m2(&times, &slope)?)?)?;
                    rest.push(exp(&m2(&times, &constant_)?)?);
                } else if factor_.is_pow() && factor_.args()[1].has(k) && !factor_.args()[0].has(k) {
                    let Some((slope, constant_)) = linear(&factor_.args()[1], k)? else {
                        return Ok(None);
                    };
                    q = m2(&q, &p2(&factor_.args()[0], &m2(&int(sign_), &slope)?)?)?;
                    rest.push(p2(&factor_.args()[0], &m2(&int(sign_), &constant_)?)?);
                } else {
                    rest.push(p2(&factor_, &int(sign_))?);
                }
            }
            pieces.push((q, mul_n(&rest)?));
        }
    }
    Ok(Some(pieces))
}

/// Whether `term(k + 1)/term(k)` is a rational function of `k`
/// (`_hypergeometric`).
fn hypergeometric(term: &Basic, k: &Basic) -> PolyResult<bool> {
    let ratio = attempted(|| cancel(&d2(&subs(term, k, &a2(k, &one())?)?, term)?))?;
    Ok(ratio.is_some_and(|r| is_rational_function(&r, k)))
}

/// The summation of [`crate::integrals::series`] for a hypergeometric term, for a
/// series proved convergent (a convergent series has its sum as Abel's sum)
/// (`_fallback_sum`).
fn fallback_sum(term: &Basic, w: &Basic, k: &Basic, start: i64) -> PolyResult<Option<ConditionalExpr>> {
    let summand: Basic = m2(&p2(w, k)?, term)?;
    if !hypergeometric(&summand, k)? {
        return Ok(None);
    }
    let verdict = attempted(|| crate::concrete::convergence::sum_convergence(&summand, k, &[], &int(start.max(1))))?;
    if !verdict.flatten().is_some_and(|v| is_true(&v)) {
        return Ok(None);
    }
    let value = crate::integrals::series::sum_series(&summand, k, start, &[])?;
    Ok(value
        .filter(|v| {
            !has_any(v, &|n| {
                matches!(n.head(), Head::NaN | Head::ComplexInfinity | Head::Infinity)
            })
        })
        .map(|v| (v, true_())))
}

// ---------------------------------------------------------------------
// The expansion

/// The series `Sum(coefficient(k)*ratio**k*y**(exponent + step*k), (k, start,
/// oo))` of a factor written in `y = exp(-c0*x)` (`SeriesPiece`).
#[derive(Debug, Clone)]
pub struct SeriesPiece {
    /// A rational function of the index (a polynomial for the poles, `-1/k` for
    /// a logarithm).
    pub coefficient: Basic,
    /// The ratio `w` of the geometric part, `|w| <= 1`.
    pub ratio: Basic,
    /// The exponent of `y` at `k = 0`.
    pub exponent: i64,
    /// The step of the exponents.
    pub step: i64,
    /// The first index.
    pub start: i64,
    /// Whether the piece comes from a pole at `Y = 1` (Fubini's theorem
    /// justifies it rather than Abel's).
    pub pole: bool,
}

/// An integrand `rest(x)*R(y)`, `y = exp(-rate*x)`, with `R(y)` expanded as
/// `sum(c*y**e for c, e in finite) + sum(pieces)` (`ExponentialSeries`).
#[derive(Debug, Clone)]
pub struct ExponentialSeries {
    /// The factor free of the exponentials of the series.
    pub rest: Basic,
    /// The rate `c0 > 0` of `y = exp(-c0*x)`.
    pub rate: Basic,
    /// The index `k` of the coefficients of the pieces.
    pub index: Basic,
    /// The finitely many exponentials `c*y**e` (`c` may contain `x`, from the
    /// logarithm of a power of `y`).
    pub finite: Vec<(Basic, i64)>,
    /// The series.
    pub pieces: Vec<SeriesPiece>,
    /// The order of the pole of `R` at `y = 1` (`x = 0`).
    pub pole: i64,
}

/// `(finite, pieces, pole)` of an [`ExponentialSeries`].
type Expansion = (Vec<(Basic, i64)>, Vec<SeriesPiece>, i64);

/// `f` with the hyperbolic functions of `x` and the powers `b**(c*x)` written
/// with `exp` (`_exponential_form`).
fn exponential_form(f: &Basic, x: &Basic) -> R {
    const HYPERBOLIC: [Function; 6] = [
        Function::Sinh,
        Function::Cosh,
        Function::Tanh,
        Function::Coth,
        Function::Sech,
        Function::Csch,
    ];
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(f, &|n| is_fn(n, &HYPERBOLIC) && n.has(x)) {
        let written: Basic = as_exponentials(&node)?;
        rule.push((node, written));
    }
    for node in atoms_where(f, &|n| n.is_pow() && n.args()[1].has(x) && !n.args()[0].has(x)) {
        let written: Basic = exp(&m2(&node.args()[1], &log(&node.args()[0])?)?)?;
        rule.push((node, written));
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    evaluated(f, &rule)
}

/// `e.xreplace(rule)` with the rebuilt nodes evaluated (`_evaluated`).
fn evaluated(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// `e.rewrite(Exp)`.
pub(super) fn as_exponentials(e: &Basic) -> R {
    crate::core::rewriting::rewrite(e, &[], "exp", &crate::core::rewriting::RewriteHints::default())
}

/// `(c, d)` with the argument `c*x + d` of an exponential (`_linear_rate`).
fn linear_rate(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let argument: &Basic = &e.args()[0];
    let c: Basic = derivative(argument, x)?;
    if c.has(x) || c == zero() {
        return Ok(None);
    }
    let d: Basic = expand(&s2(argument, &m2(&c, x)?)?)?;
    if d.has(x) {
        return Ok(None);
    }
    Ok(Some((c, d)))
}

/// An exponential, its rate `c`, its constant `d` and the ratio of its rate to
/// that of the first of its class.
type Member = (Basic, Basic, Basic, Rat);

/// The exponentials grouped by rates which are rational multiples of one another,
/// with the ratio to the first of the class (`_classes`).
fn classes(exponentials: &[(Basic, Basic, Basic)]) -> PolyResult<Vec<Vec<Member>>> {
    let mut found: Vec<Vec<Member>> = Vec::new();
    'nodes: for (node, c, d) in exponentials {
        for members in found.iter_mut() {
            if let Some(ratio) = rat_of(&cancel(&d2(c, &members[0].1)?)?) {
                members.push((node.clone(), c.clone(), d.clone(), ratio));
                continue 'nodes;
            }
        }
        found.push(vec![(node.clone(), c.clone(), d.clone(), Rat::ONE)]);
    }
    Ok(found)
}

fn radsimp(e: &Basic) -> R {
    crate::simplify::radsimp::radsimp(e, true, 4)
}

/// `R(y)` (rational) as finitely many powers of `y` and series
/// (`_rational_expansion`).
fn rational_expansion(r_: &Basic, y: &Basic, k: &Basic) -> PolyResult<Option<Expansion>> {
    let (numerator, denominator) = as_numer_denom(&cancel(r_)?)?;
    let (Some(p_num), Some(p_den)) = (poly(&numerator, y)?, poly(&denominator, y)?) else {
        return Ok(None);
    };
    if p_num.is_zero() {
        return Ok(None);
    }
    let num_terms: Vec<(i64, Basic)> = terms_of(&p_num)?;
    let den_terms: Vec<(i64, Basic)> = terms_of(&p_den)?;
    let low_num: i64 = num_terms.iter().map(|t| t.0).min().unwrap_or(0);
    let low_den: i64 = den_terms.iter().map(|t| t.0).min().unwrap_or(0);
    let mut step: i128 = 0;
    for (degree, _) in &den_terms {
        step = gcd_i128(step, i128::from(degree - low_den));
    }
    let step: i64 = step as i64;
    if step == 0 {
        return Ok(None);
    }
    let v: i64 = low_num - low_den;
    let big_y: Basic = fresh("Y", &[]);
    let mut d_terms: Vec<Basic> = Vec::new();
    for (degree, c) in &den_terms {
        d_terms.push(m2(c, &p2(&big_y, &int((degree - low_den) / step))?)?);
    }
    let Some(p_d) = poly(&add_n(&d_terms)?, &big_y)? else {
        return Ok(None);
    };
    let Some(found) = all_roots(&p_d, &big_y)? else {
        return Ok(None);
    };
    for (p, _) in &found {
        if *p == zero() || !holds(&ge(&abs_(p)?, &one())?)? {
            return Ok(None);
        }
    }
    let pole: i64 = found.iter().find(|(p, _)| *p == one()).map_or(0, |(_, m)| *m);
    let mut residues: BTreeMap<i64, Basic> = BTreeMap::new();
    for (degree, c) in &num_terms {
        let shifted_: i64 = degree - low_num;
        let term: Basic = m2(c, &p2(&big_y, &int(shifted_ / step))?)?;
        let entry: &mut Basic = residues.entry(shifted_ % step).or_insert_with(zero);
        *entry = a2(entry, &term)?;
    }
    let mut finite: Vec<(Basic, i64)> = Vec::new();
    let mut pieces: Vec<SeriesPiece> = Vec::new();
    let leading: Basic = p_d.LC()?;
    for (r, n_) in &residues {
        let Some(p_n) = poly(n_, &big_y)? else {
            return Ok(None);
        };
        let Some((quotient, remainder)) = divided(&p_n, &p_d)? else {
            return Ok(None);
        };
        for (degree, c) in terms_of(&quotient)? {
            finite.push((c, v + r + step * degree));
        }
        let rest: Basic = remainder.as_expr()?;
        if rest == zero() {
            continue;
        }
        for (p, m) in &found {
            let g: Basic = d2(&rest, &other_factors(&leading, &big_y, &found, p)?)?;
            let mut coefficient: Basic = zero();
            for i in 1..=*m {
                let order: i64 = m - i;
                let slope: Basic = differentiated(&g, &big_y, order)?;
                let a: Basic = cancel(&d2(&subs(&slope, &big_y, p)?, &factorial(order)?)?)?;
                if a == zero() {
                    continue;
                }
                // A/(Y - p)**i = A*(-p)**(-i)*(1 - Y/p)**(-i)
                let mut rising: Vec<Basic> = Vec::new();
                for j in 1..i {
                    rising.push(a2(k, &int(j))?);
                }
                let binomial_: Basic = d2(&mul_n(&rising)?, &factorial(i - 1)?)?;
                let term: E = ex(a) * p2(&ng(p)?, &int(-i)) * binomial_;
                coefficient = a2(&coefficient, &term.get()?)?;
            }
            let coefficient: Basic = expand(&radsimp(&coefficient)?)?;
            if coefficient != zero() {
                pieces.push(SeriesPiece {
                    coefficient,
                    ratio: expand(&radsimp(&d2(&one(), p)?)?)?,
                    exponent: v + r,
                    step,
                    start: 0,
                    pole: *p == one(),
                });
            }
        }
    }
    // (a polynomial without a term: the zero quotient)
    finite.retain(|(c, _)| *c != zero());
    Ok(Some((finite, pieces, pole)))
}

/// `(c, n)` with `e = c*y**n` (`_monomial`).
fn monomial(e: &Basic, y: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let (c, n) = crate::solvers::solvers::as_coeff_exponent(&cancel(e)?, y)?;
    Ok(int_value(&n).filter(|_| !c.has(y)).map(|m| (c, m)))
}

/// `c*y**e*log(kappa*y**a*(1 - w*y**n))` and `c*y**e*polylog(m, w*y**n)` as series
/// (`|w| <= 1`, `kappa > 0`) (`_logarithmic_expansion`).
fn logarithmic_expansion(r_: &Basic, y: &Basic, rate: &Basic, x: &Basic, k: &Basic) -> PolyResult<Option<Expansion>> {
    let special: Vec<Basic> = mul_args(r_)
        .into_iter()
        .filter(|f| f.has(y) && is_fn(f, &[Function::Log, Function::PolyLog]))
        .collect();
    let [node] = special.as_slice() else {
        return Ok(None);
    };
    let Some((c, e)) = monomial(&d2(r_, node)?, y)? else {
        return Ok(None);
    };
    if is_fn(node, &[Function::PolyLog]) {
        let order: Option<i64> = int_value(&node.args()[0]).filter(|o| *o >= 1);
        let inner = monomial(&node.args()[1], y)?.filter(|m| m.1 > 0);
        let (Some(order), Some((w, n))) = (order, inner) else {
            return Ok(None);
        };
        if !holds(&ge(&one(), &abs_(&w)?)?)? {
            return Ok(None);
        }
        let piece = SeriesPiece {
            coefficient: m2(&c, &p2(k, &int(-order))?)?,
            ratio: w,
            exponent: e,
            step: n,
            start: 1,
            pole: false,
        };
        return Ok(Some((Vec::new(), vec![piece], 0)));
    }
    let (numerator, denominator) = as_numer_denom(&cancel(&node.args()[0])?)?;
    let Some(below) = monomial(&denominator, y)? else {
        return Ok(None);
    };
    let Some(p_log) = poly(&numerator, y)? else {
        return Ok(None);
    };
    let terms: Vec<(i64, Basic)> = terms_of(&p_log)?;
    let [(high, beta), (low, alpha)] = terms.as_slice() else {
        return Ok(None);
    };
    let kappa: Basic = cancel(&d2(alpha, &below.0)?)?;
    let w: Basic = cancel(&d2(&ng(beta)?, alpha)?)?;
    let a: i64 = low - below.1;
    if !holds(&gt(&kappa, &zero())?)? || !holds(&ge(&one(), &abs_(&w)?)?)? {
        return Ok(None);
    }
    let mut finite: Vec<(Basic, i64)> = Vec::new();
    if kappa != one() {
        finite.push((m2(&c, &log(&kappa)?)?, e));
    }
    if a != 0 {
        // log(y**a) = -a*rate*x on the positive axis
        finite.push(((-ex(&c) * a * rate * x).get()?, e));
    }
    let piece = SeriesPiece {
        coefficient: d2(&ng(&c)?, k)?,
        ratio: w,
        exponent: e,
        step: high - low,
        start: 1,
        pole: false,
    };
    Ok(Some((finite, vec![piece], 0)))
}

/// `(h, R)` with `f = h(x)*R(y)` (`_separated`).
fn separated(f: &Basic, y: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let mut h_factors: Vec<Basic> = Vec::new();
    let mut r_factors: Vec<Basic> = Vec::new();
    for factor_ in mul_args(f) {
        if !factor_.has(y) {
            h_factors.push(factor_);
        } else if !factor_.has(x) {
            r_factors.push(factor_);
        } else {
            return Ok(None);
        }
    }
    Ok(Some((mul_n(&h_factors)?, mul_n(&r_factors)?)))
}

/// The factor of `f` which is a function of the exponentials of one class of
/// commensurable rates, expanded as a series of exponentials on `(0, oo)` (see
/// the module documentation); `None` when there is none or it has no convergent
/// expansion there (`exponential_series`).
pub fn exponential_series(f: &Basic, x: &Basic) -> PolyResult<Option<ExponentialSeries>> {
    let e: Basic = exponential_form(f, x)?;
    let mut exponentials: Vec<(Basic, Basic, Basic)> = Vec::new();
    for node in atoms_where(&e, &|n| is_fn(n, &[Function::Exp]) && n.has(x)) {
        if let Some((c, d)) = linear_rate(&node, x)? {
            exponentials.push((node, c, d));
        }
    }
    exponentials.sort_by_cached_key(|t| t.0.to_string());
    for members in classes(&exponentials)? {
        if let Some(expansion) = class_expansion(&e, x, &members)? {
            return Ok(Some(expansion));
        }
    }
    Ok(None)
}

/// `_class_expansion`.
fn class_expansion(e: &Basic, x: &Basic, members: &[Member]) -> PolyResult<Option<ExponentialSeries>> {
    let reference: &Basic = &members[0].1;
    if !yes(reference, Predicate::real) {
        return Ok(None);
    }
    let sign_: i64 = if holds(&gt(reference, &zero())?)? {
        1
    } else if holds(&gt(&zero(), reference)?)? {
        -1
    } else {
        return Ok(None);
    };
    let mut numerators = crate::numbers::int(0);
    let mut denominators = crate::numbers::int(1);
    for (_, _, _, ratio) in members {
        numerators = crate::numbers::gcd(&numerators, &numer(ratio));
        denominators = crate::numbers::lcm(&denominators, &denom(ratio));
    }
    let unit: Rat = crate::numbers::rat_from_parts(numerators, denominators);
    let rate: Basic = cancel(&(ex(sign_) * reference * rational_node(&unit)).get()?)?;
    let y: Basic = fresh("y", &[(Predicate::positive, true)]);
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (node, _, d, ratio) in members {
        // y**(-n), n = ratio/unit*sign an integer
        let n: Basic = rational_node(&(ratio.clone() / unit.clone()))?;
        let power: Basic = p2(&y, &m2(&int(-sign_), &n)?)?;
        rule.push((node.clone(), m2(&exp(d)?, &power)?));
    }
    let Some((h, r_)) = separated(&evaluated(e, &rule)?, &y, x)? else {
        return Ok(None);
    };
    let k: Basic = fresh("k", &[(Predicate::integer, true), (Predicate::nonnegative, true)]);
    let expansion: Option<Expansion> = if is_rational_function(&r_, &y) {
        rational_expansion(&r_, &y, &k)?
    } else {
        logarithmic_expansion(&r_, &y, &rate, x, &k)?
    };
    let Some((finite, pieces, pole)) = expansion.filter(|found| !found.1.is_empty()) else {
        return Ok(None);
    };
    Ok(Some(ExponentialSeries {
        rest: h,
        rate,
        index: k,
        finite,
        pieces,
        pole,
    }))
}

// ---------------------------------------------------------------------
// The rest of the integrand and the termwise integrals

/// `_real_polynomial`.
fn real_polynomial(e: &Basic, x: &Basic) -> PolyResult<bool> {
    if !is_polynomial(e, x) {
        return Ok(false);
    }
    let Some(p) = poly(e, x)? else { return Ok(false) };
    Ok(p.coeffs()?.iter().all(|c| yes(c, Predicate::real)))
}

/// Whether the functions of `h` have polynomial arguments with real coefficients
/// and its powers positive polynomial bases: `h` behaves as a power of `x` (times
/// logarithms) at 0, and its integrals against `exp(-mu*x)`, `mu > 0`, converge
/// absolutely where they converge (`_regular`).
fn regular(h: &Basic, x: &Basic) -> PolyResult<bool> {
    for node in h.preorder() {
        if !crate::core::expr::is_expr(&node) || !node.has(x) || node == *x || node.is_add() || node.is_mul() {
            continue;
        }
        if node.is_pow() {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            if exponent.has(x) {
                return Ok(false);
            }
            if base == x {
                continue;
            }
            let t: Basic = fresh("t", &[(Predicate::positive, true)]);
            if !real_polynomial(base, x)? || !holds(&gt(&subs(base, x, &t)?, &zero())?)? {
                return Ok(false);
            }
            continue;
        }
        for argument in node.args() {
            if crate::core::expr::is_expr(argument) && argument.has(x) && !real_polynomial(argument, x)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether `h` has an exponential linear in `x`.
fn has_linear_exponential(h: &Basic, x: &Basic) -> PolyResult<bool> {
    for node in atoms_where(h, &|n| is_fn(n, &[Function::Exp])) {
        if linear_rate(&node, x)?.is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `h` as `sum(exp(beta*x)*h_i)`, `(beta, h_i)`, with real rates `beta` and
/// regular `h_i` free of exponentials linear in `x` (`_rest_pieces`).
fn rest_pieces(h: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let terms: Vec<Basic> = if has_linear_exponential(h, x)? {
        add_args(&expand_mul(h)?)
    } else {
        vec![h.clone()]
    };
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for term in terms {
        let mut beta: Basic = zero();
        let mut rest: Vec<Basic> = Vec::new();
        for factor_ in mul_args(&term) {
            let found = if is_fn(&factor_, &[Function::Exp]) {
                linear_rate(&factor_, x)?
            } else {
                None
            };
            match found {
                Some((c, d)) => {
                    beta = a2(&beta, &c)?;
                    rest.push(exp(&d)?);
                }
                None => rest.push(factor_),
            }
        }
        let h_i: Basic = mul_n(&rest)?;
        let beta: Basic = expand(&beta)?;
        if !yes(&beta, Predicate::real) || has_linear_exponential(&h_i, x)? {
            return Ok(None);
        }
        match pieces.iter_mut().find(|(b, _)| *b == beta) {
            Some(entry) => entry.1 = a2(&entry.1, &h_i)?,
            None => pieces.push((beta, h_i)),
        }
    }
    pieces.retain(|(_, h_i)| *h_i != zero());
    for (_, h_i) in &pieces {
        if !regular(h_i, x)? {
            return Ok(None);
        }
    }
    Ok(Some(pieces))
}

/// The condition `condition(mu)` for every `mu >= lowest`: itself when it does not
/// depend on `mu`, true when `ask` proves it, `None` otherwise
/// (`_for_all_rates`).
fn for_all_rates(condition: &Basic, mu: &Basic, lowest: &Basic, assumptions: &[Basic]) -> OptR {
    if !condition.has(mu) {
        return Ok(Some(condition.clone()));
    }
    let t: Basic = fresh("t", &[(Predicate::nonnegative, true)]);
    let shifted_: Basic = subs(condition, mu, &a2(lowest, &t)?)?;
    if is_true(&shifted_) || asked(&shifted_, assumptions)? {
        return Ok(Some(true_()));
    }
    Ok(None)
}

/// The exponent of the leading term `c*x**rho` of `h` at 0 (the logarithms in `c`
/// aside); the step functions `Heaviside(g(x))` with `g(0) != 0` are constant near
/// 0, `oo` when one is 0 there (`_leading_exponent`).
fn leading_exponent(h: &Basic, x: &Basic) -> OptR {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(h, &|n| is_fn(n, &[Function::Heaviside])) {
        let near: Basic = heaviside(&subs(&node.args()[0], x, &zero())?)?;
        if near != zero() && near != one() {
            return Ok(None);
        }
        rule.push((node, near));
    }
    let near_zero: Basic = if rule.is_empty() {
        h.clone()
    } else {
        evaluated(h, &rule)?
    };
    if near_zero == zero() {
        return Ok(Some(oo()));
    }
    let found = attempted(|| crate::core::series::leadterm(&near_zero, x, None, &one()))?;
    Ok(found.map(|(_, exponent)| exponent).filter(|e| !e.has(x)))
}

/// `_integrate_series`.
fn integrate_series(expansion: &ExponentialSeries, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let (h, c0, k) = (&expansion.rest, &expansion.rate, &expansion.index);
    let Some(rests) = rest_pieces(h, x)? else {
        return Ok(None);
    };
    let decaying = |exponent: i64| -> PolyResult<bool> {
        for (beta, _) in &rests {
            if !holds(&gt(&(ex(c0) * exponent - beta).get()?, &zero())?)? {
                return Ok(false);
            }
        }
        Ok(true)
    };
    // the exponentials of non-positive exponents (rates of the Laplace
    // transforms not known to be positive) are integrated one by one
    let mut finite: Vec<(Basic, i64)> = expansion.finite.clone();
    let mut pieces: Vec<SeriesPiece> = Vec::new();
    for piece in &expansion.pieces {
        let mut start: i64 = piece.start;
        loop {
            let exponent: i64 = piece.exponent + piece.step * start;
            if exponent > 0 || decaying(exponent)? {
                break;
            }
            let value: Basic = subs(&piece.coefficient, k, &int(start))?;
            finite.push((cancel(&m2(&value, &p2(&piece.ratio, &int(start))?)?)?, exponent));
            start += 1;
        }
        pieces.push(SeriesPiece { start, ..piece.clone() });
    }
    let mut conditions: Vec<Basic> = Vec::new();
    let mut total: Basic = zero();
    for (coefficient, exponent) in &finite {
        if *coefficient == zero() {
            continue;
        }
        let decay: Basic = exp(&(ex(-exponent) * c0 * x).get()?)?;
        let integrand: Basic = (ex(coefficient) * decay * h).get()?;
        let Some((value, condition)) = meijerint_definite(&integrand, x, &zero(), &oo())? else {
            return Ok(None);
        };
        total = a2(&total, &value)?;
        conditions.push(condition);
    }
    let Some(lowest) = pieces.iter().map(|p| p.exponent + p.step * p.start).min() else {
        return Ok(None);
    };
    let mu: Basic = fresh("mu", &[(Predicate::positive, true)]);
    let mut transforms: Vec<(Basic, Basic)> = Vec::new();
    let mut assumptions: Vec<Basic> = Vec::new();
    for (beta, h_i) in &rests {
        // Integral(exp(-mu*x)*h, (x, 0, oo)) by the G-function method (`_laplace`)
        let weighted: Basic = m2(&exp(&m2(&ng(&mu)?, x)?)?, h_i)?;
        let Some((value, condition)) = meijerint_definite(&weighted, x, &zero(), &oo())? else {
            return Ok(None);
        };
        let smallest: Basic = expand(&(ex(c0) * lowest - beta).get()?)?;
        let positive_: Basic = gt(&smallest, &zero())?;
        if !holds(&positive_)? {
            conditions.push(positive_.clone());
            assumptions.push(positive_.clone());
        }
        let mut given: Vec<Basic> = assumptions.clone();
        given.push(positive_);
        let Some(every) = for_all_rates(&condition, &mu, &smallest, &given)? else {
            return Ok(None);
        };
        conditions.push(every);
        transforms.push((beta.clone(), value));
    }
    if expansion.pole > 0 {
        let Some(rho) = leading_exponent(h, x)? else {
            return Ok(None);
        };
        conditions.push(gt(&re(&rho)?, &int(expansion.pole - 1))?);
    }
    for piece in &pieces {
        let rate: Basic = (ex(c0) * (ex(piece.exponent) + (ex(piece.step) * k).get()).get()).get()?;
        let mut values: Vec<Basic> = Vec::new();
        for (beta, value) in &transforms {
            values.push(subs(value, &mu, &expand(&s2(&rate, beta)?)?)?);
        }
        let term: Basic = m2(&piece.coefficient, &add_n(&values)?)?;
        let Some((value, condition)) = series_sum(&term, &piece.ratio, k, piece.start)? else {
            return Ok(None);
        };
        total = a2(&total, &value)?;
        conditions.push(condition);
    }
    let condition: Basic = simplified(&conditions)?;
    if is_false(&condition) {
        return Ok(None);
    }
    Ok(Some((tidy(&total)?, condition)))
}

/// The conjunction of `conditions` without the duplicates and the conditions
/// which the others imply (`_simplified`).
fn simplified(conditions: &[Basic]) -> R {
    let mut parts: Vec<Basic> = Vec::new();
    for condition in conditions {
        for part in conjuncts(condition) {
            if !is_true(&part) && !parts.contains(&part) {
                parts.push(part);
            }
        }
    }
    if parts.iter().any(is_false) {
        return Ok(false_());
    }
    let mut kept: Vec<Basic> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let mut others: Vec<Basic> = kept.clone();
        others.extend_from_slice(&parts[i + 1..]);
        if !others.is_empty() && attempted(|| asked(part, &others))? == Some(true) {
            continue;
        }
        kept.push(part.clone());
    }
    Ok(and_(&kept))
}

// ---------------------------------------------------------------------
// Simplification of the values

/// The `c` with `F(z + shift) = F(z) + c` for `F` the digamma function (`m = 1`)
/// or `zeta(m, .)` ([DLMF] 5.5.2, 25.11.3) (the second value of `_shifted`).
fn shift_correction(m: i64, z: &Basic, shift: i64) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    let places: Vec<i64> = if shift >= 0 {
        (0..shift).collect()
    } else {
        (1..=-shift).map(|j| -j).collect()
    };
    for j in places {
        terms.push(p2(&a2(z, &int(j))?, &int(-m))?);
    }
    let total: Basic = add_n(&terms)?;
    if (m == 1) == (shift >= 0) {
        Ok(total)
    } else {
        ng(&total)
    }
}

fn cot(a: &Basic) -> R {
    f1(Function::Cot, a)
}

/// Pairs `c*polygamma(0, z) - c*polygamma(0, 1 - z + n)` written with
/// `-c*pi*cot(pi*z)` and `c*zeta(m, z) + (-1)**m*c*zeta(m, 1 - z + n)` with
/// `(-1)**(m - 1)*c*pi/(m - 1)!*d**(m-1)/dz**(m-1) cot(pi*z)`, the integer shifts
/// `n` by the recurrences ([DLMF] 5.5.2, 5.5.4, 25.11.3, 25.11.12 with the
/// derivatives of 5.15.6) (`_reflection_pairs`).
fn reflection_pairs(value: &Basic) -> R {
    let terms: Vec<Basic> = add_args(&expand(value)?);
    // (index, coefficient, order m, argument)
    let mut found: Vec<(usize, Basic, i64, Basic)> = Vec::new();
    for (i, term) in terms.iter().enumerate() {
        let nodes: Vec<Basic> = mul_args(term)
            .into_iter()
            .filter(|f| is_fn(f, &[Function::PolyGamma, Function::Zeta]))
            .collect();
        let [node] = nodes.as_slice() else { continue };
        if node.args().len() != 2 {
            continue;
        }
        let Some(order) = int_value(&node.args()[0]) else {
            continue;
        };
        let m: i64 = if is_fn(node, &[Function::PolyGamma]) {
            if order != 0 {
                continue;
            }
            1
        } else {
            if order < 2 {
                continue;
            }
            order
        };
        found.push((i, cancel(&d2(term, node)?)?, m, node.args()[1].clone()));
    }
    let mut used: Vec<usize> = Vec::new();
    let mut extra: Vec<Basic> = Vec::new();
    let zv: Basic = fresh("z", &[]);
    for (at, (i, c1, m1, z1)) in found.iter().enumerate() {
        for (j, c2, m2_, z2) in &found[at + 1..] {
            if used.contains(i) || used.contains(j) || m1 != m2_ {
                continue;
            }
            let Some(total) = int_value(&expand(&a2(z1, z2)?)?).filter(|t| (t - 1).abs() <= 8) else {
                continue;
            };
            let opposite: bool = *m1 == 1 || m1 % 2 != 0;
            let balance: Basic = if opposite { a2(c2, c1)? } else { s2(c2, c1)? };
            if cancel(&balance)? != zero() {
                continue;
            }
            // F(z2) = F(1 - z1) + correction
            let correction: Basic = shift_correction(*m1, &expand(&s2(&one(), z1)?)?, total - 1)?;
            let shift_term: Basic = m2(c2, &correction)?;
            if *m1 == 1 {
                let reflected: E = -ex(c1) * pi() * cot(&m2(&pi(), z1)?);
                extra.push((reflected + shift_term).get()?);
            } else {
                let slope: Basic = differentiated(&cot(&m2(&pi(), &zv)?)?, &zv, m1 - 1)?;
                let head: E = ex(-1).pow(m1 - 1) * c1 * pi() / factorial(m1 - 1);
                extra.push((head * subs(&slope, &zv, z1) + shift_term).get()?);
            }
            used.push(*i);
            used.push(*j);
        }
    }
    if used.is_empty() {
        return Ok(value.clone());
    }
    remaining(&terms, &used, extra)
}

/// The sum of the terms whose index is not in `used` and of `extra`.
fn remaining(terms: &[Basic], used: &[usize], extra: Vec<Basic>) -> R {
    let mut all: Vec<Basic> = terms
        .iter()
        .enumerate()
        .filter(|(i, _)| !used.contains(i))
        .map(|(_, t)| t.clone())
        .collect();
    all.extend(extra);
    add_n(&all)
}

/// `c*tan(A) + c*cot(A)` as `2*c/sin(2*A)` and `c*cot(A) - c*tan(A)` as
/// `2*c*cot(2*A)`; `c*coth(A) - c*tanh(A)` as `2*c/sinh(2*A)` and `c*tanh(A) +
/// c*coth(A)` as `2*c*coth(2*A)` (the reflected digamma pairs of two conjugate
/// arguments) (`_cofunction_pairs`).
fn cofunction_pairs(value: &Basic) -> R {
    const COFUNCTIONS: [(Function, Function, Function, bool); 2] = [
        (Function::Tan, Function::Cot, Function::Sin, true),
        (Function::Tanh, Function::Coth, Function::Sinh, false),
    ];
    let mut terms: Vec<Basic> = add_args(value);
    for (first, second, reciprocal, trigonometric) in COFUNCTIONS {
        let mut found: Vec<(usize, Basic, bool, Basic)> = Vec::new();
        for (i, term) in terms.iter().enumerate() {
            let nodes: Vec<Basic> = mul_args(term)
                .into_iter()
                .filter(|f| is_fn(f, &[first, second]))
                .collect();
            if let [node] = nodes.as_slice() {
                let coefficient: Basic = cancel(&d2(term, node)?)?;
                found.push((i, coefficient, is_fn(node, &[first]), node.args()[0].clone()));
            }
        }
        let mut used: Vec<usize> = Vec::new();
        let mut extra: Vec<Basic> = Vec::new();
        for (at, (i, c1, t1, a1)) in found.iter().enumerate() {
            for (j, c2, t2, a2_) in &found[at + 1..] {
                if used.contains(i) || used.contains(j) || t1 == t2 || expand(&s2(a1, a2_)?)? != zero() {
                    continue;
                }
                // c_t*tan + c_c*cot (tanh, coth)
                let (c_t, c_c) = if *t1 { (c1, c2) } else { (c2, c1) };
                let twice: Basic = m2(&int(2), a1)?;
                // tan + cot = 2/sin(2A), tanh + coth = 2*coth(2A),
                // cot - tan = 2*cot(2A), coth - tanh = 2/sinh(2A)
                let by_reciprocal: bool = if cancel(&s2(c_t, c_c)?)? == zero() {
                    trigonometric
                } else if cancel(&a2(c_t, c_c)?)? == zero() {
                    !trigonometric
                } else {
                    continue;
                };
                let head: E = ex(2) * c_c;
                extra.push(if by_reciprocal {
                    (head / f1(reciprocal, &twice)).get()?
                } else {
                    (head * f1(second, &twice)).get()?
                });
                used.push(*i);
                used.push(*j);
            }
        }
        if !used.is_empty() {
            let mut kept: Vec<Basic> = terms
                .iter()
                .enumerate()
                .filter(|(i, _)| !used.contains(i))
                .map(|(_, t)| t.clone())
                .collect();
            kept.extend(add_args(&add_n(&extra)?));
            terms = kept;
        }
    }
    add_n(&terms)
}

/// The reflected pairs of digamma and Hurwitz zeta values; the imaginary unit of
/// the trigonometric functions of complex arguments which they give expanded away
/// when the parameters are real (`_tidy`).
fn tidy(value: &Basic) -> R {
    let mut tidied: Basic = powsimp(&expand(&reflection_pairs(&expand(value)?)?)?)?;
    let i: Basic = imag();
    if tidied.has(&i) && tidied.free_symbols().iter().all(|s| yes(s, Predicate::real)) {
        let complex_only: Hints = Hints {
            complex: true,
            ..hints(false, false)
        };
        let real = attempted(|| expand_with(&tidied, true, complex_only))?;
        if let Some(real) = real.filter(|r| !r.has(&i) && !has_heads(r, &[Function::Re, Function::Im])) {
            tidied = real;
        }
    }
    cofunction_pairs(&tidied)
}

// ---------------------------------------------------------------------
// The integrals

/// The integral of `f` over `(0, oo)` by the expansion of a factor as a series of
/// exponentials and the termwise integration by the G-function method (see the
/// module documentation), with the condition under which it holds; `None` when `f`
/// has no such factor or a step fails (`meijerint_series`).
pub fn meijerint_series(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let t: Basic = fresh("x", &[(Predicate::positive, true)]);
    let e: Basic = subs(f, x, &t)?;
    if let Some(expansion) = attempted(|| exponential_series(&e, &t))?.flatten() {
        return integrate_series(&expansion, &t);
    }
    if e.is_add() {
        return by_linearity(&e, &t);
    }
    Ok(None)
}

/// `_by_linearity`.
fn by_linearity(e: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let mut values: Vec<Basic> = Vec::new();
    let mut conditions: Vec<Basic> = Vec::new();
    let mut expanded: bool = false;
    for term in e.args() {
        let found: Option<ConditionalExpr> = match exponential_series(term, x)? {
            Some(expansion) => {
                expanded = true;
                integrate_series(&expansion, x)?
            }
            None => meijerint_definite(term, x, &zero(), &oo())?,
        };
        let Some((value, condition)) = found else {
            return Ok(None);
        };
        values.push(value);
        conditions.push(condition);
    }
    if !expanded {
        return Ok(None);
    }
    Ok(Some((tidy(&add_n(&values)?)?, simplified(&conditions)?)))
}

/// The Mellin transform `Integral(x**(s - 1)*f, (x, 0, oo))` of a factor which is a
/// series of exponentials ([`meijerint_series`]), with the condition on `s` (and
/// the parameters) under which it holds: the transforms with zeta factors of
/// [DLMF] 25.5.1, 25.5.2 and 25.11.25 (`zeta_mellin_transform`).
pub fn zeta_mellin_transform(f: &Basic, x: &Basic, s: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let power: Basic = p2(x, &s2(s, &one())?)?;
    meijerint_series(&m2(&power, f)?, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomials() {
        assert_eq!(
            (0..=4).map(|j| binomial(4, j)).collect::<Vec<i64>>(),
            vec![1, 4, 6, 4, 1]
        );
    }

    #[test]
    fn beta_and_lerch_values() {
        assert_eq!(dirichlet_beta_value(&int(1)).unwrap(), d2(&pi(), &int(4)).unwrap());
        let cube: Basic = d2(&p2(&pi(), &int(3)).unwrap(), &int(32)).unwrap();
        assert_eq!(dirichlet_beta_value(&int(3)).unwrap(), cube);
        assert_eq!(lerch_sum(&one(), &one(), &one()).unwrap(), None);
        assert_eq!(
            lerch_sum(&int(-1), &one(), &one()).unwrap(),
            Some(log(&int(2)).unwrap())
        );
    }
}
