//! Port of `sympy_extras/integrals/holonomic_constants.py`: the particular
//! solution of the differential equation of a parametric integral, its
//! constants fixed by what is known of the integral at the points of the
//! parameter where it is computed, and at the ends of the intervals on which
//! the equation holds.
//!
//! Creative telescoping (`telescoping`, `reduction`, `dfinite`) gives a linear
//! differential equation `sum_k a_k(t) I^(k)(t) = r(t)` for `I(t) =
//! Integral(F(x, t), (x, a, b))`, whose general solution `y_0 + sum_j C_j y_j`
//! the linear ODE solvers give. Off the real roots of the leading coefficient
//! `a_J` (and the poles of `r`) the solutions are analytic, and the integral is
//! one of them on each interval between those *singular points*: the constants
//! are fixed separately on each interval, the integral may be a different
//! solution on each (`Integral(besselj(0, t*x)*sin(x)/x, (x, 0, oo))` is `pi/2`
//! for `t < 1` and `asin(1/t)` for `t > 1`). On an interval `(l, h)` the
//! constants come from linear conditions:
//!
//! * **values at an ordinary point** `t0` inside: `I^(k)(t0)` is the integral
//!   of `d^k F/dt^k` at `t0` (differentiation under the integral sign), computed
//!   by [`crate::integrals::definite::definite_integral`]; one condition per
//!   value, the values of several points mixed when the derivatives at one are
//!   not computed;
//! * **the behaviour at an end** `e` of the interval (a singular point, `0`,
//!   `oo`, `-oo`), by Lebesgue's dominated convergence theorem: when `|F(x, t)|
//!   <= G(x)` with `G` integrable for `t` near `e` the integral is bounded
//!   there, and when moreover `F` tends to `F_e(x)` pointwise its limit is the
//!   integral of `F_e` ([Rudin], 1.34). The dominating function is found factor
//!   by factor ([`end_behaviour`]): `cos`, `sin` and `J_nu` (`nu >= 0`) of real
//!   arguments are bounded by `1`, a factor continuous on the compact `[a, b] x
//!   [e, e +- delta]` is bounded, a factor `exp(t**k*g(x))` with `t**k*g <= 0` on
//!   the range is bounded by `1`, and at `t -> oo` or `-oo` such a factor with
//!   `re(g) < 0` decreases to `0` (monotone domination by its value at a point of
//!   the interval); the factors free of `t` must be absolutely integrable (of one
//!   sign on the range, with a finite integral).
//!
//! The conditions are read off the basis by *asymptotic elimination*: with `I =
//! sum_k lambda_k g_k` (`g_k` the solutions, `lambda_k` linear forms in the
//! constants, `lambda_0 = 1` for the particular solution), the limits of the
//! `g_k` at `e` are taken; if some are infinite, one of them, `g_m`, which
//! dominates the others (the limits of `g_k/g_m` finite, `r_k`) is eliminated: `I
//! = (lambda_m + sum_k r_k lambda_k) g_m + sum_k lambda_k (g_k - r_k g_m)` with the
//! second sum `o(g_m)`, so that a bounded `I` forces `lambda_m + sum_k r_k lambda_k
//! = 0`. When the remaining `g_k` have finite limits `l_k`, the limit of the
//! integral gives `sum_k lambda_k l_k = I(e)`. A limit which does not exist (an
//! oscillation) or is not computed stops the elimination at that end.
//!
//! The conditions are collected until they fix every constant (a linear system of
//! full rank, consistent): the ends of the interval first (they give the simplest
//! constants: `elliptic_e(t**2)` rather than a combination of complete elliptic
//! integrals at `t = 1/2` and `t = 2`), then the ordinary points `0, 1, 2, 1/2, 3,
//! ...` inside. A system which is inconsistent means that one of its conditions is
//! wrong (an integral not differentiable under the integral sign there): nothing is
//! claimed.
//!
//! References: [Rudin] W. Rudin, Real and Complex Analysis, 3rd ed., McGraw-Hill,
//! 1987, Theorem 1.34 (dominated convergence) and 1.26 (monotone convergence);
//! [Olver] F. W. J. Olver, Asymptotics and Special Functions, Academic Press, 1974,
//! chapter 5 (the singular points of linear differential equations and the
//! analyticity of their solutions elsewhere); [DLMF] 10.14.1 (`|J_nu(x)| <= 1` for
//! real `x` and `nu >= 0`).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::integrals::telescoping::polynomial_failure;
use crate::numbers::{Int, Rat};
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

/// A linear form `c_0 + c_1*C_1 + ... + c_n*C_n` in the constants of the
/// general solution, by its coefficients (`Form`).
pub type Form = Vec<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
}
fn infinite_end(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn diff(e: &Basic, v: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(v.clone(), n)])
}
/// `together(e).as_numer_denom()`
fn fraction(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(e, false, true)?)
}
fn is_rational_function(e: &Basic, symbols: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, symbols, crate::core::expr::PolynomialKind::Rational) == Some(true)
}
fn is_polynomial(e: &Basic, symbols: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, symbols, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
/// `e.free_symbols - {allowed}` is not empty.
fn other_symbols(e: &Basic, allowed: &Basic) -> bool {
    e.free_symbols().iter().any(|s| s != allowed)
}
fn has_head(e: &Basic, pred: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| pred(n.head()))
}
/// `e.has(nan, zoo, oo, -oo)`
fn has_infinity(e: &Basic) -> bool {
    has_head(e, &|h| {
        matches!(
            h,
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    })
}
fn has_piecewise(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Piecewise))
}
fn has_limit(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Limit | Head::AccumBounds))
}
fn attempt<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
/// A part of the time limit of the settings (none without one).
fn share(parts: f64) -> Option<f64> {
    timeout().filter(|s| *s != 0.0).map(|s| s / parts)
}
/// The time limit of a question to the assumptions: an eighth of the time
/// limit of the settings (`_budget`).
fn budget() -> Option<f64> {
    share(8.0)
}
fn ask(query: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(crate::assumptions::ask::ask(query, assumptions, None)? == Some(true))
}
/// `attempt(lambda: ask(query(), facts), _budget()) is True`
fn asked(query: impl FnOnce() -> R, facts: &[Basic]) -> PolyResult<bool> {
    Ok(attempt(budget(), || ask(&query()?, facts))? == Some(true))
}
fn element_of_reals(e: &Basic) -> R {
    crate::assumptions::facts::element(e, &Basic::atom(Head::Reals))
}
fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
fn lt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::lt(a, b)
}

/// What the polynomial layer and the limits raise on an expression they
/// cannot take (`_FAILURES`).
fn failure(e: &PolyError) -> bool {
    polynomial_failure(e) || matches!(e, PolyError::Recursion(_))
}
/// The value, `None` on a [`failure`].
fn caught<T>(result: PolyResult<T>) -> PolyResult<Option<T>> {
    match result {
        Ok(v) => Ok(Some(v)),
        Err(e) if failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `complex(e.evalf(digits))`, `None` where Python raises `TypeError`.
fn number(e: &Basic, digits: usize) -> Option<(f64, f64)> {
    let value = crate::core::evalf::value_to(e, crate::numeric::dps_to_prec(digits))?;
    let (re, im) = crate::core::evalf::parts(&value);
    Some((re.to_f64().value(), im.to_f64().value()))
}

/// The entire functions whose composition with a function continuous on a
/// compact set is bounded there (`_ENTIRE`).
const ENTIRE: [Function; 7] = [
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Sinh,
    Function::Cosh,
    Function::Erf,
    Function::Erfi,
];

/// An entire function, or a Bessel function `J_n`, `I_n` of integer order.
fn is_entire(e: &Basic) -> bool {
    ENTIRE.iter().any(|f| e.is_function(*f))
        || ((e.is_function(Function::BesselJ) || e.is_function(Function::BesselI)) && e.args()[0].is_integer_value())
}

/// An open interval `(lower, upper)` of the real parameter, the ends numbers
/// or `-oo`, `oo` (`Interval`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Interval {
    pub lower: Basic,
    pub upper: Basic,
}

impl Interval {
    pub fn new(lower: &Basic, upper: &Basic) -> Interval {
        Interval {
            lower: lower.clone(),
            upper: upper.clone(),
        }
    }

    /// Whether the number `p` lies strictly inside (`contains`).
    pub fn contains(&self, p: &Basic) -> PolyResult<bool> {
        if infinite_end(p) {
            return Ok(false);
        }
        let above: bool = self.lower == neg_oo() || positive(&sub(p, &self.lower)?)?;
        let below: bool = self.upper == oo() || positive(&sub(&self.upper, p)?)?;
        Ok(above && below)
    }

    /// `lower < t < upper`, the infinite ends left out (`condition`).
    pub fn condition(&self, t: &Basic) -> R {
        let mut parts: Vec<Basic> = Vec::new();
        if self.lower != neg_oo() {
            parts.push(gt(t, &self.lower)?);
        }
        if self.upper != oo() {
            parts.push(lt(t, &self.upper)?);
        }
        let mut result: Basic = crate::core::logic::true_();
        for part in parts {
            result = crate::core::logic::and_(&[result, part]);
        }
        Ok(result)
    }
}

/// Whether the number `e` is positive (decided numerically for the algebraic
/// numbers which the assumptions do not decide) (`_positive`).
pub(crate) fn positive(e: &Basic) -> PolyResult<bool> {
    match is(e, Predicate::positive) {
        Some(true) => return Ok(true),
        Some(false) => return Ok(false),
        None => {}
    }
    if !e.free_symbols().is_empty() {
        return Ok(false);
    }
    Ok(number(e, 30).is_some_and(|(re, im)| im.abs() < 1e-25 && re > 1e-25))
}

/// The interval of the real line on which the parameter ranges by its flags
/// and the assumptions: `(0, oo)`, `(-oo, 0)` or the whole line; `None` for a
/// parameter not known to be real (`parameter_domain`).
pub fn parameter_domain(t: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Interval>> {
    let zero: Basic = Basic::zero();
    if yes(t, Predicate::positive) || ask(&gt(t, &zero)?, assumptions)? {
        return Ok(Some(Interval::new(&zero, &oo())));
    }
    if yes(t, Predicate::negative) || ask(&lt(t, &zero)?, assumptions)? {
        return Ok(Some(Interval::new(&neg_oo(), &zero)));
    }
    if yes(t, Predicate::extended_real) || ask(&element_of_reals(t)?, assumptions)? {
        return Ok(Some(Interval::new(&neg_oo(), &oo())));
    }
    Ok(None)
}

fn real_roots(p: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    caught(crate::polys::complexrootof::real_roots(p, Some(x), true))
}

/// The real singular points of `sum_k a_k(t) I^(k) = rhs` inside the domain,
/// in increasing order: the real roots of the leading coefficient and of the
/// denominator of `rhs` (when it is a rational function of `t`; its other
/// singularities are not looked for). `None` when the roots are not found
/// (`singular_points`).
pub fn singular_points(
    coefficients: &[Basic],
    rhs: &Basic,
    t: &Basic,
    domain: &Interval,
) -> PolyResult<Option<Vec<Basic>>> {
    let mut polynomials: Vec<Basic> = vec![coefficients.last().expect("nonempty").clone()];
    if *rhs != Basic::zero() && is_rational_function(rhs, std::slice::from_ref(t)) {
        polynomials.push(fraction(rhs)?.1);
    }
    let mut found: Vec<Basic> = Vec::new();
    for p in &polynomials {
        if !p.has(t) {
            continue;
        }
        if other_symbols(p, t) {
            return Ok(None);
        }
        let Some(roots) = real_roots(p, t)? else {
            return Ok(None);
        };
        for r in roots {
            if domain.contains(&r)? && !any_same(&r, &found)? {
                found.push(r);
            }
        }
    }
    let mut keyed: Vec<(f64, Basic)> = Vec::new();
    for r in found {
        let Some((re, _)) = number(&r, 30) else {
            return Ok(None);
        };
        keyed.push((re, r));
    }
    keyed.sort_by(|u, v| u.0.total_cmp(&v.0));
    Ok(Some(keyed.into_iter().map(|(_, r)| r).collect()))
}

/// `_same`
fn same(r: &Basic, s: &Basic) -> PolyResult<bool> {
    Ok(r == s || cancel(&sub(r, s)?)? == Basic::zero())
}

fn any_same(r: &Basic, others: &[Basic]) -> PolyResult<bool> {
    for s in others {
        if same(r, s)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The domain cut at the (sorted) points (`intervals`).
pub fn intervals(domain: &Interval, points: &[Basic]) -> Vec<Interval> {
    let mut ends: Vec<Basic> = vec![domain.lower.clone()];
    ends.extend(points.iter().cloned());
    ends.push(domain.upper.clone());
    ends.windows(2).map(|w| Interval::new(&w[0], &w[1])).collect()
}

/// Points inside the interval at which the integral may be computed: the
/// small integers and halves first, the midpoint of a bounded interval, then
/// points near a finite end (`_interior_points`).
fn interior_points(j: &Interval) -> PolyResult<Vec<Basic>> {
    let candidates: [Basic; 12] = [
        int(0),
        int(1),
        int(2),
        rational(1, 2),
        int(3),
        int(-1),
        int(-2),
        rational(-1, 2),
        int(-3),
        rational(3, 2),
        rational(1, 3),
        rational(1, 4),
    ];
    let mut found: Vec<Basic> = Vec::new();
    for c in candidates {
        if j.contains(&c)? {
            found.push(c);
        }
    }
    let (below, above) = (j.lower != neg_oo(), j.upper != oo());
    if below && above {
        let middle: Basic = cancel(&div(&add(&[j.lower.clone(), j.upper.clone()])?, &int(2))?)?;
        if !any_same(&middle, &found)? {
            found.push(middle);
        }
    } else if below && found.is_empty() {
        found.push(cancel(&add(&[j.lower.clone(), int(1)])?)?);
        found.push(cancel(&add(&[j.lower.clone(), int(2)])?)?);
    } else if above && found.is_empty() {
        found.push(cancel(&sub(&j.upper, &int(1))?)?);
        found.push(cancel(&sub(&j.upper, &int(2))?)?);
    }
    found.truncate(4);
    Ok(found)
}

// ---------------------------------------------------------------------------
// the behaviour of the integral at an end of an interval

/// What is known of `I(t)` as `t` tends to an end: `I/scale` is bounded there,
/// and tends to `value` when it is known (`None` otherwise). Dominated
/// convergence gives the scale `1`, an asymptotic expansion its leading term
/// and the value `1` (`EndBehaviour`).
#[derive(Clone, Debug, PartialEq)]
pub struct EndBehaviour {
    pub value: Option<Basic>,
    pub scale: Basic,
}

impl EndBehaviour {
    /// The behaviour with the scale `1`.
    pub fn bounded(value: Option<Basic>) -> EndBehaviour {
        EndBehaviour {
            value,
            scale: Basic::one(),
        }
    }
}

/// The leading term of `Integral(F, (x, a, b))` as `t -> oo` by
/// [`crate::integrals::asymptotic::asymptotic_integral`] (Watson's lemma,
/// Laplace's method, stationary phase) as the scale of an [`EndBehaviour`] with
/// the value `1`; `None` when it gives none (`asymptotic_behaviour`).
pub fn asymptotic_behaviour(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<EndBehaviour>> {
    let expansion: Option<Basic> = attempt(timeout(), || {
        crate::integrals::asymptotic::asymptotic_integral(f, x, a, b, t, 1, assumptions, false)
    })?
    .flatten();
    let Some(expansion) = expansion else {
        return Ok(None);
    };
    let leading: Vec<Basic> = crate::core::expr::terms_of(&expansion)
        .into_iter()
        .filter(|term| !has_head(term, &|h| matches!(h, Head::Order)))
        .collect();
    let leading: Basic = add(&leading)?;
    if leading == Basic::zero() || !leading.has(t) || has_infinity(&leading) || has_piecewise(&leading) {
        return Ok(None);
    }
    Ok(Some(EndBehaviour {
        value: Some(Basic::one()),
        scale: leading,
    }))
}

/// The range of integration `(a, b)`, real, with a real dummy `xr` for `x`
/// (positive or negative when the range is) to decide signs (`_Range`).
pub(crate) struct Range {
    x: Basic,
    a: Basic,
    b: Basic,
    finite: bool,
    xr: Basic,
}

impl Range {
    pub(crate) fn new(x: &Basic, a: &Basic, b: &Basic) -> Range {
        let fact: Predicate = if yes(a, Predicate::nonnegative) {
            Predicate::positive
        } else if yes(b, Predicate::nonpositive) {
            Predicate::negative
        } else {
            Predicate::real
        };
        Range {
            x: x.clone(),
            a: a.clone(),
            b: b.clone(),
            finite: !infinite_end(a) && !infinite_end(b),
            xr: crate::core::symbol::Dummy::new("xr", &[(fact, true)]).0,
        }
    }

    /// `e` in the real dummy (`real`).
    fn real(&self, e: &Basic) -> R {
        let rule: HashMap<Basic, Basic> = HashMap::from([(self.x.clone(), self.xr.clone())]);
        crate::core::function::xreplace_evaluated(e, &rule)
    }

    /// `facts`
    fn facts(&self) -> PolyResult<Vec<Basic>> {
        self.facts_in(&self.xr)
    }

    /// The range as statements on `x` (`facts_in`).
    fn facts_in(&self, x: &Basic) -> PolyResult<Vec<Basic>> {
        let mut facts: Vec<Basic> = vec![element_of_reals(x)?];
        if self.a != neg_oo() {
            facts.push(gt(x, &self.a)?);
        }
        if self.b != oo() {
            facts.push(lt(x, &self.b)?);
        }
        Ok(facts)
    }

    fn interval(&self) -> Interval {
        Interval::new(&self.a, &self.b)
    }
}

/// Whether `e` is real for `x` in the range and `t` real (`_real_on`).
fn real_on(e: &Basic, range: &Range, t: &Basic, t_facts: &[Basic]) -> PolyResult<bool> {
    if yes(e, Predicate::extended_real) {
        return Ok(true);
    }
    let x: &Basic = &range.x;
    if is_rational_function(e, &[x.clone(), t.clone()]) && !e.has(&Basic::imaginary_unit()) {
        return Ok(e
            .free_symbols()
            .iter()
            .all(|s| s == x || s == t || yes(s, Predicate::extended_real)));
    }
    let real: Basic = range.real(e)?;
    if yes(&real, Predicate::extended_real) {
        return Ok(true);
    }
    let mut facts: Vec<Basic> = range.facts()?;
    facts.extend(t_facts.iter().cloned());
    asked(|| element_of_reals(&real), &facts)
}

/// Points of `(0, 1)` mapped into the range, at which a sign change disproves a
/// constant sign quickly (`_SAMPLES`).
const SAMPLES: [(i64, i64); 5] = [(1, 7), (2, 7), (1, 2), (5, 7), (6, 7)];

/// Whether `real` (in the real dummy, free of the parameter) takes both signs
/// at sample points of the range: a proof that it has no constant sign, the
/// values being reliable ones (`_changes_sign`).
fn changes_sign(real: &Basic, range: &Range) -> PolyResult<bool> {
    if other_symbols(real, &range.xr) {
        return Ok(false);
    }
    let (mut above, mut below) = (false, false);
    for (p, q) in SAMPLES {
        let s: Rat = crate::numbers::rat(p, q);
        let one: Rat = Rat::ONE;
        let ratio = || Basic::from_rational(&s / (&one - &s));
        let point: Basic = if range.finite {
            add(&[
                range.a.clone(),
                mul(&[sub(&range.b, &range.a)?, Basic::from_rational(s.clone())])?,
            ])?
        } else if range.a != neg_oo() {
            add(&[range.a.clone(), ratio()])?
        } else if range.b != oo() {
            sub(&range.b, &ratio())?
        } else {
            Basic::from_rational((&s + &s - &one) / (&s * (&one - &s)))
        };
        let Some((re, im)) = crate::numeric::reliable_complex(real, 15, &[(range.xr.clone(), point)]) else {
            continue;
        };
        if im != 0.0 {
            continue;
        }
        above |= re > 0.0;
        below |= re < 0.0;
    }
    Ok(above && below)
}

/// `1` when `e >= 0` on the range, `-1` when `e <= 0`, `0` when this is not
/// known (at once when sample points show both signs; the assumptions are asked
/// under a short time limit) (`_sign_on`).
pub(crate) fn sign_on(e: &Basic, range: &Range, t_facts: &[Basic]) -> PolyResult<i32> {
    let real: Basic = range.real(e)?;
    if yes(&real, Predicate::nonnegative) {
        return Ok(1);
    }
    if yes(&real, Predicate::nonpositive) {
        return Ok(-1);
    }
    if changes_sign(&real, range)? {
        return Ok(0);
    }
    let exact: i32 = rational_sign(e, range)?;
    if exact != 0 {
        return Ok(exact);
    }
    let mut facts: Vec<Basic> = range.facts()?;
    facts.extend(t_facts.iter().cloned());
    if asked(|| crate::core::relational::ge(&real, &Basic::zero()), &facts)? {
        return Ok(1);
    }
    if asked(|| crate::core::relational::le(&real, &Basic::zero()), &facts)? {
        return Ok(-1);
    }
    Ok(0)
}

/// The sign of a rational function of `x` alone (rational coefficients)
/// without a zero or a pole inside the range: the sign of its value at a point
/// inside; `0` otherwise (real root isolation) (`_rational_sign`).
fn rational_sign(e: &Basic, range: &Range) -> PolyResult<i32> {
    let x: &Basic = &range.x;
    if !e.has(x) || other_symbols(e, x) || !is_rational_function(e, std::slice::from_ref(x)) {
        return Ok(0);
    }
    let (numerator, denominator) = fraction(e)?;
    if !(no_zero_on(&numerator, range, false)? && no_zero_on(&denominator, range, false)?) {
        return Ok(0);
    }
    let points: Vec<Basic> = interior_points(&range.interval())?;
    let Some(point) = points.first() else {
        return Ok(0);
    };
    let value: Basic = subs(e, x, point)?;
    if positive(&value)? {
        return Ok(1);
    }
    if positive(&neg(&value)?)? {
        return Ok(-1);
    }
    Ok(0)
}

/// Whether the polynomial `p` in `x` (no other symbol) has no zero on the
/// range, closed (its finite ends included) or open (`_no_zero_on`).
fn no_zero_on(p: &Basic, range: &Range, closed: bool) -> PolyResult<bool> {
    let x: &Basic = &range.x;
    if !p.has(x) {
        return Ok(*p != Basic::zero());
    }
    if other_symbols(p, x) || !is_polynomial(p, std::slice::from_ref(x)) {
        return Ok(false);
    }
    let Some(roots) = real_roots(p, x)? else {
        return Ok(false);
    };
    let inside: Interval = range.interval();
    for r in &roots {
        if inside.contains(r)? || (closed && (same(r, &range.a)? || same(r, &range.b)?)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the polynomial `p` without a zero inside the range is positive
/// there (its sign at a point inside) (`_positive_inside`).
fn positive_inside(p: &Basic, range: &Range) -> PolyResult<bool> {
    match interior_points(&range.interval())?.first() {
        Some(point) => positive(&subs(p, &range.x, point)?),
        None => Ok(false),
    }
}

/// Whether `e` (a function of `x` only) is continuous on the range, closed
/// (finite) or open: polynomials, quotients by polynomials without a zero
/// there, entire functions and logarithms of continuous arguments (the latter
/// positive), powers of positive continuous bases (`_continuous_on`).
fn continuous_on(e: &Basic, range: &Range, closed: bool) -> PolyResult<bool> {
    let x: &Basic = &range.x;
    let all = |args: &[Basic]| -> PolyResult<bool> {
        for a in args {
            if !continuous_on(a, range, closed)? {
                return Ok(false);
            }
        }
        Ok(true)
    };
    if !e.has(x) {
        return Ok(yes(e, Predicate::finite) || !has_infinity(e));
    }
    if e == x {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        return all(e.args());
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if exponent.has(x) {
            return Ok(false);
        }
        let integer: bool = exponent.is_integer_value();
        if integer && exponent.as_rational().is_some_and(|r| *r >= Rat::ZERO) {
            return continuous_on(base, range, closed);
        }
        if is_polynomial(base, std::slice::from_ref(x)) && !other_symbols(base, x) {
            if !no_zero_on(base, range, closed)? {
                return Ok(false);
            }
            // an integer power, or a positive base
            return Ok(integer || positive_inside(base, range)?);
        }
        return Ok(false);
    }
    if e.is_function(Function::Log) {
        let argument: &Basic = &e.args()[0];
        return Ok(is_polynomial(argument, std::slice::from_ref(x))
            && !other_symbols(argument, x)
            && no_zero_on(argument, range, closed)?
            && positive_inside(argument, range)?);
    }
    if is_entire(e) {
        return all(e.args());
    }
    Ok(false)
}

/// `v` as `sum_k t**k g_k` with `g_k` free of `t`, or `None`
/// (`_polynomial_in`).
fn polynomial_in(v: &Basic, t: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    if !is_polynomial(v, std::slice::from_ref(t)) {
        return Ok(None);
    }
    let mut found: Vec<(i64, Basic)> = Vec::new();
    for term in crate::core::expr::terms_of(&crate::core::function::expand_default(v)?) {
        let (coefficient, power) = crate::core::expr::as_independent(&term, t, false)?;
        let k: i64 = if power == Basic::one() {
            0
        } else if power == *t {
            1
        } else if power.is_pow() && power.args()[0] == *t && power.args()[1].is_integer_value() {
            let exponent: Int = crate::numbers::numer(power.args()[1].as_rational().expect("an integer"));
            match i64::try_from(&exponent) {
                Ok(k) => k,
                Err(_) => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        match found.iter_mut().find(|(n, _)| *n == k) {
            Some(entry) => entry.1 = add(&[entry.1.clone(), coefficient])?,
            None => found.push((k, coefficient)),
        }
    }
    Ok(Some(found))
}

/// The factors of `F` sorted out: the part free of `t` (to be absolutely
/// integrable), the factor multiplied into it for a monotone domination at
/// infinity, and whether the pointwise limit is `0` (`_Domination`).
struct Domination {
    free: Vec<Basic>,
    monotone: Vec<Basic>,
    vanishes: bool,
    limit_known: bool,
}

/// An end of an interval of the parameter, approached from the side
/// `direction`.
struct End<'a> {
    point: &'a Basic,
    direction: &'a str,
    interval: &'a Interval,
}

impl End<'_> {
    fn infinite(&self) -> bool {
        infinite_end(self.point)
    }

    /// The sign of `t` close to the end on the side of the interval
    /// (`_sign_near`).
    fn sign(&self) -> PolyResult<i32> {
        let end: &Basic = self.point;
        if *end == oo() {
            return Ok(1);
        }
        if *end == neg_oo() {
            return Ok(-1);
        }
        let zero: bool = *end == Basic::zero();
        if positive(end)? || (zero && self.direction == "+") {
            return Ok(1);
        }
        if positive(&neg(end)?)? || (zero && self.direction == "-") {
            return Ok(-1);
        }
        Ok(0)
    }
}

/// The real part of `g` for real `x` in the range, in `x` (`_real_part`).
fn real_part(g: &Basic, range: &Range) -> R {
    let part: Basic = crate::functions::elementary::complexes::re(&range.real(g)?)?;
    let rule: HashMap<Basic, Basic> = HashMap::from([(range.xr.clone(), range.x.clone())]);
    crate::core::function::xreplace_evaluated(&part, &rule)
}

/// A factor `exp(v)`, `v` depending on `t` (a polynomial in `t` without a
/// constant term): bounded near the end, or decreasing to `0` at an infinite
/// end (`_exponential_factor`).
fn exponential_factor(v: &Basic, range: &Range, t: &Basic, end: &End<'_>, found: &mut Domination) -> PolyResult<bool> {
    let Some(mut terms) = polynomial_in(v, t)? else {
        return Ok(false);
    };
    if let Some(at) = terms.iter().position(|(k, _)| *k == 0) {
        found.free.push(exp(&terms.remove(at).1)?);
    }
    let sign: i32 = end.sign()?;
    if end.infinite() {
        if terms.len() != 1 || sign == 0 {
            return Ok(false);
        }
        let (k, g) = &terms[0];
        // |exp(t**k g)| = exp(t**k Re(g)) decreases with |t| when the sign
        // of t**k times Re(g) is negative: monotone domination by its value
        // at a point of the interval, and the limit is 0 where Re(g) < 0
        let power_sign: i32 = if k % 2 != 0 { sign } else { 1 };
        let real: Basic = real_part(g, range)?;
        let s: i32 = sign_on(&real, range, &[])?;
        if s == 0 || s == power_sign {
            return Ok(false);
        }
        let points: Vec<Basic> = interior_points(end.interval)?;
        let Some(anchor) = points.first() else {
            return Ok(false);
        };
        found
            .monotone
            .push(exp(&mul(&[real.clone(), pow(anchor, &int(*k))?])?)?);
        found.vanishes = found.vanishes
            || negative_almost_everywhere(&cancel(&mul(&[int(i64::from(power_sign)), real])?)?, range)?;
        return Ok(true);
    }
    let mut bounded: bool = true;
    for (_, g) in &terms {
        if !bounded_on(g, range)? {
            bounded = false;
            break;
        }
    }
    if bounded {
        // |t**k g| is bounded near the end (continuous on the compact range,
        // or rational without poles and bounded at the infinite ends)
        return Ok(true);
    }
    if sign == 0 {
        return Ok(false);
    }
    for (k, g) in &terms {
        // exp(t**k g) is bounded by 1 near the end when t**k Re(g) <= 0
        let power_sign: i32 = if k % 2 != 0 { sign } else { 1 };
        let real: Basic = real_part(g, range)?;
        if real != Basic::zero() && sign_on(&real, range, &[])? != -power_sign {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `e < 0` on the open range except at finitely many points (`-x`,
/// `-x**2` on `(0, oo)`) (`_negative_almost_everywhere`).
fn negative_almost_everywhere(e: &Basic, range: &Range) -> PolyResult<bool> {
    let real: Basic = range.real(e)?;
    let facts: Vec<Basic> = range.facts()?;
    if yes(&real, Predicate::negative) || asked(|| lt(&real, &Basic::zero()), &facts)? {
        return Ok(true);
    }
    // e <= 0 with finitely many zeros: a nonzero polynomial
    Ok(is_polynomial(e, std::slice::from_ref(&range.x))
        && *e != Basic::zero()
        && (yes(&real, Predicate::nonpositive)
            || asked(|| crate::core::relational::le(&real, &Basic::zero()), &facts)?))
}

/// Whether the factor `f` (depending on `t`) is bounded for `x` in the range
/// and `t` near the end (updating `found`) (`_bounded_factor`).
fn bounded_factor(
    f: &Basic,
    range: &Range,
    t: &Basic,
    end: &End<'_>,
    t_facts: &[Basic],
    found: &mut Domination,
) -> PolyResult<bool> {
    let x: &Basic = &range.x;
    let xt: [Basic; 2] = [x.clone(), t.clone()];
    if f.is_function(Function::Exp) {
        let (h, v) = crate::core::expr::as_independent(&f.args()[0], t, true)?;
        if h != Basic::zero() {
            found.free.push(exp(&h)?);
        }
        return exponential_factor(&v, range, t, end, found);
    }
    if f.is_function(Function::Sin) || f.is_function(Function::Cos) {
        if !real_on(&f.args()[0], range, t, t_facts)? {
            return Ok(false);
        }
        if end.infinite() {
            found.limit_known = false;
        }
        return Ok(true);
    }
    if f.is_function(Function::BesselJ) {
        let (nu, argument) = (&f.args()[0], &f.args()[1]);
        if yes(nu, Predicate::extended_real)
            && yes(nu, Predicate::nonnegative)
            && real_on(argument, range, t, t_facts)?
        {
            // |J_nu(x)| <= 1 for real x and nu >= 0 (DLMF 10.14.1)
            if end.infinite() {
                found.limit_known = false;
            }
            return Ok(true);
        }
        return Ok(false);
    }
    if end.infinite() || !range.finite {
        return Ok(false);
    }
    // a finite end and a finite range: a factor continuous on the compact
    // range times a closed neighbourhood of the end is bounded
    let at_end: Basic = subs(f, t, end.point)?;
    if has_infinity(&at_end) {
        return Ok(false);
    }
    if is_rational_function(f, &xt) {
        let denominator: Basic = fraction(f)?.1;
        return no_zero_on(&subs(&denominator, t, end.point)?, range, true);
    }
    if f.is_pow() {
        let (base, exponent) = (&f.args()[0], &f.args()[1]);
        if !exponent.has(x) && !exponent.has(t) && is_polynomial(base, &xt) {
            if yes(exponent, Predicate::extended_real) && yes(exponent, Predicate::positive) {
                // |b**r| = |b|**r with r > 0 is bounded on compact sets
                return Ok(true);
            }
            return Ok(continuous_on(&at_end, range, true)? && no_zero_on(&subs(base, t, end.point)?, range, true)?);
        }
    }
    if is_entire(f) {
        return Ok(f.args().iter().all(|a| is_polynomial(a, &xt)));
    }
    Ok(false)
}

/// `deg(denominator) - deg(numerator)` of a rational function of `x` (no other
/// symbol) without a pole on the closed range (its finite part), `None`
/// otherwise (`_rational_degrees`, of which only this number is used).
fn rational_degrees(g: &Basic, range: &Range) -> PolyResult<Option<i64>> {
    let x: &Basic = &range.x;
    if !is_rational_function(g, std::slice::from_ref(x)) || other_symbols(g, x) {
        return Ok(None);
    }
    let (numerator, denominator) = fraction(g)?;
    let lower: Basic = if range.a != neg_oo() {
        range.a.clone()
    } else {
        sub(&int(-1), &cauchy_bound(&denominator, x)?)?
    };
    let upper: Basic = if range.b != oo() {
        range.b.clone()
    } else {
        add(&[int(1), cauchy_bound(&denominator, x)?])?
    };
    if !no_zero_on(&denominator, &Range::new(x, &lower, &upper), true)? {
        return Ok(None);
    }
    if numerator == Basic::zero() {
        // the degree of the zero polynomial is -oo
        return Ok(Some(i64::MAX));
    }
    let degree = |p: &Basic| Poly::new(p, std::slice::from_ref(x))?.degree(0);
    caught((|| Ok(degree(&denominator)? - degree(&numerator)?))())
}

/// An integer above the moduli of the roots of the polynomial `p` (Cauchy's
/// bound `1 + max |c_i/c_n|`, rounded up generously) (`_cauchy_bound`).
fn cauchy_bound(p: &Basic, x: &Basic) -> R {
    let Some(coefficients) = caught(Poly::new(p, std::slice::from_ref(x)).and_then(|q| q.all_coeffs()))? else {
        return Ok(Basic::zero());
    };
    let mut moduli: Vec<f64> = Vec::new();
    for c in &coefficients {
        let Some((re, im)) = number(c, 20) else {
            return Ok(Basic::zero());
        };
        moduli.push(re.hypot(im));
    }
    if moduli.len() < 2 || moduli[0] == 0.0 {
        return Ok(Basic::zero());
    }
    let largest: f64 = moduli[1..].iter().map(|m| m / moduli[0]).fold(0.0, f64::max);
    let bound: f64 = (2.0 + largest).ceil();
    let whole: Int = format!("{:.0}", bound)
        .parse()
        .map_err(|_| crate::error::overflow("cannot convert float infinity to integer".to_string()))?;
    Ok(Basic::from_rational(crate::numbers::rat_from_int(&whole)))
}

/// Whether `g` (free of the parameter) is bounded on the range: continuous on
/// a finite closed range, or rational without poles on it and bounded at its
/// infinite ends (`_bounded_on`).
fn bounded_on(g: &Basic, range: &Range) -> PolyResult<bool> {
    if !g.has(&range.x) {
        return Ok(yes(g, Predicate::finite));
    }
    if range.finite && continuous_on(g, range, true)? {
        return Ok(true);
    }
    Ok(rational_degrees(g, range)?.is_some_and(|gap| range.finite || gap >= 0))
}

/// Whether `A` (continuous inside the range) is integrable near the end: `A =
/// O(|x - end|**(-3/4))` at a finite end, `O(x**(-5/4))` at an infinite one, as
/// limits show (`_integrable_at`, with `_LOCAL_POWER` and `_TAIL_POWER`).
fn integrable_at(a: &Basic, range: &Range, end: &Basic, direction: &str) -> PolyResult<bool> {
    let x: &Basic = &range.x;
    let (distance, power): (Basic, Basic) = if infinite_end(end) {
        (x.clone(), rational(5, 4))
    } else {
        (sub(x, end)?, rational(3, 4))
    };
    let modulus: Basic = crate::functions::elementary::complexes::abs_(&distance)?;
    let weighted: Basic = mul(&[a.clone(), pow(&modulus, &power)?])?;
    let found: Option<Basic> = attempt(share(4.0), || {
        crate::assumptions::limits::limit(&weighted, x, end, direction, &range.facts_in(x)?, None)
    })?;
    Ok(found.is_some_and(|v| {
        !has_infinity(&v) && !has_limit(&v) && !has_piecewise(&v) && v.free_symbols().is_empty()
    }))
}

/// `definite_integral(f, (x, a, b), assumptions, special_values=False)` within
/// the seconds.
fn integral_within(
    seconds: Option<f64>,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    let options = crate::integrals::definite::Options {
        special_values: false,
        ..Default::default()
    };
    attempt(seconds, || {
        crate::integrals::definite::definite_integral(f, x, a, b, assumptions, &options)
    })
}

/// Whether an integral was found: evaluated, finite, without cases.
fn is_value(value: &Basic) -> bool {
    !crate::solvers::linear_ode::has_integral(value) && !has_infinity(value) && !has_piecewise(value)
}

/// Whether `A` (free of the parameter) is absolutely integrable on the range:
/// a rational function without poles on it decreasing at least like `1/x**2` at
/// its infinite ends; a function continuous on the closed finite range; a
/// function continuous inside the range, of one sign there, integrable at both
/// ends by the comparison of [`integrable_at`] (or, failing it, with a finite
/// integral) (`_absolutely_integrable`).
pub(crate) fn absolutely_integrable(a: &Basic, range: &Range, assumptions: &[Basic]) -> PolyResult<bool> {
    if *a == Basic::zero() {
        return Ok(true);
    }
    if let Some(gap) = rational_degrees(a, range)? {
        return Ok(range.finite || gap >= 2);
    }
    if range.finite && continuous_on(a, range, true)? {
        return Ok(true);
    }
    if sign_on(a, range, &[])? == 0 {
        return Ok(false);
    }
    if continuous_on(a, range, false)?
        && integrable_at(a, range, &range.a, "+")?
        && integrable_at(a, range, &range.b, "-")?
    {
        return Ok(true);
    }
    let value: Option<Basic> = integral_within(share(4.0), a, &range.x, &range.a, &range.b, assumptions)?;
    Ok(value.as_ref().is_some_and(is_value))
}

/// What dominated convergence tells of `I(t) = Integral(F, (x, a, b))` as `t`
/// tends to the end of the interval `J` from the side `direction` (`"+"` at the
/// lower end, `"-"` at the upper one): `None` when no integrable dominating
/// function is found (see the module documentation), otherwise the integral is
/// bounded there and its limit is the integral of the pointwise limit, computed
/// with `value` when the limit exists (`0` when a factor decays exponentially at
/// infinity). At a finite end inside the domain of the parameter this is the
/// continuity of the integral there (`end_behaviour`).
#[allow(clippy::too_many_arguments)]
pub fn end_behaviour(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    end: &Basic,
    direction: &str,
    j: &Interval,
    assumptions: &[Basic],
    value: bool,
) -> PolyResult<Option<EndBehaviour>> {
    if !a.free_symbols().is_empty()
        || !b.free_symbols().is_empty()
        || !(yes(a, Predicate::extended_real) && yes(b, Predicate::extended_real))
    {
        return Ok(None);
    }
    let range: Range = Range::new(x, a, b);
    let t_facts: Vec<Basic> = vec![element_of_reals(t)?];
    let mut found: Domination = Domination {
        free: Vec::new(),
        monotone: Vec::new(),
        vanishes: false,
        limit_known: true,
    };
    let at: End<'_> = End {
        point: end,
        direction,
        interval: j,
    };
    for factor in crate::core::expr::factors_of(f) {
        if !factor.has(t) {
            found.free.push(factor);
            continue;
        }
        if !bounded_factor(&factor, &range, t, &at, &t_facts, &mut found)? {
            return Ok(None);
        }
    }
    let mut dominating: Vec<Basic> = found.free.clone();
    dominating.extend(found.monotone.iter().cloned());
    if !absolutely_integrable(&mul(&dominating)?, &range, assumptions)? {
        return Ok(None);
    }
    if found.vanishes {
        return Ok(Some(EndBehaviour::bounded(Some(Basic::zero()))));
    }
    if at.infinite() || !found.limit_known || !value {
        return Ok(Some(EndBehaviour::bounded(None)));
    }
    let at_end: Basic = subs(f, t, end)?;
    let limit_value: Option<Basic> = integral_within(timeout(), &at_end, x, a, b, assumptions)?;
    Ok(Some(EndBehaviour::bounded(limit_value.filter(is_value))))
}

// ---------------------------------------------------------------------------
// asymptotic elimination

/// The limit of `e`: a finite number, `oo`, `-oo` or `zoo`; `None` when it is
/// not found or does not exist (`_limit`).
fn limit(e: &Basic, t: &Basic, end: &Basic, direction: &str) -> R2 {
    let found: Option<Basic> = attempt(timeout(), || {
        crate::assumptions::limits::limit(e, t, end, direction, &[], None)
    })?;
    let Some(found) = found else {
        return Ok(None);
    };
    if found.has(t)
        || has_limit(&found)
        || has_head(&found, &|h| matches!(h, Head::NaN | Head::Piecewise | Head::Derivative))
    {
        return Ok(None);
    }
    if infinite(&found) {
        return Ok(Some(found));
    }
    if has_infinity(&found) {
        // I*oo and the like: an infinite limit
        return Ok(Some(Basic::atom(Head::ComplexInfinity)));
    }
    Ok(Some(found))
}

/// `_infinite`
fn infinite(v: &Basic) -> bool {
    infinite_end(v) || matches!(v.head(), Head::ComplexInfinity)
}

/// `_combine`
fn combine(forms: &[(&Basic, &Form)], width: usize) -> PolyResult<Form> {
    let mut total: Form = vec![Basic::zero(); width];
    for (c, form) in forms {
        for (i, value) in form.iter().enumerate() {
            total[i] = add(&[total[i].clone(), mul(&[(*c).clone(), value.clone()])?])?;
        }
    }
    total.iter().map(cancel).collect()
}

/// The dominant one of the unbounded functions of `terms` and the limits of
/// the ratios of the others to it; `None` when a limit is not found or none
/// dominates.
fn dominant(
    terms: &[(Basic, Form)],
    unbounded: &[usize],
    t: &Basic,
    end: &Basic,
    direction: &str,
) -> PolyResult<Option<(usize, BTreeMap<usize, Basic>)>> {
    let mut m: usize = unbounded[0];
    for _ in 0..=unbounded.len() * unbounded.len() {
        let mut ratios: BTreeMap<usize, Basic> = BTreeMap::new();
        let mut restart: bool = false;
        for &k in unbounded {
            if k == m {
                continue;
            }
            let Some(r) = limit(&cancel(&div(&terms[k].0, &terms[m].0)?)?, t, end, direction)? else {
                return Ok(None);
            };
            if infinite(&r) {
                m = k;
                restart = true;
                break;
            }
            ratios.insert(k, r);
        }
        if !restart {
            return Ok(Some((m, ratios)));
        }
    }
    Ok(None)
}

/// The linear conditions on the constants of `functions[0] + sum_j C_j
/// functions[j]` (the particular solution first) which make it bounded at the
/// end, and tend to `behaviour.value` when it is known, by asymptotic elimination
/// (see the module documentation): the forms `[c_0, c_1, ..., c_n]` of `c_0 +
/// sum_j c_j C_j = 0` (`end_conditions`).
pub fn end_conditions(
    functions: &[Basic],
    t: &Basic,
    end: &Basic,
    direction: &str,
    behaviour: &EndBehaviour,
) -> PolyResult<Vec<Form>> {
    let zero: Basic = Basic::zero();
    let width: usize = functions.len();
    let mut terms: Vec<(Basic, Form)> = Vec::new();
    for (k, f) in functions.iter().enumerate() {
        let form: Form = (0..width).map(|i| int(i64::from(i == k))).collect();
        if *f != zero {
            let scaled: Basic = if behaviour.scale == Basic::one() {
                f.clone()
            } else {
                div(f, &behaviour.scale)?
            };
            terms.push((scaled, form));
        }
    }
    let mut found: Vec<Form> = Vec::new();
    let mut limits: HashMap<Basic, Option<Basic>> = HashMap::new();
    for _ in 0..=width {
        terms.retain(|(g, form)| *g != zero && form.iter().any(|v| *v != zero));
        let mut values: Vec<Option<Basic>> = Vec::new();
        for (g, _) in &terms {
            if !limits.contains_key(g) {
                limits.insert(g.clone(), limit(g, t, end, direction)?);
            }
            values.push(limits[g].clone());
        }
        let Some(values) = values.into_iter().collect::<Option<Vec<Basic>>>() else {
            return Ok(found);
        };
        let unbounded: Vec<usize> = (0..values.len()).filter(|k| infinite(&values[*k])).collect();
        if unbounded.is_empty() {
            if let Some(value) = &behaviour.value {
                let pairs: Vec<(&Basic, &Form)> = values.iter().zip(terms.iter().map(|(_, form)| form)).collect();
                let mut total: Form = combine(&pairs, width)?;
                total[0] = cancel(&sub(&total[0], value)?)?;
                if total[1..].iter().any(|v| *v != zero) {
                    found.push(total);
                }
            }
            return Ok(found);
        }
        // the dominant one among the unbounded functions
        let Some((m, ratios)) = dominant(&terms, &unbounded, t, end, direction)? else {
            return Ok(found);
        };
        let (g_m, form_m) = terms[m].clone();
        let one: Basic = Basic::one();
        let mut parts: Vec<(&Basic, &Form)> = vec![(&one, &form_m)];
        parts.extend(ratios.iter().map(|(k, r)| (r, &terms[*k].1)));
        let condition: Form = combine(&parts, width)?;
        if condition[1..].iter().all(|v| *v == zero) {
            // the particular solution alone dominates: no bounded solution
            return Ok(if condition[0] == zero { found } else { Vec::new() });
        }
        found.push(condition);
        let mut updated: Vec<(Basic, Form)> = Vec::new();
        for (k, (g, form)) in terms.iter().enumerate() {
            if k == m {
                continue;
            }
            let g: Basic = match ratios.get(&k) {
                Some(r) if *r != zero => add(&[g.clone(), mul(&[neg(r)?, g_m.clone()])?])?,
                _ => g.clone(),
            };
            updated.push((g, form.clone()));
        }
        terms = updated;
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// the constants

/// Linear conditions on the constants, collected until they fix them; a
/// condition which contradicts the others makes the system inconsistent (one of
/// them is wrong, and nothing is claimed) (`_System`).
struct System {
    n: usize,
    forms: Vec<Form>,
    rank: usize,
    inconsistent: bool,
}

impl System {
    fn new(n: usize) -> System {
        System {
            n,
            forms: Vec::new(),
            rank: 0,
            inconsistent: false,
        }
    }

    /// `add`
    fn add(&mut self, form: Form) -> PolyResult<()> {
        if form[1..].iter().all(|v| *v == Basic::zero()) {
            if !crate::solvers::recurr::is_zero(&form[0])? {
                self.inconsistent = true;
            }
            return Ok(());
        }
        let mut candidate: Vec<Form> = self.forms.clone();
        candidate.push(form);
        let rows: Vec<Vec<Basic>> = candidate.iter().map(|f| f[1..].to_vec()).collect();
        if let Some((_, pivots)) = caught(crate::solvers::recurr::row_reduce(&rows))? {
            self.forms = candidate;
            self.rank = pivots.len();
        }
        Ok(())
    }

    /// `full`
    fn full(&self) -> bool {
        self.rank == self.n || self.inconsistent
    }

    /// `solve`
    fn solve(&self) -> PolyResult<Option<Vec<Basic>>> {
        if self.inconsistent || self.rank != self.n {
            return Ok(None);
        }
        let mut rows: Vec<Vec<Basic>> = Vec::new();
        for f in &self.forms {
            let mut row: Vec<Basic> = f[1..].to_vec();
            row.push(neg(&f[0])?);
            rows.push(row);
        }
        let Some((reduced, pivots)) = caught(crate::solvers::recurr::row_reduce(&rows))? else {
            return Ok(None);
        };
        if pivots != (0..self.n).collect::<Vec<usize>>() {
            return Ok(None);
        }
        for row in &reduced[self.n..] {
            if !crate::solvers::recurr::is_zero(row.last().expect("nonempty"))? {
                return Ok(None);
            }
        }
        Ok(Some(
            reduced[..self.n]
                .iter()
                .map(|row| row.last().expect("nonempty").clone())
                .collect(),
        ))
    }
}

/// The linear form of an expression linear in the constants (`_form`).
fn linear_form(e: &Basic, constants: &[Basic]) -> PolyResult<Option<Form>> {
    let zeros: HashMap<Basic, Basic> = constants.iter().map(|c| (c.clone(), Basic::zero())).collect();
    let mut form: Form = vec![crate::core::function::xreplace_evaluated(e, &zeros)?];
    for c in constants {
        let coefficient: Basic = diff(e, c, 1)?;
        if constants.iter().any(|d| coefficient.has(d)) {
            return Ok(None);
        }
        form.push(coefficient);
    }
    Ok(Some(form))
}

/// `I^(j)(t0)`: the integral of `d^j F/dt^j` at `t = t0` (`_value_at`).
#[allow(clippy::too_many_arguments)]
fn value_at(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    t0: &Basic,
    j: usize,
    assumptions: &[Basic],
) -> R2 {
    let integrand: Basic = subs(&diff(f, t, j as u64)?, t, t0)?;
    if has_head(&integrand, &|h| matches!(h, Head::NaN | Head::ComplexInfinity)) {
        return Ok(None);
    }
    Ok(integral_within(timeout(), &integrand, x, a, b, assumptions)?.filter(is_value))
}

/// The values of the constants with which `particular + sum_j C_j basis[j]` is
/// `Integral(F, (x, a, b))` on the interval `J` of the parameter, on which the
/// equation they solve has no singular point: from the behaviour of the integral
/// at the ends of `J` (with `ends`) and its values at points inside (see the
/// module documentation); `None` when the conditions found do not fix them or
/// contradict each other (`fixed_constants`).
#[allow(clippy::too_many_arguments)]
pub fn fixed_constants(
    particular: &Basic,
    basis: &[Basic],
    constants: &[Basic],
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    j: &Interval,
    assumptions: &[Basic],
    ends: bool,
) -> PolyResult<Option<Vec<Basic>>> {
    let n: usize = constants.len();
    if n == 0 {
        return Ok(Some(Vec::new()));
    }
    let mut system: System = System::new(n);
    let mut functions: Vec<Basic> = vec![particular.clone()];
    functions.extend(basis.iter().cloned());
    if ends {
        for (end, direction) in [(&j.lower, "+"), (&j.upper, "-")] {
            if system.full() {
                break;
            }
            let mut behaviour: Option<EndBehaviour> = None;
            if *end == oo() {
                behaviour = asymptotic_behaviour(f, x, a, b, t, assumptions)?;
            }
            if behaviour.is_none() {
                behaviour = attempt(timeout(), || {
                    end_behaviour(f, x, a, b, t, end, direction, j, assumptions, true)
                })?
                .flatten();
            }
            let Some(behaviour) = behaviour else {
                continue;
            };
            for form in end_conditions(&functions, t, end, direction, &behaviour)? {
                system.add(form)?;
            }
        }
    }
    let mut parts: Vec<Basic> = vec![particular.clone()];
    for (c, y) in constants.iter().zip(basis) {
        parts.push(mul(&[c.clone(), y.clone()])?);
    }
    let general: Basic = add(&parts)?;
    for t0 in interior_points(j)? {
        if system.full() {
            break;
        }
        for order in 0..n {
            if system.full() {
                break;
            }
            let Some(value) = value_at(f, x, a, b, t, &t0, order, assumptions)? else {
                break;
            };
            let at: Basic = subs(&diff(&general, t, order as u64)?, t, &t0)?;
            if has_infinity(&at) {
                break;
            }
            let Some(condition) = linear_form(&sub(&at, &value)?, constants)? else {
                break;
            };
            system.add(condition)?;
        }
    }
    system.solve()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_and_singular_points() {
        let t: Basic = crate::core::symbol::Symbol::new("t", &[(Predicate::positive, true)]).0;
        let domain: Interval = parameter_domain(&t, &[]).unwrap().unwrap();
        assert_eq!(domain, Interval::new(&int(0), &oo()));
        // t**3 - t has the roots -1, 0, 1: only 1 lies inside (0, oo)
        let leading: Basic = sub(&pow(&t, &int(3)).unwrap(), &t).unwrap();
        let points: Vec<Basic> = singular_points(&[t.clone(), leading], &int(0), &t, &domain)
            .unwrap()
            .unwrap();
        assert_eq!(points, vec![int(1)]);
        let pieces: Vec<Interval> = intervals(&domain, &points);
        assert_eq!(
            pieces,
            vec![Interval::new(&int(0), &int(1)), Interval::new(&int(1), &oo())]
        );
        assert!(pieces[1].contains(&int(2)).unwrap());
        assert!(!pieces[1].contains(&int(1)).unwrap());
        assert_eq!(interior_points(&pieces[0]).unwrap().len(), 3);
    }

    #[test]
    fn systems_of_conditions() {
        let mut system: System = System::new(2);
        system.add(vec![int(0), int(0), int(1)]).unwrap();
        assert!(!system.full());
        system.add(vec![int(-3), int(1), int(0)]).unwrap();
        assert_eq!(system.solve().unwrap(), Some(vec![int(3), int(0)]));
        // a condition on no constant which does not hold: inconsistent
        system.add(vec![int(1), int(0), int(0)]).unwrap();
        assert!(system.full());
        assert_eq!(system.solve().unwrap(), None);
    }
}
