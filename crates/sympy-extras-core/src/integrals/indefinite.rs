//! Port of `sympy_extras/integrals/indefinite.py`: indefinite integration,
//! every antiderivative checked before it is returned. The typed methods
//! are tried in a fixed order (the Bessel functions of the second kind of
//! integer order in Struve functions, rational functions, radicals of a
//! quadratic (as sums over the roots of a residue polynomial when it has
//! degree three or more), exponentials, trigonometric products, the Risch algorithm,
//! Cherry's error functions and logarithmic integrals, the dilogarithms of
//! Baddoura's algorithm and the polylogarithms of a power of a logarithm of a
//! linear function times a rational function with linear factors, Trager's,
//! the binomial differentials, Legendre's elliptic integrals of
//! trigonometric functions and of the root of a cubic or quartic, the
//! integration by parts of an inverse function with an elliptic or special
//! rest, the rewritten forms and the
//! substitutions, the heuristic Risch integrator, `manualintegrate`, the
//! Meijer G-function route), and a candidate `F` is returned only when
//! `F' - f` cancels, vanishes in the elementary tower, simplifies to zero
//! or vanishes at sample points where `f` is real ([`is_antiderivative`]).
//!
//! Python's `evalf(30)` of the integrand at a point followed by its
//! 128-bit value is the value at the precision of 30 digits.

#![allow(clippy::mutable_key_type)]

mod branches;
mod rational;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::integrals::risch::error_functions::erf_integral;
use crate::integrals::risch::logarithmic_integrals::li_antiderivative;
use crate::random::PyRandom;

pub use branches::{branch_nodes, BranchNode};
use branches::{differs_on_other_branches, on_principal_branches, principal_form};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
fn imag() -> Basic {
    Basic::atom(Head::ImaginaryUnit)
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    matches!(e.head(), Head::Function(f) if fs.contains(f))
}
fn has_any(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn has_heads(e: &Basic, fs: &[Function]) -> bool {
    has_any(e, &|n| is_fn(n, fs))
}
fn has_nan_zoo(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}
fn has_nan_zoo_oo(e: &Basic) -> bool {
    has_any(e, &|n| {
        matches!(
            n.head(),
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    })
}
fn has_i(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::ImaginaryUnit))
}
fn is_false(b: &Basic) -> bool {
    *b == crate::core::logic::false_()
}
fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}
fn atoms_where(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for n in e.preorder() {
        if p(&n) && !found.contains(&n) {
            found.push(n);
        }
    }
    found
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn budget() -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / 4.0)
}
fn long_budget() -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / 2.0)
}
fn attempt<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
/// The most terms of a product of two sums in the checks of
/// [`is_antiderivative`].
const MAX_CHECK_TERMS: usize = 100_000;

/// [`attempt`] which also gives up on an expansion of a product of two sums
/// to more than [`MAX_CHECK_TERMS`] terms: the Python runs out of its time
/// there, this code would fill gigabytes first.
fn attempt_bounded<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    Ok(attempt(seconds, || {
        crate::core::function::within_expansion_limit(MAX_CHECK_TERMS, f)
    })?
    .flatten())
}
fn is_unevaluated(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Integral | Head::NonElementaryIntegral))
}

/// A dummy with a name of its own (`_fresh`).
fn fresh(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    Dummy::new(
        &format!("{}_indefinite_{}", name, COUNTER.fetch_add(1, Ordering::Relaxed)),
        assumptions,
    )
    .0
}

/// `e` with the replacements of `rule`, evaluated (`_replaced`).
fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// Whether `F` is an antiderivative of `f`: `true` when `F' - f` cancels
/// or simplifies to zero, or vanishes numerically at random points
/// satisfying the assumptions; `false` when it does not vanish there;
/// `None` when nothing could be decided (`is_antiderivative`). First, where
/// the integrand or `F' - f` has nodes of [`branch_nodes`] (`exp(u)**v`,
/// `sqrt(P**3)`, `log(exp(u))`), `F' - f` is evaluated at points where they are
/// not their principal forms, complex ones when `x` is not known to be real,
/// and a value clearly not zero relatively to `f` there gives `false`.
pub fn is_antiderivative(big_f: &Basic, f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    if is_unevaluated(big_f) || has_nan_zoo(big_f) {
        return Ok(None);
    }
    let derivative: Basic = crate::core::function::diff(big_f, &[(x.clone(), 1)])?;
    let difference: Basic = s2(&almost_everywhere(&derivative)?, f)?;
    if differs_on_other_branches(&difference, f, x, assumptions)? {
        return Ok(Some(false));
    }
    let radical: bool = rational::has_radical_antiderivative(big_f, f, x);
    let seconds: Option<f64> = if radical { Some(QUICK_SECONDS) } else { budget() };
    let reduced: Option<Basic> = attempt_bounded(seconds, || cancel(&difference))?;
    if reduced.as_ref() == Some(&zero()) {
        return Ok(Some(true));
    }
    if radical && vanishes_on_both_sides(&difference, f, x, assumptions, false)? == Some(true) {
        // a rational function without parameters with an antiderivative in
        // cube roots or nested radicals (Cardano's formulas, the roots of
        // x**3 + sqrt(2)): the exact checks take their whole budgets in vain
        // there (17 s for (x**2 + x + 1)/(x**3 + sqrt(2)), 20 s for 1/(x**5 +
        // x + 1)), the numbers at the points below take a second; a
        // difference seen there goes on to the exact checks, as before
        return Ok(Some(true));
    }
    // exactly, by the structure theorem
    if attempt(Some(EXACT_SECONDS), || exactly_zero(&difference, assumptions))? == Some(true) {
        return Ok(Some(true));
    }
    let base: Basic = reduced.unwrap_or_else(|| difference.clone());
    let simpler: Option<Basic> = attempt_bounded(budget(), || simplify(&base))?;
    if simpler.as_ref() == Some(&zero()) {
        return Ok(Some(true));
    }
    let both_signs: bool = has_i(big_f) || has_heads(big_f, &[Function::ExpPolar, Function::PolarLift]);
    vanishes_on_both_sides(&difference, f, x, assumptions, both_signs)
}

/// The budget of the exact zero test of [`is_antiderivative`].
const EXACT_SECONDS: f64 = 2.0;

/// The budget of the cancellation in [`is_antiderivative`] for the
/// antiderivatives in cube roots or nested radicals of rational functions.
const QUICK_SECONDS: f64 = 1.0;

/// Whether `difference` is zero in the tower of the structure theorem
/// (`_exactly_zero`).
fn exactly_zero(difference: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    use crate::simplify::structure::{is_not_elementary, Tower};
    let mut tower: Tower = Tower::new(assumptions);
    let result = tower.element(difference).and_then(|e| tower.vanishes(&e));
    match result {
        Ok(v) => Ok(v),
        Err(e) if is_not_elementary(&e) || matches!(e, PolyError::ZeroDivision(_)) => Ok(false),
        Err(e) => Err(e),
    }
}

/// `derivative` away from the points where a `sign` or `floor` factor jumps
/// (`_almost_everywhere`).
fn almost_everywhere(derivative: &Basic) -> R {
    // (and the steps of a floor: the continuous antiderivative of sqrt(2 + 2*sin(x)), sympy/sympy#5677)
    let jump = |node: &Basic| -> bool {
        is_fn(node, &[Function::DiracDelta])
            || (matches!(node.head(), Head::Derivative) && is_fn(&node.args()[0], &[Function::Sign, Function::Floor]))
    };
    if !has_any(derivative, &|n| {
        is_fn(n, &[Function::DiracDelta]) || matches!(n.head(), Head::Derivative)
    }) {
        return Ok(derivative.clone());
    }
    crate::core::function::replace_where(derivative, &jump, &|_| Ok(zero()))
}

/// The points where the difference of the derivatives is evaluated.
fn points() -> Vec<Basic> {
    [
        (-37, 10),
        (-19, 10),
        (-13, 10),
        (-2, 5),
        (-1, 20),
        (1, 20),
        (3, 5),
        (13, 10),
        (19, 10),
        (41, 10),
    ]
    .iter()
    .map(|&(p, q)| rational(p, q))
    .collect()
}

/// Whether `difference` vanishes at the fixed real points (the parameters
/// sampled under the assumptions) where `f` is a finite real number
/// (`_vanishes_on_both_sides`).
fn vanishes_on_both_sides(
    difference: &Basic,
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    both_signs: bool,
) -> PolyResult<Option<bool>> {
    let mut parameters: Vec<Basic> = difference.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(symbol_name);
    let samples: usize = if parameters.is_empty() { 1 } else { 3 };
    let fixed: Vec<Basic> = points();
    let mut decided: bool = false;
    for index in 0..samples {
        let mut values: Vec<(Basic, Basic)> = Vec::new();
        if !parameters.is_empty() {
            let seed: String = if index == 0 {
                difference.to_string()
            } else {
                format!("{}#{}", difference, index)
            };
            let mut rng: PyRandom = PyRandom::from_string(&seed);
            match crate::integrals::conditions::sample_values(&parameters, assumptions, &mut rng)? {
                None => break,
                Some(found) => values = found,
            }
        }
        let (mut verdict, mut signs) = tested_points(difference, f, x, &values, assumptions, &fixed)?;
        if verdict.is_none() {
            let mut rng: PyRandom = PyRandom::from_string(&difference.to_string());
            let extra: Vec<Basic> = domain_points(f, x, &values, &mut rng, 6)?;
            if !extra.is_empty() {
                let mut all: Vec<Basic> = fixed.clone();
                all.extend(extra);
                (verdict, signs) = tested_points(difference, f, x, &values, assumptions, &all)?;
            }
        }
        if verdict == Some(false) {
            return Ok(Some(false));
        }
        if verdict == Some(true) && (!both_signs || signs.len() == 2) {
            decided = true;
        }
    }
    Ok(if decided { Some(true) } else { None })
}

/// Points where the radicands and the arguments of the logarithms of `f`
/// are positive (`_domain_points`).
fn domain_points(
    f: &Basic,
    x: &Basic,
    values: &[(Basic, Basic)],
    rng: &mut PyRandom,
    count: usize,
) -> PolyResult<Vec<Basic>> {
    let mut conditions: Vec<Basic> = Vec::new();
    for node in atoms_where(f, &|n| n.is_pow()) {
        let exponent: &Basic = &node.args()[1];
        if exponent.as_rational().is_some() && is(exponent, Predicate::integer) != Some(true) && node.args()[0].has(x) {
            conditions.push(crate::core::relational::gt(
                &replaced(&node.args()[0], values)?,
                &zero(),
            )?);
        }
    }
    for node in atoms_where(f, &|n| is_fn(n, &[Function::Log])) {
        let argument: &Basic = &node.args()[0];
        if argument.has(x) {
            conditions.push(crate::core::relational::gt(&replaced(argument, values)?, &zero())?);
        }
    }
    if conditions.is_empty() {
        return Ok(Vec::new());
    }
    let mut found_points: Vec<Basic> = Vec::new();
    for _ in 0..count {
        let found = attempt(budget(), || {
            crate::integrals::conditions::sample_values(std::slice::from_ref(x), &conditions, rng)
        })?
        .flatten();
        let Some(found) = found.filter(|v| !v.is_empty()) else {
            break;
        };
        let Some(point) = found.iter().find(|(k, _)| k == x).map(|(_, v)| v.clone()) else {
            break;
        };
        if !found_points.contains(&point) {
            found_points.push(point);
        }
    }
    Ok(found_points)
}

fn sign_of(point: &Basic) -> i32 {
    match crate::core::evalf::numeric_value(point, 64) {
        Some(v) if crate::core::evalf::parts(&v).0.to_f64().value() > 0.0 => 1,
        _ => -1,
    }
}

/// `(|value|, |im(value)|)` of a number at `prec` bits, `None` when it is
/// not a finite number.
fn magnitudes(v: &crate::core::evalf::Complex) -> Option<(f64, f64)> {
    let (a, b) = crate::core::evalf::parts(v);
    let (a, b) = (a.to_f64().value(), b.to_f64().value());
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some(((a * a + b * b).sqrt(), b.abs()))
}

/// The verdict of [`vanishes_on_both_sides`] at one sample of the
/// parameters and the given points, with the signs of the points tested
/// (`_tested_points`).
fn tested_points(
    difference: &Basic,
    f: &Basic,
    x: &Basic,
    values: &[(Basic, Basic)],
    facts: &[Basic],
    points: &[Basic],
) -> PolyResult<(Option<bool>, Vec<i32>)> {
    let mut tested: usize = 0;
    let mut signs: Vec<i32> = Vec::new();
    let piecewise_difference: bool = difference
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Piecewise));
    let integrand: Basic = replaced(f, values)?;
    let conditions: Vec<Basic> = if values.is_empty() {
        facts.to_vec()
    } else {
        facts
            .iter()
            .map(|fact| replaced(fact, values))
            .collect::<PolyResult<_>>()?
    };
    for point in points {
        let at: Vec<(Basic, Basic)> = vec![(x.clone(), point.clone())];
        // a point the assumptions on x exclude is not a test
        let mut excluded: bool = false;
        for fact in &conditions {
            if is_false(&replaced(fact, &at)?) {
                excluded = true;
                break;
            }
        }
        if excluded {
            continue;
        }
        let at_point: Basic = replaced(&integrand, &at)?;
        // Python's at_point.evalf(30), then its value at 128 bits
        let prec: usize = crate::numeric::dps_to_prec(30);
        let sample = attempt(budget(), || Ok(crate::core::evalf::numeric_value(&at_point, prec)))?.flatten();
        let Some(sample) = sample else {
            continue;
        };
        let Some((size, imaginary)) = magnitudes(&sample) else {
            continue;
        };
        let tiny: f64 = 1e-20;
        if size < tiny || imaginary > tiny || imaginary > size * tiny {
            continue;
        }
        // a point where the rounding chooses the side of a branch cut is
        // no test
        let mut at_both: Vec<(Basic, Basic)> = values.to_vec();
        at_both.retain(|(k, _)| k != x);
        at_both.push((x.clone(), point.clone()));
        let number = attempt(budget(), || {
            Ok(crate::numeric::reliable_value(difference, 30, &at_both))
        })?
        .flatten();
        let Some((residual, _)) = number.as_ref().and_then(magnitudes) else {
            if piecewise_difference {
                // the branch taken at a point where the integrand is real and its difference has no value is
                // not tested (the bug: the Meijer G antiderivative of sqrt(Abs(x + 1)), right on its branch for
                // Abs(x) < 1 and I times the right one beyond, was accepted on the points of the first branch
                // alone)
                return Ok((None, signs));
            }
            continue;
        };
        if residual > size.max(1.0) / 1e15 {
            return Ok((Some(false), signs));
        }
        tested += 1;
        let s: i32 = sign_of(point);
        if !signs.contains(&s) {
            signs.push(s);
        }
    }
    Ok((if tested >= 2 { Some(true) } else { None }, signs))
}

/// `F` rewritten without `I` and polar numbers when a rewriting which is
/// still an antiderivative of `f` is found; `F` itself otherwise
/// (`real_form`).
pub fn real_form(big_f: &Basic, f: &Basic, x: &Basic, assumptions: &[Basic]) -> R {
    let complex = |e: &Basic| has_i(e) || has_heads(e, &[Function::ExpPolar]);
    if !complex(big_f) || has_i(f) {
        return Ok(big_f.clone());
    }
    let candidates: [&dyn Fn() -> R; 5] = [
        &|| conjugate_logarithms(big_f, x),
        &|| simplify(&conjugate_logarithms(big_f, x)?),
        &|| crate::simplify::simplify::logcombine(big_f, true),
        &|| simplify(big_f),
        &|| simplify(&crate::simplify::simplify::logcombine(big_f, true)?),
    ];
    for candidate in candidates {
        let Some(rewritten) = attempt(budget(), candidate)? else {
            continue;
        };
        if complex(&rewritten) {
            continue;
        }
        if is_antiderivative(&rewritten, f, x, assumptions)? == Some(true) {
            return Ok(rewritten);
        }
    }
    Ok(big_f.clone())
}

/// The pairs `a*log(p) - a*log(conjugate(p))` of `F` written as the
/// arctangents `2*Im(a)*atan(u/v)` (`conjugate_logarithms`).
pub fn conjugate_logarithms(big_f: &Basic, x: &Basic) -> R {
    let real: Basic = fresh(&symbol_name(x), &[(Predicate::real, true)]);
    let to_real: Vec<(Basic, Basic)> = vec![(x.clone(), real.clone())];
    let back: Vec<(Basic, Basic)> = vec![(real, x.clone())];
    let mut terms: Vec<(Basic, Basic, Basic)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(big_f) {
        let (coefficient, rest) = crate::core::expr::as_independent(&term, x, false)?;
        if is_fn(&rest, &[Function::Log]) && is(&coefficient, Predicate::imaginary) == Some(true) {
            let argument: Basic = replaced(&rest.args()[0], &to_real)?;
            let (u, v) = match crate::functions::elementary::complexes::as_real_imag(&argument, true, None)? {
                Some(parts) => parts,
                None => (
                    crate::functions::elementary::complexes::re(&argument)?,
                    crate::functions::elementary::complexes::im(&argument)?,
                ),
            };
            terms.push((coefficient, replaced(&u, &back)?, replaced(&v, &back)?));
        } else {
            others.push(term);
        }
    }
    let mut used: Vec<usize> = Vec::new();
    for i in 0..terms.len() {
        let (a, u, v) = terms[i].clone();
        if used.contains(&i) {
            continue;
        }
        if v == zero() || u == zero() {
            // not one of a pair: kept as it is (Python dropped it)
            others.push(m2(
                &a,
                &crate::functions::elementary::exponential::log(&a2(&u, &m2(&imag(), &v)?)?)?,
            )?);
            continue;
        }
        let mut paired: bool = false;
        for (j, (b, u2, v2)) in terms.iter().enumerate().skip(i + 1) {
            if used.contains(&j) || *u2 != u || a2(v2, &v)? != zero() || a2(&a, b)? != zero() {
                continue;
            }
            // log(u + I v) - log(u - I v) = 2 I atan2(v, u): the constant
            // dropped, and atan(u/v) is continuous where v does not vanish
            let im_a: Basic = crate::functions::elementary::complexes::im(&a)?;
            let atan: Basic = crate::functions::apply_function(Function::Atan, &[d2(&u, &v)?])?;
            others.push(m2(&m2(&int(2), &im_a)?, &atan)?);
            used.push(i);
            used.push(j);
            paired = true;
            break;
        }
        if !paired {
            others.push(m2(
                &a,
                &crate::functions::elementary::exponential::log(&a2(&u, &m2(&imag(), &v)?)?)?,
            )?);
        }
    }
    if used.is_empty() {
        return Ok(big_f.clone());
    }
    crate::core::add::add(&others)
}

// ---------------------------------------------------------------------
// the methods

/// The names of the methods, in the order they are tried (`METHODS`).
pub const METHODS: [&str; 28] = [
    "derivatives",
    "cylinder functions",
    "hypergeometric",
    "half angle",
    "tangent power",
    "exponential sinusoid",
    "rational",
    "trager sums",
    "radicals",
    "exponential",
    "trigonometric",
    "symbolic powers",
    "shifted",
    "risch",
    "error functions",
    "logarithmic integrals",
    "polylogarithms",
    "trager",
    "binomial",
    "trigonometric elliptic",
    "elliptic",
    "elliptic by parts",
    "primitive by parts",
    "rewriting",
    "heurisch",
    "rewritten heurisch",
    "manual",
    "meijer",
];

/// The methods tried on a rewritten form or a substituted integrand
/// (`TYPED`).
pub const TYPED: [&str; 7] = [
    "rational",
    "radicals",
    "exponential",
    "trigonometric",
    "risch",
    "heurisch",
    "trager",
];

/// The typed methods without the heuristic (`_FAST_TYPED`).
const FAST_TYPED: [&str; 6] = [
    "rational",
    "radicals",
    "exponential",
    "trigonometric",
    "risch",
    "trager",
];

const HYPERBOLIC: [Function; 6] = [
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
];
const INVERSE_HYPERBOLIC: [Function; 6] = [
    Function::Asinh,
    Function::Acosh,
    Function::Atanh,
    Function::Acoth,
    Function::Asech,
    Function::Acsch,
];

/// Whether `f` has hyperbolic functions and no inverse ones
/// (`_hyperbolic`).
fn hyperbolic(f: &Basic) -> bool {
    has_heads(f, &HYPERBOLIC) && !has_heads(f, &INVERSE_HYPERBOLIC)
}

/// The integrands kept in [`NOT_ERF_ELEMENTARY`]
/// (`_NOT_ERF_ELEMENTARY_SIZE`).
const NOT_ERF_ELEMENTARY_SIZE: usize = 64;

thread_local! {
    /// The last integrands (with the variable) which Cherry's algorithm
    /// proved to have no antiderivative in elementary functions and error
    /// functions ([`error_functions`]), for the heuristic method: a fact about
    /// the expression, whatever the assumptions (`_NOT_ERF_ELEMENTARY`).
    static NOT_ERF_ELEMENTARY: std::cell::RefCell<std::collections::VecDeque<(Basic, Basic)>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

/// Whether `f` is one of the last integrands proved to have no
/// antiderivative in `x` in elementary functions and error functions (`(f, x)
/// in _NOT_ERF_ELEMENTARY`).
pub fn not_erf_elementary(f: &Basic, x: &Basic) -> bool {
    NOT_ERF_ELEMENTARY.with(|kept| kept.borrow().iter().any(|(g, y)| g == f && y == x))
}

/// Antiderivatives with erf, erfi and the Fresnel integrals (Cherry's
/// algorithm, integration round 31, task S1) (`_error_functions`).
pub fn error_functions(f: &Basic, x: &Basic) -> OptR {
    let Some(found) = attempt(budget(), || erf_integral(f, x))? else {
        return Ok(None);
    };
    if found.verdict == Some(false) && !not_erf_elementary(f, x) {
        NOT_ERF_ELEMENTARY.with(|kept| {
            let mut kept = kept.borrow_mut();
            kept.push_back((f.clone(), x.clone()));
            if kept.len() > NOT_ERF_ELEMENTARY_SIZE {
                kept.pop_front();
            }
        });
    }
    Ok(found.antiderivative)
}

/// An antiderivative of `f` by the method `name` of [`METHODS`], not checked.
fn method(name: &str, f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    match name {
        "derivatives" => derivatives(f, x, assumptions),
        // bessely and besselk of integer order and linear argument, in Struve functions (`_cylinder_functions`)
        "cylinder functions" => crate::integrals::cylinderfunctions::cylinder_antiderivative(f, x),
        "hypergeometric" => hypergeometric_power(f, x),
        "half angle" => half_angle_radical(f, x),
        "tangent power" => tangent_power(f, x),
        "exponential sinusoid" => exponential_sinusoid(f, x),
        "symbolic powers" => Ok(attempt(budget(), || {
            crate::integrals::trigonometric::symbolic_sin_cos_antiderivative(f, x)
        })?
        .flatten()),
        "rational" => {
            if crate::core::expr::polynomial_like(
                f,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Rational,
            ) != Some(true)
            {
                return Ok(None);
            }
            attempt(budget(), || rational::antiderivative(f, x))
        }
        "radicals" => Ok(attempt(budget(), || {
            crate::integrals::radicals::quadratic_radical_antiderivative(f, x, assumptions, true, true)
        })?
        .flatten()),
        "exponential" => {
            if !has_heads(f, &[Function::Exp]) {
                return Ok(None);
            }
            Ok(attempt(budget(), || {
                crate::integrals::exponential::exponential_antiderivative(f, x, assumptions)
            })?
            .flatten())
        }
        "trigonometric" => Ok(attempt(budget(), || {
            crate::integrals::trigonometric::trigonometric_antiderivative(f, x)
        })?
        .flatten()),
        "shifted" => shifted(f, x),
        "risch" => {
            if crate::integrals::manualintegrate::is_algebraic_expr(f, x)
                && !crate::integrals::manualintegrate::is_rational_function_in(f, std::slice::from_ref(x))
            {
                // risch_integrate hands an algebraic function to Trager's algorithm,
                // which is a method of its own here: not run twice
                return Ok(None);
            }
            let found: Option<Basic> = attempt(budget(), || {
                crate::integrals::risch::risch::risch_integrate(f, x, None, "log", None, "piecewise")
            })?;
            Ok(found.filter(|v| !is_unevaluated(v)))
        }
        // antiderivatives with erf, erfi and the Fresnel integrals (Cherry's algorithm, integration round 31, task S1)
        // (`_error_functions`)
        "error functions" => error_functions(f, x),
        // antiderivatives with Ei, li, Si, Ci, Shi and Chi (Cherry's algorithm, integration round 31, task S2)
        // (`_logarithmic_integrals`)
        "logarithmic integrals" => Ok(attempt(budget(), || li_antiderivative(f, x))?.flatten()),
        "polylogarithms" => {
            // a power of a logarithm of a linear function times a rational function with linear factors, in
            // polylogarithms (the bug: log(t)/(t**2 - 1) had no antiderivative, and log(1 - a*t)/t had
            // -polylog(2, a*t*exp_polar(2*I*pi)), the form of the Meijer route on the Riemann surface of the
            // logarithm) (`_polylogarithms`)
            const INVERSE: [Function; 6] = [
                Function::Log,
                Function::Atan,
                Function::Acot,
                Function::Atanh,
                Function::Acoth,
                Function::PolyLog,
            ];
            if has_heads(f, &INVERSE) {
                // Baddoura's decision procedure for elementary functions and dilogarithms (integration round 31,
                // task S3), then the polylogarithms of higher weight (round 32, task PL)
                let found: Option<Basic> = attempt(budget(), || {
                    crate::integrals::risch::polylogarithms::polylog_antiderivative(f, x)
                })?
                .flatten();
                if found.is_some() {
                    return Ok(found);
                }
            }
            if !has_heads(f, &[Function::Log]) {
                return Ok(None);
            }
            // (the powers of logarithms which need Li3 and higher)
            Ok(attempt(budget(), || {
                crate::integrals::logarithmic::logarithm_power_times_rational(f, x)
            })?
            .flatten())
        }
        // the heuristic Risch method; it stops early on an integrand proved to have no antiderivative in elementary
        // functions and error functions when its components are all such functions (batch 40, task B40I)
        // (`_heurisch`)
        "heurisch" => {
            let excluded: bool = not_erf_elementary(f, x);
            Ok(attempt(budget(), || crate::integrals::heurisch::heurisch_cases(f, x, excluded))?.flatten())
        }
        "trager" => Ok(attempt(budget(), || crate::integrals::trager::trager_antiderivative(f, x))?.flatten()),
        // a square root of a linear or quadratic radicand over QQ times a rational function with a denominator factor
        // of degree 3 or more, as a RootSum of logarithms instead of nested radicals (integration round 32, task TR)
        // (`_trager_sums`)
        "trager sums" => Ok(attempt(budget(), || crate::integrals::trager::rootsum_antiderivative(f, x))?.flatten()),
        "binomial" => Ok(attempt(budget(), || {
            crate::integrals::algebraic::binomial_hypergeometric_antiderivative(f, x)
        })?
        .flatten()),
        // Legendre's elliptic integrals of rational functions of sines and cosines times one square root
        // (integration round 31, task L2) (`_trigonometric_elliptic`)
        "trigonometric elliptic" => Ok(attempt(long_budget(), || {
            crate::integrals::elliptic_trigonometric::trigonometric_elliptic_antiderivative(f, x)
        })?
        .flatten()),
        // Legendre's elliptic integrals of R(x, sqrt(P)), P a cubic or a quartic, by intervals (integration round 31,
        // task L1); after the binomial method, so that the integrals it writes with 2F1 keep that form (`_elliptic`)
        "elliptic" => Ok(attempt(long_budget(), || {
            crate::integrals::elliptic_indefinite::elliptic_antiderivative(f, x, assumptions)
        })?
        .flatten()),
        // A(x)*T(u(x)) by parts, T an inverse trigonometric or hyperbolic function or a logarithm, when the rest is an
        // elliptic integral (integration round 32, task EL) (`_elliptic_by_parts`)
        "elliptic by parts" => Ok(attempt(long_budget(), || {
            crate::integrals::elliptic_indefinite::elliptic_by_parts(f, x, assumptions)
        })?
        .flatten()),
        // the elementary part of the Risch algorithm plus a remainder in special functions, for logarithms and inverse
        // trigonometric or hyperbolic functions times algebraic functions (integration round 32, task RTL)
        // (`_primitive_by_parts`)
        "primitive by parts" => Ok(attempt(long_budget(), || {
            crate::integrals::primitive_parts::primitive_by_parts(f, x, assumptions)
        })?
        .flatten()),
        "rewriting" => rewriting(f, x, assumptions),
        "rewritten heurisch" => rewritten_heurisch(f, x, assumptions),
        "manual" => {
            let found: Option<Basic> = attempt(long_budget(), || {
                crate::integrals::manualintegrate::manualintegrate(f, x)
            })?;
            Ok(found.filter(|v| !has_any(v, &|n| matches!(n.head(), Head::Integral))))
        }
        "meijer" => Ok(attempt(long_budget(), || {
            crate::integrals::meijerint::meijer_antiderivative(f, x)
        })?
        .flatten()),
        _ => Ok(None),
    }
}

fn forms_of(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    use crate::integrals::rewriting::{implied_assumptions, rewritten_forms};
    let forms: Vec<Basic> = attempt(budget(), || rewritten_forms(f, x, assumptions))?.unwrap_or_default();
    let mut implied: Vec<Basic> = assumptions.to_vec();
    implied.extend(attempt(budget(), || implied_assumptions(f, x, assumptions))?.unwrap_or_default());
    Ok((forms, implied))
}

/// The typed methods on the canonical forms of `f` and on the integrands
/// of its substitutions (`_rewriting`).
fn rewriting(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    use crate::integrals::rewriting::{power_substitutions, Substitution};
    let (forms, implied) = forms_of(f, x, assumptions)?;
    for form in &forms {
        if let Some(found) = verified_antiderivative(form, x, &implied, Some(&FAST_TYPED))? {
            return Ok(Some(found.0));
        }
    }
    // the substitutions of f and of its first canonical form
    let mut substitutions: Vec<Substitution> = attempt(budget(), || power_substitutions(f, x))?.unwrap_or_default();
    for form in forms.iter().take(1) {
        for extra in attempt(budget(), || power_substitutions(form, x))?.unwrap_or_default() {
            if substitutions.iter().all(|s| extra.back != s.back) {
                substitutions.push(extra);
            }
        }
    }
    // the facts about the parameters hold in the new variable, those about x do not
    let inner: Vec<Basic> = implied.iter().filter(|item| !item.has(x)).cloned().collect();
    for substitution in &substitutions {
        if !substitution.facts.is_empty() {
            continue;
        }
        if let Some(big_f) = substituted(substitution, &inner)? {
            if wrong_for_negative(&big_f, f, x, assumptions)? {
                if let Some(right) = right_for_negative(f, x, assumptions)? {
                    return Ok(Some(right));
                }
            }
            return Ok(Some(big_f));
        }
    }
    // hyperbolic functions: the heuristic on their exponentials
    if hyperbolic(f) {
        for form in &forms {
            if let Some(found) = verified_antiderivative(form, x, &implied, Some(&["heurisch"]))? {
                return Ok(Some(found.0));
            }
        }
    }
    // the substitutions holding on a region each, assembled piecewise
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for substitution in &substitutions {
        if substitution.facts.is_empty() {
            continue;
        }
        let Some(big_f) = substituted(substitution, &inner)? else {
            return Ok(None);
        };
        let mut facts: Vec<Basic> = implied.clone();
        facts.extend(substitution.facts.iter().cloned());
        if is_antiderivative(&big_f, f, x, &facts)? != Some(true) {
            return Ok(None);
        }
        pieces.push((big_f, crate::core::logic::and_(&substitution.facts)));
    }
    if let Some(last) = pieces.last_mut() {
        last.1 = crate::core::logic::true_();
        return Ok(Some(crate::functions::elementary::piecewise::piecewise(&pieces)?));
    }
    Ok(None)
}

/// Whether `F' - f` is seen not to vanish at a point `x < 0` where `f` is
/// complex, which [`is_antiderivative`] leaves out: the substitution `x =
/// exp(t)` holds for `x > 0` (`_wrong_for_negative`).
fn wrong_for_negative(big_f: &Basic, f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let difference: Basic = s2(&crate::core::function::derivative(big_f, x)?, f)?;
    let mut parameters: Vec<Basic> = difference.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(symbol_name);
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    if !parameters.is_empty() {
        let mut rng: PyRandom = PyRandom::from_string(&difference.to_string());
        match crate::integrals::conditions::sample_values(&parameters, assumptions, &mut rng)? {
            None => return Ok(false),
            Some(found) => values = found,
        }
    }
    for point in [rational(-7, 5), rational(-3, 11)] {
        let mut rule: Vec<(Basic, Basic)> = values.clone();
        rule.push((x.clone(), point));
        let size = crate::core::evalf::numeric_value(&replaced(f, &rule)?, 64);
        let error = crate::core::evalf::numeric_value(&replaced(&difference, &rule)?, 64);
        let (Some((size, imaginary)), Some((error, _))) =
            (size.as_ref().and_then(magnitudes), error.as_ref().and_then(magnitudes))
        else {
            continue;
        };
        if imaginary != 0.0 && error > 1e-9 * (1.0 + size) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// An antiderivative of `f` which holds for `x < 0` too, term by term or by the
/// heuristic; `None` when neither gives one (`_right_for_negative`).
fn right_for_negative(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    if f.is_add() {
        let mut parts: Vec<Basic> = Vec::new();
        for term in f.args() {
            if let Some(found) = verified_antiderivative(term, x, assumptions, None)? {
                parts.push(found.0);
            }
        }
        if parts.len() == f.args().len() {
            let total: Basic = crate::core::add::add(&parts)?;
            if !wrong_for_negative(&total, f, x, assumptions)? {
                return Ok(Some(total));
            }
        }
    }
    if let Some((found, _)) = verified_antiderivative(f, x, assumptions, Some(&["heurisch"]))? {
        if !wrong_for_negative(&found, f, x, assumptions)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// Sines, cosines and hyperbolic functions over a linear `c*x + d`
/// (`cos(2*x)/(3*x + 2)`): with `u = c*x + d` the denominator is the variable,
/// and the products of the functions are sums of functions of one argument,
/// whose integrals are `Ci`, `Si`, `Chi` and `Shi` (sympy/sympy#31275, V120)
/// (`_shifted`).
fn shifted(f: &Basic, x: &Basic) -> OptR {
    const WAVES: [Function; 4] = [Function::Sin, Function::Cos, Function::Sinh, Function::Cosh];
    if !has_heads(f, &WAVES) {
        return Ok(None);
    }
    let expand = crate::core::function::expand_default;
    let (constant, dependent) = crate::core::expr::as_independent(f, x, false)?;
    for factor in crate::core::expr::factors_of(&dependent) {
        if !factor.is_pow() || factor.args()[1] != int(-1) {
            continue;
        }
        let base: &Basic = &factor.args()[0];
        let slope: Basic = crate::core::function::derivative(base, x)?;
        if slope.has(x) || slope == zero() {
            continue;
        }
        let offset: Basic = crate::core::subs::subs(base, x, &zero())?;
        let rest: Basic = m2(&dependent, base)?;
        if offset == zero() && !rest.is_mul() && !rest.is_pow() {
            continue;
        }
        let u: Basic = fresh("u", &[]);
        let moved: Basic = crate::core::subs::subs(&rest, x, &d2(&s2(&u, &offset)?, &slope)?)?;
        // (each function of an expanded argument, the products as sums)
        let moved: Basic = crate::core::function::replace_where(&moved, &|node| is_fn(node, &WAVES), &|node| {
            let Head::Function(function) = node.head() else {
                return Ok(node.clone());
            };
            crate::functions::apply_function(*function, &[expand(&node.args()[0])?])
        })?;
        let moved: Basic = expand(&crate::simplify::fu::tr8(&moved, true)?)?;
        let integrand: Basic = expand(&d2(&moved, &u)?)?;
        let found: Option<Basic> = attempt(long_budget(), || {
            crate::integrals::manualintegrate::manualintegrate(&integrand, &u)
        })?;
        let Some(found) = found.filter(|v| !has_any(v, &|n| matches!(n.head(), Head::Integral))) else {
            continue;
        };
        let value: Basic = m2(&constant, &crate::core::subs::subs(&found, &u, base)?)?;
        return d2(&value, &slope).map(Some);
    }
    Ok(None)
}

/// A constant times a finite sum over limits free of `x`: the sum of the
/// antiderivatives of its terms, under the assumption that the index is in its
/// range (`Sum(sin(n*x), (n, 1, N))`, sympy/sympy#31275, V121)
/// (`_term_by_term`).
fn term_by_term(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    let (constant, dependent) = crate::core::expr::as_independent(f, x, false)?;
    if !matches!(dependent.head(), Head::Sum) || dependent.args().len() != 2 {
        return Ok(None);
    }
    let limits: &[Basic] = dependent.args()[1].args();
    let [n, lower, upper] = limits else {
        return Ok(None);
    };
    let infinite = |e: &Basic| matches!(e.head(), Head::Infinity | Head::NegativeInfinity);
    if infinite(lower) || infinite(upper) || lower.has(x) || upper.has(x) {
        return Ok(None);
    }
    let mut flags: Vec<(Predicate, bool)> = vec![(Predicate::integer, true)];
    if is(lower, Predicate::positive) == Some(true) {
        flags.push((Predicate::positive, true));
    }
    let index: Basic = fresh(&symbol_name(n), &flags);
    let function: Basic = crate::core::subs::subs(&dependent.args()[0], n, &index)?;
    let term: Basic = indefinite(&function, x, assumptions, true, true)?;
    if is_unevaluated(&term) {
        return Ok(None);
    }
    let summand: Basic = crate::core::subs::subs(&term, &index, n)?;
    let total: Basic = crate::concrete::expr_with_limits::sum_(&summand, &[dependent.args()[1].clone()])?;
    m2(&constant, &total).map(Some)
}

/// The integral of an order term in `x` alone: `O(x**(n + 1))` for `O(x**n)`
/// at 0 with `n > -1`, `O(x**(n + 1), (x, oo))` for `O(x**n, (x, oo))` with `n
/// < -1` (`n` rational). It is the order of the antiderivative of the remainder
/// which vanishes at the point: `|r(t)| <= C*|t|**n` near the point gives
/// `|int_0^x r| <= C*|x|**(n + 1)/(n + 1)`, and `int_x^oo |r| <= C*x**(n +
/// 1)/(-n - 1)`. `None` elsewhere: where the integral of the remainder diverges
/// at the point (`O(1/x)` and `O(x**-2)` at 0, `O(1/x)` and `O(1)` at `oo`) no
/// antiderivative of it vanishes there, and the order of another point or
/// variable, or of another function, is not integrated (`order_integral`).
pub fn order_integral(o: &Basic, x: &Basic) -> OptR {
    use crate::numbers::{rat, Rat};
    if !matches!(o.head(), Head::Order) {
        return Ok(None);
    }
    let (base, limits) = crate::core::order::parts(o);
    if limits.len() != 1 || limits[0].0 != *x {
        return Ok(None);
    }
    let n: Rat = if base == int(1) {
        rat(0, 1)
    } else if base == *x {
        rat(1, 1)
    } else if base.is_pow() && base.args()[0] == *x && base.args()[1].is_rational_class() {
        match base.args()[1].as_rational() {
            Some(n) => n.clone(),
            None => return Ok(None),
        }
    } else {
        return Ok(None);
    };
    let point: &Basic = &limits[0].1;
    if (*point == int(0) && n > rat(-1, 1)) || (*point == Basic::oo() && n < rat(-1, 1)) {
        let power: Basic = crate::core::power::pow(x, &Basic::from_rational(n + rat(1, 1)))?;
        return crate::core::order::order(&power, &[(x.clone(), point.clone())]).map(Some);
    }
    Ok(None)
}

/// The integral of a sum with an order term in `x` (a series): that of the
/// other terms plus that of the order term ([`order_integral`]), the
/// unevaluated `Integral` of the whole when either is not found (SymPy moved an
/// order term at `oo` to 0, where it absorbed the integrated terms:
/// `integrate(1/x + O(x**-3, (x, oo)), x)` was `O(x**(-2))`, sympy/sympy#32055
/// LO5). `None` without an order term in `x` (`_with_order_term`).
fn with_order_term(f: &Basic, x: &Basic, assumptions: &[Basic], special_values: bool, sympy_style: bool) -> OptR {
    let is_order = |t: &Basic| matches!(t.head(), Head::Order);
    let terms: Vec<Basic> = if f.is_add() { f.args().to_vec() } else { vec![f.clone()] };
    let orders: Vec<usize> = (0..terms.len())
        .filter(|k| is_order(&terms[*k]) && terms[*k].has(x))
        .collect();
    let unevaluated = || crate::integrals::integral::integral(f, x, None).map(Some);
    if orders.is_empty() {
        return Ok(None);
    }
    if orders.len() != 1 {
        return unevaluated();
    }
    let others: Vec<Basic> = (0..terms.len())
        .filter(|k| *k != orders[0])
        .map(|k| terms[k].clone())
        .collect();
    let rest: Basic = crate::core::add::add(&others)?;
    let Some(integrated) = order_integral(&terms[orders[0]], x)? else {
        return unevaluated();
    };
    if has_any(&rest, &is_order) {
        return unevaluated();
    }
    let antiderivative: Basic = if rest.has(x) {
        indefinite(&rest, x, assumptions, special_values, sympy_style)?
    } else {
        crate::core::mul::mul(&[rest, x.clone()])?
    };
    if is_unevaluated(&antiderivative) {
        return unevaluated();
    }
    crate::core::add::add(&[antiderivative, integrated]).map(Some)
}

/// An antiderivative in `x` of `d`, a `Derivative` with a positive integer
/// order in `x` (one order less) or `Subs(Derivative(g, xi), xi, p*x + q)`
/// with `p` free of `x` and nonzero (`g` at `p*x + q` with one order less in
/// `xi`, over `p`); `None` for anything else. Partial derivatives of undefined
/// functions are taken to commute (the functions are smooth:
/// `docs/conventions.md`) (`_undone_derivative`).
fn undone_derivative(d: &Basic, x: &Basic) -> OptR {
    use crate::core::function::{derivative, derivative_node_orders, derivative_orders, doit, subs_node};
    if matches!(d.head(), Head::Derivative) {
        if crate::core::function::has_symbolic_order(d) {
            return Ok(None);
        }
        let orders: Vec<(Basic, Basic)> = derivative_orders(d);
        if !orders.iter().any(|(s, _)| s == x) {
            return Ok(None);
        }
        let mut kept: Vec<(Basic, Basic)> = Vec::new();
        for (s, n) in orders {
            if s != *x {
                kept.push((s, n));
            } else if n != int(1) {
                let less: Basic = s2(&n, &int(1))?;
                kept.push((s, less));
            }
        }
        let function: &Basic = &d.args()[0];
        return if kept.is_empty() {
            Ok(Some(function.clone()))
        } else {
            derivative_node_orders(function, &kept).map(Some)
        };
    }
    if matches!(d.head(), Head::Subs) && d.args()[1].args().len() == 1 {
        let (inner, xi, u) = (&d.args()[0], &d.args()[1].args()[0], &d.args()[2].args()[0]);
        let polynomial = crate::core::expr::polynomial_like(
            u,
            std::slice::from_ref(x),
            crate::core::expr::PolynomialKind::Polynomial,
        );
        if !matches!(inner.head(), Head::Derivative) || inner.free_symbols().contains(x) || polynomial != Some(true) {
            return Ok(None);
        }
        let p: Basic = derivative(u, x)?;
        if p.has(x) || is(&p, Predicate::zero) != Some(false) {
            return Ok(None);
        }
        let Some(undone) = undone_derivative(inner, xi)? else {
            return Ok(None);
        };
        return d2(&doit(&subs_node(&undone, vec![xi.clone()], vec![u.clone()]))?, &p).map(Some);
    }
    Ok(None)
}

/// The terms which are a constant times a derivative in `x`
/// (`Derivative(f(x), x)`, `Subs(Derivative(f(t), t), t, x - u)`, as the
/// substitutions write the derivatives of undefined functions of a linear
/// argument), integrated by undoing the derivative (sympy/sympy#6407); the
/// other terms by the methods (`_derivatives`).
fn derivatives(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    if !has_any(f, &|n| matches!(n.head(), Head::Derivative)) {
        return Ok(None);
    }
    let mut undone: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(f) {
        let (constant, dependent) = crate::core::expr::as_independent(&term, x, false)?;
        match undone_derivative(&dependent, x)? {
            None => rest.push(term),
            Some(found) => undone.push(m2(&constant, &found)?),
        }
    }
    if undone.is_empty() {
        return Ok(None);
    }
    if !rest.is_empty() {
        let sum: Basic = crate::core::add::add(&rest)?;
        let Some((others, _)) = verified_antiderivative(&sum, x, assumptions, None)? else {
            return Ok(None);
        };
        undone.push(others);
    }
    crate::core::add::add(&undone).map(Some)
}

/// `isinstance(e, Rational)`.
fn is_rational_number(e: &Basic) -> bool {
    e.as_rational().is_some()
}

/// The exponent of `e`, a rational power of `x` (1 for `x` itself).
fn power_of(e: &Basic, x: &Basic) -> Option<Basic> {
    if e == x {
        return Some(int(1));
    }
    (e.is_pow() && e.args()[0] == *x && is_rational_number(&e.args()[1])).then(|| e.args()[1].clone())
}

/// `c*x**(s - 1)*hyper(a, b, k*x**m)` (`c`, `k` free of `x`, `s` and `m > 0`
/// rational): integrated term by term, `c*x**s/s*hyper(a + [s/m], b + [s/m +
/// 1], k*x**m)`, `s/m` not a nonpositive integer (the series of
/// `Cin(pi**2*z)/z`, the last integral of sympy/sympy#5741)
/// (`_hypergeometric_power`).
fn hypergeometric_power(f: &Basic, x: &Basic) -> OptR {
    use crate::functions::special::hyper::{hyper, hyper_ap, hyper_bq};
    let (constant, dependent) = crate::core::expr::as_independent(f, x, false)?;
    let nodes: Vec<Basic> = crate::core::expr::factors_of(&dependent)
        .into_iter()
        .filter(|factor| matches!(factor.head(), Head::Hyper))
        .collect();
    let [node] = nodes.as_slice() else {
        return Ok(None);
    };
    let (ap, bq, argument) = (hyper_ap(node), hyper_bq(node), &node.args()[2]);
    if ap.iter().chain(bq).any(|parameter| parameter.has(x)) {
        return Ok(None);
    }
    let power: Basic = cancel(&d2(&dependent, node)?)?;
    let s: Basic = if power == int(1) {
        int(1)
    } else if let Some(exponent) = power_of(&power, x) {
        a2(&exponent, &int(1))?
    } else {
        return Ok(None);
    };
    let (_, monomial) = crate::core::expr::as_independent(argument, x, false)?;
    let Some(m) = power_of(&monomial, x) else {
        return Ok(None);
    };
    if s == zero() || is(&m, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let ratio: Basic = d2(&s, &m)?;
    if is(&ratio, Predicate::integer) == Some(true) && is(&ratio, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let mut above: Vec<Basic> = ap.to_vec();
    let mut below: Vec<Basic> = bq.to_vec();
    below.push(a2(&ratio, &int(1))?);
    above.push(ratio);
    let factor: Basic = d2(&m2(&constant, &crate::core::power::pow(x, &s)?)?, &s)?;
    m2(&factor, &hyper(&above, &below, argument)?).map(Some)
}

/// `(p, q)` with `u = p*x + q`, `p` a nonzero real number and `q` a real
/// number; `None` otherwise (`_linear_argument`).
fn linear_argument(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let real_number =
        |e: &Basic| crate::core::assumptions::is_number(e) && is(e, Predicate::extended_real) == Some(true);
    let p: Basic = crate::core::function::derivative(u, x)?;
    if p.has(x) || !real_number(&p) || is(&p, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let q: Basic = crate::core::function::expand_default(&s2(u, &m2(&p, x)?)?)?;
    Ok(real_number(&q).then_some((p, q)))
}

/// `c*sqrt(A + B*cos(u))` or `c*sqrt(A + B*sin(u))` with `A > 0`, `B = +-A`
/// numbers and `u` linear in `x`: the radicand is `2*A*sin(v)**2` for a linear
/// `v` (`1 + sin(x) = 2*sin(x/2 + pi/4)**2`), and `sqrt(sin(v)**2)`
/// (principal) has the antiderivative `2*floor(re(v)/pi) - cos(v -
/// pi*floor(re(v)/pi))`: on the strip `k*pi < re(v) < (k + 1)*pi` the sign of
/// `re(sin(v))` is `(-1)**k`, so `sqrt(sin(v)**2) = (-1)**k*sin(v) = sin(v -
/// k*pi)`, and the steps of the floor make it continuous on the real line
/// (sympy/sympy#5677: `sqrt(2 + 2*sin(x))`; the conjugate form `-2*sqrt(2 -
/// 2*sin(x))` holds where `cos(x) > 0` only) (`_half_angle_radical`).
pub(crate) fn half_angle_radical(f: &Basic, x: &Basic) -> OptR {
    let expand = crate::core::function::expand_default;
    let (constant, dependent) = crate::core::expr::as_independent(f, x, false)?;
    if !dependent.is_pow() || dependent.args()[1] != Basic::half() || !dependent.args()[0].is_add() {
        return Ok(None);
    }
    let (a, rest) = crate::core::expr::as_independent(&dependent.args()[0], x, true)?;
    let (b, trig) = crate::core::expr::as_independent(&rest, x, false)?;
    let number = crate::core::assumptions::is_number;
    if !is_fn(&trig, &[Function::Sin, Function::Cos])
        || !number(&a)
        || !number(&b)
        || is(&a, Predicate::positive) != Some(true)
    {
        return Ok(None);
    }
    let Some((p, q)) = linear_argument(&trig.args()[0], x)? else {
        return Ok(None);
    };
    let pi: Basic = Basic::pi();
    let half_pi: Basic = d2(&pi, &int(2))?;
    // sin(u) = cos(u - pi/2); A + A*cos(w) = 2*A*sin(w/2 + pi/2)**2, A - A*cos(w) = 2*A*sin(w/2)**2
    let shift: Basic = if is_fn(&trig, &[Function::Sin]) {
        crate::core::mul::neg(&half_pi)?
    } else {
        zero()
    };
    let offset: Basic = if expand(&s2(&b, &a)?)? == zero() {
        half_pi
    } else if expand(&a2(&b, &a)?)? == zero() {
        zero()
    } else {
        return Ok(None);
    };
    let v: Basic = a2(
        &a2(&d2(&m2(&p, x)?, &int(2))?, &d2(&a2(&q, &shift)?, &int(2))?)?,
        &offset,
    )?;
    let k: Basic =
        crate::functions::elementary::integers::floor(&d2(&crate::functions::elementary::complexes::re(&v)?, &pi)?)?;
    let cosine: Basic = crate::functions::apply_function(Function::Cos, &[s2(&v, &m2(&pi, &k)?)?])?;
    let root: Basic = crate::core::power::pow(&m2(&int(2), &a)?, &Basic::half())?;
    let factor: Basic = d2(&m2(&m2(&constant, &root)?, &int(2))?, &p)?;
    m2(&factor, &s2(&m2(&int(2), &k)?, &cosine)?).map(Some)
}

/// `c*tan(u)**(m/n)` (or `cot`), `u` linear in `x`, `m/n` not an integer: with
/// `t = tan(u)**(1/n)`, `tan(u) = t**n` and `du = n*t**(n - 1)/(1 + t**(2*n))
/// dt`, the rational function `n*t**(m + n - 1)/(1 + t**(2*n))` (`-` and
/// `t**(2*n) + 1` the same for `cot`, `du = -n*t**(n - 1)/(1 + t**(2*n))`),
/// whose antiderivative in `t` is put back (sympy/sympy#7051:
/// `sqrt(tan(x))`). The logarithms of the rational integrator are kept apart,
/// so that no cut is crossed for `tan(u) < 0` (`_tangent_power`).
fn tangent_power(f: &Basic, x: &Basic) -> OptR {
    let pow = crate::core::power::pow;
    let (constant, dependent) = crate::core::expr::as_independent(f, x, false)?;
    if !dependent.is_pow() || !is_fn(&dependent.args()[0], &[Function::Tan, Function::Cot]) {
        return Ok(None);
    }
    let base: &Basic = &dependent.args()[0];
    let Some(exponent) = dependent.args()[1].as_rational().filter(|e| !e.is_int()) else {
        return Ok(None);
    };
    let Some((p, _)) = linear_argument(&base.args()[0], x)? else {
        return Ok(None);
    };
    let m: Basic = Basic::integer(crate::numbers::numer(exponent));
    let n: Basic = Basic::integer(crate::numbers::denom(exponent));
    let t: Basic = Dummy::new("t", &[]).0;
    let sign: Basic = int(if is_fn(base, &[Function::Tan]) { 1 } else { -1 });
    let power: Basic = pow(&t, &s2(&a2(&m, &n)?, &int(1))?)?;
    let denominator: Basic = a2(&int(1), &pow(&t, &m2(&int(2), &n)?)?)?;
    let quotient: Basic = d2(&m2(&m2(&sign, &n)?, &power)?, &denominator)?;
    let Some((found, _)) = verified_antiderivative(&quotient, &t, &[], Some(&["rational"]))? else {
        return Ok(None);
    };
    let big_g: Basic = crate::core::function::expand_log(&found, true, true, false)?;
    let root: Basic = pow(base, &d2(&int(1), &n)?)?;
    m2(&d2(&constant, &p)?, &replaced(&big_g, &[(t, root)])?).map(Some)
}

/// `c*exp(p*x + q)*trig(u1)*trig(u2)*...` (sines and cosines of linear
/// arguments, `p` and the slopes of any symbols): the product of the
/// trigonometric factors as a sum of sines and cosines of single linear
/// arguments (`TR8`), and for each `exp(p*x)*sin(k*x + phi)` the
/// antiderivative `exp(p*x)*(p*sin(k*x + phi) - k*cos(k*x + phi))/(p**2 +
/// k**2)` (`p*cos + k*sin` for a cosine). The values of the parameters at which
/// `p**2 + k**2` vanishes get their cases from [`indefinite_integral`]
/// (sympy/sympy#4232: `exp(x)*cos(a + b*x)*sin(c + d*x)` was a quotient of
/// tangent polynomials after 90 s) (`_exponential_sinusoid`).
fn exponential_sinusoid(f: &Basic, x: &Basic) -> OptR {
    const WAVES: [Function; 2] = [Function::Sin, Function::Cos];
    let exp = crate::functions::elementary::exponential::exp;
    let slope_of = |u: &Basic| crate::core::function::derivative(u, x);
    let expand = crate::core::function::expand_default;
    let (constant, dependent) = crate::core::expr::as_independent(f, x, false)?;
    let mut exponent: Basic = zero();
    let mut trigonometric: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(&dependent) {
        if is_fn(&factor, &[Function::Exp]) {
            exponent = a2(&exponent, &factor.args()[0])?;
        } else if is_fn(&factor, &WAVES) {
            trigonometric.push(factor);
        } else if factor.is_pow() && is_fn(&factor.args()[0], &WAVES) {
            let count = factor.args()[1]
                .as_rational()
                .filter(|e| e.is_int() && **e > crate::numbers::rat(0, 1))
                .map(crate::numbers::numer);
            let Some(count) = count else {
                return Ok(None);
            };
            // (more than 6 factors are declined below)
            let count: usize = usize::try_from(count).unwrap_or(7).min(7);
            trigonometric.extend(std::iter::repeat(factor.args()[0].clone()).take(count));
        } else {
            return Ok(None);
        }
    }
    if trigonometric.is_empty() || trigonometric.len() > 6 || exponent == zero() {
        // (products of sines and cosines alone: the trigonometric method's answer, as before)
        return Ok(None);
    }
    if trigonometric.len() == 1 && f.free_symbols().iter().all(|s| s == x) {
        // (one sinusoid with numbers: the trigonometric method's answer, as before)
        return Ok(None);
    }
    let p: Basic = slope_of(&exponent)?;
    if p.has(x) {
        return Ok(None);
    }
    let q: Basic = expand(&s2(&exponent, &m2(&p, x)?)?)?;
    for node in &trigonometric {
        if slope_of(&node.args()[0])?.has(x) {
            return Ok(None);
        }
    }
    let terms: Basic = expand(&crate::simplify::fu::tr8(
        &crate::core::mul::raw_mul(trigonometric),
        true,
    )?)?;
    let px: Basic = exp(&m2(&p, x)?)?;
    let mut found: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&terms) {
        let (c, trig) = crate::core::expr::as_independent(&term, x, false)?;
        if trig == int(1) {
            let value: Basic = if p != zero() { d2(&px, &p)? } else { x.clone() };
            found.push(m2(&c, &value)?);
            continue;
        }
        if !is_fn(&trig, &WAVES) {
            return Ok(None);
        }
        let u: &Basic = &trig.args()[0];
        let k: Basic = slope_of(u)?;
        if k.has(x) {
            return Ok(None);
        }
        let sine: Basic = crate::functions::apply_function(Function::Sin, std::slice::from_ref(u))?;
        let cosine: Basic = crate::functions::apply_function(Function::Cos, std::slice::from_ref(u))?;
        let combination: Basic = if is_fn(&trig, &[Function::Sin]) {
            s2(&m2(&p, &sine)?, &m2(&k, &cosine)?)?
        } else {
            a2(&m2(&p, &cosine)?, &m2(&k, &sine)?)?
        };
        let square = |e: &Basic| crate::core::power::pow(e, &int(2));
        found.push(d2(&m2(&m2(&c, &px)?, &combination)?, &a2(&square(&p)?, &square(&k)?)?)?);
    }
    m2(&m2(&constant, &exp(&q)?)?, &crate::core::add::add(&found)?).map(Some)
}

/// The heuristic Risch integrator on the canonical forms of `f`
/// (`_rewritten_heurisch`).
fn rewritten_heurisch(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    if hyperbolic(f) {
        return Ok(None);
    }
    let (forms, implied) = forms_of(f, x, assumptions)?;
    for form in &forms {
        if let Some(found) = verified_antiderivative(form, x, &implied, Some(&["heurisch"]))? {
            return Ok(Some(found.0));
        }
    }
    Ok(None)
}

/// The antiderivative of `f` through `substitution` (`_substituted`).
fn substituted(substitution: &crate::integrals::rewriting::Substitution, inner: &[Basic]) -> OptR {
    use crate::integrals::rewriting::{rewritten_forms, substitute_back};
    let (g, t) = (&substitution.integrand, &substitution.variable);
    let mut candidates: Vec<Basic> = vec![g.clone()];
    candidates.extend(attempt(budget(), || rewritten_forms(g, t, inner))?.unwrap_or_default());
    for candidate in &candidates {
        if let Some(found) = verified_antiderivative(candidate, t, inner, Some(&TYPED))? {
            return Ok(Some(substitute_back(&found.0, t, &substitution.back)?));
        }
    }
    Ok(None)
}

/// An antiderivative of `f` which checks by [`is_antiderivative`], with
/// the name of the method which found it; `None` when no method gives
/// one; `methods` restricts the names tried (`verified_antiderivative`).
pub fn verified_antiderivative(
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    methods: Option<&[&str]>,
) -> PolyResult<Option<(Basic, String)>> {
    if methods.is_none() {
        if let Some(form) = principal_form(f, x, assumptions)? {
            if let Some(principal) = on_principal_branches(f, x, assumptions, &form)? {
                return Ok(Some(principal));
            }
            // (then the methods on f itself, whose antiderivatives keep the nodes whole: li(x*exp(x)) of
            // (x + 1)*exp(x)/log(x*exp(x)) holds everywhere, where the form (x + 1)*exp(x)/(x + log(x) + c) has
            // none; those which take exp(u)**v for exp(u*v) are refused by the check of the regions where it is
            // not)
        }
    }
    for name in METHODS {
        if methods.is_some_and(|m| !m.contains(&name)) {
            continue;
        }
        let found: Option<Basic> = match method(name, f, x, assumptions) {
            Ok(v) => v,
            // the internals fail on some inputs
            Err(
                PolyError::ZeroDivision(_) | PolyError::Index(_) | PolyError::Recursion(_) | PolyError::Arithmetic(_),
            ) => None,
            Err(e) => return Err(e),
        };
        let Some(found) = found else {
            continue;
        };
        if is_unevaluated(&found) || has_nan_zoo_oo(&found) {
            continue;
        }
        let allowed = f.free_symbols();
        if found.free_symbols().iter().any(|s| s != x && !allowed.contains(s)) {
            // a constant of integration or a dummy leaked
            continue;
        }
        let mut found: Basic = found;
        if has_heads(&found, &[Function::PolyLog]) && has_heads(&found, &[Function::ExpPolar, Function::PolarLift]) {
            // a polylogarithm of an argument on the Riemann surface of the logarithm (the Meijer route): on the
            // plane, as the definite integrals have it, and checked like any other form
            found = crate::integrals::marichev::principal_polylogarithms(&found)?;
        }
        let found: Basic = real_form(&found, f, x, assumptions)?;
        if is_antiderivative(&found, f, x, assumptions)? == Some(true) {
            return Ok(Some((found, name.to_string())));
        }
    }
    Ok(None)
}

/// `Integral(f, x)` by the methods, each result checked; the unevaluated
/// `Integral` when none gives an antiderivative which checks; with
/// `special_values` the isolated values of the parameters get cases
/// (`indefinite_integral`).
///
/// In an integrand with `exp(u)**v`, `sqrt(P**3)`, `log(exp(u))` (the nodes of
/// [`branch_nodes`]) each node is written as a constant times its principal
/// form, the integrand integrated so and the constant put back as the quotient
/// of the node by its principal form (or their difference, for a logarithm),
/// locally constant: the antiderivative of `exp(2*x**2)**(3/2)` is
/// `sqrt(3)*sqrt(pi)*exp(-3*x**2)*exp(2*x**2)**(3/2)*erfi(sqrt(3)*x)/6`, and
/// `sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6` for a real `x` or under `x > 0`.
pub fn indefinite_integral(f: &Basic, x: &Basic, assumptions: &[Basic], special_values: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    indefinite(f, x, assumptions, special_values, true)
}

/// An antiderivative of `f` within `seconds` (the time limit of the
/// settings when `None`), with the cases of the special values when
/// `cases`; `None` when none checks or the time is up, and with `closed`
/// also when it has a `Piecewise` or a polar number
/// (`closed_antiderivative`).
pub fn closed_antiderivative(f: &Basic, x: &Basic, cases: bool, closed: bool, seconds: Option<f64>) -> OptR {
    let limit: Option<f64> = seconds.or(crate::settings::settings().timeout);
    let found: Option<Basic> = attempt(limit, || indefinite(f, x, &[], cases, true))?;
    let Some(found) = found.filter(|v| !is_unevaluated(v)) else {
        return Ok(None);
    };
    if closed && (has_any(&found, &|n| matches!(n.head(), Head::Piecewise)) || has_heads(&found, &[Function::ExpPolar]))
    {
        return Ok(None);
    }
    Ok(Some(found))
}

/// [`indefinite_integral`]; the cases of the special values in SymPy's
/// form with `sympy_style` (`_indefinite`).
fn indefinite(f: &Basic, x: &Basic, assumptions: &[Basic], special_values: bool, sympy_style: bool) -> R {
    if let Some(termwise) = term_by_term(f, x, assumptions)? {
        return Ok(termwise);
    }
    if let Some(with_order) = with_order_term(f, x, assumptions, special_values, sympy_style)? {
        return Ok(with_order);
    }
    let found: Basic = match verified_antiderivative(f, x, assumptions, None)? {
        Some((found, _)) => found,
        None => {
            // the elementary part which the Risch algorithm splits off a
            // nonelementary integral, and the rest by the methods or left
            // unevaluated (integration round 32, task RX)
            let Some(split) = risch_partial(f, x, assumptions)? else {
                return crate::integrals::integral::integral(f, x, None);
            };
            if is_unevaluated(&split) {
                return Ok(split);
            }
            split
        }
    };
    if !special_values {
        return Ok(found);
    }
    let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(symbol_name);
    let at_point = |point: &crate::special_values::Point, at: &[Basic]| -> OptR {
        Ok(Some(indefinite(
            &crate::special_values::replaced(f, point)?,
            x,
            at,
            true,
            false,
        )?))
    };
    // an error of the test (Python's raises through with_special_values)
    // is kept and raised after it
    let failure: std::cell::RefCell<Option<PolyError>> = std::cell::RefCell::new(None);
    let defined = |point: &crate::special_values::Point| -> bool {
        if failure.borrow().is_some() {
            return false;
        }
        match crate::special_values::replaced(f, point) {
            Ok(g) => crate::special_values::defined_problem(&g, std::slice::from_ref(x)),
            Err(e) => {
                *failure.borrow_mut() = Some(e);
                false
            }
        }
    };
    let value: R = crate::special_values::with_special_values_and_algebraic_points(
        &found,
        &parameters,
        assumptions,
        &at_point,
        Some(&defined),
        sympy_style,
        None,
        false,
        Some(&|e: &Basic| {
            let mut found: Vec<Basic> = rational::vanishing_radical_norms(e, x)?;
            found.extend(rational::vanishing_leading_coefficients(e, x)?);
            Ok(found)
        }),
        false,
        &[],
        crate::special_values::MAX_POINTS,
        true,
    );
    if let Some(e) = failure.into_inner() {
        return Err(e);
    }
    // (and at the zeros of functions of the parameters: sin(a) = -1)
    crate::special_values::with_kernel_values(
        &value?,
        std::slice::from_ref(f),
        &parameters,
        assumptions,
        &|at: &[Basic], statements: &[Basic]| Ok(Some(indefinite(&at[0], x, statements, true, false)?)),
        &|at: &[Basic]| crate::special_values::defined_problem(&at[0], std::slice::from_ref(x)),
        sympy_style,
        None,
        false,
    )
}

/// When no method integrates `f`: `g + G` with `(g, h)` the split of
/// `risch_integrate_partial` (`f == D(g) + h`, `h` proved to have no
/// elementary integral) and `G` the antiderivative of `h` by the methods
/// (special functions), checked against `f`; otherwise `g` plus the
/// antiderivatives of the terms of `h` which the methods find (four terms at
/// most) and the unevaluated `Integral` of the others; `None` when the Risch
/// algorithm splits nothing off (`_risch_partial`).
fn risch_partial(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptR {
    let split: Option<(Basic, Basic)> = attempt(budget(), || {
        crate::integrals::risch::risch::risch_integrate_partial(f, x)
    })?
    .flatten();
    let Some((g, h)) = split else {
        return Ok(None);
    };
    let left_over = |e: &Basic| -> R { crate::integrals::integral::integral(e, x, None) };
    if let Some((rest, _)) = verified_antiderivative(&h, x, assumptions, None)? {
        let total: Basic = a2(&g, &rest)?;
        if is_antiderivative(&total, f, x, assumptions)? == Some(true) {
            return Ok(Some(total));
        }
    }
    // the terms of h which the methods integrate (exp(x**2) in erfi), the
    // others unevaluated
    let terms: Vec<Basic> = crate::core::expr::terms_of(&h);
    let mut found: Vec<Basic> = vec![g.clone()];
    let mut left: Vec<Basic> = Vec::new();
    if terms.len() > 1 && terms.len() <= 4 {
        for term in terms {
            match verified_antiderivative(&term, x, assumptions, None)? {
                None => left.push(term),
                Some((antiderivative, _)) => found.push(antiderivative),
            }
        }
    }
    if found.len() == 1 {
        return a2(&g, &left_over(&h)?).map(Some);
    }
    if left.is_empty() {
        let total: Basic = crate::core::add::add(&found)?;
        if is_antiderivative(&total, f, x, assumptions)? == Some(true) {
            return Ok(Some(total));
        }
        return a2(&g, &left_over(&h)?).map(Some);
    }
    found.push(left_over(&crate::core::add::add(&left)?)?);
    crate::core::add::add(&found).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Subs(Derivative(f(xi), xi), xi, 2*x - a)` has the antiderivative
    /// `f(2*x - a)/2` in `x`.
    #[test]
    fn the_derivative_of_a_linear_argument_is_undone() {
        let symbol = |name: &str| crate::core::symbol::Symbol::new(name, &[]).0;
        let parse = |text: &str| crate::core::parsing::parse(text, true).expect("an expression");
        let (x, xi) = (symbol("x"), symbol("xi"));
        let inner: Basic = crate::core::function::derivative_node(&parse("f(xi)"), &[(xi.clone(), 1)]);
        let at = |point: &str| crate::core::function::subs_node(&inner, vec![xi.clone()], vec![parse(point)]);
        let undone = |point: &str| undone_derivative(&at(point), &x).expect("no error");
        assert_eq!(undone("2*x - a"), Some(parse("f(2*x - a)/2")));
        assert_eq!(undone("x**2"), None);
    }
}
