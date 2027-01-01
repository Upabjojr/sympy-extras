//! Port of `sympy_extras/integrals/antiderivative.py`: definite integrals
//! from an antiderivative, cut at the discontinuities of the
//! antiderivative and the singularities of the integrand inside the range
//! and evaluated by one-sided limits; the principal value and Hadamard's
//! finite part by the symmetric excision at the singular points.
//!
//! Python's binary operators evaluate at each step: the expressions are
//! built with the binary helpers in the same association.

#![allow(clippy::mutable_key_type)]
#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_integer_class};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// An antiderivative of `f` in `x` under the assumptions, by the exact
/// methods or (with the last argument `true`) by the heuristic ones
/// (`AntiderivativeStep`).
pub type AntiderivativeStep<'a> = &'a dyn Fn(&Basic, &Basic, &[Basic], bool) -> OptR;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn one() -> Basic {
    Basic::one()
}
fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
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
fn p2(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn ng(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn log(a: &Basic) -> R {
    crate::functions::elementary::exponential::log(a)
}
fn exp(a: &Basic) -> R {
    crate::functions::elementary::exponential::exp(a)
}
fn abs_(a: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(a)
}
fn im(a: &Basic) -> R {
    crate::functions::elementary::complexes::im(a)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn budget(share: f64) -> Option<f64> {
    timeout().map(|t| t / share)
}
fn attempt<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
fn ask(query: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    crate::assumptions::ask::ask(query, assumptions, None)
}
fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
fn lt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::lt(a, b)
}
fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    matches!(e.head(), Head::Function(f) if fs.contains(f))
}
fn has_any(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn has_fn(e: &Basic, fs: &[Function]) -> bool {
    has_any(e, &|n| is_fn(n, fs))
}
fn has_infinities(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Infinity | Head::NegativeInfinity))
}
fn is_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e)
}
fn is_unevaluated(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Integral))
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
fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(crate) fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}
fn is_symbol(e: &Basic) -> bool {
    matches!(e.head(), Head::Symbol(_) | Head::Dummy(..))
}
fn xreplace(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}
fn is_polynomial_in(e: &Basic, syms: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, syms, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
}
fn reals() -> Basic {
    crate::sets::sets::reals()
}

/// A dummy with a name of its own (`_fresh`).
fn fresh(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    Dummy::new(
        &format!("{}_{}", name, COUNTER.fetch_add(1, Ordering::Relaxed)),
        assumptions,
    )
    .0
}

/// The methods of the indefinite dispatcher tried for a definite integral.
pub const METHODS: [&str; 14] = [
    "derivatives",
    "hypergeometric",
    "half angle",
    "tangent power",
    "exponential sinusoid",
    "rational",
    "radicals",
    "exponential",
    "trigonometric",
    "risch",
    "trager",
    "binomial",
    "manual",
    "meijer",
];

/// The heuristic methods, tried late and under a larger budget.
const LATE_METHODS: [&str; 5] = ["heurisch", "rewriting", "rewritten heurisch", "manual", "meijer"];

/// The elementary functions of linear arguments which integrate takes at
/// once (`_ELEMENTARY`).
const ELEMENTARY: [Function; 5] = [
    Function::Sin,
    Function::Cos,
    Function::Exp,
    Function::Sinh,
    Function::Cosh,
];

/// An antiderivative of `f` by the radical table, by
/// [`elementary_antiderivative`] for a polynomial in elementary functions,
/// by parts for the shapes with `log(x)` or `erf`, and by the verified
/// methods of `indefinite` otherwise (`antiderivative`).
pub fn antiderivative(f: &Basic, x: &Basic, assumptions: &[Basic], late: bool) -> OptR {
    // (the jumps of the antiderivative are placed by the caller: the substitution which avoids them between the
    // roots of the radicand gave sqrt(x**2 + x)/(x**2 + 1)**2 a form whose values at the ends of (0, 1) were not
    // found in time)
    if let Some(found) = crate::integrals::radicals::quadratic_radical_antiderivative(f, x, &[], true, false)? {
        return Ok(Some(found));
    }
    if elementary_polynomial(f, x)? {
        let g: Basic = crate::core::function::replace_where(f, &|n| is_fn(n, &ELEMENTARY), &expanded_argument)?;
        if let Some(found) = elementary_antiderivative(&g, x, timeout())? {
            return Ok(Some(found));
        }
    }
    if has_fn(f, &[Function::Exp]) {
        if let Some(found) = crate::integrals::exponential::half_power_exponential(f, x)? {
            return Ok(Some(found));
        }
    }
    if let Some(found) = logarithm_by_parts(f, x)? {
        return Ok(Some(found));
    }
    if let Some(found) = error_function_by_parts(f, x)? {
        return Ok(Some(found));
    }
    if let Some(found) = integral_function_by_parts(f, x)? {
        return Ok(Some(found));
    }
    if !late {
        // log(P)*R with a rational antiderivative of R, by parts onto a rational integrand, the parameters of P
        // kept (the bug: log(t**2 + a)/(t + 1)**2 had no antiderivative within the time of the step)
        if let Some(found) = crate::integrals::logarithmic::logarithm_times_rational(f, x, None)? {
            return Ok(Some(found));
        }
        // a power of a logarithm of a linear function times a rational function with simple poles:
        // polylogarithms (the bug: log(t)/(t**2 - 1) over (1, 2) and over (0, 2) came back unevaluated, no method
        // having its antiderivative)
        if let Some(found) = crate::integrals::logarithmic::logarithm_power_times_rational(f, x)? {
            return Ok(Some(found));
        }
    }
    let methods: Vec<&str> = if late { LATE_METHODS.to_vec() } else { METHODS.to_vec() };
    let share: f64 = if late { 4.0 } else { 8.0 };
    let verified = attempt(budget(share), || {
        crate::integrals::indefinite::verified_antiderivative(f, x, assumptions, Some(&methods))
    })?
    .flatten();
    if let Some(found) = verified {
        return Ok(Some(found.0));
    }
    let terms: Vec<Basic> = if late { Vec::new() } else { numerator_terms(f, x)? };
    if terms.is_empty() {
        return Ok(None);
    }
    let mut total: Basic = zero();
    for term in &terms {
        let part = attempt(budget(8.0), || {
            crate::integrals::indefinite::verified_antiderivative(term, x, assumptions, Some(&methods))
        })?
        .flatten();
        let Some(part) = part else {
            return Ok(None);
        };
        total = a2(&total, &part.0)?;
    }
    Ok(Some(total))
}

/// The terms `c*x**k*g` of `f = (c0 + c1*x)*g` with a square root of a
/// quadratic polynomial with parameters in `g` (the bug: `(x + 1)/(sqrt(a -
/// x**2)*(x**2 + 1))` had no antiderivative, where `x/(sqrt(a - x**2)*(x**2 +
/// 1))` and `1/(sqrt(a - x**2)*(x**2 + 1))` have theirs, the field of the two
/// together being too large); none for another integrand
/// (`_numerator_terms`).
fn numerator_terms(f: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    if f.free_symbols().iter().all(|s| s == x) || has_any(f, &is_application) {
        return Ok(Vec::new());
    }
    let roots: Vec<Basic> = atoms_where(f, &|n| n.is_pow() && n.has(x) && !n.args()[1].is_integer_value());
    if roots.is_empty()
        || roots
            .iter()
            .any(|n| n.args()[1].has(x) || !is_polynomial_in(&n.args()[0], std::slice::from_ref(x)))
    {
        return Ok(Vec::new());
    }
    let factors: Vec<Basic> = mul_args(f);
    for (i, factor) in factors.iter().enumerate() {
        if factor.is_add() && factor.has(x) && is_polynomial_in(factor, std::slice::from_ref(x)) {
            let mut others: Vec<Basic> = factors[..i].to_vec();
            others.extend_from_slice(&factors[i + 1..]);
            let rest: Basic = crate::core::mul::mul(&others)?;
            let constant: Basic = subs(factor, x, &zero())?;
            let slope: Basic = expand(&s2(factor, &constant)?)?;
            if constant == zero() || !linear(&slope, x)? {
                return Ok(Vec::new());
            }
            return Ok(vec![m2(&slope, &rest)?, m2(&constant, &rest)?]);
        }
    }
    Ok(Vec::new())
}

/// The methods tried on the terms of a polynomial in elementary functions
/// which the rules do not integrate (`_ELEMENTARY_METHODS`).
const ELEMENTARY_METHODS: [&str; 2] = ["exponential", "heurisch"];

/// An antiderivative of `f`, a polynomial in `x` and in elementary
/// functions of linear arguments, within `seconds`
/// (`elementary_antiderivative`).
pub fn elementary_antiderivative(f: &Basic, x: &Basic, seconds: Option<f64>) -> OptR {
    use crate::integrals::indefinite::{is_antiderivative, verified_antiderivative};
    let run = || -> OptR {
        let found: Basic = crate::integrals::manualintegrate::manualintegrate(f, x)?;
        if !is_unevaluated(&found) && is_antiderivative(&found, f, x, &[])? == Some(true) {
            return Ok(Some(found));
        }
        if let Some(v) = verified_antiderivative(f, x, &[], Some(&ELEMENTARY_METHODS))? {
            return Ok(Some(v.0));
        }
        let terms: Vec<Basic> = crate::core::expr::terms_of(&expand(f)?);
        if terms.len() < 2 {
            return Ok(None);
        }
        let mut total: Basic = zero();
        for term in &terms {
            let mut piece: Basic = crate::integrals::manualintegrate::manualintegrate(term, x)?;
            if is_unevaluated(&piece) || is_antiderivative(&piece, term, x, &[])? != Some(true) {
                let Some(v) = verified_antiderivative(term, x, &[], Some(&ELEMENTARY_METHODS))? else {
                    return Ok(None);
                };
                piece = v.0;
            }
            total = a2(&total, &piece)?;
        }
        Ok(Some(total))
    };
    Ok(attempt(seconds, run)?.flatten())
}

/// An elementary function with its argument expanded
/// (`_expanded_argument`).
fn expanded_argument(node: &Basic) -> R {
    let Head::Function(f) = node.head() else {
        return Ok(node.clone());
    };
    crate::functions::apply_function(*f, &[expand(&node.args()[0])?])
}

fn is_application(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(_) | Head::Undefined(_) | Head::Hyper | Head::MeijerG | Head::Piecewise
    )
}

/// Whether `f` is a polynomial in `x` and in sines, cosines, exponentials
/// and hyperbolic functions of arguments linear in `x`
/// (`elementary_polynomial`).
pub fn elementary_polynomial(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(f, &is_application) {
        if !node.has(x) {
            continue;
        }
        if !is_fn(&node, &ELEMENTARY) || node.args().len() != 1 {
            return Ok(false);
        }
        if !linear(&node.args()[0], x)? {
            return Ok(false);
        }
        replacement.push((node.clone(), fresh("e", &[])));
    }
    let substituted: Basic = xreplace(f, &replacement)?;
    let mut variables: Vec<Basic> = vec![x.clone()];
    variables.extend(replacement.iter().map(|(_, s)| s.clone()));
    Ok(is_polynomial_in(&substituted, &variables))
}

/// Whether `argument` is a polynomial of degree one in `x` (`_linear`).
fn linear(argument: &Basic, x: &Basic) -> PolyResult<bool> {
    if !is_polynomial_in(argument, std::slice::from_ref(x)) {
        return Ok(false);
    }
    let slope: Basic = crate::core::function::diff(argument, &[(x.clone(), 1)])?;
    Ok(!slope.has(x) && is(&slope, Predicate::zero) != Some(true))
}

/// Whether `f` is of a shape the antiderivative comes at once for: a polynomial
/// in `x` and in elementary functions of linear arguments, or such a polynomial
/// with exponentials times `log(x)` or times one error function, or the square
/// root `c*sqrt(A + B*sin(u))` (or with `cos`) with `B = +-A` of the half-angle
/// formula (`quick_shape`).
pub fn quick_shape(f: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(elementary_polynomial(f, x)?
        || by_parts_shape(f, x)?
        || error_function_shape(f, x)?
        || half_angle_shape(f, x)?
        || arctangent_shape(f, x)?)
}

/// Whether `f` is a polynomial in `x` plus a polynomial in `x` times `atan` of a
/// linear argument, whose antiderivative comes by parts at once (known bugs,
/// batch 31: `pi/2 - atan(x)`, the integrand of `atan(1/(x - c))` over `(0, 1)`
/// at `c = 0`, spent 10 s on the Mellin route before the antiderivative)
/// (`_arctangent_shape`).
pub fn arctangent_shape(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let mut nodes: Vec<Basic> = atoms_where(f, &is_application);
    nodes.retain(|node| node.has(x));
    if nodes.len() != 1 || !nodes[0].is_function(Function::Atan) || !linear(&nodes[0].args()[0], x)? {
        return Ok(false);
    }
    let e: Basic = fresh("e", &[]);
    let substituted: Basic = xreplace(f, &[(nodes[0].clone(), e.clone())])?;
    if !is_polynomial_in(&substituted, &[x.clone(), e.clone()]) {
        return Ok(false);
    }
    let slope: Basic = crate::core::function::diff(&substituted, &[(e.clone(), 1)])?;
    Ok(crate::core::function::diff(&slope, &[(e, 1)])? == zero())
}

/// Whether the half-angle method of [`super::indefinite`] integrates `f` (the
/// bug: `sqrt(2 + 2*sin(x))` over `(0, 2*pi)`, whose antiderivative that method
/// has at once, went through the quarter periods first, where the methods spent a
/// minute on the substituted forms) (`_half_angle_shape`).
fn half_angle_shape(f: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(has_fn(f, &[Function::Sin, Function::Cos]) && crate::integrals::indefinite::half_angle_radical(f, x)?.is_some())
}

fn error_functions(f: &Basic) -> Vec<Basic> {
    mul_args(f)
        .into_iter()
        .filter(|e| e.is_function(Function::Erf))
        .collect()
}

fn error_function_shape(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let errors: Vec<Basic> = error_functions(f);
    Ok(errors.len() == 1 && elementary_polynomial(&d2(f, &errors[0])?, x)?)
}

/// Whether `f` is a polynomial in `x` and exponentials times `log(x)`
/// (`by_parts_shape`).
pub fn by_parts_shape(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let logarithms: Vec<Basic> = mul_args(f)
        .into_iter()
        .filter(|e| e.is_function(Function::Log))
        .collect();
    let log_x: Basic = log(x)?;
    if logarithms.len() != 1 || logarithms[0] != log_x {
        return Ok(false);
    }
    let g: Basic = d2(f, &log_x)?;
    Ok(!has_fn(&g, &[Function::Log]) && elementary_polynomial(&g, x)? && has_fn(&g, &[Function::Exp]))
}

/// `g(x)*erf(k*x)` by parts (`_error_function_by_parts`).
fn error_function_by_parts(f: &Basic, x: &Basic) -> OptR {
    let errors: Vec<Basic> = error_functions(f);
    if errors.len() != 1 {
        return Ok(None);
    }
    let argument: &Basic = &errors[0].args()[0];
    let (k, variable) = crate::core::expr::as_independent(argument, x, false)?;
    if variable != *x || k.has(x) {
        return Ok(None);
    }
    let g: Basic = d2(f, &errors[0])?;
    if has_fn(&g, &[Function::Erf]) || !elementary_polynomial(&g, x)? {
        return Ok(None);
    }
    let plain: Basic = fresh(&symbol_name(x), &[]);
    let g: Basic = subs(&g, x, &plain)?;
    let share: Option<f64> = budget(8.0);
    let Some(big_g) = elementary_antiderivative(&g, &plain, share)? else {
        return Ok(None);
    };
    let rewritten: Basic =
        crate::core::rewriting::rewrite(&big_g, &[], "exp", &crate::core::rewriting::RewriteHints::default())?;
    let gauss: Basic = exp(&m2(&ng(&p2(&k, &int(2))?)?, &p2(&plain, &int(2))?)?)?;
    let remainder: Basic = expand(&m2(&rewritten, &gauss)?)?;
    let measure = |e: &Basic| crate::core::function::count_ops(e);
    let mut big_h: Basic = zero();
    for term in crate::core::expr::terms_of(&remainder) {
        let combined: Basic =
            crate::simplify::powsimp::powsimp(&term, false, crate::simplify::powsimp::Combine::Exp, false, &measure)?;
        let Some(piece) = elementary_antiderivative(&combined, &plain, share)? else {
            return Ok(None);
        };
        big_h = a2(&big_h, &piece)?;
    }
    let erf: Basic = crate::functions::apply_function(Function::Erf, &[m2(&k, &plain)?])?;
    let second: Basic = m2(&d2(&m2(&int(2), &k)?, &p2(&Basic::pi(), &Basic::half())?)?, &big_h)?;
    Ok(Some(subs(&s2(&m2(&big_g, &erf)?, &second)?, &plain, x)?))
}

/// `g(x)*log(x)` by parts (`_logarithm_by_parts`).
fn logarithm_by_parts(f: &Basic, x: &Basic) -> OptR {
    if !by_parts_shape(f, x)? {
        return Ok(None);
    }
    let plain: Basic = fresh(&symbol_name(x), &[]);
    let g: Basic = subs(&d2(f, &log(x)?)?, x, &plain)?;
    let share: Option<f64> = budget(8.0);
    let Some(big_g) = elementary_antiderivative(&g, &plain, share)? else {
        return Ok(None);
    };
    // (with a parameter in the exponent: the branch of its generic values; the bug: exp(a*x)*log(x) had no
    // antiderivative, the rules giving Piecewise((x, Eq(a, 0)), (exp(a*x)/a, True)) for the exponential, which
    // they do not divide by x and integrate again)
    let big_g: Basic = generic_antiderivative(&big_g, &plain)?;
    let Some(big_h) = elementary_antiderivative(&cancel(&d2(&big_g, &plain)?)?, &plain, share)? else {
        return Ok(None);
    };
    let big_h: Basic = generic_antiderivative(&big_h, &plain)?;
    Ok(Some(subs(&s2(&m2(&big_g, &log(&plain)?)?, &big_h)?, &plain, x)?))
}

/// The integral functions whose derivatives are elementary
/// (`_INTEGRAL_FUNCTIONS`).
const INTEGRAL_FUNCTIONS: [Function; 5] = [Function::Ei, Function::Si, Function::Ci, Function::Shi, Function::Chi];

/// `g(x)*S(k*x + c)` for one of the integral functions `S` (`Ei`, `Si`,
/// `Ci`, `Shi`, `Chi`) of an argument linear in `x` and a polynomial `g` in
/// `x` and in elementary functions of linear arguments, by parts: `G*S -
/// Integral(G*S')` with `G` the antiderivative of `g` (the branch of the
/// generic values of the parameters) and `S'` elementary,
/// `k*exp(k*x + c)/(k*x + c)` for `Ei`; `Ei(a*x)` gives `x*Ei(a*x) -
/// exp(a*x)/a` (the bug: it had no antiderivative with a parameter `a`, and
/// its integral over `(0, 1)` came back unevaluated). `None` for another
/// shape (`_integral_function_by_parts`).
fn integral_function_by_parts(f: &Basic, x: &Basic) -> OptR {
    let nodes: Vec<Basic> = mul_args(f)
        .into_iter()
        .filter(|n| is_fn(n, &INTEGRAL_FUNCTIONS) && n.has(x))
        .collect();
    if nodes.len() != 1 || !linear(&nodes[0].args()[0], x)? {
        return Ok(None);
    }
    let g: Basic = d2(f, &nodes[0])?;
    if has_fn(&g, &INTEGRAL_FUNCTIONS) || !elementary_polynomial(&g, x)? {
        return Ok(None);
    }
    let plain: Basic = fresh(&symbol_name(x), &[]);
    let node: Basic = subs(&nodes[0], x, &plain)?;
    let share: Option<f64> = budget(8.0);
    let argument: Basic = node.args()[0].clone();
    // (for a constant g the antiderivative which vanishes with the argument: (k*x + c)/k, which cancels the
    // denominator of S')
    let big_g: Option<Basic> = if g.has(x) {
        elementary_antiderivative(&subs(&g, x, &plain)?, &plain, share)?
    } else {
        Some(m2(
            &g,
            &d2(
                &argument,
                &crate::core::function::diff(&argument, &[(plain.clone(), 1)])?,
            )?,
        )?)
    };
    let Some(big_g) = big_g else {
        return Ok(None);
    };
    let big_g: Basic = generic_antiderivative(&big_g, &plain)?;
    let derivative: Basic = crate::core::function::diff(&node, &[(plain.clone(), 1)])?;
    let remainder: Basic = expand(&cancel(&m2(&big_g, &derivative)?)?)?;
    let mut big_h: Basic = zero();
    for term in crate::core::expr::terms_of(&remainder) {
        let Some(piece) = elementary_antiderivative(&term, &plain, share)? else {
            return Ok(None);
        };
        big_h = a2(&big_h, &generic_antiderivative(&piece, &plain)?)?;
    }
    Ok(Some(subs(&s2(&m2(&big_g, &node)?, &big_h)?, &plain, x)?))
}

/// Whether `p` is not real once the parameters the assumptions make real
/// are taken as such (`_not_real`).
fn not_real(p: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for q in p.free_symbols() {
        if !is_symbol(&q) {
            continue;
        }
        let name: String = symbol_name(&q);
        if ask(&gt(&q, &zero())?, assumptions)? == Some(true) {
            replacement.push((q.clone(), fresh(&name, &[(Predicate::positive, true)])));
        } else if ask(&lt(&q, &zero())?, assumptions)? == Some(true) {
            replacement.push((q.clone(), fresh(&name, &[(Predicate::negative, true)])));
        } else if yes(&q, Predicate::extended_real)
            || ask(&crate::assumptions::facts::element(&q, &reals())?, assumptions)? == Some(true)
        {
            replacement.push((q.clone(), fresh(&name, &[(Predicate::real, true)])));
        }
    }
    if replacement.is_empty() {
        return Ok(false);
    }
    let substituted: Basic = xreplace(p, &replacement)?;
    if is(&substituted, Predicate::extended_real) == Some(false) {
        return Ok(true);
    }
    let imaginary: Basic = im(&substituted)?;
    Ok(!has_fn(&imaginary, &[Function::Im]) && is(&imaginary, Predicate::zero) == Some(false))
}

/// The points strictly inside `(a, b)`, sorted; `None` when a position is
/// undecided (`_points_in`).
pub(crate) fn points_in(
    points: &[Basic],
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<Vec<Basic>>> {
    let mut inside: Vec<Basic> = Vec::new();
    for p in points {
        if is(p, Predicate::extended_real) == Some(false) || not_real(p, assumptions)? {
            continue;
        }
        let below: Option<bool> = if *a == neg_oo() {
            Some(true)
        } else {
            ask(&gt(p, a)?, assumptions)?
        };
        let above: Option<bool> = if *b == oo() {
            Some(true)
        } else {
            ask(&lt(p, b)?, assumptions)?
        };
        let (Some(below), Some(above)) = (below, above) else {
            return Ok(None);
        };
        if below && above && !inside.contains(p) {
            inside.push(p.clone());
        }
    }
    for i in 0..inside.len() {
        for j in (i + 1)..inside.len() {
            if ask(&lt(&inside[i], &inside[j])?, assumptions)?.is_none() {
                return Ok(None);
            }
        }
    }
    let mut keyed: Vec<(usize, Basic)> = Vec::new();
    for p in &inside {
        let mut below: usize = 0;
        for q in &inside {
            if ask(&lt(q, p)?, assumptions)? == Some(true) {
                below += 1;
            }
        }
        keyed.push((below, p.clone()));
    }
    keyed.sort_by_key(|k| k.0);
    Ok(Some(keyed.into_iter().map(|(_, p)| p).collect()))
}

/// The real zeros of `u` in `x` under the facts (`_real_zeros`).
fn real_zeros(u: &Basic, x: &Basic, facts: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let mut u: Basic = u.clone();
    while u.is_function(Function::Abs) {
        u = u.args()[0].clone();
    }
    let sign = || -> PolyResult<bool> {
        Ok(ask(&gt(&u, &zero())?, facts)? == Some(true) || ask(&lt(&u, &zero())?, facts)? == Some(true))
    };
    let signed: bool = match sign() {
        // a target which is not real (x + I, from the antiderivative log(x + I) of 1/(x + I)) has no sign: its
        // real zeros are the solver's (the bug: the comparison raised, and the integral of exp(I*x)/(x**2 +
        // 1)**2 over the real line, whose half-lines tried this antiderivative, came back unevaluated)
        Err(e) if crate::error::is_non_real_comparison(&e) => false,
        verdict => verdict?,
    };
    if signed {
        return Ok(Some(Vec::new()));
    }
    let r: Basic = reals();
    let zeros = attempt(timeout(), || {
        crate::assumptions::solve::solve(
            std::slice::from_ref(&u),
            Some(std::slice::from_ref(x)),
            facts,
            Some(&r),
            false,
        )
    })?;
    let Some(zeros) = zeros else {
        return Ok(None);
    };
    Ok(real_candidates(&zeros, x))
}

/// Whether a part of a set of zeros is the case of the solver at values of
/// the parameters which an equation fixes: `ConditionSet(x, Eq(a, 0) &
/// Eq(b, 0), Reals)` beside `b/a` for the zeros of `a*x - b` (the case in
/// which the leading coefficient vanishes, which the solver gives over the
/// reals). The candidates to place against a range are those of the other
/// values of the parameters: such a part gives none (the statement that a
/// solution is real, `Eq(im(...), 0)`, is no such equation)
/// (`at_fixed_parameters`).
pub fn at_fixed_parameters(zeros: &Basic, x: &Basic) -> bool {
    if !matches!(zeros.head(), Head::ConditionSet) || zeros.args()[1].free_symbols().contains(x) {
        return false;
    }
    let condition: &Basic = &zeros.args()[1];
    let parts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    parts.iter().any(|c| {
        matches!(c.head(), Head::Relational(crate::core::basic::RelOp::Eq))
            && !c
                .preorder()
                .iter()
                .any(|n| matches!(n.head(), Head::Function(_) | Head::Undefined(_)))
    })
}

/// The candidates for the real elements of a set of solutions of the
/// native `solve` over the reals: the points of a finite set, those of
/// `Intersection({...}, Reals)` and of a set under a condition `c` on the
/// parameters, `ConditionSet(x, c, {...})` (solutions which are real
/// numbers, or satisfy the statements on the unknown, at some values of
/// the parameters only: `sqrt(a)` under `a >= 0` for `x**2 = a`, `c` under
/// `(c > 0) & (c < 1)` for `x = c` on `(0, 1)`), and those of the parts of
/// a union (none for a part at fixed values of the parameters,
/// [`at_fixed_parameters`]); `None` for another set (`real_candidates`).
pub fn real_candidates(zeros: &Basic, x: &Basic) -> Option<Vec<Basic>> {
    if *zeros == crate::sets::sets::empty_set() || at_fixed_parameters(zeros, x) {
        return Some(Vec::new());
    }
    match zeros.head() {
        Head::FiniteSet => Some(zeros.args().to_vec()),
        Head::Intersection => {
            if zeros.args().len() != 2 {
                return None;
            }
            let finite: Vec<&Basic> = zeros
                .args()
                .iter()
                .filter(|p| matches!(p.head(), Head::FiniteSet))
                .collect();
            if finite.len() == 1 && zeros.args().iter().any(|p| matches!(p.head(), Head::Reals)) {
                return Some(finite[0].args().to_vec());
            }
            None
        }
        Head::ConditionSet => {
            // ConditionSet(sym, condition, base_set)
            let (condition, base) = (&zeros.args()[1], &zeros.args()[2]);
            if !condition.free_symbols().contains(x) {
                return real_candidates(base, x);
            }
            None
        }
        Head::Union => {
            let mut points: Vec<Basic> = Vec::new();
            for part in zeros.args() {
                for p in real_candidates(part, x)? {
                    if !points.contains(&p) {
                        points.push(p);
                    }
                }
            }
            Some(points)
        }
        _ => None,
    }
}

/// The real points where `u` is an integer, at most `last` when it is given;
/// `None` when the range of `x` under the facts gives no bounds of `u` up to
/// 64, or the points are not found (`_integer_values`).
fn integer_values(u: &Basic, x: &Basic, facts: &[Basic], last: Option<i64>) -> PolyResult<Option<Vec<Basic>>> {
    // an integer k with v > -k
    let least = |v: &Basic| -> PolyResult<Option<i64>> {
        for k in [0i64, 1, 2, 4, 8, 16, 32, 64] {
            match gt(v, &int(-k)).and_then(|above| ask(&above, facts)) {
                Ok(Some(true)) => return Ok(Some(k)),
                Ok(_) => {}
                Err(e) if crate::error::is_non_real_comparison(&e) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    };
    let below: Option<i64> = least(u)?;
    let above: Option<i64> = match last {
        Some(last) => Some(last),
        None => least(&ng(u)?)?,
    };
    let (Some(below), Some(above)) = (below, above) else {
        return Ok(None);
    };
    let mut points: Vec<Basic> = Vec::new();
    for value in 1 - below..=above {
        let Some(found) = real_zeros(&s2(u, &int(value))?, x, facts)? else {
            return Ok(None);
        };
        for p in found {
            if !points.contains(&p) {
                points.push(p);
            }
        }
    }
    Ok(Some(points))
}

/// The real zeros of a target found first by a cheaper rule.
pub type Zeros<'a> = &'a dyn Fn(&Basic) -> PolyResult<Option<Vec<Basic>>>;

/// The real isolated singularities of `f` in `x` as SymPy's
/// `singularities` finds them, under the assumptions (`singularities`).
pub fn singularities(
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    zeros: Option<Zeros<'_>>,
) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::rewriting::{rewrite, RewriteHints};
    let hints = RewriteHints::default();
    let e: Basic = rewrite(
        f,
        &[Function::Sec, Function::Csc, Function::Cot, Function::Tan],
        "cos",
        &hints,
    )?;
    let e: Basic = rewrite(
        &e,
        &[Function::Sech, Function::Csch, Function::Coth, Function::Tanh],
        "cosh",
        &hints,
    )?;
    let mut targets: Vec<Basic> = Vec::new();
    for node in atoms_where(&e, &|n| n.is_pow()) {
        let exponent: &Basic = &node.args()[1];
        if yes(exponent, Predicate::infinite) {
            return Ok(None);
        }
        if yes(exponent, Predicate::negative) {
            targets.push(node.args()[0].clone());
        }
    }
    for node in atoms_where(f, &|n| is_fn(n, &[Function::Log, Function::Asech, Function::Acsch])) {
        targets.push(node.args()[0].clone());
    }
    for node in atoms_where(f, &|n| is_fn(n, &[Function::Atanh, Function::Acoth])) {
        targets.push(s2(&node.args()[0], &one())?);
        targets.push(a2(&node.args()[0], &one())?);
    }
    // not SymPy's, which finds no singularity of gamma, zeta, li or Ei: the logarithmic points of the integral
    // functions, the pole of zeta and those of the functions of the family of gamma
    let last_argument = |n: &Basic| -> Basic { n.args().last().cloned().unwrap_or_else(zero) };
    for node in atoms_where(f, &|n| {
        is_fn(
            n,
            &[
                Function::Ei,
                Function::Ci,
                Function::Chi,
                Function::LogIntegral,
                Function::OffsetLogIntegral,
                Function::Expint,
                Function::BesselY,
                Function::BesselK,
            ],
        )
    }) {
        targets.push(last_argument(&node));
    }
    for node in atoms_where(f, &|n| {
        is_fn(n, &[Function::LogIntegral, Function::OffsetLogIntegral, Function::Zeta])
    }) {
        targets.push(s2(&node.args()[0], &one())?);
    }
    let mut points: Vec<Basic> = Vec::new();
    for node in atoms_where(f, &|n| {
        is_fn(
            n,
            &[
                Function::Gamma,
                Function::LogGamma,
                Function::PolyGamma,
                Function::DiGamma,
                Function::TriGamma,
                Function::Factorial,
            ],
        )
    }) {
        let mut u: Basic = last_argument(&node);
        if u.has(x) {
            if node.is_function(Function::Factorial) {
                u = a2(&u, &one())?;
            }
            let Some(poles) = integer_values(&u, x, assumptions, Some(0))? else {
                return Ok(None);
            };
            for p in poles {
                if !points.contains(&p) {
                    points.push(p);
                }
            }
        }
    }
    for u in &targets {
        if !u.has(x) {
            continue;
        }
        let mut found: Option<Vec<Basic>> = match zeros {
            Some(z) => z(u)?,
            None => None,
        };
        if found.is_none() {
            found = real_zeros(u, x, assumptions)?;
        }
        let Some(found) = found else {
            return Ok(None);
        };
        for p in found {
            if !points.contains(&p) {
                points.push(p);
            }
        }
    }
    Ok(Some(points))
}

/// The points of `(a, b)` where the antiderivative `F` may be
/// discontinuous: its singularities, the poles of the arguments of `atan`
/// and `acot` and the zeros of those of `acot`, the kinks of `Abs`, `sign`,
/// `Heaviside` and `Piecewise` and the jumps of `floor`, `ceiling` and
/// `frac` (`discontinuities`).
pub fn discontinuities(
    big_f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<Vec<Basic>>> {
    let bounded: Vec<Basic> = bounded(assumptions, x, a, b)?;
    let Some(mut candidates) = singularities(big_f, x, &bounded, None)? else {
        return Ok(None);
    };
    let mut arguments: Vec<Basic> = Vec::new();
    for node in atoms_where(big_f, &|n| is_fn(n, &[Function::Atan, Function::Acot])) {
        if node.has(x) {
            let (_, denominator) = crate::core::expr::as_numer_denom(&node.args()[0])?;
            if denominator.has(x) {
                arguments.push(denominator);
            }
            if node.is_function(Function::Acot) {
                arguments.push(node.args()[0].clone()); // (acot(x) jumps by pi at 0)
            }
        }
    }
    for node in atoms_where(big_f, &|n| is_fn(n, &[Function::Log])) {
        if node.has(x) {
            arguments.push(node.args()[0].clone());
        }
    }
    for node in atoms_where(big_f, &|n| {
        is_fn(n, &[Function::Abs, Function::Sign, Function::Heaviside])
    }) {
        if node.has(x) {
            arguments.push(node.args()[0].clone());
        }
    }
    for node in atoms_where(big_f, &|n| matches!(n.head(), Head::Piecewise)) {
        for pair in node.args() {
            if !matches!(pair.head(), Head::ExprCondPair) {
                continue;
            }
            for relation in atoms_where(&pair.args()[1], &|n| matches!(n.head(), Head::Relational(_))) {
                let difference: Basic = s2(&relation.args()[0], &relation.args()[1])?;
                if difference.has(x) {
                    arguments.push(difference);
                }
            }
        }
    }
    for node in atoms_where(big_f, &|n| {
        is_fn(n, &[Function::Floor, Function::Ceiling, Function::Frac])
    }) {
        if node.has(x) {
            let Some(jumps) = integer_values(&node.args()[0], x, &bounded, None)? else {
                return Ok(None);
            };
            candidates.extend(jumps);
        }
    }
    for u in &arguments {
        let Some(zeros) = real_zeros(u, x, &bounded)? else {
            return Ok(None);
        };
        candidates.extend(zeros);
    }
    // (only an argument with the imaginary unit leaves the real line for a real x: the others are real where
    // defined, and their imaginary parts are slow to take)
    let unit: Basic = Basic::atom(Head::ImaginaryUnit);
    let mut branched: Vec<Basic> = Vec::new();
    for node in atoms_where(big_f, &|n| {
        is_fn(n, &[Function::Log]) || (n.is_pow() && !yes(&n.args()[1], Predicate::integer))
    }) {
        let u: &Basic = &node.args()[0];
        if u.has(x) && u.has(&unit) && !branched.contains(u) {
            branched.push(u.clone());
        }
    }
    for u in &branched {
        let Some(crossings) = cut_crossings(u, x, &bounded)? else {
            return Ok(None);
        };
        candidates.extend(crossings);
    }
    points_in(&candidates, a, b, assumptions)
}

/// The points of the real line where `u`, the argument of a logarithm or the
/// base of a power with a non-integer exponent, crosses the cut of the
/// principal branch, the negative real numbers, from the upper half plane to
/// the lower one or back (the zeros of its imaginary part at which its real
/// part may be negative): `exp(I*x)**I` jumps at `x = pi`, where `exp(I*x)`
/// crosses `-1` (the bug: its integral over `(0, 4*pi)` was `1 - exp(-4*pi)`,
/// the value of `exp(-x)`, which ignores the jumps of `log(exp(I*x)) = I*x -
/// 2*pi*I*k`). None for a real `u`; `None` when they cannot be located
/// (`_cut_crossings`).
fn cut_crossings(u: &Basic, x: &Basic, facts: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let r: Basic = Dummy::new("r", &[(Predicate::real, true)]).0;
    let to_real: HashMap<Basic, Basic> = [(x.clone(), r.clone())].into_iter().collect();
    let imaginary: Basic = im(&u.xreplace(&to_real))?;
    if imaginary == zero() || !imaginary.has(&r) {
        // (a constant imaginary part: the argument never crosses the cut,
        // or stays on the real line, where the zeros are the jumps)
        return Ok(Some(Vec::new()));
    }
    if has_fn(&imaginary, &[Function::Im, Function::Re]) {
        return Ok(None);
    }
    // (the facts on x itself, x > 0 for a positive x, are true and gone)
    let mut known: Vec<Basic> = Vec::new();
    if yes(x, Predicate::positive) {
        known.push(gt(&r, &zero())?);
    } else if yes(x, Predicate::negative) {
        known.push(lt(&r, &zero())?);
    }
    if yes(x, Predicate::nonnegative) {
        known.push(crate::core::relational::ge(&r, &zero())?);
    } else if yes(x, Predicate::nonpositive) {
        known.push(crate::core::relational::le(&r, &zero())?);
    }
    known.extend(facts.iter().map(|fact| fact.xreplace(&to_real)));
    let Some(zeros) = real_zeros(&imaginary, &r, &known)? else {
        return Ok(None);
    };
    let mut crossings: Vec<Basic> = Vec::new();
    for point in zeros {
        let at: HashMap<Basic, Basic> = [(x.clone(), point.clone())].into_iter().collect();
        let real_part: Basic = crate::functions::elementary::complexes::re(&u.xreplace(&at))?;
        let positive: bool = match gt(&real_part, &zero()).and_then(|query| ask(&query, facts)) {
            Err(e) if crate::error::is_non_real_comparison(&e) => false,
            verdict => verdict? == Some(true),
        };
        if !positive {
            crossings.push(point);
        }
    }
    Ok(Some(crossings))
}

pub(crate) fn bounded(assumptions: &[Basic], x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    let mut facts: Vec<Basic> = Vec::new();
    if *a != neg_oo() {
        facts.push(gt(x, a)?);
    }
    if *b != oo() {
        facts.push(lt(x, b)?);
    }
    facts.extend(assumptions.iter().cloned());
    Ok(facts)
}

/// The branch of a `Piecewise` antiderivative which holds on `(a, b)`
/// (`select_branch`).
pub fn select_branch(big_f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptR {
    let sample: Basic = if *a == neg_oo() && *b == oo() {
        zero()
    } else if *a == neg_oo() {
        s2(b, &one())?
    } else if *b == oo() {
        a2(a, &one())?
    } else {
        d2(&a2(a, b)?, &int(2))?
    };
    let mut result: Basic = big_f.clone();
    let r: Basic = reals();
    for node in atoms_where(big_f, &|n| matches!(n.head(), Head::Piecewise)) {
        let mut chosen: Option<Basic> = None;
        for pair in node.args() {
            if !matches!(pair.head(), Head::ExprCondPair) {
                return Ok(None);
            }
            let (value, condition) = (&pair.args()[0], &pair.args()[1]);
            if *condition == crate::core::logic::true_() {
                chosen = Some(value.clone());
                break;
            }
            // the same branch must hold on the whole range
            for atom in atoms_where(condition, &|n| matches!(n.head(), Head::Relational(_))) {
                let facts: Vec<Basic> = bounded(assumptions, x, a, b)?;
                let difference: Basic = s2(&atom.args()[0], &atom.args()[1])?;
                let zeros = attempt(timeout(), || {
                    crate::assumptions::solve::solve(
                        &[difference],
                        Some(std::slice::from_ref(x)),
                        &facts,
                        Some(&r),
                        false,
                    )
                })?;
                if zeros != Some(crate::sets::sets::empty_set()) {
                    return Ok(None);
                }
            }
            let Some(holds) = ask(&subs(condition, x, &sample)?, assumptions)? else {
                return Ok(None);
            };
            if holds {
                chosen = Some(value.clone());
                break;
            }
        }
        let Some(chosen) = chosen else {
            return Ok(None);
        };
        result = xreplace(&result, &[(node, chosen)])?;
    }
    Ok(Some(result))
}

/// Whether `condition` is built of equations free of `x`
/// (`_equalities_of_parameters`).
fn equalities_of_parameters(condition: &Basic, x: &Basic) -> bool {
    if condition.has(x) {
        return false;
    }
    if matches!(condition.head(), Head::Relational(crate::core::basic::RelOp::Eq)) {
        return true;
    }
    if matches!(condition.head(), Head::And | Head::Or) {
        return condition.args().iter().all(|c| equalities_of_parameters(c, x));
    }
    false
}

/// `F` with each `Piecewise` whose cases before the last are isolated
/// values of the parameters replaced by its last branch (and each
/// `Piecewise((generic, Ne(b, 0)), (special, True))`, the form of the rules
/// for a single value, by its first) (`generic_antiderivative`).
pub fn generic_antiderivative(big_f: &Basic, x: &Basic) -> R {
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(big_f, &|n| matches!(n.head(), Head::Piecewise)) {
        let pairs: Vec<Basic> = node
            .args()
            .iter()
            .filter(|p| matches!(p.head(), Head::ExprCondPair))
            .cloned()
            .collect();
        if pairs.len() != node.args().len()
            || pairs.len() < 2
            || pairs[pairs.len() - 1].args()[1] != crate::core::logic::true_()
        {
            continue;
        }
        if pairs[..pairs.len() - 1]
            .iter()
            .all(|p| equalities_of_parameters(&p.args()[1], x))
        {
            replacement.push((node.clone(), pairs[pairs.len() - 1].args()[0].clone()));
        } else if pairs.len() == 2
            && matches!(
                pairs[0].args()[1].head(),
                Head::Relational(crate::core::basic::RelOp::Ne)
            )
            && !pairs[0].args()[1].has(x)
        {
            replacement.push((node.clone(), pairs[0].args()[0].clone()));
        }
    }
    if replacement.is_empty() {
        return Ok(big_f.clone());
    }
    let generic: Basic = xreplace(big_f, &replacement)?;
    if generic == *big_f {
        return Ok(generic);
    }
    generic_antiderivative(&generic, x)
}

/// Whether `F`, as a function of a real `x`, is proved continuous at
/// `x = point` under the assumptions, by its tree: sums, products, `Abs`,
/// the entire functions (`Si` and `Shi` among them), `atan`, `tanh` and
/// `asinh` of a real argument, integer powers of a base nonzero at the
/// point, other powers and logarithms of a base positive there,
/// `log(Abs(u))`, `Ei(u)`, `Ci(u)` and `Chi(u)` with a real `u` nonzero
/// there. With `generic` a real `u` which is at the point a polynomial in
/// the parameters, not the zero one, counts as nonzero: the claim is then
/// for the generic values of the parameters (`continuous_at`).
pub fn continuous_at(
    big_f: &Basic,
    x: &Basic,
    point: &Basic,
    assumptions: &[Basic],
    generic: bool,
) -> PolyResult<bool> {
    let nonzero = |u: &Basic| -> PolyResult<bool> {
        let at: Basic = subs(u, x, point)?;
        if ask(&gt(&at, &zero())?, assumptions)? == Some(true) || ask(&lt(&at, &zero())?, assumptions)? == Some(true) {
            return Ok(true);
        }
        let mut symbols: Vec<Basic> = at.free_symbols().into_iter().filter(|q| q.is_symbol()).collect();
        symbols.sort_by_key(symbol_name);
        Ok(generic
            && !symbols.is_empty()
            && is_polynomial_in(&at, &symbols)
            && expand(&at)? != zero()
            && ask(&crate::assumptions::facts::element(&at, &reals())?, assumptions)? == Some(true))
    };
    let positive =
        |u: &Basic| -> PolyResult<bool> { Ok(ask(&gt(&subs(u, x, point)?, &zero())?, assumptions)? == Some(true)) };
    let real = |u: &Basic| -> PolyResult<bool> {
        let q: Basic = crate::assumptions::facts::element(&subs(u, x, point)?, &reals())?;
        Ok(ask(&q, assumptions)? == Some(true))
    };
    fn continuous(
        e: &Basic,
        x: &Basic,
        nonzero: &dyn Fn(&Basic) -> PolyResult<bool>,
        positive: &dyn Fn(&Basic) -> PolyResult<bool>,
        real: &dyn Fn(&Basic) -> PolyResult<bool>,
    ) -> PolyResult<bool> {
        if !e.has(x) || e == x {
            return Ok(true);
        }
        if e.is_add() || e.is_mul() {
            for arg in e.args() {
                if !continuous(arg, x, nonzero, positive, real)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if e.is_pow() {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            if !continuous(base, x, nonzero, positive, real)? || !continuous(exponent, x, nonzero, positive, real)? {
                return Ok(false);
            }
            if exponent.has(x) || !exponent.as_rational().is_some_and(|q| q.is_int()) {
                return positive(base);
            }
            return Ok(yes(exponent, Predicate::nonnegative) || nonzero(base)?);
        }
        if !is_application(e) || e.args().len() != 1 {
            return Ok(false);
        }
        let u: &Basic = &e.args()[0];
        if !continuous(u, x, nonzero, positive, real)? {
            return Ok(false);
        }
        if is_fn(
            e,
            &[
                Function::Abs,
                Function::Si,
                Function::Shi,
                Function::Exp,
                Function::Sin,
                Function::Cos,
                Function::Sinh,
                Function::Cosh,
            ],
        ) {
            return Ok(true);
        }
        if is_fn(e, &[Function::Atan, Function::Tanh, Function::Asinh]) {
            return real(u);
        }
        if is_fn(e, &[Function::Ei, Function::Ci, Function::Chi]) {
            return Ok(real(u)? && nonzero(u)?);
        }
        if e.is_function(Function::Log) {
            if u.is_function(Function::Abs) {
                return nonzero(&u.args()[0]);
            }
            return positive(u);
        }
        Ok(false)
    }
    continuous(big_f, x, &nonzero, &positive, &real)
}

fn limit(e: &Basic, x: &Basic, point: &Basic, direction: &str, assumptions: &[Basic]) -> R {
    crate::assumptions::limits::limit(e, x, point, direction, assumptions, None)
}

/// `lim F(x)` as `x` tends to `point` from the side `'+'` or `'-'`;
/// `oo` or `-oo` for a signed infinity, `None` when the limit does not
/// exist or cannot be found (`one_sided_limit`).
pub fn one_sided_limit(big_f: &Basic, x: &Basic, point: &Basic, direction: &str, assumptions: &[Basic]) -> OptR {
    let has_limit = |v: &Basic| has_any(v, &|n| matches!(n.head(), Head::Limit));
    let value: Option<Basic> = if *point == oo()
        && has_fn(big_f, &[Function::PolyLog])
        && !has_any(big_f, &|n| matches!(n.head(), Head::ImaginaryUnit))
        && big_f
            .free_symbols()
            .iter()
            .all(|s| s == x || is(s, Predicate::extended_real) == Some(true))
    {
        // polylogarithms at infinity, which the limits do not expand: the inversion formulas (the bug: log(t +
        // 1)/((t + 1)*(t + 2)) over (0, oo), pi**2/12, came back unevaluated, its antiderivative log(t + 1)**2/2 -
        // log(t + 1)*log(t + 2) - polylog(2, -t - 1) having no limit); with real coefficients, so that no argument
        // tends to a cut from a side its lower terms choose
        match crate::integrals::logarithmic::limit_at_infinity(big_f, x, None)? {
            Some(value) => Some(value),
            None => attempt(timeout(), || limit(big_f, x, point, "+", assumptions))?,
        }
    } else if *point == oo() || *point == neg_oo() {
        attempt(timeout(), || limit(big_f, x, point, "+", assumptions))?
    } else if !is_number(point) && continuous_at(big_f, x, point, assumptions, false)? {
        Some(subs(big_f, x, point)?)
    } else if is_number(point)
        && big_f.free_symbols().iter().any(|s| s != x)
        && continuous_at(big_f, x, point, assumptions, true)?
        && !has_any(&subs(big_f, x, point)?, &|n| {
            matches!(
                n.head(),
                Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
            )
        })
    {
        // a number at which F is continuous for the generic values of its parameters: its value there (the limit
        // under the assumptions took ten seconds for exp(a*x)*log(x)/a - Ei(a*x)/a at x = 1 with a real a, case
        // by case on its sign, and the integral over (0, 1) ran out of its time)
        Some(subs(big_f, x, point)?)
    } else {
        let v: Option<Basic> = attempt(timeout(), || limit(big_f, x, point, direction, assumptions))?;
        if (v.is_none() || v.as_ref().is_some_and(has_limit)) && !is_number(point) {
            Some(subs(big_f, x, point)?)
        } else {
            v
        }
    };
    let value: Option<Basic> = match value {
        Some(cases) if matches!(cases.head(), Head::Piecewise) => {
            generic_limit(big_f, x, point, direction, &cases, assumptions)?
        }
        other => other,
    };
    let Some(value) = value else {
        return Ok(None);
    };
    if value == oo() || value == neg_oo() {
        return Ok(Some(value));
    }
    if has_any(&value, &|n| {
        matches!(
            n.head(),
            Head::Infinity
                | Head::NegativeInfinity
                | Head::ComplexInfinity
                | Head::NaN
                | Head::Limit
                | Head::Piecewise
                | Head::AccumBounds
        )
    }) {
        return Ok(None);
    }
    let allowed = big_f.free_symbols();
    let own = point.free_symbols();
    if value
        .free_symbols()
        .iter()
        .any(|s| !allowed.contains(s) && !own.contains(s))
    {
        return Ok(None);
    }
    Ok(Some(value))
}

/// The one expression for a limit which the limit under the assumptions
/// gives case by case on the parameters (the sign of a real `a`): the limit
/// of the core, taken for the generic values of the parameters, when it
/// agrees with every case which is not an isolated value of them, at a
/// sample of the parameters in the case (the bug: `exp(a*x)*log(x)/a -
/// Ei(a*x)/a` at `0` from above is `(-log(Abs(a)) - EulerGamma)/a` for a
/// real `a`, which the cases `a > 0`, `a < 0` and `Eq(a, 0)` hid, and the
/// integrals of `exp(a*x)*log(x)` and `Ei(a*x)` over `(0, 1)` came back
/// unevaluated); `None` otherwise. The isolated values are left to the
/// cases of the special values of the driver (`_generic_limit`).
fn generic_limit(
    big_f: &Basic,
    x: &Basic,
    point: &Basic,
    direction: &str,
    cases: &Basic,
    assumptions: &[Basic],
) -> OptR {
    let pairs: Vec<(Basic, Basic)> = cases
        .args()
        .iter()
        .filter(|p| matches!(p.head(), Head::ExprCondPair))
        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
        .collect();
    let kept: Vec<(Basic, Basic)> = pairs
        .iter()
        .filter(|(_, c)| !equalities_of_parameters(c, x))
        .cloned()
        .collect();
    if kept.is_empty() || pairs.len() != cases.args().len() {
        return Ok(None);
    }
    let bad = |e: &Basic| {
        has_any(e, &|n| {
            matches!(
                n.head(),
                Head::Infinity
                    | Head::NegativeInfinity
                    | Head::ComplexInfinity
                    | Head::NaN
                    | Head::Limit
                    | Head::Piecewise
                    | Head::AccumBounds
            )
        })
    };
    let generic: Option<Basic> = if *point == oo() || *point == neg_oo() {
        attempt(budget(8.0), || crate::core::limits::limit(big_f, x, point, "+"))?
    } else {
        attempt(budget(8.0), || crate::core::limits::limit(big_f, x, point, direction))?
    };
    let Some(generic) = generic else {
        return Ok(None);
    };
    if bad(&generic) {
        return Ok(None);
    }
    let mut symbols: Vec<Basic> = big_f
        .free_symbols()
        .into_iter()
        .chain(point.free_symbols())
        .filter(|q| q.is_symbol() && q != x)
        .collect();
    symbols.sort_by_key(symbol_name);
    symbols.dedup();
    let mut rng: crate::random::PyRandom =
        crate::random::PyRandom::from_string(&format!("({}, {}, '{}')", big_f, point, direction));
    for (value, condition) in &kept {
        if bad(value) {
            return Ok(None);
        }
        let mut under: Vec<Basic> = vec![condition.clone()];
        under.extend(assumptions.iter().cloned());
        let Some(values) = crate::integrals::conditions::sample_values(&symbols, &under, &mut rng)? else {
            return Ok(None);
        };
        let Some(difference) = crate::numeric::reliable_value(&s2(&generic, value)?, 20, &values) else {
            return Ok(None);
        };
        let (re, im) = crate::core::evalf::parts(&difference);
        let size: f64 = re.to_f64().value().hypot(im.to_f64().value());
        if !size.is_finite() || size > 1e-12 {
            return Ok(None);
        }
    }
    Ok(Some(generic))
}

/// The antiderivative on its branch of the range (`_prepared`).
pub(crate) fn prepared(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    late: bool,
    known: Option<&Basic>,
    step: Option<AntiderivativeStep<'_>>,
) -> OptR {
    let big_f: Option<Basic> = match (known, step) {
        (Some(k), _) => Some(k.clone()),
        (None, Some(s)) => s(f, x, assumptions, late)?,
        (None, None) => antiderivative(f, x, assumptions, late)?,
    };
    let Some(big_f) = big_f else {
        return Ok(None);
    };
    let big_f: Basic = cancelled_logarithms(&big_f, x)?;
    if has_any(&big_f, &|n| matches!(n.head(), Head::Piecewise)) {
        return select_branch(&big_f, x, a, b, assumptions);
    }
    Ok(Some(big_f))
}

fn ops(e: &Basic) -> i64 {
    crate::core::function::count_ops(e).unwrap_or(0)
}

/// `F` with the rational arguments of its logarithms in `x` cancelled
/// when that makes them smaller (`cancelled_logarithms`).
pub fn cancelled_logarithms(big_f: &Basic, x: &Basic) -> R {
    let query = |node: &Basic| -> bool {
        node.is_function(Function::Log)
            && node.has(x)
            && crate::core::expr::polynomial_like(
                &node.args()[0],
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Rational,
            ) == Some(true)
    };
    let value = |node: &Basic| -> R {
        let argument: &Basic = &node.args()[0];
        let cancelled: Basic = cancel(argument)?;
        if ops(&cancelled) < ops(argument) {
            log(&cancelled)
        } else {
            Ok(node.clone())
        }
    };
    crate::core::function::replace_where(big_f, &query, &value)
}

pub(crate) fn cut_points(
    f: &Basic,
    big_f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<Vec<Basic>>> {
    let Some(points) = discontinuities(big_f, x, a, b, assumptions)? else {
        return Ok(None);
    };
    let Some(mut singular) = singularities(f, x, &bounded(assumptions, x, a, b)?, None)? else {
        return Ok(None);
    };
    singular.extend(points);
    points_in(&singular, a, b, assumptions)
}

/// `Integral(f, (x, a, b))` from an antiderivative, cut at the
/// discontinuities and singularities inside the range and evaluated by
/// one-sided limits (`antiderivative_integral`).
pub fn antiderivative_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    late: bool,
    known: Option<&Basic>,
    step: Option<AntiderivativeStep<'_>>,
) -> PolyResult<Option<ConditionalValue>> {
    let Some(ready) = prepared(f, x, a, b, assumptions, late, known, step)? else {
        return Ok(None);
    };
    let mut complex_integrand: bool = false;
    if f.free_symbols().iter().all(|s| s == x)
        && is_number(a)
        && is_number(b)
        && crate::integrals::branchcuts::complex_valued(f, x, a, b)?
    {
        // a complex integrand over a real range: the branch cuts of its
        // antiderivative, crossed along the range, are found exactly and the
        // antiderivative is made continuous (integration round 32, task CP1;
        // the bugs: asinh(1 - 2*I) + asinh(1 + 2*I), about 2.94, for 1/sqrt(1 -
        // (I*x + 2)**2) over (-1, 1), whose value is 0.3048, the cut of asinh
        // at 0 missed; a finite value for the divergent -x/((x - 1)*sqrt(1 -
        // I*x)) over (0, 1), the limit of atan at its branch point I taken
        // finite). When that method declines, the cuts below are used, and the
        // value must agree with the quadrature over the pieces (the piece of
        // sqrt(x**3 - 2) over (0, 2**(1/3)) of the driver)
        let value: Option<Basic> =
            crate::integrals::branchcuts::continuous_definite_integral(f, x, a, b, Some(&ready), assumptions)?;
        if let Some(value) = value {
            return Ok(Some(ConditionalValue::new(value, crate::core::logic::true_())));
        }
        complex_integrand = true;
    }
    let big_f: Basic = real_logarithms(&on_the_real_line(&ready, x, a, b)?, x)?;
    let Some(more) = cut_points(f, &big_f, x, a, b, assumptions)? else {
        return Ok(None);
    };
    let mut bounds: Vec<Basic> = vec![a.clone()];
    bounds.extend(more);
    bounds.push(b.clone());
    let mut total: Basic = zero();
    for w in bounds.windows(2) {
        let (lower, upper) = (&w[0], &w[1]);
        let Some(right) = one_sided_limit(&big_f, x, upper, "-", assumptions)? else {
            return Ok(None);
        };
        let Some(left) = one_sided_limit(&big_f, x, lower, "+", assumptions)? else {
            return Ok(None);
        };
        // an infinite limit is checked against the sign of the integrand
        if (right == oo() || right == neg_oo()) && !integrand_has_sign(f, x, upper, "-", &right, assumptions)? {
            return Ok(None);
        }
        if (left == oo() || left == neg_oo()) && !integrand_has_sign(f, x, lower, "+", &ng(&left)?, assumptions)? {
            return Ok(None);
        }
        total = a2(&total, &s2(&right, &left)?)?;
    }
    if has_any(&total, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity)) {
        return Ok(None);
    }
    if not_real_number(&total)? && real_on_range(f, x, &bounds)? {
        return Ok(None);
    }
    if complex_integrand && crate::integrals::branchcuts::quadrature_agrees(f, x, &bounds, &total) != Some(true) {
        return Ok(None);
    }
    Ok(Some(ConditionalValue::new(
        absorbed(&total)?,
        crate::core::logic::true_(),
    )))
}

/// The value of `e` to 15 digits as `(re, im)`, `None` when unreliable.
fn value15(e: &Basic) -> Option<(f64, f64)> {
    let v = crate::numeric::reliable_value(e, 15, &[])?;
    let (a, b) = crate::core::evalf::parts(&v);
    Some((a.to_f64().value(), b.to_f64().value()))
}

/// Whether `f` without parameters is real at a point inside every piece
/// between the bounds (`_real_on_range`).
fn real_on_range(f: &Basic, x: &Basic, bounds: &[Basic]) -> PolyResult<bool> {
    if f.free_symbols().iter().any(|s| s != x) {
        return Ok(false);
    }
    for w in bounds.windows(2) {
        let (lower, upper) = (&w[0], &w[1]);
        if !(is_number(lower) && is_number(upper)) {
            return Ok(false);
        }
        let sample: Basic = if *lower == neg_oo() && *upper == oo() {
            zero()
        } else if *lower == neg_oo() {
            s2(upper, &one())?
        } else if *upper == oo() {
            a2(lower, &one())?
        } else {
            d2(&a2(lower, upper)?, &int(2))?
        };
        let at: Basic = match subs(f, x, &sample) {
            Ok(v) => v,
            Err(PolyError::ZeroDivision(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        match value15(&at) {
            Some((_, 0.0)) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Whether `total` has an imaginary part known to be nonzero
/// (`_not_real_number`).
fn not_real_number(total: &Basic) -> PolyResult<bool> {
    let imaginary: Basic = im(total)?;
    Ok(!has_fn(&imaginary, &[Function::Im]) && is(&imaginary, Predicate::zero) == Some(false))
}

/// `F` with `re(x)` written `x` and `im(x)` written 0 when the range `(a, b)` is
/// real: the same function on the range, whose jumps the solver finds (the bug:
/// the `floor((re(x)/2 + pi/4)/pi)` of the antiderivative of `sqrt(2 +
/// 2*sin(x))` was not solved, the antiderivative was refused after four seconds
/// on every piece of the range, and the driver spent a minute before the endpoint
/// values gave 8 over `(0, 2*pi)`) (`_on_the_real_line`).
pub fn on_the_real_line(big_f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> R {
    if !yes(a, Predicate::extended_real) || !yes(b, Predicate::extended_real) {
        return Ok(big_f.clone());
    }
    let rule: Vec<(Basic, Basic)> = big_f
        .atoms(Some(&|n: &Basic| {
            is_fn(n, &[Function::Re, Function::Im]) && n.args()[0] == *x
        }))
        .into_iter()
        .map(|node| {
            let value: Basic = if is_fn(&node, &[Function::Re]) {
                x.clone()
            } else {
                zero()
            };
            (node, value)
        })
        .collect();
    if rule.is_empty() {
        return Ok(big_f.clone());
    }
    crate::core::subs::subs_mapping(big_f, &rule)
}

/// `log(u)` written `log(Abs(u))` for the real arguments `u` depending on
/// `x` whose coefficient in `F` does not depend on `x`: the same
/// antiderivative where `u` keeps its sign, real where `u` is negative. A
/// logarithm with a coefficient depending on `x` stays: `x*log(Abs(x)) - x`
/// is no antiderivative of `log(x)` where `x` is negative (the bug: the
/// integral of `log(x)` over `(0, b)` was `b*log(Abs(b)) - b`, which lacks
/// `I*pi*b` for `b < 0`) (`real_logarithms`).
pub fn real_logarithms(big_f: &Basic, x: &Basic) -> R {
    let real: Basic = fresh(&symbol_name(x), &[(Predicate::real, true)]);
    let constant_coefficient = |node: &Basic| -> bool {
        let t: Basic = fresh("t", &[]);
        let replaced: Basic = big_f.xreplace(&HashMap::from([(node.clone(), t.clone())]));
        match crate::core::function::derivative(&replaced, &t) {
            Ok(coefficient) => !coefficient.has(x) && !coefficient.has(&t),
            Err(_) => false,
        }
    };
    let query = |node: &Basic| -> bool {
        if !node.is_function(Function::Log) || !node.has(x) || node.args()[0].is_function(Function::Abs) {
            return false;
        }
        match subs(&node.args()[0], x, &real) {
            Ok(v) => yes(&v, Predicate::extended_real) && constant_coefficient(node),
            Err(_) => false,
        }
    };
    let value = |node: &Basic| -> R { log(&abs_(&node.args()[0])?) };
    crate::core::function::replace_where(big_f, &query, &value)
}

/// `total` with the finite numbers of a sum absorbed into its infinity
/// (`_absorbed`).
fn absorbed(total: &Basic) -> R {
    if *total == oo() || *total == neg_oo() || !has_infinities(total) {
        return Ok(total.clone());
    }
    let terms: Vec<Basic> = crate::core::expr::terms_of(total);
    let infinite: Vec<&Basic> = terms.iter().filter(|t| has_infinities(t)).collect();
    let finite: Vec<&Basic> = terms.iter().filter(|t| !has_infinities(t)).collect();
    if finite.is_empty() || !finite.iter().all(|t| is_number(t)) {
        return Ok(total.clone());
    }
    if infinite.iter().all(|t| **t == oo()) {
        return Ok(oo());
    }
    if infinite.iter().all(|t| **t == neg_oo()) {
        return Ok(neg_oo());
    }
    Ok(total.clone())
}

/// Whether `f` has the sign of `infinity` at three points approaching
/// `point` from `side`, the parameters sampled under the assumptions
/// (`_integrand_has_sign`).
fn integrand_has_sign(
    f: &Basic,
    x: &Basic,
    point: &Basic,
    side: &str,
    infinity: &Basic,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    let mut parameters: Vec<Basic> = f
        .free_symbols()
        .union(&point.free_symbols())
        .filter(|s| *s != x)
        .cloned()
        .collect();
    parameters.sort_by_key(symbol_name);
    let symbols: Vec<Basic> = parameters.into_iter().filter(is_symbol).collect();
    let values: Vec<(Basic, Basic)> = if symbols.is_empty() {
        Vec::new()
    } else {
        let mut rng = crate::random::PyRandom::from_string(&format!("({}, {})", f, point));
        match crate::integrals::conditions::sample_values(&symbols, assumptions, &mut rng)? {
            None => return Ok(true),
            Some(v) => v,
        }
    };
    let g: Basic = xreplace(f, &values)?;
    let p: Basic = xreplace(point, &values)?;
    let samples: Vec<Basic> = if p == oo() {
        vec![int(10), int(100), int(1000)]
    } else if p == neg_oo() {
        vec![int(-10), int(-100), int(-1000)]
    } else {
        let step: i64 = if side == "+" { 1 } else { -1 };
        let mut v: Vec<Basic> = Vec::new();
        for k in [2u32, 4, 6] {
            let delta: Basic = Basic::from_rational(Rat::from_parts(
                Int::from(step),
                dashu_int::UBig::from(10u8).pow(k as usize),
            ));
            v.push(a2(&p, &delta)?);
        }
        v
    };
    let positive: bool = *infinity == oo();
    for sample in samples {
        let at: Basic = match subs(&g, x, &sample) {
            Ok(v) => v,
            Err(PolyError::ZeroDivision(_)) => return Ok(true),
            Err(e) => return Err(e),
        };
        let Some((re_part, im_part)) = value15(&at) else {
            return Ok(true);
        };
        if im_part != 0.0 {
            return Ok(true);
        }
        let wrong: bool = if positive { re_part < 0.0 } else { re_part > 0.0 };
        if wrong {
            return Ok(false);
        }
    }
    Ok(true)
}

use crate::numbers::{Int, Rat};

/// The jump of the antiderivative across a point, for the principal value
/// and the finite part.
type Jump<'a> = &'a dyn Fn(&Basic, &Basic) -> OptR;

/// The limits at the ends minus the jump of the antiderivative across
/// every point inside (`_regularized`).
fn regularized(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    step: Option<AntiderivativeStep<'_>>,
    jump: Jump<'_>,
) -> PolyResult<Option<ConditionalValue>> {
    let Some(big_f) = prepared(f, x, a, b, assumptions, false, None, step)? else {
        return Ok(None);
    };
    let Some(inside) = cut_points(f, &big_f, x, a, b, assumptions)? else {
        return Ok(None);
    };
    let right = one_sided_limit(&big_f, x, b, "-", assumptions)?;
    let left = one_sided_limit(&big_f, x, a, "+", assumptions)?;
    let (Some(right), Some(left)) = (right, left) else {
        return Ok(None);
    };
    if right == oo() || right == neg_oo() || left == oo() || left == neg_oo() {
        return Ok(None);
    }
    let mut total: Basic = s2(&right, &left)?;
    let epsilon: Basic = fresh("epsilon", &[(Predicate::positive, true)]);
    let allowed = big_f.free_symbols();
    for c in &inside {
        let excised: Basic = s2(
            &subs(&big_f, x, &a2(c, &epsilon)?)?,
            &subs(&big_f, x, &s2(c, &epsilon)?)?,
        )?;
        let Some(value) = jump(&excised, &epsilon)? else {
            return Ok(None);
        };
        if value.free_symbols().iter().any(|s| !allowed.contains(s)) {
            return Ok(None);
        }
        total = s2(&total, &value)?;
    }
    Ok(Some(ConditionalValue::new(total, crate::core::logic::true_())))
}

/// Cauchy's principal value of `Integral(f, (x, a, b))` from an
/// antiderivative (`principal_value_integral`).
pub fn principal_value_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    step: Option<AntiderivativeStep<'_>>,
) -> PolyResult<Option<ConditionalValue>> {
    let jump = |excised: &Basic, epsilon: &Basic| -> OptR {
        let value: Option<Basic> = attempt(timeout(), || limit(excised, epsilon, &zero(), "+", assumptions))?;
        let Some(value) = value else {
            return Ok(None);
        };
        if has_any(&value, &|n| {
            matches!(
                n.head(),
                Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN | Head::Limit
            )
        }) {
            return Ok(None);
        }
        Ok(Some(value))
    };
    regularized(f, x, a, b, assumptions, step, &jump)
}

/// Whether `factor` stays bounded as `epsilon -> 0+`: a sine or a cosine of a real
/// argument, an exponential of `I` times one (`_bounded_in`).
fn bounded_in(factor: &Basic) -> PolyResult<bool> {
    if factor.is_pow() && is_integer_class(&factor.args()[1]) && yes(&factor.args()[1], Predicate::positive) {
        return bounded_in(&factor.args()[0]);
    }
    if is_fn(factor, &[Function::Sin, Function::Cos]) {
        return Ok(yes(&factor.args()[0], Predicate::extended_real));
    }
    if is_fn(factor, &[Function::Exp]) {
        let argument: Basic = d2(&factor.args()[0], &Basic::imaginary_unit())?;
        return Ok(yes(&argument, Predicate::extended_real));
    }
    Ok(false)
}

/// For a term `c*epsilon**p*log(epsilon)**k*B` with `B` a product of bounded
/// oscillations ([`bounded_in`]): whether `p` is positive (the term tends to 0,
/// whatever `k` and `B`) and whether `B` is there; `None` for another term
/// (`_epsilon_order`).
fn epsilon_order(term: &Basic, epsilon: &Basic) -> PolyResult<Option<(bool, bool)>> {
    let log_epsilon = |e: &Basic| is_fn(e, &[Function::Log]) && e.args()[0] == *epsilon;
    let mut power: Basic = zero();
    let mut oscillating: bool = false;
    for factor in crate::core::expr::factors_of(term) {
        if factor == *epsilon {
            power = a2(&power, &one())?;
        } else if factor.is_pow() && factor.args()[0] == *epsilon && !factor.args()[1].has(epsilon) {
            power = a2(&power, &factor.args()[1])?;
        } else if log_epsilon(&factor)
            || (factor.is_pow() && log_epsilon(&factor.args()[0]) && is_integer_class(&factor.args()[1]))
        {
            continue;
        } else if factor.has(epsilon) {
            if !bounded_in(&factor)? {
                return Ok(None);
            }
            oscillating = true;
        }
    }
    let positive: bool = yes(&power, Predicate::extended_real) && yes(&power, Predicate::extended_positive);
    Ok(Some((positive, oscillating)))
}

/// The constant term of the expansion of `jump` at `epsilon = 0`, the terms in
/// negative powers of `epsilon` and in `log(epsilon)` dropped (Hadamard's finite
/// part); `None` when the expansion has another term in `epsilon`, but a bounded
/// oscillation times a positive power of `epsilon`, which tends to 0. The asymptotic
/// expansions of the Bessel, Airy and Kelvin functions at infinity have such factors
/// (`besselj(1, 1/epsilon)` is `sqrt(2*epsilon/pi)*cos(1/epsilon - 3*pi/4) + ...`), and
/// exponentials which grow: `airybi(1/epsilon)` has no finite part (known bugs, batch
/// 39: the finite part of the integral of the derivative of `airybi(1/x)` over `(-1, 1)`
/// was `airybi(1) - airybi(-1)`, the exponential dropped as a term in `epsilon`)
/// (`_finite_part`).
pub fn finite_part(jump: &Basic, epsilon: &Basic) -> OptR {
    let found: PolyResult<Option<Basic>> = attempt(timeout(), || {
        crate::core::order::remove_o(&crate::core::series::series(
            jump,
            Some(epsilon),
            &zero(),
            1,
            "+",
            None,
            &zero(),
        )?)
    });
    let expansion: Basic = match found {
        Ok(Some(expansion)) => expansion,
        // (cos(1/epsilon): no expansion)
        Ok(None) | Err(PolyError::Pole(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut constant: Basic = zero();
    for term in crate::core::expr::terms_of(&crate::core::function::expand_method(&expansion)?) {
        if !term.has(epsilon) {
            constant = a2(&constant, &term)?;
            continue;
        }
        // (the remainders of the factors of the expansion come out as terms: O(epsilon**(3/2)*exp(I/epsilon)))
        let remainder: bool = matches!(term.head(), Head::Order);
        let order = epsilon_order(if remainder { &term.args()[0] } else { &term }, epsilon)?;
        match order {
            Some((positive, oscillating)) if positive || !(oscillating || remainder) => {}
            // another term in epsilon, or an oscillation which does not tend to 0
            _ => return Ok(None),
        }
    }
    if has_any(&constant, &|n| {
        matches!(
            n.head(),
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    }) {
        return Ok(None);
    }
    Ok(Some(constant))
}

/// Hadamard's finite part of `Integral(f, (x, a, b))`
/// (`finite_part_integral`).
pub fn finite_part_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    step: Option<AntiderivativeStep<'_>>,
) -> PolyResult<Option<ConditionalValue>> {
    let jump = |excised: &Basic, epsilon: &Basic| -> OptR { finite_part(excised, epsilon) };
    regularized(f, x, a, b, assumptions, step, &jump)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    #[test]
    fn half_angle_example_of_the_conventions() {
        // Python: test_half_angle_example_of_the_conventions
        let read = |text: &str| parse(text, true).expect("an expression");
        let x: Basic = read("x");
        for (text, quick) in [
            ("sqrt(2 + 2*sin(x))", true),
            ("3*sqrt(1 - cos(2*x + 1))", true),
            ("sqrt(2 + sin(x))", false),
        ] {
            assert_eq!(quick_shape(&read(text), &x).expect("a shape"), quick, "{text}");
        }
        let f: Basic = read("floor(re(x)/pi) + im(x)");
        let on = |f: &Basic, a: &str, b: &str| on_the_real_line(f, &x, &read(a), &read(b)).expect("a value");
        assert_eq!(on(&f, "0", "2*pi"), read("floor(x/pi)"));
        assert_eq!(on(&f, "I", "1"), f);
        let found = antiderivative_integral(
            &read("sqrt(2 + 2*sin(x))"),
            &x,
            &zero(),
            &read("2*pi"),
            &[],
            false,
            None,
            None,
        );
        assert_eq!(found.expect("a value").expect("an integral").value, int(8));
    }
}
