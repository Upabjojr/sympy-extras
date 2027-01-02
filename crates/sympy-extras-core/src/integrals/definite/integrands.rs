//! The integrand prepared before the methods (the part of
//! `sympy_extras/integrals/definite.py` around `definite_integral`):
//! `set_integral`, `_finite_sums_written_out`, `_derivatives_evaluated`,
//! `_null_conditions_dropped`,
//! `_cosine_integrals_as_series`, `_atoms_outside_integrals`,
//! `_with_abstract_exponent`, `_with_symbolic_floats`, `_smooth_in` and
//! `_of_undefined_functions`.

#![allow(clippy::mutable_key_type)]

use std::collections::{HashMap, HashSet};

use super::{
    a2, add_args, caught, definite_integral, exp, expand, fresh, has_function, has_head, has_infinity, int, integer_of,
    is_unevaluated, log, m2, mul_args, neg_oo, oo, p2, pairs, rat, rel_op, s2, subs, true_b, OptCV, Options,
};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_independent, polynomial_like, PolynomialKind};
use crate::core::logic::false_;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;
use crate::numbers::Rat;
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// `e.is_polynomial(x)`.
pub(super) fn is_polynomial(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true)
}

/// `Poly(e, x)`, `None` on the errors after which the Python gives up
/// (`BasePolynomialError`, `ValueError`, `TypeError`).
pub(super) fn poly_in(e: &Basic, x: &Basic) -> PolyResult<Option<Poly>> {
    match Poly::new(e, std::slice::from_ref(x)) {
        Ok(p) => Ok(Some(p)),
        Err(error) if caught(&error, true) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The integral of `f` in `x` over a set of real numbers: an `Interval`, a
/// finite `Union` of them, a finite set or `Reals`, with
/// [`definite_integral`] on each interval (sympy/sympy#9189, where
/// `integrate(1, (x, Union(Interval(1, 2), Interval(3, 5))))` raised an
/// error).
///
/// The integral is Lebesgue's: points have measure zero, so a finite set
/// contributes `0` and the open or closed ends of the intervals do not matter
/// (a `DiracDelta` at an end is taken as by [`definite_integral`] over that
/// interval). The parts of a union are integrated separately when they
/// overlap in a set of measure zero at most, which the evaluated `union`
/// gives for numerical ends; `NotImplemented` for any other set (a union of
/// intervals with symbolic ends whose overlap is not known, a
/// `ConditionSet`) (`set_integral`).
pub fn set_integral(f: &Basic, x: &Basic, domain: &Basic, assumptions: &[Basic]) -> R {
    use crate::sets::sets::{intersection, interval_parts, union};
    let whole: Basic = if matches!(domain.head(), Head::Union) {
        union(std::slice::from_ref(domain))?
    } else {
        domain.clone()
    };
    let parts: Vec<Basic> = if matches!(whole.head(), Head::Union) {
        whole.args().to_vec()
    } else {
        vec![whole]
    };
    let of_measure_zero = |s: &Basic| matches!(s.head(), Head::EmptySet | Head::FiniteSet);
    for (i, first) in parts.iter().enumerate() {
        for second in &parts[i + 1..] {
            if !of_measure_zero(&intersection(&[first.clone(), second.clone()])?) {
                return Err(PolyError::NotImplemented(format!(
                    "the overlap of {} and {} is not known",
                    first, second
                )));
            }
        }
    }
    let options: Options = Options::default();
    let mut terms: Vec<Basic> = Vec::new();
    for part in &parts {
        match part.head() {
            Head::EmptySet | Head::FiniteSet => {}
            Head::Reals => terms.push(definite_integral(f, x, &neg_oo(), &oo(), assumptions, &options)?),
            Head::Interval => {
                let (start, end, _, _) = interval_parts(part);
                terms.push(definite_integral(f, x, &start, &end, assumptions, &options)?);
            }
            _ => return Err(PolyError::NotImplemented(format!("integration over {}", part))),
        }
    }
    crate::core::add::add(&terms)
}

/// The most terms of a finite sum in the integrand written out
/// (`_WRITTEN_OUT_SUM`).
const WRITTEN_OUT_SUM: i64 = 64;

/// `f` with each finite `Sum` over the integers whose summand depends on `x`
/// written out term by term (at most [`WRITTEN_OUT_SUM`] terms):
/// `Sum(DiracDelta(x - y), (y, 1, 3))/2` was left unevaluated over `(0, 5)`,
/// where it is `3/2` (sympy/sympy#31320; SymPy gave `0`, its shift of `x` by
/// the summation index). A finite sum and the integral commute
/// (`_finite_sums_written_out`).
pub(super) fn finite_sums_written_out(f: &Basic, x: &Basic) -> R {
    fn written_out(node: &Basic, x: &Basic) -> OptR {
        if !matches!(node.head(), Head::Sum) || !node.args()[0].free_symbols().contains(x) {
            return Ok(None);
        }
        let mut terms: Vec<Basic> = vec![node.args()[0].clone()];
        for (k, lower, upper) in crate::concrete::expr_with_limits::limits(node).into_iter().rev() {
            // (a bound beyond a machine word: a sum of too many terms, or an empty one, which stays)
            let (Some(low), Some(high)) = (integer_of(&lower), integer_of(&upper)) else {
                return Ok(None);
            };
            let count: i64 = high.saturating_sub(low).saturating_add(1);
            if count > WRITTEN_OUT_SUM || (terms.len() as i64) * count.max(0) > WRITTEN_OUT_SUM {
                return Ok(None);
            }
            let mut written: Vec<Basic> = Vec::new();
            for term in &terms {
                for i in low..=high {
                    let rule: HashMap<Basic, Basic> = HashMap::from([(k.clone(), int(i))]);
                    written.push(term.xreplace(&rule));
                }
            }
            terms = written;
        }
        crate::core::add::add(&terms).map(Some)
    }
    if !has_head(f, &|h| matches!(h, Head::Sum)) {
        return Ok(f.clone());
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.preorder() {
        if rule.contains_key(&node) {
            continue;
        }
        if let Some(found) = written_out(&node, x)? {
            rule.insert(node, found);
        }
    }
    Ok(if rule.is_empty() { f.clone() } else { f.xreplace(&rule) })
}

/// `f` with its unevaluated derivatives of known functions evaluated
/// (`Derivative(Heaviside(t - 1), t)` is `DiracDelta(t - 1)`); those of undefined
/// functions, and those of a symbolic order, stay. The methods read the kinks of
/// an integrand as branches, which inside a derivative lose its delta functions
/// (known bugs, batch 39: the integral of `Derivative(Heaviside(t - 1), t)` over
/// `(0, 2)` was `0`, its `Heaviside` replaced by the branches `0` and `1`)
/// (`_derivatives_evaluated`).
pub(super) fn derivatives_evaluated(f: &Basic) -> R {
    if !has_head(f, &|h| matches!(h, Head::Derivative)) {
        return Ok(f.clone());
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.preorder() {
        if !matches!(node.head(), Head::Derivative)
            || rule.contains_key(&node)
            || crate::core::function::has_symbolic_order(&node)
        {
            continue;
        }
        if !has_head(&node.args()[0], &|h| matches!(h, Head::Undefined(_))) {
            let value: Basic = crate::core::function::doit(&node)?;
            rule.insert(node, value);
        }
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    crate::core::function::xreplace_evaluated(f, &rule)
}

/// `f` with the equations `Eq(p, q)` in the conditions of its `Piecewise`,
/// `p - q` a polynomial of positive degree in `x`, false (and `Ne` true):
/// they hold at finitely many points of the range, a set of measure zero
/// (`Piecewise((0, Eq(y, 0) | Eq(z, 0)), ((1 - cos(pi*y*z))/(y*z), True))`,
/// the inner integral of sympy/sympy#5741, came back unevaluated in `y`). Not
/// with a `DiracDelta`, whose value at those points matters
/// (`_null_conditions_dropped`).
pub(super) fn null_conditions_dropped(f: &Basic, x: &Basic) -> R {
    if !has_head(f, &|h| matches!(h, Head::Piecewise)) || has_function(f, &[Function::DiracDelta]) {
        return Ok(f.clone());
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Piecewise))) {
        for (_, condition) in pairs(&node) {
            for relation in condition.atoms(Some(&|n: &Basic| matches!(rel_op(n), Some(RelOp::Eq | RelOp::Ne)))) {
                let difference: Basic = expand(&s2(&relation.args()[0], &relation.args()[1])?)?;
                if difference.has(x) && is_polynomial(&difference, x) {
                    let value: Basic = if rel_op(&relation) == Some(RelOp::Eq) {
                        false_()
                    } else {
                        true_b()
                    };
                    rule.insert(relation, value);
                }
            }
        }
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    crate::core::function::xreplace_evaluated(f, &rule)
}

/// `f` with `Ci(u)` written `EulerGamma + log(u) - Cin(u)` and `Chi(u)`
/// written `EulerGamma + log(u) + Cinh(u)` (principal logarithms, both
/// identities hold on the whole plane), the entire functions `Cin(u) =
/// u**2/4*hyper((1, 1), (3/2, 2, 2), -u**2/4)` and `Cinh(u)` (the same at
/// `u**2/4`) as series, when the logarithms of `x` then cancel and the range
/// is finite: the integrand is a hypergeometric series which integrates term
/// by term (`(EulerGamma + log(pi**2*z) - Ci(pi**2*z))/z` over `(0, pi)`, the
/// last integral of sympy/sympy#5741, was left unevaluated); `f` itself
/// otherwise (`_cosine_integrals_as_series`).
pub(super) fn cosine_integrals_as_series(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> R {
    let infinite = |e: &Basic| has_head(e, &|h| matches!(h, Head::Infinity | Head::NegativeInfinity));
    let integral_function = |n: &Basic| (n.is_function(Function::Ci) || n.is_function(Function::Chi)) && n.has(x);
    if infinite(a) || infinite(b) || !f.preorder().iter().any(integral_function) {
        return Ok(f.clone());
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.preorder() {
        if !integral_function(&node) {
            continue;
        }
        let u: &Basic = &node.args()[0];
        let sign: i64 = if node.is_function(Function::Ci) { -1 } else { 1 };
        let quarter: Basic = m2(&rat(sign, 4), &p2(u, &int(2))?)?;
        let series: Basic =
            crate::functions::special::hyper::hyper(&[int(1), int(1)], &[rat(3, 2), int(2), int(2)], &quarter)?;
        let value: Basic = crate::core::add::add(&[Basic::atom(Head::EulerGamma), log(u)?, m2(&quarter, &series)?])?;
        rule.insert(node, value);
    }
    let logarithms: Basic = crate::core::function::expand_log(&f.xreplace(&rule), true, false, false)?;
    let rewritten: Basic = expand(&logarithms)?;
    if rewritten
        .preorder()
        .iter()
        .any(|n| n.is_function(Function::Log) && n.has(x))
    {
        return Ok(f.clone());
    }
    Ok(rewritten)
}

/// The nodes of `e` with `wanted` which are not inside an unevaluated
/// `Integral`: the kinks of an integrand in the inner variable of such an
/// integral are no kinks in the outer one (the Heaviside(z - x) of the inner
/// integral in x made the integral over z of the second step of
/// sympy/sympy#6427 a case on the bound x) (`_atoms_outside_integrals`).
pub(super) fn atoms_outside_integrals(e: &Basic, wanted: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    let found: Vec<Basic> = e.atoms(Some(wanted));
    if found.is_empty() || !has_head(e, &|h| matches!(h, Head::Integral)) {
        return found;
    }
    let outside: HashSet<Basic> = super::orders::outside_integrals(e).into_iter().collect();
    found.into_iter().filter(|n| outside.contains(n)).collect()
}

/// `K*exp(A*x**2 + B*x + C)` (`K` free of `x`) with compound coefficients
/// `A`, `B` of the parameters: the integral of `exp(alpha*x**2 + beta*x)`
/// with new symbols, its cases included, and `A`, `B` put back. The integral
/// is an identity in `alpha` and `beta`, so it holds at every value of the
/// parameters, and its cases become cases of the parameters (`Eq(alpha, 0)`
/// is `Eq(2*c*d, 0)`). `exp(-2*c*d*x*(1 - x) - 2*c*x)` over `(0, p)`,
/// sympy/sympy#6524, was left unevaluated: the methods took the products of
/// the parameters for unknown signs. `None` when `f` is not of that form or
/// the coefficients are plain symbols already (`_with_abstract_exponent`).
pub(super) fn with_abstract_exponent(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    integral: &dyn Fn(&Basic, &[Basic]) -> R,
) -> OptR {
    let (constant, dependent) = as_independent(f, x, false)?;
    if !dependent.is_function(Function::Exp) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    let exponent: Basic = expand(&dependent.args()[0])?;
    if !is_polynomial(&exponent, x) {
        return Ok(None);
    }
    let Some(poly) = poly_in(&exponent, x)? else {
        return Ok(None);
    };
    let coefficients: Vec<Basic> = poly.all_coeffs()?;
    let [ca, cb, cc] = coefficients.as_slice() else {
        return Ok(None);
    };
    let plain = |e: &Basic| e.is_symbol() || e.is_rational_class();
    if (plain(ca) && plain(cb)) || (ca.free_symbols().is_empty() && cb.free_symbols().is_empty()) {
        return Ok(None);
    }
    let alpha: Basic = crate::core::symbol::Dummy::new("alpha", &[]).0;
    let beta: Basic = crate::core::symbol::Dummy::new("beta", &[]).0;
    let g: Basic = exp(&a2(&m2(&alpha, &p2(x, &int(2))?)?, &m2(&beta, x)?)?)?;
    let value: Basic = integral(&g, &[])?;
    if is_unevaluated(&value) {
        return Ok(None);
    }
    let rule: HashMap<Basic, Basic> = HashMap::from([(alpha, ca.clone()), (beta, cb.clone())]);
    let back: Basic = crate::core::function::xreplace_evaluated(&value, &rule)?;
    crate::core::mul::mul(&[constant, exp(cc)?, back]).map(Some)
}

/// The integral of [`with_exact_floats`](super::with_exact_floats) with each
/// decimal which is not an exponent nor an integer replaced by a positive
/// symbol times its sign, and the rational numbers put in the closed form
/// afterwards: the integral with rationals of twenty digits spent 30 to 80 s
/// in the factorisations of their numerators
/// (`9.06603243541811e-6*v**2*exp(-2.26650810885453e-6*v**2)` over
/// `(10360.5809078537, oo)`, sympy/sympy#14637), the one with symbols takes
/// two seconds. `None` when that integral has no value, or a case or an
/// integral is left once the numbers are in, under a fifth of the time limit
/// (`_with_symbolic_floats`; `rule` gives the exact number of each decimal in
/// the order in which they are met).
pub(super) fn with_symbolic_floats(
    f: &Basic,
    a: &Basic,
    b: &Basic,
    rule: &[(Basic, Basic)],
    integrate: &dyn Fn(&Basic, &Basic, &Basic) -> R,
) -> OptR {
    let mut exponents: HashSet<Basic> = HashSet::new();
    for e in [f, a, b] {
        for node in e.preorder() {
            if node.is_pow() {
                exponents.insert(node.args()[1].clone());
            }
        }
    }
    let mut symbols: HashMap<Basic, Basic> = HashMap::new();
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for (key, exact) in rule {
        let Some(number) = exact.as_rational() else {
            continue;
        };
        if exponents.contains(key) || number.is_int() {
            continue;
        }
        let negative: bool = *number < Rat::ZERO;
        let magnitude: Basic = Basic::from_rational(if negative { -number.clone() } else { number.clone() });
        let known: Option<Basic> = values.iter().find(|(_, v)| *v == magnitude).map(|(s, _)| s.clone());
        let symbol: Basic = match known {
            Some(symbol) => symbol,
            None => {
                let symbol: Basic = fresh(&format!("c{}", values.len()), &[(Predicate::positive, true)]);
                values.push((symbol.clone(), magnitude));
                symbol
            }
        };
        let signed: Basic = if negative { super::ng(&symbol)? } else { symbol };
        symbols.insert(key.clone(), signed);
    }
    if symbols.is_empty() {
        return Ok(None);
    }
    for (key, exact) in rule {
        if !symbols.contains_key(key) {
            symbols.insert(key.clone(), exact.clone());
        }
    }
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 5.0);
    let value: Option<Basic> = crate::timeout::attempt_within(budget, || {
        integrate(&f.xreplace(&symbols), &a.xreplace(&symbols), &b.xreplace(&symbols))
    })?;
    let Some(value) = value.filter(|v| !is_unevaluated(v)) else {
        return Ok(None);
    };
    let numeric: Basic = crate::core::subs::subs_pairs(&value, &values)?;
    if !numeric.free_symbols().is_empty()
        || has_head(&numeric, &|h| {
            matches!(h, Head::Piecewise | Head::NaN | Head::ComplexInfinity)
        })
        || is_unevaluated(&numeric)
    {
        return Ok(None);
    }
    Ok(Some(numeric))
}

/// Whether `e` is built from `x`, terms free of `x`, sums, products, powers
/// with a nonnegative integer exponent and undefined functions (with their
/// derivatives and substitutions) of such arguments: an entire function of
/// `x`, the undefined functions being taken as smooth
/// (`docs/conventions.md`) (`_smooth_in`).
pub(super) fn smooth_in(e: &Basic, x: &Basic) -> bool {
    if !e.has(x) || e == x {
        return true;
    }
    let args: &[Basic] = e.args();
    match e.head() {
        Head::Add | Head::Mul | Head::Undefined(_) => args.iter().all(|t| smooth_in(t, x)),
        Head::Pow => {
            args[1]
                .as_rational()
                .is_some_and(|n| args[1].is_integer_value() && *n >= Rat::ZERO)
                && smooth_in(&args[0], x)
        }
        Head::Derivative => !crate::core::function::has_symbolic_order(e) && smooth_in(&args[0], x),
        Head::Subs => {
            !args[1].args().contains(x) && smooth_in(&args[0], x) && args[2].args().iter().all(|u| smooth_in(u, x))
        }
        _ => false,
    }
}

/// `F(b) - F(a)` for an integrand with undefined functions of `x` whose
/// antiderivative `F` is smooth in the sense of [`smooth_in`] and finite ends
/// (the fundamental theorem of calculus: `Integral(f(t).diff(t), (t, 0, x))`
/// is `f(x) - f(0)`, sympy/sympy#6407); `None` otherwise. The undefined
/// functions are taken as smooth, as SymPy does (`docs/conventions.md`)
/// (`_of_undefined_functions`).
pub(super) fn of_undefined_functions(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if !f.has(x) || !has_head(f, &|h| matches!(h, Head::Undefined(_))) {
        return Ok(None);
    }
    if has_infinity(a) || has_infinity(b) || !smooth_in(f, x) {
        return Ok(None);
    }
    let Some((found, _)) = crate::integrals::indefinite::verified_antiderivative(f, x, assumptions, None)? else {
        return Ok(None);
    };
    if !smooth_in(&found, x) {
        return Ok(None);
    }
    let value: Basic = s2(&subs(&found, x, b)?, &subs(&found, x, a)?)?;
    Ok(Some(ConditionalValue::new(value, true_b())))
}

/// `numerator`, a polynomial in sines, cosines and exponentials of real
/// multiples of `I*x`, as the terms `(k, w)` of `k*exp(I*w*x)` (`k` free of
/// `x`, `w` a real number); `None` for anything else (`_frequencies`).
pub(super) fn frequencies(numerator: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let rewritten: Basic = crate::core::rewriting::rewrite(numerator, &[], "exp", &Default::default())?;
    let imaginary: Basic = m2(&Basic::atom(Head::ImaginaryUnit), x)?;
    // (the frequencies with their coefficients)
    let mut terms: Vec<(Basic, Basic)> = Vec::new();
    for term in add_args(&expand(&rewritten)?) {
        let (coefficient, dependent) = as_independent(&term, x, false)?;
        let mut w: Basic = Basic::zero();
        if dependent != Basic::one() {
            let mut argument: Basic = Basic::zero();
            for piece in mul_args(&dependent) {
                if piece.is_function(Function::Exp) {
                    argument = a2(&argument, &piece.args()[0])?;
                } else if piece.is_pow()
                    && piece.args()[0].is_function(Function::Exp)
                    && piece.args()[1].is_integer_value()
                {
                    argument = a2(&argument, &m2(&piece.args()[1], &piece.args()[0].args()[0])?)?;
                } else {
                    return Ok(None);
                }
            }
            w = expand(&super::d2(&argument, &imaginary)?)?;
            if w.has(x) || !super::is_number(&w) || !super::yes(&w, Predicate::extended_real) {
                return Ok(None);
            }
        }
        match terms.iter_mut().find(|(v, _)| *v == w) {
            Some((_, k)) => *k = a2(k, &coefficient)?,
            None => terms.push((w, coefficient)),
        }
    }
    Ok(Some(
        terms
            .into_iter()
            .filter(|(_, k)| *k != Basic::zero())
            .map(|(w, k)| (k, w))
            .collect(),
    ))
}
