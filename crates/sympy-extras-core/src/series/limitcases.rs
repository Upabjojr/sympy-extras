//! Port of `sympy_extras/series/limitcases.py`: the cases of a limit at the
//! isolated values of its parameters.
//!
//! `limit(x/(x + b), x, 0)` is `0` for every `b` but `b = 0`, where the
//! expression is `1`: the limit functions of the package return the generic
//! value, as SymPy's `limit` and Mathematica's `Limit` do, and with cases
//! the values of the parameters at which the limit differs from it get cases
//! of their own, before the generic value: `Piecewise((1, Eq(b, 0)), (0,
//! True))`.
//!
//! The candidates are found by the machinery of the closed forms of the
//! package ([`crate::special_values::special_points`]), applied to the parts
//! of the expression which decide its behaviour at the point: with the
//! variable written `x0 + t` (`1/t` at infinity), the lowest coefficient in
//! `t` of the numerator and of the denominator of every sum and product
//! which is a rational function of `t` (the coefficient which vanishes where
//! the leading term changes: `b` in `t + b`, in `b*t` and, at infinity, in
//! `b*x + 2`), the coefficients of the terms of the other sums (`b` in
//! `exp(x) + b`, whose term `exp(x)` leads at `-oo` where `b = 0`), the
//! exponents with parameters (`a` in `x**a`), and the zeros of the
//! denominators of the generic value itself. At each candidate point
//! the limit of the expression written there is computed (with its own
//! cases, so that the cases cascade: `x/(x**2 + b*x + c)` at `c = 0`, then `b
//! = 0`) and compared with the generic value at the point; a case is written
//! only where they differ or the generic value is undefined. An expression
//! which is undefined for every value of the variable at the point
//! (`sin(a*x)/(b*x)` at `b = 0`) has no limit there: its case is `nan`. A
//! point at which the limit is not found gets no case.
//!
//! The search has a budget of its own, `BUDGET_SHARE` of the time limit of
//! the settings; the points not reached in time get no case.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, RelOp};
use crate::core::expr::is;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::special_values::{point_assumptions, point_condition, replaced, special_points, Point};

type R = PolyResult<Basic>;

/// The limit of the expression at a point of the parameters (with its own
/// cases), `None` when it is not found (`LimitAt`).
pub type LimitAt<'a> = &'a dyn Fn(&Point) -> PolyResult<Option<Basic>>;

/// The share of the time limit of the settings given to the cases of one
/// limit (`_BUDGET_SHARE`).
const BUDGET_SHARE: f64 = 0.1;
/// The most candidate points tried (`_MAX_POINTS`).
const MAX_POINTS: usize = 6;
/// The most parts of the expression looked into (`_MAX_PARTS`).
const MAX_PARTS: usize = 16;

fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}

fn has_head(e: &Basic, p: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| p(n.head()))
}

fn undefined(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity))
}

fn parameters_of(expr: &Basic, z: &Basic, z0: &Basic) -> Vec<Basic> {
    let mut symbols: BTreeSet<Basic> = expr.free_symbols().into_iter().collect();
    symbols.extend(z0.free_symbols());
    let mut found: Vec<Basic> = symbols.into_iter().filter(|s| s != z).collect();
    found.sort_by_key(|s| match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    });
    found
}

/// The coefficient of the lowest power of `t` in the polynomial `p`
/// (`None` when `p` is no polynomial in `t` or has no `t`)
/// (`_lowest_coefficient`).
fn lowest_coefficient(p: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if !p.has(t) || polynomial_like(p, std::slice::from_ref(t), PolynomialKind::Polynomial) != Some(true) {
        return Ok(None);
    }
    let mut degrees: std::collections::BTreeMap<i64, Vec<Basic>> = std::collections::BTreeMap::new();
    for term in crate::core::expr::terms_of(&expand(p)?) {
        let (coefficient, exponent) = crate::solvers::solvers::as_coeff_exponent(&term, t)?;
        let degree: Option<i64> = match exponent.head() {
            Head::Rational {
                integer_class: true, ..
            } => exponent
                .as_rational()
                .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok()),
            _ => None,
        };
        let Some(degree) = degree.filter(|_| !coefficient.has(t)) else {
            return Ok(None);
        };
        degrees.entry(degree).or_default().push(coefficient);
    }
    for coefficients in degrees.values() {
        let c: Basic = expand(&crate::core::add::add(coefficients)?)?;
        if c != Basic::zero() {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

/// The parts of `expr` whose zeros in the parameters are candidates (see the
/// module documentation) (`_candidate_parts`).
fn candidate_parts(expr: &Basic, z: &Basic, z0: &Basic, parameters: &[Basic]) -> PolyResult<Vec<Basic>> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let inverse: Basic = crate::core::power::pow(&t, &Basic::negative_one())?;
    let image: Basic = match z0.head() {
        Head::Infinity => inverse,
        Head::NegativeInfinity => crate::core::mul::neg(&inverse)?,
        _ => crate::core::add::add(&[z0.clone(), t.clone()])?,
    };
    let shifted: Basic = replaced_symbol(expr, z, &image)?;
    let mut parts: Vec<Basic> = Vec::new();
    let keep = |c: Basic, parts: &mut Vec<Basic>| {
        let free = c.free_symbols();
        if parameters.iter().any(|p| free.contains(p)) && !c.has(&t) && !parts.contains(&c) && parts.len() < MAX_PARTS {
            parts.push(c);
        }
    };
    let nodes: Vec<Basic> = shifted.preorder();
    for (index, node) in nodes.iter().enumerate() {
        if parts.len() >= MAX_PARTS {
            break;
        }
        if !crate::core::expr::is_expr(node) || !node.has(&t) {
            continue;
        }
        if node.is_pow() && !node.args()[1].has(&t) {
            keep(node.args()[1].clone(), &mut parts);
        }
        // (the first node is the expression itself)
        if index == 0 || node.is_add() || node.is_mul() {
            let (numerator, denominator) = crate::core::expr::as_numer_denom(node)?;
            for p in [&numerator, &denominator] {
                if let Some(c) = lowest_coefficient(p, &t)? {
                    keep(c, &mut parts);
                } else if !p.has(&t) {
                    // a side free of t: where it vanishes the quotient is no power of t (acot(a*x) at oo is
                    // acot(a/t), 0, and pi/2 at a = 0, which had no case)
                    keep(p.clone(), &mut parts);
                }
            }
        }
    }
    // the coefficients of the terms of the sums which are no polynomials in t: where one vanishes the term which leads
    // may be another one (exp(x)/(exp(x) + b) at -oo is 0, and 1 at b = 0, which was not seen)
    for node in &nodes {
        use crate::core::expr::{polynomial_like, PolynomialKind};
        if parts.len() >= MAX_PARTS {
            break;
        }
        if node.is_add()
            && node.has(&t)
            && polynomial_like(node, std::slice::from_ref(&t), PolynomialKind::Polynomial) != Some(true)
        {
            for term in node.args() {
                if crate::core::expr::is_expr(term) {
                    keep(crate::core::expr::as_independent(term, &t, false)?.0, &mut parts);
                }
            }
        }
    }
    Ok(parts)
}

fn replaced_symbol(e: &Basic, old: &Basic, new: &Basic) -> R {
    let rule: std::collections::HashMap<Basic, Basic> = [(old.clone(), new.clone())].into_iter().collect();
    crate::core::function::xreplace_evaluated(e, &rule)
}

/// Whether two limit values are the same; `None` when undecided
/// (`_same_value`).
fn same_value(special: &Basic, generic: &Basic) -> PolyResult<Option<bool>> {
    if special == generic {
        return Ok(Some(true));
    }
    if undefined(generic) || undefined(special) {
        return Ok(Some(false));
    }
    if is(special, Predicate::infinite) == Some(true) || is(generic, Predicate::infinite) == Some(true) {
        return Ok(Some(false));
    }
    let difference: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::simplify::simplify::simplify(
            &crate::core::add::sub(special, generic)?,
            &crate::simplify::simplify::Options::default(),
        )
    })?;
    let Some(difference) = difference else {
        return Ok(None);
    };
    if difference == Basic::zero() {
        return Ok(Some(true));
    }
    if crate::core::assumptions::is_number(&difference) && is(&difference, Predicate::zero) == Some(false) {
        return Ok(Some(false));
    }
    Ok(None)
}

/// The value at a point as cases under the point's `condition`
/// (`_flattened`).
fn flattened(special: &Basic, condition: &Basic) -> Vec<(Basic, Basic)> {
    if matches!(special.head(), Head::Piecewise) {
        return special
            .args()
            .iter()
            .map(|pair| {
                (
                    pair.args()[0].clone(),
                    crate::core::logic::and_(&[condition.clone(), pair.args()[1].clone()]),
                )
            })
            .collect();
    }
    vec![(special.clone(), condition.clone())]
}

/// The value of `r`, `None` for the errors `ValueError`, `TypeError`,
/// `ZeroDivisionError` and `PoleError`.
fn defined(r: R) -> PolyResult<Option<Basic>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) | PolyError::Pole(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `generic`, the limit of `expr` as `z` tends to `z0`, with a case before
/// it for each isolated value of the parameters at which the limit
/// `at(point)` of the expression written there differs from it (see the
/// module documentation); `generic` itself when there is none, or when it is
/// an unevaluated `Limit` (`limit_cases`).
pub fn limit_cases(generic: &Basic, expr: &Basic, z: &Basic, z0: &Basic, at: LimitAt, assumptions: &[Basic]) -> R {
    let parameters: Vec<Basic> = parameters_of(expr, z, z0);
    let is_limit = |h: &Head| matches!(h, Head::Limit);
    if parameters.is_empty() || has_head(generic, &is_limit) {
        return Ok(generic.clone());
    }
    let end: Option<f64> = crate::settings::settings().timeout.map(|t| BUDGET_SHARE * t);
    let branches: Vec<(Basic, Basic)> = if matches!(generic.head(), Head::Piecewise) {
        generic
            .args()
            .iter()
            .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
            .collect()
    } else {
        vec![(generic.clone(), crate::core::logic::boolean(true))]
    };
    let search = || -> PolyResult<Vec<(Basic, Basic, usize)>> {
        let mut looked_into: Vec<Basic> = Vec::new();
        for c in candidate_parts(expr, z, z0, &parameters)? {
            looked_into.push(crate::core::power::pow(&c, &Basic::negative_one())?);
        }
        looked_into.extend(branches.iter().map(|(value, _)| value.clone()));
        let mut points: Vec<Point> = Vec::new();
        for part in &looked_into {
            for point in special_points(part, &parameters, assumptions, None)? {
                if !points.contains(&point) && !point.iter().any(|(_, v)| v.has(z)) {
                    points.push(point);
                }
            }
        }
        let mut found: Vec<(Basic, Basic, usize)> = Vec::new();
        for point in points.iter().take(MAX_POINTS) {
            if point_assumptions(point, assumptions)?.is_none() {
                continue;
            }
            let Some(instance) = defined(replaced(expr, point))? else {
                continue;
            };
            let Some(generic_at) = defined(replaced(generic, point))? else {
                continue;
            };
            let special: Option<Basic> = if undefined(&instance) {
                // undefined for every value of the variable: no limit
                Some(Basic::nan())
            } else {
                at(point)?
            };
            let Some(special) = special.filter(|s| !has_head(s, &|h| matches!(h, Head::Limit | Head::AccumBounds)))
            else {
                continue;
            };
            for (value, condition) in flattened(&special, &point_condition(point)?) {
                // (a branch of the value at the point which the generic value gives there needs no case: the
                // generic one of (a*x + 1)/(b*x + 2) at a = 0 is 0, a/b there)
                if same_value(&value, &generic_at)? == Some(true) {
                    continue;
                }
                if found.iter().all(|other| condition != other.1) {
                    let equations: usize = condition
                        .atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(RelOp::Eq))))
                        .len();
                    found.push((value, condition, equations));
                }
            }
        }
        Ok(found)
    };
    let mut cases: Vec<(Basic, Basic, usize)> = crate::timeout::attempt_within(end, search)?.unwrap_or_default();
    if cases.is_empty() {
        return Ok(generic.clone());
    }
    // (the cases with more equations first, as the closed forms of the package)
    cases.sort_by_key(|case| std::cmp::Reverse(case.2));
    let mut pieces: Vec<(Basic, Basic)> = cases
        .into_iter()
        .map(|(value, condition, _)| (value, condition))
        .collect();
    pieces.extend(branches);
    crate::functions::elementary::piecewise::piecewise(&pieces)
}
