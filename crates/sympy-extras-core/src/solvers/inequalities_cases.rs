//! Port of `sympy_extras/solvers/inequalities_cases.py`: a formula in one real
//! unknown with `Max` or `Min` of it, solved case by case.
//!
//! `Max(u1, ..., uk)` is `ui` where `ui` is the first of the largest arguments:
//! `ui > uj` for the arguments before it and `ui >= uj` for those after it
//! (`Min` likewise with the smallest), and these cases cover the real line where
//! the arguments are defined, without overlapping. The formula is the
//! disjunction of `case & formula[Max -> ui]`, each disjunct solved by
//! [`crate::assumptions::solve::solve`] (rational ones by the cylindrical
//! decomposition, periodic ones over a period), and the solutions are their
//! union. The kernel reduction of [`super::transcendental`] splits such
//! functions likewise, but needs each region to be polynomial; here a region may
//! be rational (`x >= 1/x`) or periodic (`sin(x) >= cos(x)`).
//!
//! Each disjunct is equivalent to the formula on its case (the arguments are
//! defined wherever `Max` is, and the cases need nothing else), so the union is
//! exact; a disjunct which is not solved makes the whole refused (`None`).
//!
//! [`solve_by_constant_pieces`] solves a relation `f(x) op 0` whose side `f` has
//! the derivative zero (as a rational function of its atoms): `f` is constant on
//! each interval of its domain where it is continuous, which it is on the whole
//! of its domain when it is built from functions continuous where they are
//! defined (no `floor`, `sign`, `acot`, which jumps at 0 though defined there), so
//! the relation holds on a whole interval of the domain or nowhere on it, decided
//! at one rational point. `atan(x) + atan(1/x) > 0` is `x > 0`.

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use super::inequalities::{has_condition_set, solution_set, unsolved};
use super::inequalities_integers::approximate;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::function::xreplace_evaluated;
use crate::core::logic::{and_, truth};
use crate::core::relational::evaluate_relation;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{numer, Int, Rat};
use crate::sets::conditionset::condition_set;
use crate::sets::sets::{contains, contains_node, finite_set, interval_parts, reals, union};
use crate::simplify::nsimplify::{f64_to_rat, limit_denominator};

/// The most disjuncts solved (`_MAX_CASES`).
const MAX_CASES: usize = 16;

fn is_extremum(e: &Basic) -> bool {
    e.is_function(Function::Max) || e.is_function(Function::Min)
}

/// `_innermost`.
fn innermost(formula: &Basic, x: &Basic) -> Option<Basic> {
    let mut found: Vec<Basic> = formula.atoms(Some(&is_extremum));
    found.retain(|a| a.has(x));
    found.sort_by_cached_key(|a| a.to_string());
    found
        .iter()
        .find(|a| !found.iter().any(|o| o != *a && a.has(o)))
        .cloned()
}

/// `_cases`.
fn cases(atom: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let (strict, weak): (RelOp, RelOp) = if atom.is_function(Function::Max) {
        (RelOp::Gt, RelOp::Ge)
    } else {
        (RelOp::Lt, RelOp::Le)
    };
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for (i, u) in atom.args().iter().enumerate() {
        let mut conditions: Vec<Basic> = Vec::new();
        for (j, v) in atom.args().iter().enumerate() {
            if j != i {
                conditions.push(evaluate_relation(if j < i { strict } else { weak }, u, v)?);
            }
        }
        found.push((and_(&conditions), u.clone()));
    }
    Ok(found)
}

/// The formula as disjuncts without `Max` and `Min` of `x` (`_disjuncts`).
fn disjuncts(formula: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut pending: Vec<Basic> = vec![formula.clone()];
    let mut done: Vec<Basic> = Vec::new();
    while let Some(current) = pending.pop() {
        let Some(atom) = innermost(&current, x) else {
            done.push(current);
            continue;
        };
        for (condition, value) in cases(&atom)? {
            let there: Basic = xreplace_evaluated(&current, &HashMap::from([(atom.clone(), value)]))?;
            pending.push(and_(&[condition, there]));
        }
        if pending.len() + done.len() > MAX_CASES {
            return Ok(None);
        }
    }
    Ok(Some(done))
}

/// The real solutions of a formula in one unknown with `Max` or `Min` of it, case
/// by case; `None` without them, with parameters, or when a case is not solved.
/// `Max(x, 1/x) > 2` is `(0, 1/2) | (2, oo)`, `Min(sin(x), cos(x)) > 0` is
/// `Contains(Mod(x, 2*pi), Interval.open(0, pi/2))`
/// (`solve_by_cases_of_extrema`).
pub fn solve_by_cases_of_extrema(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !formula.free_symbols().iter().eq([x]) || innermost(formula, x).is_none() {
        return Ok(None);
    }
    let Some(found) = disjuncts(formula, x)? else {
        return Ok(None);
    };
    let mut pieces: Vec<Basic> = Vec::new();
    for d in &found {
        let Some(found) = solution_set(d, x, &reals())? else {
            return Ok(None);
        };
        if has_condition_set(&found) && !periodic(&found) {
            return Ok(None);
        }
        pieces.push(found);
    }
    joined(&union(&pieces)?, x).map(Some)
}

/// Whether every condition set of `s` is a periodic one, `Contains(Mod(x, T),
/// ...)` over the reals (`_periodic`).
fn periodic(s: &Basic) -> bool {
    match s.head() {
        Head::Union => s.args().iter().all(periodic),
        Head::ConditionSet => s.args()[1].preorder().iter().any(|n| n.is_function(Function::Mod)),
        _ => true,
    }
}

/// The period `T` and the set `S` of `ConditionSet(x, Contains(Mod(x, T), S),
/// Reals)`.
fn periodic_part(part: &Basic, x: &Basic) -> Option<(Basic, Basic)> {
    if !matches!(part.head(), Head::ConditionSet)
        || part.args()[0] != *x
        || !matches!(part.args()[2].head(), Head::Reals)
    {
        return None;
    }
    let condition: &Basic = &part.args()[1];
    if !matches!(condition.head(), Head::Contains) {
        return None;
    }
    let remainder: &Basic = &condition.args()[0];
    if !remainder.is_function(Function::Mod) || remainder.args()[0] != *x {
        return None;
    }
    Some((remainder.args()[1].clone(), condition.args()[1].clone()))
}

/// The periodic parts `ConditionSet(x, Contains(Mod(x, T), S), Reals)` of a union
/// with the same period `T` as one, their sets `S` joined (`_joined`).
fn joined(s: &Basic, x: &Basic) -> PolyResult<Basic> {
    if !matches!(s.head(), Head::Union) {
        return Ok(s.clone());
    }
    let mut by_period: Vec<(Basic, Vec<Basic>)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for part in s.args() {
        let Some((period, set)) = periodic_part(part, x) else {
            others.push(part.clone());
            continue;
        };
        match by_period.iter_mut().find(|(p, _)| *p == period) {
            Some((_, sets)) => sets.push(set),
            None => by_period.push((period, vec![set])),
        }
    }
    let mut pieces: Vec<Basic> = Vec::new();
    for (period, sets) in by_period {
        let remainder: Basic = Basic::new(Head::Function(Function::Mod), vec![x.clone(), period]);
        pieces.push(condition_set(x, &contains_node(&remainder, &union(&sets)?), &reals())?);
    }
    pieces.extend(others);
    union(&pieces)
}

/// Whether `e` is built from functions which are continuous on the set where
/// [`super::domainrule::defined_where`] says they are defined, by sums, products,
/// powers with a constant exponent or a positive constant base
/// (`_continuous_where_defined`).
fn continuous_where_defined(e: &Basic, x: &Basic) -> bool {
    if !e.has(x) || e == x {
        return true;
    }
    if e.is_pow() {
        let (base, exponent): (&Basic, &Basic) = (&e.args()[0], &e.args()[1]);
        if exponent.has(x) && (base.has(x) || !crate::core::expr::is_true(base, Predicate::positive)) {
            return false;
        }
    }
    // (not tan: its domain is no finite union of intervals)
    let composed: bool = e.is_add()
        || e.is_mul()
        || e.is_pow()
        || matches!(
            e.head(),
            Head::Function(
                Function::Exp
                    | Function::Log
                    | Function::Abs
                    | Function::Sin
                    | Function::Cos
                    | Function::Asin
                    | Function::Acos
                    | Function::Atan
                    | Function::Sinh
                    | Function::Cosh
                    | Function::Tanh
                    | Function::Asinh
                    | Function::Acosh
                    | Function::Atanh
            )
        );
    composed && e.args().iter().all(|a| continuous_where_defined(a, x))
}

/// A rational point inside an interval with constant ends (`_inside`).
fn inside(part: &Basic) -> PolyResult<Option<Basic>> {
    let (start, end, _, _) = interval_parts(part);
    let lower_infinite: bool = matches!(start.head(), Head::NegativeInfinity);
    let upper_infinite: bool = matches!(end.head(), Head::Infinity);
    let low: Option<f64> = if lower_infinite { None } else { approximate(&start) };
    let high: Option<f64> = if upper_infinite { None } else { approximate(&end) };
    if (low.is_none() && !lower_infinite) || (high.is_none() && !upper_infinite) {
        return Ok(None);
    }
    let truncated = |v: f64| -> PolyResult<Int> { Ok(numer(&f64_to_rat(v.trunc())?)) };
    let candidates: Vec<Basic> = match (low, high) {
        (None, None) => vec![Basic::zero()],
        (None, Some(high)) => vec![Basic::integer(truncated(high)? - Int::from(2))],
        (Some(low), None) => vec![Basic::integer(truncated(low)? + Int::from(2))],
        (Some(low), Some(high)) => {
            let middle: Rat = f64_to_rat((low + high) / 2.0)?;
            [2i64, 10, 1000, 1_000_000, 1_000_000_000_000]
                .iter()
                .map(|d| Basic::from_rational(limit_denominator(&middle, &Int::from(*d))))
                .collect()
        }
    };
    for c in candidates {
        if truth(&contains(part, &c)?) == Some(true) {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

/// `_sign_at`.
fn sign_at(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<Option<i32>> {
    let value: Basic = xreplace_evaluated(f, &HashMap::from([(x.clone(), point.clone())]))?;
    if value == Basic::zero() || crate::numeric::proved_zero_number(&value)? {
        return Ok(Some(0));
    }
    Ok(approximate(&value)
        .filter(|approximation| approximation.abs() >= 1e-25)
        .map(|approximation| if approximation > 0.0 { 1 } else { -1 }))
}

/// `_holds`.
fn holds(op: RelOp, sign: i32) -> bool {
    match op {
        RelOp::Lt => sign < 0,
        RelOp::Le => sign <= 0,
        RelOp::Gt => sign > 0,
        RelOp::Ge => sign >= 0,
        RelOp::Eq => sign == 0,
        RelOp::Ne => sign != 0,
    }
}

/// The real solutions of a relation `f op g` in one unknown when `f - g` is
/// constant on each interval of its domain (its derivative is zero as a rational
/// function, and its functions are continuous where they are defined); `None`
/// otherwise, or when the domain is not a finite union of intervals and points,
/// or a sign is not decided. `atan(x) + atan(1/x) > 0` is `(0, oo)`, `asin(x) +
/// acos(x) >= 1` is `[-1, 1]` (`solve_by_constant_pieces`).
pub fn solve_by_constant_pieces(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Head::Relational(op) = formula.head() else {
        return Ok(None);
    };
    if !formula.free_symbols().iter().eq([x]) {
        return Ok(None);
    }
    let f: Basic = crate::core::add::sub(&formula.args()[0], &formula.args()[1])?;
    if !f.has(x) || !continuous_where_defined(&f, x) {
        return Ok(None);
    }
    let domain: Basic = match domain_of_a_constant(&f, x) {
        Ok(Some(domain)) => domain,
        Ok(None) => return Ok(None),
        Err(e) if unsolved(&e) || matches!(e, PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let parts: Vec<Basic> = if matches!(domain.head(), Head::Union) {
        domain.args().to_vec()
    } else {
        vec![domain]
    };
    let mut kept: Vec<Basic> = Vec::new();
    for part in parts {
        match part.head() {
            Head::FiniteSet => {
                for p in part.args() {
                    let Some(sign) = sign_at(&f, x, p)? else {
                        return Ok(None);
                    };
                    if holds(*op, sign) {
                        kept.push(finite_set(std::slice::from_ref(p)));
                    }
                }
            }
            Head::Interval | Head::Reals => {
                let Some(point) = inside(&part)? else {
                    return Ok(None);
                };
                let Some(sign) = sign_at(&f, x, &point)? else {
                    return Ok(None);
                };
                if holds(*op, sign) {
                    kept.push(part);
                }
            }
            _ => return Ok(None),
        }
    }
    union(&kept).map(Some)
}

/// The set where `f` is defined, `None` when its derivative is not zero as a
/// rational function of its atoms.
fn domain_of_a_constant(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let slope: Basic = crate::polys::rationaltools::together(&crate::core::function::derivative(f, x)?, false, true)?;
    if crate::polys::polytools::cancel(&slope, &[])? != Basic::zero() {
        return Ok(None);
    }
    let defined: Vec<Basic> = super::domainrule::defined_where(f, &BTreeSet::from([x.clone()]))?;
    crate::assumptions::solve::solve(
        &[and_(&defined)],
        Some(std::slice::from_ref(x)),
        &[],
        Some(&reals()),
        false,
    )
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cases_of_a_maximum() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[(Predicate::real, true)]).0;
        let one: Basic = Basic::one();
        let largest: Basic = Basic::new(Head::Function(Function::Max), vec![x.clone(), one.clone()]);
        let found: Vec<(Basic, Basic)> = cases(&largest).unwrap();
        assert_eq!(
            found,
            vec![
                (evaluate_relation(RelOp::Ge, &x, &one).unwrap(), x.clone()),
                (evaluate_relation(RelOp::Gt, &one, &x).unwrap(), one)
            ]
        );
    }

    #[test]
    fn points_inside() {
        let interval = crate::sets::sets::interval_node(&Basic::zero(), &Basic::one(), true, true);
        assert_eq!(
            inside(&interval).unwrap(),
            Some(Basic::from_rational(crate::numbers::rat(1, 2)))
        );
    }
}
