//! Port of `sympy_extras/solvers/inequalities_integers.py`: the integers of a
//! solution set, bounded sets listed, unbounded ones as ranges.
//!
//! The solution set of an inequality over the integers is found over the reals
//! and met with the integers ([`crate::assumptions::solve`] writes
//! `Intersection(Integers, Interval.open(-sqrt(10), sqrt(10)))` for `x**2 <
//! 10`). Here such a set is written as Mathematica's `Reduce` writes it over
//! the integers: a bounded one as the finite set of its elements (`{-3, -2, -1,
//! 0, 1, 2, 3}`), an unbounded one as a range of integers with integer, closed
//! ends (`Intersection(Integers, Interval(3, oo))` for `2*x + 3 > 7`), the
//! counterpart of SymPy's `Range`.
//!
//! The least integer of an interval with a constant end `a` is found from a
//! reliable value of `a` ([`crate::numeric::reliable_complex`], which no
//! rounding error decides) and confirmed by the exact membership of the
//! integers next to it: an end which is an integer in disguise
//! (`log(8)/log(2)`) is decided by the membership, or left as it is.

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, RelOp};
use crate::core::logic::truth;
use crate::error::PolyResult;
use crate::numbers::{rat_floor, rat_from_int, Int, Rat};
use crate::sets::sets::{
    contains, empty_set, finite_set, intersection_node, interval_node, interval_parts, is_set, union,
};
use crate::simplify::nsimplify::f64_to_rat;

/// The most integers listed for a bounded set (`MAX_LISTED`).
pub const MAX_LISTED: i64 = 1000;

/// An integer range: its least and its greatest element, `None` for an
/// infinite side (`IntegerRange`).
pub type IntegerRange = (Option<Int>, Option<Int>);

fn integers() -> Basic {
    Basic::atom(Head::Integers)
}

/// The value of an integer (`Integer.p`).
fn integer_value(e: &Basic) -> Option<Int> {
    if e.is_integer_value() {
        e.as_rational().map(crate::numbers::numer)
    } else {
        None
    }
}

/// The exact membership of the integer `k` in `s`, `None` when it is not
/// decided (`_decided`).
fn decided(s: &Basic, k: &Int) -> PolyResult<Option<bool>> {
    Ok(truth(&contains(s, &Basic::integer(k.clone()))?))
}

/// A reliable approximation of a real constant, `None` when there is none (not
/// a real number, or no reliable value) (`_approximate`).
pub(super) fn approximate(e: &Basic) -> Option<f64> {
    if !e.free_symbols().is_empty() {
        return None;
    }
    let (real, imaginary) = crate::numeric::reliable_complex(e, 30, &[])?;
    (imaginary == 0.0 && real.is_finite()).then_some(real)
}

/// The least and the greatest integer of an interval with constant ends: `None`
/// for an infinite side; `None` altogether when an end is not a real constant,
/// or the membership of an integer next to it is not decided. An interval
/// without an integer gives a pair with the first element above the second
/// (`integer_bounds`).
pub fn integer_bounds(s: &Basic) -> PolyResult<Option<IntegerRange>> {
    let (start, end, _, _) = interval_parts(s);
    let one: Int = Int::ONE;
    let mut low: Option<Int> = None;
    let mut high: Option<Int> = None;
    if !matches!(start.head(), Head::NegativeInfinity) {
        let Some(value) = approximate(&start) else {
            return Ok(None);
        };
        // (the least integer of the interval is ceiling(start) or the next one)
        let mut candidate: Int = rat_floor(&f64_to_rat(value)?) - &one;
        let beyond: Rat = f64_to_rat(value + 2.0)?;
        loop {
            match decided(s, &candidate)? {
                None => return Ok(None),
                Some(true) => break,
                Some(false) => {}
            }
            if rat_from_int(&candidate) > beyond {
                // no integer at all near the start: the interval has none
                let below: Int = &candidate - &one;
                return Ok(Some((Some(candidate), Some(below))));
            }
            candidate += &one;
        }
        if decided(s, &(&candidate - &one))? != Some(false) {
            return Ok(None);
        }
        low = Some(candidate);
    }
    if !matches!(end.head(), Head::Infinity) {
        let Some(value) = approximate(&end) else {
            return Ok(None);
        };
        let mut candidate: Int = crate::numbers::rat_ceil(&f64_to_rat(value)?) + &one;
        let beyond: Rat = f64_to_rat(value - 2.0)?;
        loop {
            match decided(s, &candidate)? {
                None => return Ok(None),
                Some(true) => break,
                Some(false) => {}
            }
            if rat_from_int(&candidate) < beyond {
                let above: Int = &candidate + &one;
                return Ok(Some((Some(above), Some(candidate))));
            }
            candidate -= &one;
        }
        if decided(s, &(&candidate + &one))? != Some(false) {
            return Ok(None);
        }
        high = Some(candidate);
    }
    Ok(Some((low, high)))
}

/// Whether a range has no element.
fn is_void(r: &IntegerRange) -> bool {
    matches!(r, (Some(low), Some(high)) if low > high)
}

/// `_ranges_of`.
fn ranges_of(s: &Basic) -> PolyResult<Option<Vec<IntegerRange>>> {
    match s.head() {
        Head::EmptySet => Ok(Some(Vec::new())),
        Head::Integers => Ok(Some(vec![(None, None)])),
        Head::FiniteSet => Ok(s
            .args()
            .iter()
            .map(|e| integer_value(e).map(|p| (Some(p.clone()), Some(p))))
            .collect()),
        Head::Union => {
            let mut collected: Vec<IntegerRange> = Vec::new();
            for part in s.args() {
                let Some(ranges) = ranges_of(part)? else {
                    return Ok(None);
                };
                collected.extend(ranges);
            }
            Ok(Some(collected))
        }
        Head::Intersection => {
            let is_interval = |a: &Basic| matches!(a.head(), Head::Interval | Head::Reals);
            let intervals: Vec<&Basic> = s.args().iter().filter(|a| is_interval(a)).collect();
            let [only] = intervals.as_slice() else {
                return Ok(None);
            };
            if !s
                .args()
                .iter()
                .all(|a| is_interval(a) || matches!(a.head(), Head::Integers))
            {
                return Ok(None);
            }
            Ok(integer_bounds(only)?.map(|bounds| if is_void(&bounds) { Vec::new() } else { vec![bounds] }))
        }
        Head::Complement => {
            let (whole, removed) = (&s.args()[0], &s.args()[1]);
            if !matches!(removed.head(), Head::FiniteSet) {
                return Ok(None);
            }
            let Some(mut ranges) = ranges_of(whole)? else {
                return Ok(None);
            };
            for e in removed.args() {
                match integer_value(e) {
                    Some(k) => ranges = without(&ranges, &k),
                    None if crate::core::expr::is_false(e, Predicate::integer) => {}
                    None => return Ok(None),
                }
            }
            Ok(Some(ranges))
        }
        _ => Ok(None),
    }
}

/// The ranges without the integer `k` (`_without`).
fn without(ranges: &[IntegerRange], k: &Int) -> Vec<IntegerRange> {
    let mut kept: Vec<IntegerRange> = Vec::new();
    let (before, after): (Int, Int) = (k - Int::ONE, k + Int::ONE);
    for (low, high) in ranges {
        let holds: bool = low.as_ref().map_or(true, |l| l <= k) && high.as_ref().map_or(true, |h| k <= h);
        if !holds {
            kept.push((low.clone(), high.clone()));
            continue;
        }
        if low.as_ref().map_or(true, |l| *l <= before) {
            kept.push((low.clone(), Some(before.clone())));
        }
        if high.as_ref().map_or(true, |h| after <= *h) {
            kept.push((Some(after.clone()), high.clone()));
        }
    }
    kept
}

/// The ranges sorted, the overlapping and adjacent ones joined (`_merged`).
fn merged(ranges: &[IntegerRange]) -> Vec<IntegerRange> {
    let mut sorted: Vec<IntegerRange> = ranges.to_vec();
    // (None, an infinite lower side, comes first)
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut joined: Vec<IntegerRange> = Vec::new();
    for (low, high) in sorted {
        if let Some((_, last_high)) = joined.last_mut() {
            let touches: bool = match (last_high.as_ref(), low.as_ref()) {
                (Some(last), Some(l)) => *l <= last + Int::ONE,
                _ => true,
            };
            if touches {
                *last_high = match (last_high.take(), high) {
                    (Some(last), Some(h)) => Some(last.max(h)),
                    _ => None,
                };
                continue;
            }
        }
        joined.push((low, high));
    }
    joined
}

/// A set of integers as disjoint ranges `(least, greatest)` in increasing
/// order, `None` for an infinite side: the sets which
/// [`crate::assumptions::solve::solve`] returns over the integers (finite sets,
/// `Integers` met with intervals with constant ends, their unions, `Complement`
/// of finitely many integers). `None` for another set, or when an end is not
/// decided (`integer_ranges`).
pub fn integer_ranges(s: &Basic) -> PolyResult<Option<Vec<IntegerRange>>> {
    Ok(ranges_of(s)?.map(|mut ranges| {
        ranges.retain(|r| !is_void(r));
        merged(&ranges)
    }))
}

/// The set of the integers of a range: listed when bounded (and at most
/// [`MAX_LISTED`]), otherwise `Integers` met with a closed interval with integer
/// ends (`range_set`).
pub fn range_set(r: &IntegerRange) -> Basic {
    let (low, high) = r;
    if let (Some(low), Some(high)) = (low, high) {
        if high < low {
            return empty_set();
        }
        if high - low < Int::from(MAX_LISTED) {
            let mut listed: Vec<Basic> = Vec::new();
            let mut k: Int = low.clone();
            while k <= *high {
                listed.push(Basic::integer(k.clone()));
                k += Int::ONE;
            }
            return finite_set(&listed);
        }
    }
    if low.is_none() && high.is_none() {
        return integers();
    }
    let start: Basic = low.clone().map_or_else(Basic::negative_oo, Basic::integer);
    let end: Basic = high.clone().map_or_else(Basic::oo, Basic::integer);
    intersection_node(vec![integers(), interval_node(&start, &end, false, false)])
}

/// `s` with each part which is a set of integers with constant bounds written
/// as its elements when it is bounded (at most [`MAX_LISTED`] of them) and as a
/// range with closed integer ends when it is not; the other parts, and the
/// parts whose ends are not decided, are kept as they are (`integer_points`).
pub fn integer_points(s: &Basic) -> PolyResult<Basic> {
    if matches!(s.head(), Head::Union) {
        if !s.args().iter().all(is_set) {
            return Ok(s.clone());
        }
        let parts: Vec<Basic> = s.args().iter().map(integer_points).collect::<PolyResult<_>>()?;
        return union(&parts);
    }
    if !matches!(s.head(), Head::Intersection | Head::Complement) {
        return Ok(s.clone());
    }
    match integer_ranges(s)? {
        None => Ok(s.clone()),
        Some(ranges) => union(&ranges.iter().map(range_set).collect::<Vec<Basic>>()),
    }
}

/// `_tightened_relation`.
fn tightened_relation(relation: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::core::add::{add, sub};
    use crate::core::expr::{as_coefficients_dict, polynomial_like, terms_of, PolynomialKind};
    use crate::core::relational::evaluate_relation;
    let Head::Relational(op) = relation.head() else {
        return Ok(None);
    };
    let d: Basic = crate::core::function::expand_default(&sub(&relation.args()[0], &relation.args()[1])?)?;
    if !d.free_symbols().iter().all(|s| unknowns.contains(s))
        || polynomial_like(&d, unknowns, PolynomialKind::Polynomial) != Some(true)
    {
        return Ok(None);
    }
    if !as_coefficients_dict(&d)?
        .iter()
        .all(|(_, c)| matches!(c.head(), Head::Rational { .. }))
    {
        return Ok(None);
    }
    let (_, p) = crate::core::exprtools::as_content_primitive(&d, false, true)?;
    // (as_independent of several symbols: the terms free of all of them, and the others)
    let (dependent, independent): (Vec<Basic>, Vec<Basic>) = terms_of(&p)
        .into_iter()
        .partition(|t| unknowns.iter().any(|u| t.has(u)));
    let (c, q): (Basic, Basic) = (add(&independent)?, add(&dependent)?);
    let (op, bound): (RelOp, Basic) = match op {
        RelOp::Gt => (RelOp::Ge, sub(&Basic::one(), &c)?),
        RelOp::Lt => (RelOp::Le, sub(&Basic::int(-1), &c)?),
        other => (*other, crate::core::mul::neg(&c)?),
    };
    evaluate_relation(op, &q, &bound).map(Some)
}

/// The formula with its strict polynomial relations made non-strict, true at the
/// same integer points: a polynomial `p` with integer coefficients is an integer
/// at an integer point, so `p > 0` is `p >= 1` there (rational coefficients are
/// cleared first, by the content of `p`). Over the reals the new formula may
/// describe a bounded set where the old one did not: `x > 0, y > 0, x*y < 6` is
/// unbounded, `x >= 1, y >= 1, x*y <= 5` is not. `None` when a relation is not
/// polynomial with rational coefficients in the unknowns
/// (`tightened_over_integers`).
pub fn tightened_over_integers(formula: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Basic>> {
    if !formula.free_symbols().iter().all(|s| unknowns.contains(s)) {
        return Ok(None);
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in formula.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(_)))) {
        let Some(new) = tightened_relation(&atom, unknowns)? else {
            return Ok(None);
        };
        rule.insert(atom, new);
    }
    crate::core::function::xreplace_evaluated(formula, &rule).map(Some)
}

/// The integer solutions of a formula in polynomial relations with rational
/// coefficients: [`crate::assumptions::solve::solve`] over the integers of the
/// formula [`tightened_over_integers`], whose real solutions may be bounded where
/// those of the formula are not (bounded sets of integer points are listed), and
/// [`integer_points`] of the answer in one unknown. `None` when the formula is not
/// of that kind (`solve_over_integers`).
pub fn solve_over_integers(formula: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Basic>> {
    let Some(tight) = tightened_over_integers(formula, unknowns)? else {
        return Ok(None);
    };
    let found: Basic = crate::assumptions::solve::solve(&[tight], Some(unknowns), &[], Some(&integers()), false)?;
    if unknowns.len() == 1 {
        integer_points(&found).map(Some)
    } else {
        Ok(Some(found))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(low: Option<i64>, high: Option<i64>) -> IntegerRange {
        (low.map(Int::from), high.map(Int::from))
    }

    #[test]
    fn ranges_are_cut_and_joined() {
        assert_eq!(
            without(&[range(None, Some(5))], &Int::from(3)),
            vec![range(None, Some(2)), range(Some(4), Some(5))]
        );
        assert_eq!(without(&[range(Some(3), Some(3))], &Int::from(3)), vec![]);
        assert_eq!(
            merged(&[
                range(Some(3), Some(10)),
                range(Some(1), Some(1)),
                range(Some(2), Some(2))
            ]),
            vec![range(Some(1), Some(10))]
        );
        assert_eq!(
            merged(&[range(Some(4), None), range(None, Some(1))]),
            vec![range(None, Some(1)), range(Some(4), None)]
        );
    }

    #[test]
    fn bounded_ranges_are_listed() {
        assert_eq!(
            range_set(&range(Some(4), Some(5))),
            finite_set(&[Basic::int(4), Basic::int(5)])
        );
        assert_eq!(range_set(&range(Some(4), Some(2))), empty_set());
        assert_eq!(range_set(&range(None, None)), integers());
    }
}
