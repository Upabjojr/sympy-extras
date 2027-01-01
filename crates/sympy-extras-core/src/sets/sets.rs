//! Port of `sympy_extras/sets/sets.py`: the sets of the core as nodes
//! ([`Head::EmptySet`], [`Head::UniversalSet`], [`Head::Reals`],
//! [`Head::Interval`], [`Head::FiniteSet`], [`Head::Union`],
//! [`Head::Intersection`], [`Head::Complement`], [`Head::ProductSet`],
//! [`Head::PointSet`], and the boolean [`Head::Contains`]), their methods
//! (membership, complements, subsets, emptiness, finiteness, infimum and
//! supremum, the condition of membership) and the evaluating functions
//! ([`interval`], [`finite_set`], [`union`], [`intersection`],
//! [`complement`], [`contains`], [`product_set`], [`point_set`]), with the
//! rules of SymPy's handlers.

use crate::core::add::sub;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::evalf::{numeric_value, parts};
use crate::core::expr::{is, is_comparable, is_expr, is_true};
use crate::core::logic::{and_, boolean, false_, not_, or_, true_, truth};
use crate::core::relational::{eq, ge, le, lt, rel};
use crate::core::sorting::{ordered, sort_key, total_key, CompareKey, SortKey};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::elementary::miscellaneous::{max_, min_};

/// A fuzzy truth value.
pub type Truth = Option<bool>;

/// `fuzzy_and`.
pub fn fuzzy_and(values: impl IntoIterator<Item = Truth>) -> Truth {
    let mut rv: Truth = Some(true);
    for v in values {
        match v {
            None => {
                if rv == Some(true) {
                    rv = None;
                }
            }
            Some(false) => return Some(false),
            Some(true) => {}
        }
    }
    rv
}

/// `fuzzy_not`.
pub fn fuzzy_not(v: Truth) -> Truth {
    v.map(|b| !b)
}

/// `fuzzy_or`.
pub fn fuzzy_or(values: impl IntoIterator<Item = Truth>) -> Truth {
    fuzzy_not(fuzzy_and(values.into_iter().map(fuzzy_not)))
}

/// The seconds given to prove that a difference of two ends is zero
/// (`_numeric._PROOF_SECONDS`).
pub(crate) const PROOF_SECONDS: f64 = 2.0;

/// The order of two ends of intervals, by the core, then, for two numbers, by
/// the reliable value of the difference when it is the same at two
/// precisions, and equal when it is proved zero (its minimal polynomial) or is
/// 0 at every precision; `None` when it is not decided (a hidden zero which is
/// not proved) (`_order_of_ends`).
fn order_of_ends(a: &Basic, b: &Basic) -> PolyResult<Option<std::cmp::Ordering>> {
    use std::cmp::Ordering;
    if a == b {
        return Ok(Some(Ordering::Equal));
    }
    let (below, above) = (fuzzy_bool(&lt(a, b)?), fuzzy_bool(&crate::core::relational::gt(a, b)?));
    if below == Some(true) {
        return Ok(Some(Ordering::Less));
    }
    if above == Some(true) {
        return Ok(Some(Ordering::Greater));
    }
    if below == Some(false) && above == Some(false) {
        return Ok(Some(Ordering::Equal)); // (0.5 and 1/2, which are not == as written)
    }
    let difference: Basic = sub(a, b)?;
    if !a.free_symbols().is_empty()
        || !b.free_symbols().is_empty()
        || is_true(a, Predicate::infinite)
        || is_true(b, Predicate::infinite)
    {
        return Ok(if is_true(&difference, Predicate::zero) {
            Some(Ordering::Equal)
        } else {
            None
        });
    }
    // (a difference which is zero without being written 0 has a value which is a rounding error, taken for its sign:
    // (1 + sqrt(2))**2 was below 3 + 2*sqrt(2), so Interval.open((1 + sqrt(2))**2, 10) swallowed the closed end of
    // Interval(3 + 2*sqrt(2), 9), sympy/sympy#32183 TA5; a sign is taken from a value which is the same at two
    // precisions, well above the noise, a zero from a proof, or from a value which is 0 at every precision)
    let nonzero: bool = crate::core::expr::nonzero_at_a_point(&difference)?;
    if !nonzero
        && crate::timeout::attempt_within(Some(PROOF_SECONDS), || crate::numeric::proved_zero_number(&difference))?
            == Some(true)
    {
        return Ok(Some(Ordering::Equal));
    }
    let Some(value) = crate::numeric::reliable_value(&difference, 20, &[]) else {
        return Ok(None);
    };
    let (real, imaginary) = crate::core::evalf::parts(&value);
    if !imaginary.repr().significand().is_zero() {
        return Ok(None);
    }
    let order: Ordering = real.cmp(&crate::core::evalf::Real::ZERO);
    Ok(if order != Ordering::Equal && !nonzero {
        None
    } else {
        Some(order)
    })
}

/// `_fuzzy_bool` of a condition.
fn fuzzy_bool(b: &Basic) -> Truth {
    truth(b)
}

// ---------------------------------------------------------------------
// the nodes

pub fn empty_set() -> Basic {
    Basic::atom(Head::EmptySet)
}

pub fn universal_set() -> Basic {
    Basic::atom(Head::UniversalSet)
}

pub fn reals() -> Basic {
    Basic::atom(Head::Reals)
}

/// Whether the node is a set.
pub fn is_set(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::EmptySet
            | Head::UniversalSet
            | Head::Reals
            | Head::Interval
            | Head::FiniteSet
            | Head::Union
            | Head::Intersection
            | Head::Complement
            | Head::ProductSet
            | Head::PointSet
            | Head::ConditionSet
            | Head::SetOfSets
            | Head::PowerSet
            | Head::Naturals
            | Head::Naturals0
            | Head::Integers
            | Head::Rationals
            | Head::Complexes
            | Head::ImageSet
    )
}

/// The unevaluated `Interval(start, end, left_open, right_open)`.
pub fn interval_node(start: &Basic, end: &Basic, left_open: bool, right_open: bool) -> Basic {
    Basic::new(
        Head::Interval,
        vec![start.clone(), end.clone(), boolean(left_open), boolean(right_open)],
    )
}

/// `Interval(-oo, oo, True, True)`, equal to `Reals`.
pub fn whole_line() -> Basic {
    interval_node(&Basic::negative_oo(), &Basic::oo(), true, true)
}

/// Whether an interval is the whole line (`_is_whole_line`).
pub fn is_whole_line(e: &Basic) -> bool {
    matches!(e.head(), Head::Interval)
        && matches!(e.args()[0].head(), Head::NegativeInfinity)
        && matches!(e.args()[1].head(), Head::Infinity)
        && truth(&e.args()[2]) == Some(true)
        && truth(&e.args()[3]) == Some(true)
}

/// Whether the node is an interval (`Reals` is one).
pub(crate) fn is_interval(e: &Basic) -> bool {
    matches!(e.head(), Head::Interval | Head::Reals)
}

/// `(start, end, left_open, right_open)` of an interval (or of `Reals`).
pub fn interval_parts(e: &Basic) -> (Basic, Basic, bool, bool) {
    if matches!(e.head(), Head::Reals) {
        return (Basic::negative_oo(), Basic::oo(), true, true);
    }
    let a = e.args();
    (
        a[0].clone(),
        a[1].clone(),
        truth(&a[2]) == Some(true),
        truth(&a[3]) == Some(true),
    )
}

fn finite_node(elements: Vec<Basic>) -> Basic {
    Basic::new(Head::FiniteSet, elements)
}

fn dedupe(items: Vec<Basic>) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    for i in items {
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// The order of the sets of a union (`Set._infimum_key`): the infimum as a
/// float, `oo` when it is not a comparable number, the canonical key
/// breaking ties.
#[derive(Debug, Clone, PartialEq, PartialOrd)]
struct InfimumKey(f64, (SortKey, CompareKey));

fn infimum_key(s: &Basic) -> InfimumKey {
    let mut value: f64 = f64::INFINITY;
    if is_set(s) {
        let infimum: Basic = inf(s).unwrap_or_else(|_| Basic::oo());
        match infimum.head() {
            Head::Infinity => value = f64::INFINITY,
            Head::NegativeInfinity => value = f64::NEG_INFINITY,
            _ if is_comparable(&infimum) => {
                if let Some(v) = numeric_value(&infimum, 53) {
                    value = parts(&v).0.to_f64().value();
                }
            }
            _ => {}
        }
    }
    InfimumKey(value, total_key(s))
}

fn sorted_sets(sets: Vec<Basic>) -> Vec<Basic> {
    let mut keyed: Vec<(InfimumKey, Basic)> = sets.into_iter().map(|s| (infimum_key(&s), s)).collect();
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    keyed.into_iter().map(|(_, s)| s).collect()
}

/// The unevaluated `Union(*sets)`: deduplicated, in the order of the
/// infima.
pub fn union_node(sets: Vec<Basic>) -> Basic {
    Basic::new(Head::Union, sorted_sets(dedupe(sets)))
}

/// The unevaluated `Intersection(*sets)`.
pub fn intersection_node(sets: Vec<Basic>) -> Basic {
    Basic::new(Head::Intersection, sorted_sets(dedupe(sets)))
}

pub fn complement_node(a: &Basic, b: &Basic) -> Basic {
    Basic::new(Head::Complement, vec![a.clone(), b.clone()])
}

pub fn contains_node(x: &Basic, s: &Basic) -> Basic {
    Basic::new(Head::Contains, vec![x.clone(), s.clone()])
}

/// The sets among the arguments (`sets`).
fn sets_of(s: &Basic) -> Vec<Basic> {
    s.args().iter().filter(|a| is_set(a)).cloned().collect()
}

// ---------------------------------------------------------------------
// the methods

/// Whether `x` is an element: `true`, `false`, a condition or an
/// unevaluated `Contains` (`Set.contains`).
pub fn contains(s: &Basic, x: &Basic) -> PolyResult<Basic> {
    if is_set(x) {
        return Ok(contains_set_rule(s, x)?.unwrap_or_else(|| contains_node(x, s)));
    }
    if matches!(x.head(), Head::Tuple) {
        return Ok(contains_point_rule(s, x)?.unwrap_or_else(|| contains_node(x, s)));
    }
    match contains_rule(s, x)? {
        Some(c) => Ok(c),
        None => Ok(contains_node(x, s)),
    }
}

fn contains_true(s: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(truth(&contains(s, x)?) == Some(true))
}

/// Whether the expression may stand for a tuple (a point): a symbol or an
/// undefined function applied (SymPy's `Eq` of a tuple and one of these is
/// undecided, of a tuple and another expression false), unless its
/// assumptions make it a number (`Symbol('t', real=True)`, which SymPy leaves
/// undecided too) (`_may_be_a_tuple`).
pub fn may_be_a_tuple(e: &Basic) -> bool {
    (e.is_symbol() || matches!(e.head(), Head::Undefined(_)))
        && !is_true(e, Predicate::complex)
        && !is_true(e, Predicate::extended_real)
}

/// `_contains`: `None` when there is no rule.
fn contains_rule(s: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(match s.head() {
        Head::EmptySet => Some(false_()),
        Head::UniversalSet => Some(true_()),
        Head::Interval | Head::Reals => {
            if matches!(x.head(), Head::NaN) || crate::core::expr::is_false(x, Predicate::real) || x.has(&Basic::zoo())
            {
                return Ok(Some(false_()));
            }
            if is_interval(s) && is_whole_line(&canonical_interval(s)) {
                if let Some(v) = is(x, Predicate::real) {
                    return Ok(Some(boolean(v)));
                }
            }
            let found: Basic = as_relational(s, x)?;
            let (start, end, lo, ro) = interval_parts(s);
            if truth(&found).is_some() || [x, &start, &end].iter().any(|e| !e.free_symbols().is_empty()) {
                return Ok(Some(found));
            }
            // (numbers which the core does not compare: by their values, a hidden zero proved; 3 + 2*sqrt(2) was left
            // undecided in Interval.Ropen(0, (1 + sqrt(2))**2), sympy/sympy#32183 TA5)
            let (Some(after_start), Some(before_end)) = (order_of_ends(&start, x)?, order_of_ends(x, &end)?) else {
                return Ok(Some(found));
            };
            let inside: bool = (after_start.is_lt() || (after_start.is_eq() && !lo))
                && (before_end.is_lt() || (before_end.is_eq() && !ro));
            Some(boolean(inside))
        }
        Head::FiniteSet => {
            if s.args().contains(x) {
                return Ok(Some(true_()));
            }
            let mut terms: Vec<Basic> = Vec::new();
            for e in s.args() {
                terms.push(eq(e, x)?);
            }
            Some(or_(&terms))
        }
        Head::Union => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                terms.push(contains(&t, x)?);
            }
            Some(or_(&terms))
        }
        Head::Intersection => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                terms.push(contains(&t, x)?);
            }
            Some(and_(&terms))
        }
        Head::Complement => {
            let (a, b) = (&s.args()[0], &s.args()[1]);
            Some(and_(&[contains(a, x)?, not_(&contains(b, x)?)]))
        }
        Head::ProductSet => {
            // the elements are tuples: an expression is not one, but a symbol
            // may stand for one ([`may_be_a_tuple`])
            if may_be_a_tuple(x) {
                None
            } else {
                Some(false_())
            }
        }
        Head::PointSet => {
            // SymPy's Eq of a tuple and an expression is false, and undecided for a symbol or an undefined function,
            // which may stand for a tuple (the bug: x was no element of {(1, 2), (3, 4)}, and {x} no element of its
            // power set; SymPy leaves both undecided)
            if may_be_a_tuple(x) {
                None
            } else {
                Some(false_())
            }
        }
        Head::ConditionSet => super::conditionset::condition_set_contains(s, x)?,
        // the elements are sets: SymPy's Eq of a set and an expression is false
        Head::SetOfSets => Some(false_()),
        // an expression is not a set
        Head::PowerSet => None,
        _ if super::fancysets::is_named_set(s) => super::fancysets::named_contains(s, x)?,
        Head::ImageSet => super::fancysets::image_set_contains(s, x)?,
        // Set._contains: the Python raises it too
        _ => return Err(PolyError::NotImplemented(format!("{}._contains", s.class_name()))),
    })
}

/// Whether the set `x` is an element (`_contains_set`), `None` when it is
/// not decided; the sets of numbers and of points have no set as an
/// element.
fn contains_set_rule(s: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(match s.head() {
        Head::EmptySet => Some(false_()),
        Head::UniversalSet => Some(true_()),
        Head::Interval | Head::Reals | Head::FiniteSet | Head::ProductSet | Head::PointSet => Some(false_()),
        // a set is not a number; the images are expressions or tuples
        _ if super::fancysets::is_named_set(s) || matches!(s.head(), Head::ImageSet) => Some(false_()),
        Head::Union => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                terms.push(contains(&t, x)?);
            }
            Some(or_(&terms))
        }
        Head::Intersection => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                terms.push(contains(&t, x)?);
            }
            Some(and_(&terms))
        }
        Head::Complement => {
            let (a, b) = (&s.args()[0], &s.args()[1]);
            Some(and_(&[contains(a, x)?, not_(&contains(b, x)?)]))
        }
        Head::SetOfSets => {
            // FiniteSet._contains: the equations of sets decided by inclusion
            if s.args().contains(x) {
                return Ok(Some(true_()));
            }
            let mut found: Vec<Truth> = Vec::new();
            for e in s.args() {
                found.push(set_equal(e, x)?);
            }
            if found.contains(&Some(true)) {
                Some(true_())
            } else if found.iter().all(|f| *f == Some(false)) {
                Some(false_())
            } else {
                None
            }
        }
        Head::PowerSet => is_subset(x, &s.args()[0])?.map(boolean),
        _ => None,
    })
}

/// Whether the tuple `x` is an element (`_contains_point`, SymPy's `_contains`
/// of a `Tuple`), `None` when it is not decided; the sets of numbers and of
/// sets have no tuple as an element.
fn contains_point_rule(s: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(match s.head() {
        Head::EmptySet => Some(false_()),
        Head::UniversalSet => Some(true_()),
        // a tuple is not a number, nor a set
        Head::Interval | Head::Reals | Head::SetOfSets | Head::PowerSet => Some(false_()),
        _ if super::fancysets::is_named_set(s) => Some(false_()),
        // SymPy's Eq of an expression and a tuple: false, undecided for an
        // element which may stand for a tuple (a symbol)
        Head::FiniteSet => {
            if s.args().iter().any(may_be_a_tuple) {
                None
            } else {
                Some(false_())
            }
        }
        Head::Union | Head::Intersection => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                terms.push(contains(&t, x)?);
            }
            Some(if matches!(s.head(), Head::Union) {
                or_(&terms)
            } else {
                and_(&terms)
            })
        }
        Head::Complement => {
            let (a, b) = (&s.args()[0], &s.args()[1]);
            Some(and_(&[contains(a, x)?, not_(&contains(b, x)?)]))
        }
        // PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet._contains
        Head::ProductSet => {
            if x.args().len() != s.args().len() {
                return Ok(Some(false_()));
            }
            let mut terms: Vec<Basic> = Vec::new();
            for (factor, c) in s.args().iter().zip(x.args()) {
                terms.push(contains(factor, c)?);
            }
            Some(and_(&terms))
        }
        // PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._contains (the equations of tuples, coordinate by coordinate)
        Head::PointSet => {
            if s.args().contains(x) {
                return Ok(Some(true_()));
            }
            let mut found: Vec<Option<Basic>> = Vec::new();
            for p in s.args() {
                found.push(points_equal(p, x)?);
            }
            if found.contains(&Some(true_())) {
                return Ok(Some(true_()));
            }
            let conditions: Option<Vec<Basic>> = found.into_iter().collect();
            conditions.map(|c| or_(&c))
        }
        Head::ConditionSet => super::conditionset::condition_set_contains_point(s, x)?,
        Head::ImageSet => super::fancysets::image_set_contains_point(s, x)?,
        _ => None,
    })
}

/// SymPy's `Eq` of two elements of sets (expressions, tuples, sets): a
/// condition, `None` when it is not decided (a tuple and a symbol, which may
/// stand for one) (`_elements_equal`).
fn elements_equal(u: &Basic, v: &Basic) -> PolyResult<Option<Basic>> {
    if u == v {
        return Ok(Some(true_()));
    }
    let tuple = |e: &Basic| matches!(e.head(), Head::Tuple);
    if tuple(u) && tuple(v) {
        return points_equal(u, v);
    }
    if is_set(u) && is_set(v) {
        return Ok(set_equal(u, v)?.map(boolean));
    }
    if is_expr(u) && is_expr(v) {
        return eq(u, v).map(Some);
    }
    if (is_expr(u) && tuple(v) && may_be_a_tuple(u)) || (tuple(u) && is_expr(v) && may_be_a_tuple(v)) {
        return Ok(None);
    }
    // (a set and an expression or a tuple: SymPy's Eq is false)
    Ok(Some(false_()))
}

/// SymPy's `Eq` of two tuples: false for tuples of different lengths, the
/// equations of the coordinates otherwise (`_points_equal`).
fn points_equal(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    if a.args().len() != b.args().len() {
        return Ok(Some(false_()));
    }
    let mut parts_: Vec<Basic> = Vec::new();
    let mut undecided: bool = false;
    for (u, v) in a.args().iter().zip(b.args()) {
        match elements_equal(u, v)? {
            Some(e) if truth(&e) == Some(false) => return Ok(Some(false_())),
            Some(e) => parts_.push(e),
            None => undecided = true,
        }
    }
    Ok(if undecided { None } else { Some(and_(&parts_)) })
}

/// Whether two sets are equal (each a subset of the other).
fn set_equal(a: &Basic, b: &Basic) -> PolyResult<Truth> {
    if a == b {
        return Ok(Some(true));
    }
    Ok(fuzzy_and([is_subset(a, b)?, is_subset(b, a)?]))
}

fn canonical_interval(s: &Basic) -> Basic {
    if matches!(s.head(), Head::Reals) {
        whole_line()
    } else {
        s.clone()
    }
}

/// The condition that `x` is an element (`as_relational`).
pub fn as_relational(s: &Basic, x: &Basic) -> PolyResult<Basic> {
    Ok(match s.head() {
        Head::EmptySet => false_(),
        Head::UniversalSet => true_(),
        Head::Interval | Head::Reals => {
            let (start, end, lo, ro) = interval_parts(s);
            let right: Basic = if ro { lt(x, &end)? } else { le(x, &end)? };
            let left: Basic = if lo { lt(&start, x)? } else { le(&start, x)? };
            and_(&[left, right])
        }
        Head::FiniteSet => {
            let terms: Vec<Basic> = s
                .args()
                .iter()
                .map(|e| rel(crate::core::basic::RelOp::Eq, x, e))
                .collect();
            or_(&terms)
        }
        Head::Union => {
            let parts_: Vec<Basic> = sets_of(s);
            if parts_.len() == 2 && parts_.iter().all(is_interval) {
                let (a, b) = (&parts_[0], &parts_[1]);
                let (a_start, a_end, a_lo, a_ro) = interval_parts(a);
                let (b_start, b_end, b_lo, b_ro) = interval_parts(b);
                // (only for two intervals known not to be empty: (0, x) | (x, 2) is (0, 3) at x = 3; SymPy asks for
                // the common end only, sympy/sympy#31288 A5)
                if a_end == b_start && a_ro && b_lo && is_empty(a)? == Some(false) && is_empty(b)? == Some(false) {
                    let mincond: Basic = if a_lo {
                        crate::core::relational::gt(x, &a_start)?
                    } else {
                        ge(x, &a_start)?
                    };
                    let maxcond: Basic = if b_ro { lt(x, &b_end)? } else { le(x, &b_end)? };
                    return Ok(and_(&[rel(crate::core::basic::RelOp::Ne, x, &a_end), mincond, maxcond]));
                }
            }
            let mut terms: Vec<Basic> = Vec::new();
            for t in parts_ {
                terms.push(as_relational(&t, x)?);
            }
            or_(&terms)
        }
        Head::Intersection => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                terms.push(as_relational(&t, x)?);
            }
            and_(&terms)
        }
        Head::Complement => and_(&[as_relational(&s.args()[0], x)?, not_(&as_relational(&s.args()[1], x)?)]),
        Head::ConditionSet => super::conditionset::condition_set_as_relational(s, x)?,
        // (they raised NotImplementedError, and so did the relations of the unions and intersections with them,
        // sympy/sympy#32183 TF9)
        Head::Naturals | Head::Naturals0 | Head::Integers => {
            super::fancysets::integer_relation(x, &super::fancysets::named_inf(s)?)?
        }
        Head::ImageSet => super::fancysets::image_set_as_relational(s, x)?,
        // Set.as_relational: the Python raises it too
        _ => return Err(PolyError::NotImplemented(format!("{}.as_relational", s.class_name()))),
    })
}

/// The infimum (`inf`).
pub fn inf(s: &Basic) -> PolyResult<Basic> {
    match s.head() {
        Head::Interval | Head::Reals => Ok(interval_parts(s).0),
        Head::FiniteSet => min_(s.args()),
        Head::Union => union_bound(s, true),
        _ if super::fancysets::is_named_set(s) => super::fancysets::named_inf(s),
        _ => Err(PolyError::NotImplemented(format!("({})._inf", s))),
    }
}

/// The supremum (`sup`).
pub fn sup(s: &Basic) -> PolyResult<Basic> {
    match s.head() {
        Head::Interval | Head::Reals => Ok(interval_parts(s).1),
        Head::FiniteSet => max_(s.args()),
        Head::Union => union_bound(s, false),
        _ if super::fancysets::is_named_set(s) => super::fancysets::named_sup(s),
        _ => Err(PolyError::NotImplemented(format!("({})._sup", s))),
    }
}

// PORTED FROM SYMPY: sympy/sets/sets.py:Union._inf, Union._sup (members which may be empty: not SymPy's)
/// The infimum (`lowest`) or the supremum of a union: the least infimum, or
/// the greatest supremum, of the members which are not empty. An interval
/// which may be empty (symbolic ends) counts only where it is not:
/// `Piecewise((its bound, start <= end), (oo, True))` for the infimum (`-oo`
/// for the supremum, the bounds of the empty set), folded when there are at
/// most two such members; without a case when its other end lies within a
/// member known not to be empty (an empty `[x, y]` has `y < x`: `[0, a] | [0,
/// 3]` has the supremum `Max(3, a)` for every real `a`). SymPy takes
/// `Min`/`Max` over all the members: the supremum of `[0, 1] | [5, x]` was
/// `Max(1, x)`, 3 at `x = 3`, where `[5, 3]` is empty and the supremum is 1
/// (sympy/sympy#32183 TA7). Another member which may be empty is
/// `NotImplemented`, as the infimum of the empty set is (`Union._bound`).
fn union_bound(s: &Basic, lowest: bool) -> PolyResult<Basic> {
    use crate::functions::elementary::piecewise::{piecewise, piecewise_fold};
    let name: &str = if lowest { "infimum" } else { "supremum" };
    let bound_of = |t: &Basic| if lowest { inf(t) } else { sup(t) };
    let members: Vec<Basic> = sets_of(s);
    let mut emptiness: Vec<Truth> = Vec::new();
    for t in &members {
        emptiness.push(is_empty(t)?);
    }
    // the bounds of the members known not to be empty
    let mut known: Vec<Basic> = Vec::new();
    for (t, empty) in members.iter().zip(&emptiness) {
        if *empty == Some(false) {
            known.push(bound_of(t)?);
        }
    }
    let mut bounds: Vec<Basic> = known.clone();
    let mut cases: usize = 0;
    for (t, empty) in members.iter().zip(&emptiness) {
        if empty.is_some() {
            continue;
        }
        if !is_interval(t) {
            return Err(PolyError::NotImplemented(format!(
                "the {} of {}, whose member {} may be empty",
                name, s, t
            )));
        }
        let (start, end, lo, ro) = interval_parts(t);
        // (empty, the interval has its end at or below its start: its bound is then beyond the other end)
        let (bound, other_end): (&Basic, &Basic) = if lowest { (&start, &end) } else { (&end, &start) };
        let mut within: bool = false;
        for k in &known {
            let beyond: Basic = if lowest { ge(other_end, k)? } else { le(other_end, k)? };
            if fuzzy_bool(&beyond) == Some(true) {
                within = true;
                break;
            }
        }
        if within {
            bounds.push(bound.clone());
            continue;
        }
        let not_empty: Basic = if lo || ro { lt(&start, &end)? } else { le(&start, &end)? };
        let filler: Basic = if lowest { Basic::oo() } else { Basic::negative_oo() };
        bounds.push(piecewise(&[(bound.clone(), not_empty), (filler, true_())])?);
        cases += 1;
    }
    if bounds.is_empty() {
        return Err(PolyError::NotImplemented(format!(
            "the {} of {}, whose members are empty",
            name, s
        )));
    }
    let found: Basic = if lowest { min_(&bounds)? } else { max_(&bounds)? };
    if (1..=2).contains(&cases) {
        piecewise_fold(&found, Some(true))
    } else {
        Ok(found)
    }
}

/// The measure of an interval or a finite set; the other classes of the
/// Python have no such property. The length of an interval is `Max(0, end -
/// start)` when it may be empty (as in SymPy: `interval(0, x).measure` was
/// `x`, -1 at `x = -1`, where the interval is empty, found with
/// sympy/sympy#32183 TA7) (`measure`).
pub fn measure(s: &Basic) -> PolyResult<Basic> {
    match s.head() {
        Head::Interval | Head::Reals => {
            let (start, end, _, _) = interval_parts(s);
            let length: Basic = sub(&end, &start)?;
            if is_empty(s)? == Some(false) {
                Ok(length)
            } else {
                max_(&[Basic::zero(), length])
            }
        }
        Head::FiniteSet => Ok(Basic::zero()),
        _ => Err(PolyError::Type(format!(
            "'{}' object has no attribute 'measure'",
            s.class_name()
        ))),
    }
}

/// `is_empty`.
pub fn is_empty(s: &Basic) -> PolyResult<Truth> {
    Ok(match s.head() {
        Head::EmptySet => Some(true),
        Head::UniversalSet | Head::Reals => Some(false),
        Head::Interval => {
            let (start, end, lo, ro) = interval_parts(s);
            let found: Truth = if lo || ro {
                fuzzy_bool(&ge(&start, &end)?)
            } else {
                fuzzy_bool(&crate::core::relational::gt(&start, &end)?)
            };
            if found.is_some() || !start.free_symbols().is_empty() || !end.free_symbols().is_empty() {
                return Ok(found);
            }
            // (numbers which the core does not compare, as interval does)
            order_of_ends(&start, &end)?.map(|order| order.is_gt() || (order.is_eq() && (lo || ro)))
        }
        Head::FiniteSet | Head::PointSet | Head::SetOfSets => Some(s.args().is_empty()),
        _ if super::fancysets::is_named_set(s) => Some(false),
        Head::Union => {
            let mut values: Vec<Truth> = Vec::new();
            for t in sets_of(s) {
                values.push(is_empty(&t)?);
            }
            fuzzy_and(values)
        }
        Head::ProductSet => {
            let mut values: Vec<Truth> = Vec::new();
            for t in sets_of(s) {
                values.push(is_empty(&t)?);
            }
            fuzzy_or(values)
        }
        Head::ImageSet => super::fancysets::image_set_is_empty(s)?,
        _ => None,
    })
}

/// `is_finite_set`.
pub fn is_finite_set(s: &Basic) -> PolyResult<Truth> {
    Ok(match s.head() {
        Head::EmptySet | Head::FiniteSet | Head::PointSet | Head::SetOfSets => Some(true),
        _ if super::fancysets::is_named_set(s) => Some(false),
        Head::UniversalSet => Some(false),
        Head::Interval | Head::Reals => {
            // (an interval of nonzero length may be empty, Interval(0, x) at x = -1: SymPy looks at the length only)
            let degenerate: Truth = is(&measure(s)?, Predicate::zero);
            if degenerate == Some(true) {
                Some(true)
            } else {
                match is_empty(s)? {
                    Some(true) => Some(true),
                    Some(false) if degenerate == Some(false) => Some(false),
                    _ => None,
                }
            }
        }
        Head::Union => {
            let mut values: Vec<Truth> = Vec::new();
            for t in sets_of(s) {
                values.push(is_finite_set(&t)?);
            }
            fuzzy_and(values)
        }
        Head::Intersection => {
            let mut values: Vec<Truth> = Vec::new();
            for t in sets_of(s) {
                values.push(is_finite_set(&t)?);
            }
            if fuzzy_or(values) == Some(true) {
                Some(true)
            } else {
                None
            }
        }
        Head::Complement => {
            let a_finite: Truth = is_finite_set(&s.args()[0])?;
            if a_finite == Some(true) {
                Some(true)
            } else if a_finite == Some(false) && is_finite_set(&s.args()[1])? == Some(true) {
                Some(false)
            } else {
                None
            }
        }
        Head::ImageSet => super::fancysets::image_set_is_finite_set(s)?,
        Head::ProductSet => {
            let mut values: Vec<Truth> = Vec::new();
            for t in sets_of(s) {
                values.push(is_finite_set(&t)?);
            }
            let all_finite: Truth = fuzzy_and(values);
            fuzzy_or([is_empty(s)?, all_finite])
        }
        _ => None,
    })
}

fn is_comparable_intervals(a: &Basic, b: &Basic) -> bool {
    let (a0, a1, _, _) = interval_parts(a);
    let (b0, b1, _, _) = interval_parts(b);
    [a0, a1, b0, b1].iter().all(is_comparable)
}

/// Whether `a` is a proper subset of `b` (not SymPy's, which compares the two
/// sets as written: `{1/2}` was a proper subset of `{0.5}`;
/// `is_proper_subset`).
pub fn is_proper_subset(a: &Basic, b: &Basic) -> PolyResult<Truth> {
    if a == b {
        return Ok(Some(false));
    }
    Ok(fuzzy_and([is_subset(a, b)?, fuzzy_not(is_subset(b, a)?)]))
}

/// Whether `a` is a subset of `b` (`is_subset`).
pub fn is_subset(a: &Basic, b: &Basic) -> PolyResult<Truth> {
    if matches!(a.head(), Head::Union) {
        let mut values: Vec<Truth> = Vec::new();
        for t in sets_of(a) {
            values.push(is_subset(&t, b)?);
        }
        return Ok(fuzzy_and(values));
    }
    if a == b {
        return Ok(Some(true));
    }
    let empty: Truth = is_empty(a)?;
    if empty == Some(true) {
        return Ok(Some(true));
    }
    if fuzzy_not(empty) == Some(true) && is_empty(b)? == Some(true) {
        return Ok(Some(false));
    }
    if is_finite_set(a)? == Some(false) && is_finite_set(b)? == Some(true) {
        return Ok(Some(false));
    }
    if matches!(a.head(), Head::FiniteSet) {
        let mut values: Vec<Truth> = Vec::new();
        for e in a.args() {
            let c: Option<Basic> = contains_rule(b, e)?;
            values.push(c.as_ref().and_then(fuzzy_bool));
        }
        if let Some(v) = fuzzy_and(values) {
            return Ok(Some(v));
        }
    }
    if let Some(v) = eval_is_subset(a, b)? {
        return Ok(Some(v));
    }
    if let Some(v) = is_subset_sets(a, b)? {
        return Ok(Some(v));
    }
    if intersection(&[a.clone(), b.clone()])? == *a {
        return Ok(Some(true));
    }
    Ok(None)
}

/// The most tuples of a product of finite sets which [`is_subset`] checks one
/// by one (`_ITERATED_TUPLES`).
const ITERATED_TUPLES: usize = 1000;

/// The `_eval_is_subset` of the sets of points, of sets and the power sets.
fn eval_is_subset(a: &Basic, b: &Basic) -> PolyResult<Truth> {
    match a.head() {
        Head::PointSet => {
            // each point an element of the other set; a point is not a number,
            // nor an element of an interval, but an element which is a symbol
            // may stand for one
            let mut results: Vec<Truth> = Vec::new();
            for p in a.args() {
                results.push(fuzzy_bool(&contains(b, p)?));
            }
            Ok(fuzzy_and(results))
        }
        // PORTED FROM SYMPY: sympy/sets/handlers/issubset.py:is_subset_sets (ProductSet, ProductSet)
        Head::ProductSet => {
            if !matches!(b.head(), Head::ProductSet) {
                // a product of finite sets given by their elements, of a few tuples: each of them (SymPy iterates any
                // product, and raised TypeError for [x, y] x {1} and did not end for (Naturals & [0, x]) x {1},
                // sympy/sympy#32183 TA12; here {1} x {1} was not found a subset of {(1, 1)})
                let mut size: usize = 1;
                for factor in a.args() {
                    size = size.saturating_mul(finite_elements(factor).map_or(ITERATED_TUPLES + 1, |f| f.len()));
                }
                if size > ITERATED_TUPLES {
                    return Ok(None);
                }
                let mut results: Vec<Truth> = Vec::new();
                for t in product_elements(a)? {
                    let holds: Truth = fuzzy_bool(&contains(b, &t)?);
                    if holds == Some(false) {
                        return Ok(holds);
                    }
                    results.push(holds);
                }
                return Ok(fuzzy_and(results));
            }
            // (not SymPy's, which says False for a product with a factor which may be empty: the empty product is a
            // subset of any set)
            let nonempty: bool = is_empty(a)? == Some(false);
            if a.args().len() != b.args().len() {
                return Ok(if nonempty { Some(false) } else { None });
            }
            let mut results: Vec<Truth> = Vec::new();
            for (s, t) in a.args().iter().zip(b.args()) {
                results.push(is_subset(s, t)?);
            }
            let found: Truth = fuzzy_and(results);
            Ok(if found == Some(false) && !nonempty { None } else { found })
        }
        Head::SetOfSets => {
            let mut results: Vec<Truth> = Vec::new();
            for e in a.args() {
                let c: Option<Basic> = contains_set_rule(b, e)?;
                results.push(c.as_ref().and_then(fuzzy_bool));
            }
            Ok(fuzzy_and(results))
        }
        Head::PowerSet => {
            if matches!(b.head(), Head::PowerSet) {
                return is_subset(&a.args()[0], &b.args()[0]);
            }
            Ok(None)
        }
        // the inclusions of the named sets and of the images of the integers
        _ if super::fancysets::is_named_set(a) => super::fancysets::named_eval_is_subset(a, b),
        Head::ImageSet => super::fancysets::image_set_eval_is_subset(a, b),
        _ => Ok(None),
    }
}

/// The subset rules between intervals and unions of intervals. They find a
/// point of `a` outside of `b`: `a` is known not to be empty, and to have a
/// positive length for the rules which may be wrong at a single point (not
/// SymPy's, for which `Interval(0, x)` is no subset of `Interval(1, 2)`: it is
/// at `x = -1`, sympy/sympy#31288 A6; `_is_subset_sets`).
fn is_subset_sets(a: &Basic, b: &Basic) -> PolyResult<Truth> {
    if !is_interval(a) || is_empty(a)? != Some(false) {
        return Ok(None);
    }
    let (a_start, a_end, a_lo, a_ro) = interval_parts(a);
    if is_interval(b) {
        let (b_start, b_end, b_lo, b_ro) = interval_parts(b);
        if fuzzy_bool(&lt(&a_start, &b_start)?) == Some(true) {
            return Ok(Some(false));
        }
        if fuzzy_bool(&crate::core::relational::gt(&a_end, &b_end)?) == Some(true) {
            return Ok(Some(false));
        }
        if b_lo && !a_lo && fuzzy_bool(&eq(&a_start, &b_start)?) == Some(true) {
            return Ok(Some(false));
        }
        if b_ro && !a_ro && fuzzy_bool(&eq(&a_end, &b_end)?) == Some(true) {
            return Ok(Some(false));
        }
        return Ok(None);
    }
    if is(&measure(a)?, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    if matches!(b.head(), Head::FiniteSet) {
        return Ok(Some(false));
    }
    // (SymPy's rules for an interval in the rationals and in a Range: a set of numbers which is countable)
    if matches!(
        b.head(),
        Head::Naturals | Head::Naturals0 | Head::Integers | Head::Rationals
    ) || (matches!(b.head(), Head::ImageSet)
        && is_finite_set(b)? == Some(false)
        && b.args()[0].args().len() == 1
        && b.args().len() == 3
        && matches!(b.args()[2].head(), Head::Naturals | Head::Naturals0 | Head::Integers))
    {
        return Ok(Some(false));
    }
    if matches!(b.head(), Head::Union) {
        let members: Vec<Basic> = sets_of(b);
        if members
            .iter()
            .all(|s| is_interval(s) || matches!(s.head(), Head::FiniteSet))
        {
            let intervals: Vec<Basic> = members.into_iter().filter(is_interval).collect();
            let mut all_before: bool = true;
            let mut all_after: bool = true;
            for s in &intervals {
                let (s_start, s_end, _, _) = interval_parts(s);
                if fuzzy_bool(&lt(&a_start, &s_start)?) != Some(true) {
                    all_before = false;
                }
                if fuzzy_bool(&crate::core::relational::gt(&a_end, &s_end)?) != Some(true) {
                    all_after = false;
                }
            }
            if all_before {
                return Ok(Some(false));
            }
            if all_after {
                return Ok(Some(false));
            }
            let mut all_apart: bool = true;
            for s in &intervals {
                let (s_start, s_end, _, _) = interval_parts(s);
                let apart: Truth = fuzzy_or([fuzzy_bool(&le(&s_end, &a_start)?), fuzzy_bool(&ge(&s_start, &a_end)?)]);
                if apart != Some(true) {
                    all_apart = false;
                }
            }
            if all_apart {
                return Ok(Some(false));
            }
        }
        return Ok(None);
    }
    Ok(None)
}

/// `other - s` when a rule of `s` applies (`_complement`).
fn complement_rule(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    match s.head() {
        Head::EmptySet => return Ok(Some(other.clone())),
        Head::UniversalSet => return Ok(Some(empty_set())),
        Head::Union => {
            let mut parts_: Vec<Basic> = Vec::new();
            for t in sets_of(s) {
                parts_.push(complement(other, &t)?);
            }
            return Ok(Some(intersection(&parts_)?));
        }
        Head::Interval | Head::Reals => {
            if is_interval(other) && is_whole_line(&canonical_interval(other)) {
                let (start, end, lo, ro) = interval_parts(s);
                let a: Basic = interval(&Basic::negative_oo(), &start, true, !lo)?;
                let b: Basic = interval(&end, &Basic::oo(), !ro, true)?;
                return Ok(Some(union(&[a, b])?));
            }
            if matches!(other.head(), Head::FiniteSet) && !other.args().iter().any(crate::core::assumptions::is_number)
            {
                return Ok(None);
            }
        }
        Head::FiniteSet => {
            if is_interval(other) {
                let mut nums: Vec<Basic> = Vec::new();
                let mut syms: Vec<Basic> = Vec::new();
                for m in s.args() {
                    if crate::core::assumptions::is_number(m) && is_true(m, Predicate::real) {
                        nums.push(m.clone());
                    } else if crate::core::expr::is_false(m, Predicate::real) {
                    } else {
                        syms.push(m.clone());
                    }
                }
                if is_whole_line(&canonical_interval(other)) && !nums.is_empty() {
                    let nums: Vec<Basic> = sort_numbers(nums)?;
                    let mut intervals: Vec<Basic> = vec![interval(&Basic::negative_oo(), &nums[0], true, true)?];
                    for w in nums.windows(2) {
                        intervals.push(interval(&w[0], &w[1], true, true)?);
                    }
                    intervals.push(interval(nums.last().expect("a number"), &Basic::oo(), true, true)?);
                    if !syms.is_empty() {
                        return Ok(Some(complement_node(&union_node(intervals), &finite_set(&syms))));
                    }
                    return Ok(Some(union_node(intervals)));
                }
                if nums.is_empty() {
                    if !syms.is_empty() {
                        return Ok(Some(complement_node(other, &finite_set(&syms))));
                    }
                    return Ok(Some(other.clone()));
                }
            } else if matches!(other.head(), Head::FiniteSet) {
                // (not SymPy's, which subtracts only the elements whose membership in other is not decided: {x, 1} -
                // {1} was {x}, sympy/sympy#31288 A1; an element which is in other may equal an undecided one of
                // other)
                let mut left: Vec<Basic> = Vec::new();
                for i in other.args() {
                    if truth(&contains(s, i)?) != Some(true) {
                        left.push(i.clone());
                    }
                }
                let mut subtracted: Vec<Basic> = Vec::new();
                for i in s.args() {
                    if truth(&contains(other, i)?) != Some(false) {
                        subtracted.push(i.clone());
                    }
                }
                if left.len() == other.args().len() && subtracted.len() == s.args().len() {
                    return Ok(None);
                }
                return Ok(Some(complement(&finite_set(&left), &finite_set(&subtracted))?));
            } else if super::fancysets::is_named_set(other)
                || matches!(other.head(), Head::ImageSet | Head::ConditionSet)
            {
                // (not SymPy's: the elements which are not in other are not subtracted; 2*pi*k - {1} was a Complement)
                let mut kept: Vec<Basic> = Vec::new();
                for e in s.args() {
                    if truth(&contains(other, e)?) != Some(false) {
                        kept.push(e.clone());
                    }
                }
                if kept.len() == s.args().len() {
                    return Ok(None);
                }
                return Ok(Some(complement(other, &finite_set(&kept))?));
            }
        }
        // the images of the integers (IntegersClass._complement, ImageSet._complement)
        Head::Integers | Head::ImageSet => {
            if let Some(found) = super::fancysets::family_complement_rule(s, other)? {
                return Ok(Some(found));
            }
        }
        // SymPy's FiniteSet._complement for the points and the sets: with `other` finite, its elements not surely
        // subtracted minus the subtracted elements which may be in it; when none of these is decided, Set._complement
        // below ({1, x} - {(1, 2), (3, 4)} is {1} and the complement of {x}) (`_finite_complement`)
        Head::PointSet | Head::SetOfSets
            if matches!(other.head(), Head::FiniteSet | Head::PointSet | Head::SetOfSets) =>
        {
            let mut left: Vec<Basic> = Vec::new();
            for i in other.args() {
                if truth(&contains(s, i)?) != Some(true) {
                    left.push(i.clone());
                }
            }
            let mut subtracted: Vec<Basic> = Vec::new();
            for i in s.args() {
                if truth(&contains(other, i)?) != Some(false) {
                    subtracted.push(i.clone());
                }
            }
            if left.len() != other.args().len() || subtracted.len() != s.args().len() {
                return Ok(Some(complement(&finite_of(&left)?, &finite_of(&subtracted)?)?));
            }
        }
        _ => {}
    }
    // Set._complement
    if is_interval(other) {
        if is_interval(s) || matches!(s.head(), Head::FiniteSet) {
            return Ok(Some(intersection(&[other.clone(), complement(&reals(), s)?])?));
        }
        return Ok(None);
    }
    match other.head() {
        Head::Union => {
            let mut parts_: Vec<Basic> = Vec::new();
            for o in sets_of(other) {
                parts_.push(complement(&o, s)?);
            }
            Ok(Some(union(&parts_)?))
        }
        Head::Complement => {
            let inner: Basic = union(&[other.args()[1].clone(), s.clone()])?;
            Ok(Some(complement_node(&other.args()[0], &inner)))
        }
        Head::EmptySet => Ok(Some(empty_set())),
        Head::FiniteSet | Head::PointSet | Head::SetOfSets => {
            let mut false_part: Vec<Basic> = Vec::new();
            let mut unknown: Vec<Basic> = Vec::new();
            for x in other.args() {
                match fuzzy_bool(&contains(s, x)?) {
                    Some(false) => false_part.push(x.clone()),
                    None => unknown.push(x.clone()),
                    Some(true) => {}
                }
            }
            let rest: Basic = if unknown.is_empty() {
                empty_set()
            } else {
                complement_node(&finite_of(&unknown)?, s)
            };
            Ok(Some(union(&[finite_of(&false_part)?, rest])?))
        }
        _ => Ok(None),
    }
}

/// The real numbers in increasing order (`nums.sort()`, by `<`).
fn sort_numbers(nums: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    let mut failure: Option<PolyError> = None;
    let mut nums: Vec<Basic> = nums;
    nums.sort_by(|a, b| {
        if failure.is_some() {
            return std::cmp::Ordering::Equal;
        }
        let less = |x: &Basic, y: &Basic| -> PolyResult<Option<bool>> { Ok(truth(&lt(x, y)?)) };
        match less(a, b) {
            Ok(Some(true)) => std::cmp::Ordering::Less,
            Ok(Some(false)) => match less(b, a) {
                Ok(Some(true)) => std::cmp::Ordering::Greater,
                Ok(_) => std::cmp::Ordering::Equal,
                Err(e) => {
                    failure = Some(e);
                    std::cmp::Ordering::Equal
                }
            },
            Ok(None) => {
                failure = Some(PolyError::Type(format!(
                    "cannot determine truth value of {} < {}",
                    a, b
                )));
                std::cmp::Ordering::Equal
            }
            Err(e) => {
                failure = Some(e);
                std::cmp::Ordering::Equal
            }
        }
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(nums),
    }
}

// ---------------------------------------------------------------------
// the evaluating functions

/// The interval, evaluated: empty when `end < start`, `{start}` when
/// degenerate and closed, infinite ends open (`interval`).
pub fn interval(a: &Basic, b: &Basic, left_open: bool, right_open: bool) -> PolyResult<Basic> {
    let (mut lo, mut ro) = (left_open, right_open);
    let difference: Basic = sub(b, a)?;
    let real: Truth = fuzzy_and([
        is(a, Predicate::extended_real),
        is(b, Predicate::extended_real),
        is(&difference, Predicate::extended_real),
    ]);
    if fuzzy_not(real) == Some(true) {
        return Err(value_error("Non-real intervals are not supported".to_string()));
    }
    if fuzzy_bool(&lt(b, a)?) == Some(true) {
        return Ok(empty_set());
    }
    if is_true(&difference, Predicate::negative) {
        return Ok(empty_set());
    }
    // (numbers which the core does not compare, equal or very close: by their values, a hidden zero proved;
    // Interval((1 + sqrt(2))**2, 3 + 2*sqrt(2)) was no finite set, sympy/sympy#32183 TA5)
    let order: Option<std::cmp::Ordering> =
        if !a.free_symbols().is_empty() || !b.free_symbols().is_empty() || b == a || fuzzy_bool(&lt(a, b)?).is_some() {
            None
        } else {
            order_of_ends(a, b)?
        };
    if order.is_some_and(std::cmp::Ordering::is_gt) {
        return Ok(empty_set());
    }
    // (equal ends by their values, not as written: SymPy's Interval(0.5, 1/2) is no finite set, sympy/sympy#31288 A2)
    if b == a
        || order.is_some_and(std::cmp::Ordering::is_eq)
        || (fuzzy_bool(&lt(b, a)?) == Some(false) && fuzzy_bool(&lt(a, b)?) == Some(false))
    {
        if lo || ro || matches!(a.head(), Head::Infinity | Head::NegativeInfinity) {
            return Ok(empty_set());
        }
        let point: &Basic = if has_float(a) { a } else { b };
        return Ok(finite_set(std::slice::from_ref(point)));
    }
    if matches!(a.head(), Head::NegativeInfinity) {
        lo = true;
    }
    if matches!(b.head(), Head::Infinity) {
        ro = true;
    }
    if matches!(a.head(), Head::Infinity) || matches!(b.head(), Head::NegativeInfinity) {
        return Ok(empty_set());
    }
    Ok(interval_node(a, b, lo, ro))
}

/// The finite set of expressions, evaluated: duplicates removed, empty is
/// `EmptySet` (`finite_set` of expressions; [`finite_of`] for elements of any
/// kind).
pub fn finite_set(elements: &[Basic]) -> Basic {
    if elements.is_empty() {
        return empty_set();
    }
    let mut keyed: Vec<(InfimumKey, Basic)> = dedupe(elements.to_vec())
        .into_iter()
        .map(|e| (infimum_key(&e), e))
        .collect();
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    finite_node(keyed.into_iter().map(|(_, e)| e).collect())
}

/// Whether the set is of the kind of `head` (the Python's `type(x) is kind`).
fn same_kind(s: &Basic, head: &Head) -> bool {
    std::mem::discriminant(s.head()) == std::mem::discriminant(head)
}

/// What a union rule gives: one set, or two (`_union_sets`).
enum Unioned {
    One(Basic),
    Two(Basic, Basic),
}

fn union_sets(a: &Basic, b: &Basic) -> PolyResult<Option<Unioned>> {
    match a.head() {
        Head::EmptySet => return Ok(Some(Unioned::One(b.clone()))),
        Head::UniversalSet => return Ok(Some(Unioned::One(a.clone()))),
        _ => {}
    }
    if is_interval(a) && is_interval(b) {
        if !is_comparable_intervals(a, b) {
            return Ok(None);
        }
        let (a_start, a_end, a_lo, a_ro) = interval_parts(a);
        let (b_start, b_end, b_lo, b_ro) = interval_parts(b);
        // (the ends compared by their values, not as written: SymPy joined [0, 1/2) and (0.5, 1] to [0, 1],
        // sympy/sympy#31288 A2)
        let first_to_end = order_of_ends(&a_start, &b_end)?;
        let second_to_end = order_of_ends(&b_start, &a_end)?;
        let (Some(first_to_end), Some(second_to_end), Some(starts), Some(ends)) = (
            first_to_end,
            second_to_end,
            order_of_ends(&a_start, &b_start)?,
            order_of_ends(&a_end, &b_end)?,
        ) else {
            return Ok(None);
        };
        if first_to_end.is_gt()
            || second_to_end.is_gt()
            || (first_to_end.is_eq() && a_lo && b_ro)
            || (second_to_end.is_eq() && b_lo && a_ro)
        {
            return Ok(None);
        }
        let left_open: bool = (starts.is_gt() || a_lo) && (starts.is_lt() || b_lo);
        let right_open: bool = (ends.is_lt() || a_ro) && (ends.is_gt() || b_ro);
        let start: &Basic = if starts.is_le() { &a_start } else { &b_start };
        let end: &Basic = if ends.is_ge() { &a_end } else { &b_end };
        return Ok(Some(Unioned::One(interval(start, end, left_open, right_open)?)));
    }
    if is_interval(a) && matches!(b.head(), Head::UniversalSet) {
        return Ok(Some(Unioned::One(universal_set())));
    }
    if is_interval(a) {
        let (a_start, a_end, a_lo, a_ro) = interval_parts(a);
        let open_left: bool = a_lo && contains_true(b, &a_start)? && is_true(&a_start, Predicate::finite);
        let open_right: bool = a_ro && contains_true(b, &a_end)? && is_true(&a_end, Predicate::finite);
        if open_left || open_right {
            let new_a: Basic = interval(
                &a_start,
                &a_end,
                a_lo && !contains_true(b, &a_start)?,
                a_ro && !contains_true(b, &a_end)?,
            )?;
            return Ok(Some(Unioned::Two(new_a, b.clone())));
        }
        return Ok(None);
    }
    if matches!(a.head(), Head::FiniteSet) && matches!(b.head(), Head::FiniteSet) {
        let mut elements: Vec<Basic> = a.args().to_vec();
        elements.extend(b.args().iter().filter(|e| !a.args().contains(e)).cloned());
        return Ok(Some(Unioned::One(finite_set(&elements))));
    }
    if matches!(a.head(), Head::FiniteSet) {
        let mut any: bool = false;
        for x in a.args() {
            if contains_true(b, x)? {
                any = true;
            }
        }
        if any {
            let mut kept: Vec<Basic> = Vec::new();
            for x in a.args() {
                if !contains_true(b, x)? {
                    kept.push(x.clone());
                }
            }
            return Ok(Some(Unioned::Two(finite_set(&kept), b.clone())));
        }
        return Ok(None);
    }
    // the finite sets of points and of sets as SymPy's finite sets
    if matches!(a.head(), Head::PointSet | Head::SetOfSets) {
        if same_kind(a, b.head()) {
            let mut elements: Vec<Basic> = a.args().to_vec();
            elements.extend(b.args().iter().filter(|e| !a.args().contains(e)).cloned());
            return Ok(Some(Unioned::One(finite_of(&elements)?)));
        }
        let mut kept: Vec<Basic> = Vec::new();
        for x in a.args() {
            if !contains_true(b, x)? {
                kept.push(x.clone());
            }
        }
        if kept.len() < a.args().len() {
            return Ok(Some(Unioned::Two(finite_of(&kept)?, b.clone())));
        }
        return Ok(None);
    }
    // not SymPy's but for the named sets: the rules of the images of the integers and of the condition sets
    if let Some(found) = super::conditionset::condition_union(a, b)? {
        return Ok(Some(Unioned::One(found)));
    }
    Ok(super::fancysets::image_union(a, b)?.map(Unioned::One))
}

/// The union, evaluated (`union`, SymPy's `simplify_union`).
pub fn union(sets: &[Basic]) -> PolyResult<Basic> {
    let mut args: Vec<Basic> = Vec::new();
    for s in sets {
        if !is_set(s) {
            return Err(PolyError::Type("Input args to Union must be Sets".to_string()));
        }
        if matches!(s.head(), Head::Union) {
            args.extend(sets_of(s));
        } else {
            args.push(s.clone());
        }
    }
    if args.is_empty() {
        return Ok(empty_set());
    }
    let finite: Vec<Basic> = args
        .iter()
        .filter(|x| matches!(x.head(), Head::FiniteSet))
        .cloned()
        .collect();
    if finite.len() > 1 {
        let elements: Vec<Basic> = finite.iter().flat_map(|f| f.args().iter().cloned()).collect();
        let mut rest: Vec<Basic> = vec![finite_set(&elements)];
        rest.extend(args.iter().filter(|x| !matches!(x.head(), Head::FiniteSet)).cloned());
        args = rest;
    }
    for kind in [Head::PointSet, Head::SetOfSets] {
        let same: Vec<Basic> = args.iter().filter(|x| same_kind(x, &kind)).cloned().collect();
        if same.len() > 1 {
            let elements: Vec<Basic> = same.iter().flat_map(|f| f.args().iter().cloned()).collect();
            let mut rest: Vec<Basic> = vec![finite_of(&elements)?];
            rest.extend(args.iter().filter(|x| !same_kind(x, &kind)).cloned());
            args = rest;
        }
    }
    let mut work: Vec<Basic> = dedupe(sorted_sets(args));
    if work.iter().filter(|s| matches!(s.head(), Head::ImageSet)).count() > 1 {
        // (the families step*k + offset of the integers which make up the residues of a smaller step joined)
        work = dedupe(super::fancysets::merged_families(work)?);
    }
    'outer: loop {
        for i in 0..work.len() {
            for j in 0..work.len() {
                if i == j {
                    continue;
                }
                let Some(new) = union_sets(&work[i], &work[j])? else {
                    continue;
                };
                let mut rest: Vec<Basic> = work
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i && *k != j)
                    .map(|(_, w)| w.clone())
                    .collect();
                match new {
                    Unioned::One(s) => rest.push(s),
                    Unioned::Two(s, t) => {
                        rest.push(s);
                        rest.push(t);
                    }
                }
                work = dedupe(rest);
                continue 'outer;
            }
        }
        break;
    }
    if work.len() == 1 {
        return Ok(work.remove(0));
    }
    Ok(union_node(work))
}

pub(crate) fn has_float(e: &Basic) -> bool {
    e.preorder().iter().any(Basic::is_float)
}

/// The intersection of two sets when a rule applies (`intersection_sets`).
fn intersection_sets(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    if is_interval(a) && is_interval(b) {
        let (a_start, a_end, a_lo, a_ro) = interval_parts(a);
        let (b_start, b_end, b_lo, b_ro) = interval_parts(b);
        if is_whole_line(&canonical_interval(a)) {
            let real_or_infinite =
                |e: &Basic| is_true(e, Predicate::real) || matches!(e.head(), Head::Infinity | Head::NegativeInfinity);
            if real_or_infinite(&a_start) || real_or_infinite(&a_end) {
                return Ok(Some(b.clone()));
            }
        }
        if !is_comparable_intervals(a, b) {
            return Ok(None);
        }
        // (not SymPy's, where the comparison of two numbers is decided: the first of the ends was taken for the
        // greater one, Interval(LambertW(1), oo) & Interval.open(0, oo) was Interval.open(0, oo))
        let (Some(first_to_end), Some(second_to_end), Some(starts), Some(ends)) = (
            order_of_ends(&a_start, &b_end)?,
            order_of_ends(&b_start, &a_end)?,
            order_of_ends(&a_start, &b_start)?,
            order_of_ends(&a_end, &b_end)?,
        ) else {
            return Ok(None);
        };
        if first_to_end.is_le() && second_to_end.is_le() {
            let (start, left_open): (Basic, bool) = if starts.is_lt() {
                (b_start.clone(), b_lo)
            } else if starts.is_gt() {
                (a_start.clone(), a_lo)
            } else {
                let mut start: Basic = a_start.clone();
                if a_start != b_start {
                    if has_float(&b_start) && !has_float(&a_start) {
                        start = b_start.clone();
                    } else if !(has_float(&a_start) && !has_float(&b_start)) {
                        let first: Basic = ordered(vec![a.clone(), b.clone()]).remove(0);
                        start = interval_parts(&first).0;
                    }
                }
                (start, a_lo || b_lo)
            };
            let (end, right_open): (Basic, bool) = if ends.is_lt() {
                (a_end.clone(), a_ro)
            } else if ends.is_gt() {
                (b_end.clone(), b_ro)
            } else {
                let mut end: Basic = a_end.clone();
                if a_end != b_end {
                    if has_float(&b_end) && !has_float(&a_end) {
                        end = b_end.clone();
                    } else if !(has_float(&a_end) && !has_float(&b_end)) {
                        let first: Basic = ordered(vec![a.clone(), b.clone()]).remove(0);
                        end = interval_parts(&first).1;
                    }
                }
                (end, a_ro || b_ro)
            };
            if is_true(&sub(&end, &start)?, Predicate::zero) && (left_open || right_open) {
                return Ok(Some(empty_set()));
            }
            return Ok(Some(interval(&start, &end, left_open, right_open)?));
        }
        return Ok(Some(empty_set()));
    }
    match a.head() {
        Head::EmptySet => return Ok(Some(empty_set())),
        Head::UniversalSet => return Ok(Some(b.clone())),
        _ => {}
    }
    // PORTED FROM SYMPY: sympy/sets/handlers/intersection.py:intersection_sets (ProductSet, ProductSet)
    if matches!(a.head(), Head::ProductSet) && matches!(b.head(), Head::ProductSet) {
        if a.args().len() != b.args().len() {
            return Ok(Some(empty_set()));
        }
        let mut factors: Vec<Basic> = Vec::new();
        for (s, t) in a.args().iter().zip(b.args()) {
            factors.push(intersection(&[s.clone(), t.clone()])?);
        }
        return Ok(Some(product_set(&factors)?));
    }
    if matches!(a.head(), Head::FiniteSet) && matches!(b.head(), Head::FiniteSet) {
        let kept: Vec<Basic> = a.args().iter().filter(|e| b.args().contains(e)).cloned().collect();
        return Ok(Some(finite_set(&kept)));
    }
    if matches!(a.head(), Head::FiniteSet) {
        let mut kept: Vec<Basic> = Vec::new();
        for el in a.args() {
            let c: Basic = contains(b, el)?;
            match truth(&c) {
                Some(true) => kept.push(el.clone()),
                Some(false) => {}
                None => return Ok(None),
            }
        }
        return Ok(Some(finite_set(&kept)));
    }
    // the condition sets, the named sets and the images of the integers
    if let Some(found) = super::conditionset::condition_intersection(a, b)? {
        return Ok(Some(found));
    }
    super::fancysets::image_intersection(a, b)
}

/// `Intersection._handle_finite_sets`: the elements of the finite sets (of
/// expressions, of points, of sets) in all the sets, with the undecided ones
/// kept.
fn handle_finite_sets(args: &[Basic]) -> PolyResult<Option<Basic>> {
    let of_elements = |s: &Basic| matches!(s.head(), Head::FiniteSet | Head::PointSet | Head::SetOfSets);
    let fs_args: Vec<&Basic> = args.iter().filter(|s| of_elements(s)).collect();
    let mut others: Vec<Basic> = args.iter().filter(|s| !of_elements(s)).cloned().collect();
    if fs_args.is_empty() {
        return Ok(None);
    }
    let mut fs_sets: Vec<Vec<Basic>> = fs_args.iter().map(|f| f.args().to_vec()).collect();
    let mut all_elements: Vec<Basic> = Vec::new();
    for fs in &fs_sets {
        for e in fs {
            if !all_elements.contains(e) {
                all_elements.push(e.clone());
            }
        }
    }
    let mut definite: Vec<Basic> = Vec::new();
    for e in &all_elements {
        let mut values: Vec<Truth> = Vec::new();
        for s in args {
            values.push(fuzzy_bool(&contains(s, e)?));
        }
        let inall: Truth = fuzzy_and(values);
        if inall == Some(true) && !definite.contains(e) {
            definite.push(e.clone());
        }
        if inall.is_some() {
            for fs in fs_sets.iter_mut() {
                if let Some(position) = fs.iter().position(|x| x == e) {
                    fs.remove(position);
                }
            }
        }
    }
    let mut fs_elements: Vec<Basic> = Vec::new();
    for fs in &fs_sets {
        for e in fs {
            if !fs_elements.contains(e) {
                fs_elements.push(e.clone());
            }
        }
    }
    let mut fs_symsets: Vec<Basic> = fs_sets.iter().map(|fs| finite_of(fs)).collect::<PolyResult<_>>()?;
    'outer: while !fs_elements.is_empty() {
        for k in 0..fs_elements.len() {
            let e: Basic = fs_elements[k].clone();
            let mut values: Vec<Truth> = Vec::new();
            for s in &fs_symsets {
                values.push(fuzzy_bool(&contains(s, &e)?));
            }
            let infs: Truth = fuzzy_and(values);
            if infs == Some(true) && !definite.contains(&e) {
                definite.push(e.clone());
            }
            if infs.is_some() {
                for (n, fs) in fs_sets.iter_mut().enumerate() {
                    if let Some(position) = fs.iter().position(|x| *x == e) {
                        fs.remove(position);
                        fs_symsets[n] = finite_of(fs)?;
                    }
                }
                fs_elements.remove(k);
                continue 'outer;
            }
        }
        break;
    }
    if !fs_sets.iter().all(|fs| !fs.is_empty()) {
        fs_sets = vec![Vec::new()];
    }
    if !definite.is_empty() {
        for fs in fs_sets.iter_mut() {
            for d in &definite {
                if !fs.contains(d) {
                    fs.push(d.clone());
                }
            }
        }
    }
    if fs_sets.len() == 1 && fs_sets[0].is_empty() {
        return Ok(Some(empty_set()));
    }
    let mut sets: Vec<Basic> = fs_sets.iter().map(|fs| finite_of(fs)).collect::<PolyResult<_>>()?;
    let every: Vec<Basic> = fs_sets.iter().flat_map(|fs| fs.iter().cloned()).collect();
    let mut kept_others: Vec<Basic> = Vec::new();
    for o in others.drain(..) {
        let mut all_in: bool = true;
        for e in &every {
            if fuzzy_bool(&contains(&o, e)?) != Some(true) {
                all_in = false;
                break;
            }
        }
        if !all_in {
            kept_others.push(o);
        }
    }
    if !kept_others.is_empty() {
        let rest: Basic = intersection(&kept_others)?;
        if matches!(rest.head(), Head::EmptySet) {
            return Ok(Some(empty_set()));
        }
        if matches!(rest.head(), Head::Intersection) {
            sets.extend(sets_of(&rest));
        } else {
            sets.push(rest);
        }
    }
    if sets.len() == 1 {
        return Ok(Some(sets.remove(0)));
    }
    Ok(Some(intersection_node(sets)))
}

/// The intersection, evaluated (`intersection`, SymPy's
/// `simplify_intersection`).
pub fn intersection(sets: &[Basic]) -> PolyResult<Basic> {
    let mut args: Vec<Basic> = Vec::new();
    for s in sets {
        if !is_set(s) {
            return Err(PolyError::Type("Input args to Intersection must be Sets".to_string()));
        }
        if matches!(s.head(), Head::Intersection) {
            args.extend(sets_of(s));
        } else {
            args.push(s.clone());
        }
    }
    let args: Vec<Basic> = ordered(dedupe(args));
    if args.is_empty() {
        return Ok(universal_set());
    }
    if args.iter().any(|s| matches!(s.head(), Head::EmptySet)) {
        return Ok(empty_set());
    }
    if let Some(rv) = handle_finite_sets(&args)? {
        return Ok(rv);
    }
    for (i, s) in args.iter().enumerate() {
        if matches!(s.head(), Head::Union) {
            let other_sets: Vec<Basic> = args
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != i)
                .map(|(_, o)| o.clone())
                .collect();
            if !other_sets.is_empty() {
                let other: Basic = intersection(&other_sets)?;
                let mut parts_: Vec<Basic> = Vec::new();
                for arg in sets_of(s) {
                    parts_.push(intersection(&[arg, other.clone()])?);
                }
                return union(&parts_);
            }
            return union(&sets_of(s));
        }
    }
    for (i, s) in args.iter().enumerate() {
        if matches!(s.head(), Head::Complement) {
            let mut rest: Vec<Basic> = args
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != i)
                .map(|(_, o)| o.clone())
                .collect();
            rest.push(s.args()[0].clone());
            return complement(&intersection(&rest)?, &s.args()[1]);
        }
    }
    let mut work: Vec<Basic> = args;
    'outer: loop {
        for i in 0..work.len() {
            for j in 0..work.len() {
                if i == j {
                    continue;
                }
                let Some(new) = intersection_sets(&work[i], &work[j])? else {
                    continue;
                };
                let mut rest: Vec<Basic> = work
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i && *k != j)
                    .map(|(_, w)| w.clone())
                    .collect();
                rest.push(new);
                work = dedupe(rest);
                continue 'outer;
            }
        }
        break;
    }
    if work.len() == 1 {
        return Ok(work.remove(0));
    }
    Ok(intersection_node(work))
}

/// `a - b`, evaluated (`complement`, SymPy's `Complement.reduce`).
pub fn complement(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    if matches!(b.head(), Head::UniversalSet) || is_subset(a, b)? == Some(true) {
        return Ok(empty_set());
    }
    if matches!(b.head(), Head::Union) {
        let mut parts_: Vec<Basic> = Vec::new();
        for s in sets_of(b) {
            parts_.push(complement(a, &s)?);
        }
        return intersection(&parts_);
    }
    if let Some(result) = complement_rule(b, a)? {
        return Ok(result);
    }
    if let Some(result) = super::conditionset::condition_complement(a, b)? {
        return Ok(result);
    }
    Ok(complement_node(a, b))
}

/// The Cartesian product, evaluated (`product_set`).
pub fn product_set(sets: &[Basic]) -> PolyResult<Basic> {
    if sets.is_empty() {
        return Err(value_error(
            "the product of no set is not ported (SymPy gives FiniteSet(()))".to_string(),
        ));
    }
    if sets.iter().any(|s| matches!(s.head(), Head::EmptySet)) {
        return Ok(empty_set());
    }
    Ok(Basic::new(Head::ProductSet, sets.to_vec()))
}

// PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet.__iter__ (finite factors)
/// The tuples of a product of finite sets, in the order of
/// `itertools.product`; `TypeError` for another factor.
pub fn product_elements(s: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Vec<Basic>> = vec![Vec::new()];
    for factor in s.args() {
        let Some(elements) = finite_elements(factor) else {
            return Err(PolyError::Type(format!(
                "the product {} of a set which is not finite is not iterable",
                s
            )));
        };
        let mut longer: Vec<Vec<Basic>> = Vec::new();
        for head in &found {
            for e in &elements {
                crate::timeout::check()?;
                let mut point: Vec<Basic> = head.clone();
                point.push(e.clone());
                longer.push(point);
            }
        }
        found = longer;
    }
    Ok(found.into_iter().map(|p| Basic::new(Head::Tuple, p)).collect())
}

/// The finite set of points (tuples), evaluated (`point_set`).
pub fn point_set(points: &[Basic]) -> PolyResult<Basic> {
    let mut unique: Vec<Basic> = Vec::new();
    for p in points {
        if !matches!(p.head(), Head::Tuple) {
            return Err(PolyError::Type(format!("a point is a tuple, got {}", p)));
        }
        if !unique.contains(p) {
            unique.push(p.clone());
        }
    }
    if unique.is_empty() {
        return Ok(empty_set());
    }
    Ok(Basic::new(Head::PointSet, ordered(unique)))
}

/// The finite set of sets, evaluated (`set_of_sets`): duplicates removed,
/// in SymPy's order (by infimum), empty is `EmptySet`.
pub fn set_of_sets(elements: &[Basic]) -> PolyResult<Basic> {
    let mut unique: Vec<Basic> = Vec::new();
    for e in elements {
        if !is_set(e) {
            return Err(PolyError::Type(format!(
                "an element of a set of sets is a set, got {}",
                e
            )));
        }
        if !unique.contains(e) {
            unique.push(e.clone());
        }
    }
    if unique.is_empty() {
        return Ok(empty_set());
    }
    Ok(Basic::new(Head::SetOfSets, sorted_sets(unique)))
}

/// The unevaluated `PowerSet(arg)` (its constructor never evaluates).
pub fn power_set(arg: &Basic) -> PolyResult<Basic> {
    if !is_set(arg) {
        return Err(value_error(format!("{} must be a set.", arg)));
    }
    Ok(Basic::new(Head::PowerSet, vec![arg.clone()]))
}

/// The elements of a finite set given by its elements (the empty set, a
/// `FiniteSet`, a `PointSet`, a `SetOfSets`), `None` for another set
/// (`finite_elements`).
pub fn finite_elements(s: &Basic) -> Option<Vec<Basic>> {
    match s.head() {
        Head::EmptySet | Head::FiniteSet | Head::PointSet | Head::SetOfSets => Some(s.args().to_vec()),
        _ => None,
    }
}

/// The finite set of `elements`, of their kind: expressions, tuples (a
/// `PointSet`) or sets (a `SetOfSets`); elements of several kinds give the union
/// of a finite set of each kind (`finite_set`, `_finite_of`).
pub fn finite_of(elements: &[Basic]) -> PolyResult<Basic> {
    let mut exprs: Vec<Basic> = Vec::new();
    let mut points: Vec<Basic> = Vec::new();
    let mut sets: Vec<Basic> = Vec::new();
    for e in elements {
        if is_set(e) {
            sets.push(e.clone());
        } else if matches!(e.head(), Head::Tuple) {
            points.push(e.clone());
        } else if is_expr(e) {
            exprs.push(e.clone());
        } else {
            return Err(PolyError::Type(format!(
                "an element of a set is an expression, a tuple or a set, got {}",
                e
            )));
        }
    }
    let mut kinds: Vec<Basic> = Vec::new();
    if !exprs.is_empty() {
        kinds.push(finite_set(&exprs));
    }
    if !points.is_empty() {
        kinds.push(point_set(&points)?);
    }
    if !sets.is_empty() {
        kinds.push(set_of_sets(&sets)?);
    }
    match kinds.len() {
        0 => Ok(empty_set()),
        1 => Ok(kinds.remove(0)),
        _ => union(&kinds),
    }
}

/// The `k`-element subsets in `itertools.combinations` order.
pub(crate) fn subsets_of_size(items: &[Basic], k: usize) -> Vec<Vec<Basic>> {
    fn go(items: &[Basic], k: usize, start: usize, current: &mut Vec<Basic>, out: &mut Vec<Vec<Basic>>) {
        if current.len() == k {
            out.push(current.clone());
            return;
        }
        for i in start..items.len() {
            current.push(items[i].clone());
            go(items, k, i + 1, current, out);
            current.pop();
        }
    }
    let mut out: Vec<Vec<Basic>> = Vec::new();
    go(items, k, 0, &mut Vec::new(), &mut out);
    out
}

// PORTED FROM SYMPY: sympy/sets/sets.py:Set.powerset, Set._eval_powerset (SymPy 1.14)
/// The set of the subsets: the finite set of them for a finite set, a
/// `PowerSet` otherwise (`Set.powerset`).
pub fn powerset(s: &Basic) -> PolyResult<Basic> {
    let Some(elements) = finite_elements(s) else {
        return power_set(s);
    };
    let mut subsets: Vec<Basic> = Vec::new();
    for k in 0..=elements.len() {
        for sub in subsets_of_size(&elements, k) {
            subsets.push(finite_of(&sub)?);
        }
    }
    set_of_sets(&subsets)
}

// PORTED FROM SYMPY: sympy/sets/powerset.py:PowerSet.__iter__ (SymPy 1.14)
/// The elements of a power set in SymPy's order of iteration; `TypeError`
/// when its argument is not given by its elements.
pub fn power_set_elements(p: &Basic) -> PolyResult<Vec<Basic>> {
    let arg: &Basic = &p.args()[0];
    let Some(elements) = finite_elements(arg) else {
        return Err(PolyError::Type(format!("the power set of {} is not iterable", arg)));
    };
    let mut result: Vec<Basic> = vec![empty_set()];
    let mut found: Vec<Vec<Basic>> = vec![Vec::new()];
    for x in &elements {
        let mut temp: Vec<Vec<Basic>> = Vec::new();
        for y in &found {
            let mut new: Vec<Basic> = vec![x.clone()];
            new.extend(y.iter().cloned());
            result.push(finite_of(&new)?);
            temp.push(new);
        }
        found.extend(temp);
    }
    Ok(result)
}

/// The evaluated rebuild of a set node (`_evaluated`).
pub fn rebuild_set(head: &Head, args: &[Basic]) -> PolyResult<Basic> {
    match head {
        Head::EmptySet => Ok(empty_set()),
        Head::UniversalSet => Ok(universal_set()),
        Head::Reals => Ok(reals()),
        Head::Interval => {
            let flag = |b: &Basic| truth(b) == Some(true);
            interval(&args[0], &args[1], flag(&args[2]), flag(&args[3]))
        }
        Head::FiniteSet => {
            if !args.iter().all(is_expr) {
                return Err(PolyError::Type("FiniteSet takes expressions".to_string()));
            }
            Ok(finite_set(args))
        }
        Head::Union => union(args),
        Head::Intersection => intersection(args),
        Head::Complement => complement(&args[0], &args[1]),
        Head::Contains => contains(&args[1], &args[0]),
        Head::ProductSet => product_set(args),
        Head::PointSet => point_set(args),
        Head::ConditionSet => super::conditionset::condition_set(&args[0], &args[1], &args[2]),
        Head::SetOfSets => set_of_sets(args),
        Head::PowerSet => power_set(&args[0]),
        Head::Naturals | Head::Naturals0 | Head::Integers | Head::Rationals | Head::Complexes => {
            Ok(Basic::atom(head.clone()))
        }
        Head::ImageSet => super::fancysets::rebuild_image_set(args),
        _ => unreachable!("not a set"),
    }
}

/// `str` of a set node (`_sympystr`); `doprint` prints a subexpression.
pub fn print_set(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    match e.head() {
        Head::EmptySet => "EmptySet".to_string(),
        Head::UniversalSet => "UniversalSet".to_string(),
        Head::Reals => "Reals".to_string(),
        Head::Interval => {
            let (a, b, lo, ro) = interval_parts(e);
            let infinite = |x: &Basic| is_true(x, Predicate::infinite);
            let m: &str =
                if (infinite(&a) && infinite(&b)) || (infinite(&a) && !ro) || (infinite(&b) && !lo) || (!lo && !ro) {
                    ""
                } else if lo && ro {
                    ".open"
                } else if lo {
                    ".Lopen"
                } else {
                    ".Ropen"
                };
            format!("Interval{}({}, {})", m, a, b)
        }
        Head::FiniteSet | Head::PointSet => {
            let mut items: Vec<Basic> = e.args().to_vec();
            items.sort_by_cached_key(total_key);
            let shown: Vec<String> = items.iter().map(doprint).collect();
            format!("{{{}}}", shown.join(", "))
        }
        Head::Union | Head::Intersection => {
            let mut items: Vec<Basic> = e.args().to_vec();
            items.sort_by_cached_key(sort_key);
            let shown: Vec<String> = items.iter().map(doprint).collect();
            format!("{}({})", e.class_name(), shown.join(", "))
        }
        Head::SetOfSets => {
            // StrPrinter._print_FiniteSet: FiniteSet(...) when an element
            // contains a finite set
            let mut items: Vec<Basic> = e.args().to_vec();
            items.sort_by_cached_key(total_key);
            let shown: Vec<String> = items.iter().map(doprint).collect();
            let nested: bool = items.iter().any(|i| {
                i.preorder()
                    .iter()
                    .any(|n| matches!(n.head(), Head::FiniteSet | Head::PointSet | Head::SetOfSets))
            });
            if nested {
                format!("FiniteSet({})", shown.join(", "))
            } else {
                format!("{{{}}}", shown.join(", "))
            }
        }
        Head::PowerSet => format!("PowerSet({})", doprint(&e.args()[0])),
        _ if super::fancysets::is_named_set(e) => super::fancysets::set_name(e).to_string(),
        Head::ImageSet => super::fancysets::print_image_set(e, doprint),
        Head::Complement | Head::Contains | Head::ProductSet | Head::ConditionSet => {
            let shown: Vec<String> = e.args().iter().map(doprint).collect();
            format!("{}({})", e.class_name(), shown.join(", "))
        }
        _ => unreachable!("not a set"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_symbol_may_stand_for_a_point() {
        use crate::core::symbol::Symbol;
        let x: Basic = Symbol::new("x", &[]).0;
        let t: Basic = Symbol::new("t", &[(Predicate::real, true)]).0;
        let points: Basic = point_set(&[Basic::new(Head::Tuple, vec![Basic::int(1), Basic::int(2)])]).expect("points");
        assert_eq!(contains(&points, &x), Ok(contains_node(&x, &points)));
        assert_eq!(contains(&points, &t), Ok(false_()));
        assert_eq!(contains(&points, &Basic::int(1)), Ok(false_()));
        assert_eq!(is_subset(&points, &finite_set(&[x])), Ok(None));
        assert_eq!(is_subset(&points, &finite_set(&[t])), Ok(Some(false)));
    }

    fn point(a: i64, b: i64) -> Basic {
        Basic::new(Head::Tuple, vec![Basic::int(a), Basic::int(b)])
    }

    #[test]
    fn a_tuple_is_an_element_of_a_set() {
        // A.contains((1, 2)) raised, and the operations of two sets of points stayed unevaluated
        let a: Basic = finite_of(&[point(1, 2), point(3, 4)]).unwrap();
        let b: Basic = finite_of(&[point(3, 4), point(5, 6)]).unwrap();
        assert_eq!(contains(&a, &point(1, 2)), Ok(true_()));
        assert_eq!(contains(&a, &point(1, 5)), Ok(false_()));
        assert_eq!(contains(&reals(), &point(1, 2)), Ok(false_()));
        assert_eq!(union(&[a.clone(), b.clone()]).unwrap().args().len(), 3);
        assert_eq!(intersection(&[a.clone(), b.clone()]), point_set(&[point(3, 4)]));
        assert_eq!(complement(&a, &b), point_set(&[point(1, 2)]));
        let product: Basic = product_set(&[
            finite_set(&[Basic::int(1), Basic::int(3)]),
            finite_set(&[Basic::int(2), Basic::int(4)]),
        ])
        .unwrap();
        assert_eq!(product_elements(&product).unwrap().len(), 4);
        assert_eq!(is_subset(&a, &product), Ok(Some(true)));
        assert_eq!(intersection(&[product, b]), point_set(&[point(3, 4)]));
        // elements of several kinds: the union of a finite set of each kind
        let mixed: Basic = finite_of(&[Basic::int(1), point(1, 2)]).unwrap();
        assert!(matches!(mixed.head(), Head::Union));
        assert_eq!(contains(&mixed, &point(2, 1)), Ok(false_()));
    }
}
