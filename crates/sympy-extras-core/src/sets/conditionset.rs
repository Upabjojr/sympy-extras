//! Port of `sympy_extras/sets/conditionset.py`: [`Head::ConditionSet`],
//! the elements of a base set at which a condition holds, as a condition
//! on an unknown (a symbol or a tuple of symbols, bound), and its
//! evaluating function [`condition_set`]. The intersection with a set is the
//! condition set of the intersection of the base set (SymPy's rule); two
//! condition sets meet in one of both conditions and, with the same base set,
//! unite in one of either; a set is subtracted from the base set (the last
//! three are not SymPy's).

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::basic::{Basic, Head, RelOp};
use crate::core::expr::equals_opt;
use crate::core::function::xreplace_evaluated;
use crate::core::logic::{and_, false_, or_, truth};
use crate::core::subs::subs;
use crate::error::{is_non_real_comparison, value_error, PolyError, PolyResult};

use super::sets::{
    complement, contains, contains_node, empty_set, finite_set, intersection, may_be_a_tuple, point_set, union,
};

/// The symbols of the unknown: a symbol or a tuple of symbols
/// (`_unknowns`).
pub fn unknowns(sym: &Basic) -> PolyResult<Vec<Basic>> {
    if sym.is_symbol() {
        return Ok(vec![sym.clone()]);
    }
    if matches!(sym.head(), Head::Tuple) && sym.args().iter().all(|s| s.is_symbol()) {
        return Ok(sym.args().to_vec());
    }
    Err(PolyError::Type(format!(
        "the unknown of a ConditionSet is a symbol or a tuple of symbols, got {}",
        sym
    )))
}

/// The unevaluated `ConditionSet(sym, condition, base_set)`.
pub fn condition_set_node(sym: &Basic, condition: &Basic, base_set: &Basic) -> Basic {
    Basic::new(
        Head::ConditionSet,
        vec![sym.clone(), condition.clone(), base_set.clone()],
    )
}

/// The free symbols: those of the condition but the unknowns, and those of
/// the base set.
pub fn condition_set_free_symbols(e: &Basic) -> BTreeSet<Basic> {
    let (sym, condition, base) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    let bound: Vec<Basic> = unknowns(sym).unwrap_or_default();
    let mut out: BTreeSet<Basic> = condition
        .free_symbols()
        .into_iter()
        .filter(|s| !bound.contains(s))
        .collect();
    out.extend(base.free_symbols());
    out
}

/// The set `e` with values put in: empty where the base set has no element
/// with the flags of the unknown any more (`Interval.open(b, -4)` for a
/// positive one, at `a = -4` of `Interval.open(b, a)`), of which
/// [`condition_set`] makes a `TypeError` (`_at_values`).
pub fn at_values(e: &Basic, sym: Basic, condition: Basic, base_set: Basic) -> PolyResult<Basic> {
    if sym.is_symbol()
        && super::sets::is_set(&base_set)
        && truth(&condition) != Some(true)
        && truth(&contains(&base_set, &sym)?) == Some(false)
    {
        return Ok(empty_set());
    }
    crate::core::function::rebuild_evaluated(e, vec![sym, condition, base_set])
}

/// `_contains`: `None` when it is not decided.
pub fn condition_set_contains(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    let (sym, condition, base) = (&s.args()[0], &s.args()[1], &s.args()[2]);
    if !sym.is_symbol() {
        // an expression is not a point, but a symbol may stand for one of a set of points (not SymPy's, whose ok_sig
        // says false for a symbol too, where its Eq of a tuple and a symbol is undecided)
        let points: bool = matches!(base.head(), Head::PointSet | Head::ProductSet);
        return Ok(if points && may_be_a_tuple(other) {
            None
        } else {
            Some(false_())
        });
    }
    let decided: Basic = contains(base, other)?;
    let base_cond: Basic = if truth(&decided).is_some() {
        decided
    } else {
        contains_node(other, base)
    };
    if truth(&base_cond) == Some(false) {
        return Ok(Some(false_()));
    }
    // (an inequality holds between real numbers: ConditionSet(x, x > 1, Complexes) does not contain I)
    match subs(condition, sym, other) {
        Ok(holds) => Ok(Some(and_(&[base_cond, asked_of_numbers(&holds)?]))),
        Err(raised) if is_non_real_comparison(&raised) => Ok(Some(false_())),
        Err(raised) => Err(raised),
    }
}

// PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet._contains (ok_sig, a tuple)
/// Whether the tuple `other` is an element, `None` when it is not decided
/// (`_contains_point`).
pub fn condition_set_contains_point(s: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    let (sym, condition, base) = (&s.args()[0], &s.args()[1], &s.args()[2]);
    if !matches!(sym.head(), Head::Tuple) || sym.args().len() != other.args().len() {
        // an unknown which is a symbol stands for an expression, and a tuple
        // of another length is no element
        return Ok(Some(false_()));
    }
    if !sym.args().iter().all(|u| u.is_symbol()) || !other.args().iter().all(crate::core::expr::is_expr) {
        return Ok(None);
    }
    let decided: Basic = contains(base, other)?;
    let base_cond: Basic = if truth(&decided).is_some() {
        decided
    } else {
        contains_node(other, base)
    };
    if truth(&base_cond) == Some(false) {
        return Ok(Some(false_()));
    }
    let at_point: HashMap<Basic, Basic> = sym.args().iter().cloned().zip(other.args().iter().cloned()).collect();
    match xreplace_evaluated(condition, &at_point).and_then(|c| asked_of_numbers(&c)) {
        Ok(holds) => Ok(Some(and_(&[base_cond, holds]))),
        Err(raised) if is_non_real_comparison(&raised) => Ok(Some(false_())),
        Err(raised) => Err(raised),
    }
}

/// `as_relational`.
pub fn condition_set_as_relational(s: &Basic, x: &Basic) -> PolyResult<Basic> {
    let (sym, condition, base) = (&s.args()[0], &s.args()[1], &s.args()[2]);
    if !sym.is_symbol() {
        return Err(PolyError::Type(
            "the condition of a set of points is not a relation of an expression".to_string(),
        ));
    }
    Ok(and_(&[subs(condition, sym, x)?, contains(base, x)?]))
}

/// The condition with the predicates of `Q` applied to numbers decided
/// (`Q.prime(2)`, which never evaluates by itself): the condition of a set
/// at values of its parameters is a truth value where the core knows it.
/// SymPy's `ConditionSet` keeps `ConditionSet(p, Q.prime(2), {2})`
/// (`_asked_of_numbers`).
fn asked_of_numbers(condition: &Basic) -> PolyResult<Basic> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in condition.atoms(Some(&|n: &Basic| matches!(n.head(), Head::AppliedPredicate))) {
        if !atom.free_symbols().is_empty() {
            continue;
        }
        let truth: Option<bool> = match crate::core::ask::ask_simple(&atom) {
            Ok(t) => t,
            Err(PolyError::Type(_) | PolyError::Value(_) | PolyError::NotImplemented(_)) => None,
            Err(e) => return Err(e),
        };
        if let Some(t) = truth {
            rule.insert(atom, crate::core::logic::boolean(t));
        }
    }
    if rule.is_empty() {
        return Ok(condition.clone());
    }
    xreplace_evaluated(condition, &rule)
}

/// The condition with its equations and inequations between numbers decided
/// by `Expr.equals` (exact: a value far from zero, or a minimal
/// polynomial), which `Eq` never does by itself: the condition of a
/// solution set at values of its parameters (`Eq(sqrt(x + 3), x)` at
/// `x = 1/2 + sqrt(13)/2`; `_equations_of_numbers`).
fn equations_of_numbers(condition: &Basic) -> PolyResult<Basic> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in condition.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Relational(RelOp::Eq | RelOp::Ne))
    })) {
        if !atom.free_symbols().is_empty()
            || atom
                .preorder()
                .iter()
                .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
        {
            continue;
        }
        let equal: Option<bool> = match equals_opt(&atom.args()[0], &atom.args()[1]) {
            Ok(t) => t,
            Err(
                PolyError::Type(_) | PolyError::Value(_) | PolyError::NotImplemented(_) | PolyError::ZeroDivision(_),
            ) => None,
            Err(e) => return Err(e),
        };
        if let Some(t) = equal {
            let holds: bool = if matches!(atom.head(), Head::Relational(RelOp::Eq)) {
                t
            } else {
                !t
            };
            rule.insert(atom, crate::core::logic::boolean(holds));
        }
    }
    if rule.is_empty() {
        return Ok(condition.clone());
    }
    xreplace_evaluated(condition, &rule)
}

/// The set evaluated as SymPy's `ConditionSet` constructor does
/// (`condition_set`).
///
/// The unknown may also be an undefined function applied to arguments, `f(x)`,
/// which SymPy accepts as a symbol-like unknown: it is replaced by a dummy
/// symbol named after the function (the node takes symbols only;
/// sympy/sympy#32183 TI15, where SymPy's `contains` and `as_relational`
/// raise). A condition with a derivative or an unevaluated substitution of the
/// unknown is a `TypeError`.
pub fn condition_set(sym: &Basic, condition: &Basic, base_set: &Basic) -> PolyResult<Basic> {
    if let Head::Undefined(function) = sym.head() {
        let calculus = |n: &Basic| matches!(n.head(), Head::Derivative | Head::Subs);
        if condition.atoms(Some(&calculus)).iter().any(|node| node.has(sym)) {
            return Err(PolyError::Type(format!(
                "the unknown {} of a ConditionSet is differentiated in the condition {}",
                sym, condition
            )));
        }
        let unknown: Basic = crate::core::symbol::Dummy::new(&function.name, &[]).0;
        let replaced: Basic = xreplace_evaluated(condition, &HashMap::from([(sym.clone(), unknown.clone())]))?;
        return condition_set(&unknown, &replaced, base_set);
    }
    let unknown: Vec<Basic> = unknowns(sym)?;
    let distinct: BTreeSet<&Basic> = unknown.iter().collect();
    if distinct.len() != unknown.len() {
        return Err(value_error("Duplicate symbols detected".to_string()));
    }
    let mut sym: Basic = sym.clone();
    let mut cond: Basic = asked_of_numbers(condition)?;
    match truth(&cond) {
        Some(true) => return Ok(base_set.clone()),
        Some(false) => return Ok(empty_set()),
        None => {}
    }
    if matches!(base_set.head(), Head::EmptySet) {
        return Ok(empty_set());
    }
    if sym.is_symbol() && truth(&contains(base_set, &sym)?) == Some(false) {
        return Err(PolyError::Type(format!(
            "sym `{}` is not in base_set `{}`",
            sym, base_set
        )));
    }
    let mut know: Option<Basic> = None;
    let mut base: Basic = base_set.clone();
    if matches!(base.head(), Head::FiniteSet) && sym.is_symbol() {
        let mut kept: Vec<Basic> = Vec::new();
        let mut undecided: Vec<Basic> = Vec::new();
        for e in base.args() {
            // (a relation between numbers which are not both real does not hold, as for the points below:
            // ConditionSet(x, asin(x) <= 1/2, {3*pi/4}) raised)
            let holds: Option<bool> = match subs(&cond, &sym, e) {
                Ok(holds) => match truth(&holds) {
                    None if holds.free_symbols().is_empty() => truth(&equations_of_numbers(&holds)?),
                    known => known,
                },
                Err(raised) if is_non_real_comparison(&raised) => Some(false),
                Err(raised) => return Err(raised),
            };
            match holds {
                Some(true) => kept.push(e.clone()),
                None => undecided.push(e.clone()),
                Some(false) => {}
            }
        }
        if undecided.is_empty() {
            return Ok(finite_set(&kept));
        }
        know = Some(finite_set(&kept));
        base = finite_set(&undecided);
    } else if matches!(base.head(), Head::PointSet)
        && matches!(sym.head(), Head::Tuple)
        && base.args().iter().all(|point| point.args().len() == unknown.len())
    {
        // (the points of a system as well: ConditionSet((x, y), 2 >= x**2, {(0, 1)}) stayed)
        let mut sure: Vec<Basic> = Vec::new();
        let mut open: Vec<Basic> = Vec::new();
        for point in base.args() {
            let at_point: HashMap<Basic, Basic> = unknown.iter().cloned().zip(point.args().iter().cloned()).collect();
            let holds: Option<bool> = match xreplace_evaluated(&cond, &at_point) {
                Ok(holds) => truth(&holds),
                Err(raised) if is_non_real_comparison(&raised) => Some(false),
                Err(raised) => return Err(raised),
            };
            match holds {
                Some(true) => sure.push(point.clone()),
                None => open.push(point.clone()),
                Some(false) => {}
            }
        }
        if open.is_empty() {
            return point_set(&sure);
        }
        know = Some(point_set(&sure)?);
        base = point_set(&open)?;
    }
    if matches!(base.head(), Head::ConditionSet) {
        let (s, c, b) = (base.args()[0].clone(), base.args()[1].clone(), base.args()[2].clone());
        let inner: Vec<Basic> = unknowns(&s)?;
        let c_free: BTreeSet<Basic> = c.free_symbols();
        let cond_free: BTreeSet<Basic> = cond.free_symbols();
        if s == sym {
            cond = and_(&[cond, c]);
            base = b;
        } else if !unknown.iter().any(|u| c_free.contains(u)) {
            let reps: HashMap<Basic, Basic> = inner.iter().cloned().zip(unknown.iter().cloned()).collect();
            cond = and_(&[cond, xreplace_evaluated(&c, &reps)?]);
            base = b;
        } else if !inner.iter().any(|v| cond_free.contains(v)) {
            let reps: HashMap<Basic, Basic> = unknown.iter().cloned().zip(inner.iter().cloned()).collect();
            sym = xreplace_evaluated(&sym, &reps)?;
            cond = and_(&[xreplace_evaluated(&cond, &reps)?, c]);
            base = b;
        }
    }
    if truth(&cond) == Some(false) {
        // (the conditions of nested sets which contradict each other:
        // Eq(c, 0) under Ne(c, 0))
        return Ok(know.unwrap_or_else(empty_set));
    }
    if matches!(cond.head(), Head::Contains) && sym == cond.args()[0] {
        let member_of: Basic = cond.args()[1].clone();
        return intersection(&[member_of, base]);
    }
    let rv: Basic = condition_set_node(&sym, &cond, &base);
    match know {
        None => Ok(rv),
        Some(k) => union(&[k, rv]),
    }
}

// ---------------------------------------------------------------------------
// intersections, unions and complements (the intersection with a set which
// is not a condition set is SymPy's rule; the others are not SymPy's)

/// Dummies of the shape of the unknown of the condition set `c`
/// (`_fresh_unknown`).
fn fresh_unknown(c: &Basic) -> PolyResult<Basic> {
    let sym: &Basic = &c.args()[0];
    let fresh = |s: &Basic| crate::core::symbol::Dummy::new(&crate::core::symbol::name_key(s), &[]).0;
    if sym.is_symbol() {
        return Ok(fresh(sym));
    }
    Ok(Basic::new(Head::Tuple, unknowns(sym)?.iter().map(fresh).collect()))
}

/// The condition of `c` on `unknown`, of the same shape as its own
/// (`_renamed`).
fn renamed(c: &Basic, unknown: &Basic) -> PolyResult<Basic> {
    // (an unknown which keeps its name is no replacement: equal symbols may be two nodes here, and a membership whose
    // arguments were rebuilt would be evaluated, where the Python keeps the node)
    let pairs = unknowns(&c.args()[0])?.into_iter().zip(unknowns(unknown)?);
    let rule: HashMap<Basic, Basic> = pairs.filter(|(old, new)| old != new).collect();
    if rule.is_empty() {
        return Ok(c.args()[1].clone());
    }
    xreplace_evaluated(&c.args()[1], &rule)
}

/// An unknown for a condition set made of `a` and `b`: that of `a` when it is
/// free in neither `b` nor the base set of `a`, dummies otherwise; `None` when
/// `b` is a condition set whose unknown has another shape (`_common_unknown`).
fn common_unknown(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    let sym: &Basic = &a.args()[0];
    let symbols: Vec<Basic> = unknowns(sym)?;
    if matches!(b.head(), Head::ConditionSet) {
        let other: &Basic = &b.args()[0];
        if unknowns(other)?.len() != symbols.len() || sym.is_symbol() != other.is_symbol() {
            return Ok(None);
        }
    }
    let (in_b, in_base): (BTreeSet<Basic>, BTreeSet<Basic>) = (b.free_symbols(), a.args()[2].free_symbols());
    if symbols.iter().any(|s| in_b.contains(s) || in_base.contains(s)) {
        return fresh_unknown(a).map(Some);
    }
    Ok(Some(sym.clone()))
}

/// `None` for a `TypeError` (the `except TypeError` of the rules below).
fn unless_type_error(found: PolyResult<Option<Basic>>) -> PolyResult<Option<Basic>> {
    match found {
        Err(PolyError::Type(_)) => Ok(None),
        other => other,
    }
}

/// `a & b` for a condition set `a`: the condition set of the intersection of
/// the base sets, with both conditions for two condition sets (SymPy keeps
/// `Intersection` of two condition sets), `None` otherwise
/// (`_condition_intersection`).
pub(crate) fn condition_intersection(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    if !matches!(a.head(), Head::ConditionSet) {
        return Ok(None);
    }
    let Some(unknown) = common_unknown(a, b)? else {
        return Ok(None);
    };
    let meet = || -> PolyResult<Option<Basic>> {
        let base: &Basic = &a.args()[2];
        if matches!(b.head(), Head::ConditionSet) {
            let both: Basic = and_(&[renamed(a, &unknown)?, renamed(b, &unknown)?]);
            return condition_set(&unknown, &both, &intersection(&[base.clone(), b.args()[2].clone()])?).map(Some);
        }
        // PORTED FROM SYMPY: sympy/sets/handlers/intersection.py:intersection_sets (ConditionSet, Set)
        let condition: Basic = renamed(a, &unknown)?;
        condition_set(&unknown, &condition, &intersection(&[base.clone(), b.clone()])?).map(Some)
    };
    unless_type_error(meet())
}

/// `a | b` for two condition sets with the same base set whose conditions are
/// on the parameters only (cases): the condition set of either condition; for
/// two memberships of one expression, the membership of the union (`None`
/// otherwise: an `Or` of two conditions on the unknown is no simpler than the
/// union) (`_condition_union`).
pub(crate) fn condition_union(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    if !matches!(a.head(), Head::ConditionSet) || !matches!(b.head(), Head::ConditionSet) || a.args()[2] != b.args()[2]
    {
        return Ok(None);
    }
    let Some(unknown) = common_unknown(a, b)? else {
        return Ok(None);
    };
    let base: &Basic = &a.args()[2];
    let (first, second): (Basic, Basic) = (renamed(a, &unknown)?, renamed(b, &unknown)?);
    let join = || -> PolyResult<Option<Basic>> {
        if matches!(first.head(), Head::Contains)
            && matches!(second.head(), Head::Contains)
            && first.args()[0] == second.args()[0]
        {
            // (one membership of the union, kept as a membership where it is not decided: Mod(x, 2*pi) in (0, pi/4] or
            // in (pi/4, pi/2) is in (0, pi/2))
            let element: &Basic = &first.args()[0];
            let joined: Basic = union(&[first.args()[1].clone(), second.args()[1].clone()])?;
            let found: Basic = contains(&joined, element)?;
            let member: Basic = if truth(&found).is_some() {
                found
            } else {
                contains_node(element, &joined)
            };
            return condition_set(&unknown, &member, base).map(Some);
        }
        let symbols: Vec<Basic> = unknowns(&unknown)?;
        let (in_first, in_second): (BTreeSet<Basic>, BTreeSet<Basic>) = (first.free_symbols(), second.free_symbols());
        if symbols.iter().any(|s| in_first.contains(s) || in_second.contains(s)) {
            return Ok(None);
        }
        condition_set(&unknown, &or_(&[first.clone(), second.clone()]), base).map(Some)
    };
    unless_type_error(join())
}

/// `a - b` for a condition set `a`: the condition set of the complement of its
/// base set (`None` otherwise) (`_condition_complement`).
pub(crate) fn condition_complement(a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    if !matches!(a.head(), Head::ConditionSet) {
        return Ok(None);
    }
    let Some(unknown) = common_unknown(a, b)? else {
        return Ok(None);
    };
    let left = || -> PolyResult<Option<Basic>> {
        let condition: Basic = renamed(a, &unknown)?;
        condition_set(&unknown, &condition, &complement(&a.args()[2], b)?).map(Some)
    };
    unless_type_error(left())
}
