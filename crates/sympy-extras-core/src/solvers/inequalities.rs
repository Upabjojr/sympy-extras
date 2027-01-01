//! Port of `sympy_extras/solvers/inequalities.py` (SymPy's
//! `_solve_inequality`): a relational solved for one variable; linear
//! ones by dividing out the coefficient of known sign (with the conditions
//! at the infinities and at the lost denominators), rational ones with
//! rational coefficients by the CAD, the others by the native
//! transcendental solver; and the entry points of the inequalities in one or
//! several unknowns ([`inequality_set`], [`solve_univariate_inequality`],
//! [`reduce_inequalities`]), with the forms which
//! [`crate::assumptions::solve::solve`] leaves unsolved solved by the
//! `inequalities_*` modules ([`solve_unsolved_univariate`]).

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{factors_of, is, terms_of};
use crate::error::{PolyError, PolyResult};
use crate::solvers::transcendental::relation;

type R = PolyResult<Basic>;

fn true_() -> Basic {
    crate::core::logic::boolean(true)
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}

fn expanded_terms(e: &Basic, s: &Basic) -> PolyResult<Option<Vec<(Basic, i64)>>> {
    let ex: Basic = crate::core::function::expand_default(e)?;
    let mut found: Vec<(Basic, i64)> = Vec::new();
    for t in terms_of(&ex) {
        let (c, k) = crate::solvers::solvers::as_coeff_exponent(&t, s)?;
        let kv: Option<i64> = if k.is_integer_value() {
            k.as_rational()
                .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
        } else {
            None
        };
        match kv {
            Some(v) if v >= 0 && !c.has(s) => found.push((c, v)),
            _ => return Ok(None),
        }
    }
    Ok(Some(found))
}

fn degree(e: &Basic, s: &Basic) -> PolyResult<Option<i64>> {
    Ok(expanded_terms(e, s)?.map(|ts| ts.iter().map(|(_, k)| *k).max().unwrap_or(0).max(0)))
}

/// The truth of `ie` at `s = value` (`nan` for a type error), `None`
/// when undecided (`_classify`).
fn classify(ie: &Basic, s: &Basic, value: &Basic) -> PolyResult<Option<Basic>> {
    let v: Basic = match crate::core::subs::subs(ie, s, value) {
        Ok(v) => v,
        Err(PolyError::Type(_)) => return Ok(Some(Basic::nan())),
        Err(e) => return Err(e),
    };
    if matches!(v.head(), Head::NaN) {
        return Ok(Some(v));
    }
    if !is_true(&v) && !is_false(&v) {
        return Ok(None);
    }
    Ok(Some(v))
}

fn classify_is(ie: &Basic, s: &Basic, value: &Basic, truth: bool) -> PolyResult<bool> {
    Ok(classify(ie, s, value)?.is_some_and(|v| if truth { is_true(&v) } else { is_false(&v) }))
}

fn rel_parts(ie: &Basic) -> (RelOp, Basic, Basic) {
    let Head::Relational(op) = ie.head() else {
        unreachable!("a relation")
    };
    (*op, ie.args()[0].clone(), ie.args()[1].clone())
}

pub(super) fn reversed_op(op: RelOp) -> RelOp {
    match op {
        RelOp::Lt => RelOp::Gt,
        RelOp::Le => RelOp::Ge,
        RelOp::Gt => RelOp::Lt,
        RelOp::Ge => RelOp::Le,
        other => other,
    }
}

fn rational_set(ie: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    let (op, l, r) = rel_parts(ie);
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(
        &crate::core::add::sub(&l, &r)?,
        false,
        true,
    )?)?;
    for part in [&numerator, &denominator] {
        match expanded_terms(part, s)? {
            Some(ts) if ts.iter().all(|(c, _)| is(c, Predicate::rational) == Some(true)) => {}
            _ => return Ok(None),
        }
    }
    // the denominators which together cancelled (x - 1 in (2*x - 2)/(x - 1)) vanish where ie is not defined
    let mut kept: Vec<Basic> = Vec::new();
    for d in denominators(&crate::core::add::sub(&l, &r)?)? {
        if !d.has(s) {
            continue;
        }
        match expanded_terms(&d, s)? {
            Some(ts) if ts.iter().all(|(c, _)| is(c, Predicate::rational) == Some(true)) => kept.push(d),
            _ => return Ok(None),
        }
    }
    if denominator.has(s) {
        kept.push(denominator.clone());
    }
    let mut parts: Vec<Basic> = vec![relation(
        op,
        &crate::core::mul::mul(&[numerator.clone(), denominator.clone()])?,
        &Basic::zero(),
    )?];
    for d in &kept {
        parts.push(crate::core::relational::ne(d, &Basic::zero())?);
    }
    let formula: Basic = crate::core::logic::and_(&parts);
    Ok(Some(crate::polys::roots::in_radicals(
        &crate::polys::cad::qe::solution_set(&formula, s, &[], None, true)?,
    )?))
}

fn plain(t: &Basic) -> bool {
    match t.head() {
        Head::EmptySet | Head::FiniteSet | Head::Interval | Head::Reals => true,
        Head::Union => t.args().iter().all(plain),
        _ => false,
    }
}

fn transcendental_set(ie: &Basic, s: &Basic) -> R {
    // the zero-set solver of assumptions/analysis
    let solver = |formula: &Basic, v: &Basic| crate::assumptions::analysis::native_solver_pub(formula, v);
    let solved: Option<Basic> =
        crate::solvers::transcendental::solve_transcendental(ie, s, Some(&solver), None, false)?;
    match solved {
        Some(set) if plain(&set) => Ok(set),
        _ => Err(PolyError::NotImplemented(format!(
            "The inequality {} cannot be solved for {}",
            ie, s
        ))),
    }
}

fn nonlinear(ie: &Basic, s: &Basic) -> R {
    use crate::core::relational as rl;
    let solved: Basic = match rational_set(ie, s)? {
        Some(set) => set,
        None => transcendental_set(ie, s)?,
    };
    let mut rv: Basic = crate::sets::sets::as_relational(&solved, s)?;
    let (oo, moo) = (Basic::oo(), Basic::negative_oo());
    let okoo: bool = classify_is(ie, s, &oo, true)?;
    if okoo && classify_is(&rv, s, &oo, false)? {
        rv = crate::core::subs::subs(&rv, &rl::lt(s, &oo)?, &true_())?;
    }
    let oknoo: bool = classify_is(ie, s, &moo, true)?;
    if oknoo && classify_is(&rv, s, &moo, false)? {
        rv = crate::core::subs::subs(&rv, &rl::lt(&moo, s)?, &true_())?;
        rv = crate::core::subs::subs(&rv, &rl::gt(s, &moo)?, &true_())?;
    }
    if is_true(&rv) {
        rv = if okoo { rl::le(s, &oo)? } else { rl::lt(s, &oo)? };
        if !oknoo {
            rv = crate::core::logic::and_(&[rl::lt(&moo, s)?, rv]);
        }
    }
    Ok(rv)
}

/// The factors of the denominators of every subexpression (`denoms`),
/// those which a cancellation removes included.
pub fn denominators(b: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for p in b.preorder() {
        if matches!(p.head(), Head::Relational(_) | Head::Tuple) || crate::core::logic::is_boolean(&p) {
            continue;
        }
        let d: Basic = crate::simplify::radsimp::denom_of(&p)?;
        if d == Basic::one() {
            continue;
        }
        for f in factors_of(&d) {
            if !found.contains(&f) {
                found.push(f);
            }
        }
    }
    Ok(found)
}

/// A condition of definition (a relation, or a Boolean combination of
/// relations) solved for `s` by [`solve_inequality`] (`_solved_condition`).
fn solved_condition(c: &Basic, s: &Basic) -> R {
    if matches!(c.head(), Head::And | Head::Or) {
        let parts: Vec<Basic> = c
            .args()
            .iter()
            .map(|a| solved_condition(a, s))
            .collect::<PolyResult<_>>()?;
        return Ok(if matches!(c.head(), Head::And) {
            crate::core::logic::and_(&parts)
        } else {
            crate::core::logic::or_(&parts)
        });
    }
    solve_inequality(c, s)
}

/// `ie` solved for `s` (`_solve_inequality`); `NotImplemented` when it is
/// not solved.
///
/// Departures from SymPy (sympy/sympy#32063): the coefficient of `s` in an
/// inequality is divided out only when it is known positive or known negative,
/// which makes it finite (`x/y**2 > 1` for a real `y` and `p*x > 1` for an
/// `extended_positive` `p` are returned as they are; SymPy reversed them); a
/// value of `s` at which a denominator which the result lost vanishes is
/// excluded unless it is known not to satisfy the result (`x*(y/x - 1) < 0` is
/// `(x > y) & Ne(x, 0)`); and the conditions of definition of terms which
/// cancel in `lhs - rhs` are kept (`1/x < 1 + 1/x` is `Ne(x, 0)`, not `True`).
pub fn solve_inequality(ie: &Basic, s: &Basic) -> R {
    use crate::core::relational as rl;
    if !matches!(ie.head(), Head::Relational(_)) || !ie.free_symbols().contains(s) {
        return Ok(ie.clone());
    }
    let real: BTreeSet<Basic> = ie
        .free_symbols()
        .into_iter()
        .filter(|p| p == s || is(p, Predicate::real) == Some(true))
        .collect();
    let lost: Vec<Basic> = crate::solvers::domainrule::lost_conditions(ie, &real)?;
    if !lost.is_empty() {
        // the relation is solved as lhs - rhs op 0, which lost the conditions of definition of the terms which
        // cancelled: 1/x < 1 + 1/x is Ne(x, 0), not True (sympy/sympy#32063 IT2)
        let (op, l, r) = rel_parts(ie);
        let mut parts: Vec<Basic> = vec![solve_inequality(
            &relation(op, &crate::core::add::sub(&l, &r)?, &Basic::zero())?,
            s,
        )?];
        for c in &lost {
            parts.push(solved_condition(c, s)?);
        }
        return Ok(crate::core::logic::and_(&parts));
    }
    let mut ie: Basic = ie.clone();
    if ie.args()[1] == *s {
        ie = rl::reversed(&ie);
    }
    let (op, l, r) = rel_parts(&ie);
    if l == *s && !r.free_symbols().contains(s) {
        return Ok(ie);
    }
    let expr: Basic = crate::core::add::sub(&l, &r)?;
    let deg: Option<i64> = degree(&expr, s)?;
    if deg.is_none() || deg.is_some_and(|d| d > 1) {
        return nonlinear(&ie, s);
    }
    let mut conds: Vec<Basic> = Vec::new();
    let rv: Basic = if deg == Some(0) {
        relation(op, &crate::core::function::expand_default(&expr)?, &Basic::zero())?
    } else {
        let mut e: Basic = crate::core::function::expand_default(&expr)?;
        let (b, _) = crate::core::expr::as_independent(&e, s, true)?;
        e = crate::core::add::sub(&e, &b)?;
        let mut rhs: Basic = crate::core::add::sub(&Basic::zero(), &b)?;
        let ef: Basic = crate::core::exprtools::factor_terms(&e, false, false, false, true)?;
        let (mut a, mut e2) = crate::core::expr::as_independent(&ef, s, false)?;
        // (a coefficient of an inequality is divided out when its sign is known: 1/y**2 is not known positive, it is
        // infinite at y = 0, and x/y**2 > 1 came back reversed as x < y**2, sympy/sympy#32063 IA1)
        let sign_unknown: bool = is(&a, Predicate::positive) != Some(true) && is(&a, Predicate::negative) != Some(true);
        if is(&a, Predicate::zero) != Some(false) || (sign_unknown && !matches!(op, RelOp::Ne | RelOp::Eq)) {
            e2 = ef.clone();
            a = Basic::one();
        }
        rhs = crate::core::mul::div(&rhs, &a)?;
        let rv: Basic = if is(&a, Predicate::positive) == Some(true) {
            relation(op, &e2, &rhs)?
        } else {
            relation(reversed_op(op), &e2, &rhs)?
        };
        let current: Vec<Basic> = denominators(&rv)?;
        for d in denominators(&ie)? {
            if current.contains(&d) {
                continue;
            }
            let c: Basic = solve_inequality(&rl::eq(&d, &Basic::zero())?, s)?;
            if matches!(c.head(), Head::Relational(RelOp::Eq))
                && c.args()[0] == *s
                // (also where this is not decided: x*(y/x - 1) < 0 is x > y without x = 0, sympy/sympy#32063 IA5)
                && !classify_is(&rv, s, &c.args()[1], false)?
            {
                conds.push(crate::core::logic::not_(&c));
            }
        }
        for i in [Basic::negative_oo(), Basic::oo()] {
            if classify_is(&rv, s, &i, true)? && !classify_is(&ie, s, &i, true)? {
                conds.push(if matches!(i.head(), Head::Infinity) {
                    rl::lt(s, &i)?
                } else {
                    rl::lt(&i, s)?
                });
            }
        }
        rv
    };
    conds.push(rv);
    Ok(crate::core::logic::and_(&conds))
}

/// Whether the error is one which the methods of the `inequalities_*` modules take
/// as a formula which is not solved (`except (NotImplementedError, ValueError,
/// TypeError)`); a part of the port which is missing is none.
pub(super) fn unsolved(e: &PolyError) -> bool {
    match e {
        PolyError::NotImplemented(message) => !message.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::Value(_) | PolyError::Type(_) => true,
        _ => false,
    }
}

/// The solutions of a formula in one unknown by
/// [`crate::assumptions::solve::solve`], `None` for an error which says that it
/// is not solved ([`unsolved`]).
pub(super) fn solution_set(formula: &Basic, v: &Basic, domain: &Basic) -> PolyResult<Option<Basic>> {
    solution_set_given(formula, v, &[], domain)
}

/// [`solution_set`] under assumptions.
pub(super) fn solution_set_given(
    formula: &Basic,
    v: &Basic,
    assumptions: &[Basic],
    domain: &Basic,
) -> PolyResult<Option<Basic>> {
    match crate::assumptions::solve::solve(
        std::slice::from_ref(formula),
        Some(std::slice::from_ref(v)),
        assumptions,
        Some(domain),
        false,
    ) {
        Ok(found) => Ok(Some(found)),
        Err(e) if unsolved(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether a set holds a `ConditionSet` (`found.has(ConditionSet)`).
pub(super) fn has_condition_set(s: &Basic) -> bool {
    s.preorder().iter().any(|n| matches!(n.head(), Head::ConditionSet))
}

/// Whether a formula in one unknown has a form which
/// [`solve_unsolved_univariate`] solves and [`crate::assumptions::solve::solve`]
/// leaves unsolved, or solves inexactly: a rounding function of the unknown
/// (`floor`, `ceiling`, `frac`, `Mod`), a power whose base and exponent both hold
/// it or two powers with different constant bases and the unknown in their
/// exponents, two logarithms of it or more, a conjunction of a periodic relation
/// with one which is not (`(x < 0) & (cos(x) >= 0)`, which the methods of `solve`
/// spent seconds on before leaving it as a `ConditionSet`)
/// (`unsolved_by_solve`).
pub fn unsolved_by_solve(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    let free: BTreeSet<Basic> = formula.free_symbols();
    if !free.contains(x) {
        return Ok(false);
    }
    let with_x = |kind: &dyn Fn(&Basic) -> bool| -> Vec<Basic> {
        let mut found: Vec<Basic> = formula.atoms(Some(kind));
        found.retain(|a| a.has(x));
        found
    };
    if !with_x(&super::inequalities_floor::is_rounding).is_empty() {
        // (with real parameters too: floor(x) > a is x >= floor(a) + 1)
        return Ok(free.iter().all(|s| s == x || is(s, Predicate::real) == Some(true)));
    }
    if free.len() != 1 {
        return Ok(false);
    }
    let bases: BTreeSet<Basic> = with_x(&|e: &Basic| e.is_pow())
        .iter()
        .filter(|p| p.args()[1].has(x))
        .map(|p| p.args()[0].clone())
        .collect();
    if bases.len() > 1 || bases.iter().any(|b| b.has(x)) {
        return Ok(true);
    }
    if with_x(&|e: &Basic| e.is_function(Function::Log)).len() > 1 {
        return Ok(true);
    }
    if matches!(formula.head(), Head::And) {
        // (inequalities: the ImageSets of periodic equations are solve's own)
        let mut kinds: BTreeSet<bool> = BTreeSet::new();
        let mut periodic_equation: bool = false;
        for a in formula.args() {
            let Head::Relational(op) = a.head() else { continue };
            let periodic: bool = periodic_relation(a, x)?;
            kinds.insert(periodic);
            periodic_equation |= periodic && matches!(op, RelOp::Eq | RelOp::Ne);
        }
        return Ok(kinds.len() == 2 && !periodic_equation);
    }
    Ok(false)
}

/// Whether `lhs - rhs` has a positive finite constant period in `x`
/// ([`crate::calculus::util::periodicity`]) (`_periodic_relation`).
fn periodic_relation(relation: &Basic, x: &Basic) -> PolyResult<bool> {
    let difference: Basic = crate::core::add::sub(&relation.args()[0], &relation.args()[1])?;
    if !difference.has(x) {
        return Ok(false);
    }
    let period: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::calculus::util::periodicity(&difference, x, false)
    })?
    .flatten();
    Ok(period.is_some_and(|period| {
        period.free_symbols().is_empty()
            && is(&period, Predicate::positive) == Some(true)
            && is(&period, Predicate::finite) == Some(true)
    }))
}

/// The real solutions of a formula in one real unknown and no parameter by the
/// methods of the `inequalities_*` modules: rounding functions by the cells of
/// their jumps ([`super::inequalities_floor::solve_floor_relations`], which also
/// solves one rounding function of `x` in a relation with real parameters,
/// `floor(x) > a`), `Max` and `Min` case by case ([`super::inequalities_cases::solve_by_cases_of_extrema`]),
/// products of positive powers by their logarithms and sums of logarithms by the
/// logarithm of a product ([`super::inequalities_logarithmic`]), sides constant
/// on each interval of their domain
/// ([`super::inequalities_cases::solve_by_constant_pieces`]), conjunctions conjunct
/// by conjunct, the periodic conjuncts over the region of the others
/// ([`super::inequalities_cases::solve_by_conjuncts`]), disjunctions disjunct by
/// disjunct ([`super::inequalities_cases::solve_by_disjuncts`]). `None` when none of
/// them applies or solves it (`solve_unsolved_univariate`).
pub fn solve_unsolved_univariate(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use super::inequalities_cases::{
        solve_by_cases_of_extrema, solve_by_conjuncts, solve_by_constant_pieces, solve_by_disjuncts,
    };
    use super::inequalities_floor::solve_floor_relations;
    use super::inequalities_logarithmic::{solve_by_combined_logarithms, solve_by_logarithms};
    let free: BTreeSet<Basic> = formula.free_symbols();
    if !free.contains(x) {
        return Ok(None);
    }
    if free.len() != 1 {
        // (real parameters: one rounding function of x in a relation, floor(x) > a, frac(x) < a)
        return solve_floor_relations(formula, x);
    }
    for method in [
        solve_floor_relations,
        solve_by_cases_of_extrema,
        solve_by_logarithms,
        solve_by_combined_logarithms,
        solve_by_constant_pieces,
        solve_by_conjuncts,
        solve_by_disjuncts,
    ] {
        let found: Option<Basic> = method(formula, x)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

/// Whether a solution set is explicit: every `ConditionSet` in it is a periodic
/// one, `Contains(Mod(x, P), S)` (`solve` writes `sin(x) > 0` so), none holds the
/// formula left unsolved (`is_solved`).
pub fn is_solved(s: &Basic) -> bool {
    s.preorder()
        .iter()
        .filter(|c| matches!(c.head(), Head::ConditionSet))
        .all(|c| {
            c.args()[1]
                .preorder()
                .iter()
                .any(|m| m.is_function(Function::Mod) && m.args()[0] == c.args()[0])
        })
}

/// The set of the values of `x` in `domain` (the reals by default) at which the
/// formula holds: [`crate::assumptions::solve::solve`], with the forms which it
/// leaves unsolved solved by [`solve_unsolved_univariate`], and over the integers
/// the bounded sets listed and the unbounded ones written as ranges with integer
/// ends ([`super::inequalities_integers::integer_points`]). `floor(x) > x/2` is
/// `[1, oo)`, `x**2 < 10` over the integers `{-3, ..., 3}` (`inequality_set`).
pub fn inequality_set(formula: &Basic, x: &Basic, domain: Option<&Basic>) -> R {
    use std::collections::HashMap;
    let where_: Basic = domain.cloned().unwrap_or_else(crate::sets::sets::reals);
    let over_reals: bool = matches!(where_.head(), Head::Reals);
    // (the unknown made real for the methods, and back unevaluated: a periodic answer is Contains(Mod(x, P), S) for a
    // plain x too)
    let real: Basic = crate::core::symbol::Symbol::new(&crate::core::symbol::name_key(x), &[(Predicate::real, true)]).0;
    let renamed: Basic =
        crate::core::function::xreplace_evaluated(formula, &HashMap::from([(x.clone(), real.clone())]))?;
    let back: HashMap<Basic, Basic> = HashMap::from([(real.clone(), x.clone())]);
    if over_reals && unsolved_by_solve(&renamed, &real)? {
        if let Some(found) = solve_unsolved_univariate(&renamed, &real)? {
            return Ok(found.xreplace(&back));
        }
    }
    let result: Basic = crate::assumptions::solve::solve(
        std::slice::from_ref(formula),
        Some(std::slice::from_ref(x)),
        &[],
        Some(&where_),
        false,
    )?;
    if matches!(where_.head(), Head::Integers) {
        return super::inequalities_integers::integer_points(&result);
    }
    if over_reals && !is_solved(&result) {
        if let Some(found) = solve_unsolved_univariate(&renamed, &real)?.filter(is_solved) {
            return Ok(found.xreplace(&back));
        }
    }
    Ok(result)
}

/// SymPy's `solve_univariate_inequality(expr, gen)` (with `relational=True`): the
/// set of [`inequality_set`] as a relation in `gen`. `NotImplemented` when the
/// inequality is not solved.
///
/// Departure from SymPy: a periodic inequality is solved over the whole real line
/// (`sin(x) > 0` is `Contains(Mod(x, 2*pi), Interval.open(0, pi))`), SymPy answers
/// over one period (`solve_univariate_inequality`).
pub fn solve_univariate_inequality(expr: &Basic, gen: &Basic, domain: Option<&Basic>) -> R {
    let found: Basic = inequality_set(expr, gen, domain)?;
    if !is_solved(&found) {
        return Err(PolyError::NotImplemented(format!(
            "The inequality {} cannot be solved for {}",
            expr, gen
        )));
    }
    let mut relations: Vec<Basic> = Vec::new();
    for part in subsets(&found) {
        if matches!(part.head(), Head::ConditionSet)
            && matches!(part.args()[2].head(), Head::Reals)
            && part.args()[0].is_symbol()
        {
            // (a periodic set: its condition alone, -oo < x < oo said nothing)
            let rule = std::collections::HashMap::from([(part.args()[0].clone(), gen.clone())]);
            relations.push(crate::core::function::xreplace_evaluated(&part.args()[1], &rule)?);
        } else {
            relations.push(crate::sets::sets::as_relational(&part, gen)?);
        }
    }
    Ok(crate::core::logic::or_(&relations))
}

/// The members of a union, itself for another set (`_subsets`).
fn subsets(s: &Basic) -> Vec<Basic> {
    if matches!(s.head(), Head::Union) {
        return s.args().iter().flat_map(subsets).collect();
    }
    vec![s.clone()]
}

/// SymPy's `reduce_inequalities`: a system of inequalities (and equations) over the
/// reals as a condition, for one unknown its intervals and points as relations,
/// for several the cylindrical description of
/// [`crate::assumptions::solve::solve`] (the first unknown bounded by numbers, the
/// next ones by functions of those before). The unknowns are the free symbols when
/// none are given; one unknown may be given as a bare symbol in the Python, a slice
/// of one here. `NotImplemented` when the system is not solved
/// (`reduce_inequalities`).
pub fn reduce_inequalities(statements: &[Basic], symbols: &[Basic]) -> R {
    let formula: Basic = crate::core::logic::and_(statements);
    let unknowns: Vec<Basic> = if symbols.is_empty() {
        let mut free: Vec<Basic> = formula.free_symbols().into_iter().collect();
        free.sort_by_cached_key(crate::core::symbol::name_key);
        free
    } else {
        symbols.to_vec()
    };
    if let [unknown] = unknowns.as_slice() {
        return solve_univariate_inequality(&formula, unknown, None);
    }
    let found: Basic = crate::assumptions::solve::solve(
        statements,
        Some(&unknowns),
        &[],
        Some(&crate::sets::sets::reals()),
        false,
    )?;
    system_condition(&found, statements, &unknowns)
}

/// The set of points `part` as a condition on the unknowns (the `condition` of
/// `reduce_inequalities`).
fn system_condition(part: &Basic, statements: &[Basic], unknowns: &[Basic]) -> R {
    use crate::core::logic::{and_, or_};
    match part.head() {
        Head::EmptySet => Ok(crate::core::logic::boolean(false)),
        Head::Union => {
            let members: Vec<Basic> = part
                .args()
                .iter()
                .map(|a| system_condition(a, statements, unknowns))
                .collect::<PolyResult<_>>()?;
            Ok(or_(&members))
        }
        Head::ConditionSet if matches!(part.args()[0].head(), Head::Tuple) && part.args()[0].args() == unknowns => {
            Ok(part.args()[1].clone())
        }
        Head::PointSet => {
            let mut points: Vec<Basic> = Vec::new();
            for point in part.args() {
                let equations: Vec<Basic> = unknowns
                    .iter()
                    .zip(point.args())
                    .map(|(u, v)| crate::core::relational::eq(u, v))
                    .collect::<PolyResult<_>>()?;
                points.push(and_(&equations));
            }
            Ok(or_(&points))
        }
        _ => {
            let listed = |items: &[Basic]| -> String {
                let texts: Vec<String> = items.iter().map(|e| e.to_string()).collect();
                format!("[{}]", texts.join(", "))
            };
            Err(PolyError::NotImplemented(format!(
                "The system {} cannot be reduced for {}",
                listed(statements),
                listed(unknowns)
            )))
        }
    }
}
