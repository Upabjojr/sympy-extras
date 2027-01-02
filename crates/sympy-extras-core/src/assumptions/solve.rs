//! Port of `sympy_extras/assumptions/solve.py`: equations and inequalities
//! solved under assumptions. One unknown: the CAD for polynomial
//! formulas, the transcendental solver, the periodic formulas tile by
//! tile, the native `solveset` (with the rational equations by
//! `solveset_rational`), the isolated real roots; several: integer linear
//! systems, regular chains, the CAD, SymPy's substitution method; with
//! `cases`, the parametric discussions. The solutions respect the flags
//! of the unknowns.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::assumptions::ask::{evaluate, facts_of};
use crate::assumptions::facts::{conjuncts, normalize, to_polynomial, Facts};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::core::function::xreplace_evaluated;
use crate::core::logic::{and_, boolean, is_boolean};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::sets::conditionset::condition_set;
use crate::sets::sets as st;
use crate::solvers::domainrule::{lost_conditions, pieces_by_domain_rule, DomainRule};
use crate::solvers::inequalities::{is_solved, solve_unsolved_univariate, unsolved_by_solve};
use crate::solvers::inequalities_integers::{integer_points, solve_over_integers, tightened_over_integers};
use crate::solvers::solvers::SignOp;

type R = PolyResult<Basic>;
type Truth = Option<bool>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}
fn true_() -> Basic {
    boolean(true)
}
fn reals() -> Basic {
    st::reals()
}
fn complexes() -> Basic {
    Basic::atom(Head::Complexes)
}
fn empty() -> Basic {
    Basic::atom(Head::EmptySet)
}
fn rel(b: &Basic) -> Option<RelOp> {
    match b.head() {
        Head::Relational(op) => Some(*op),
        _ => None,
    }
}
fn sorted_symbols(s: &BTreeSet<Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = s.iter().filter(|x| x.is_symbol()).cloned().collect();
    v.sort_by_key(crate::core::symbol::name_key);
    v
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn is_subset_reals(s: &Basic) -> PolyResult<bool> {
    Ok(st::is_subset(s, &reals())? == Some(true))
}

fn as_statement(item: &Basic) -> R {
    if is_boolean(item) {
        return Ok(item.clone());
    }
    if crate::sets::sets::is_set(item) || matches!(item.head(), Head::Tuple) {
        return Err(PolyError::Type(format!(
            "an equation or a Boolean is expected, got {}",
            item
        )));
    }
    crate::core::relational::eq(item, &int(0))
}

/// `x in s`, decided when the set decides it (`_membership`).
fn membership(x: &Basic, s: &Basic) -> R {
    let found: Basic = st::contains(s, x)?;
    if is_true(&found) || is_false(&found) {
        return Ok(found);
    }
    Ok(Basic::new(Head::Contains, vec![x.clone(), s.clone()]))
}

fn unevaluated(s: &Basic) -> bool {
    if matches!(s.head(), Head::Intersection | Head::Complement) {
        return true;
    }
    s.args().iter().filter(|a| st::is_set(a)).any(unevaluated)
}

fn evaluated_set(s: &Basic) -> R {
    if !unevaluated(s) {
        return Ok(s.clone());
    }
    evaluate_operations(s)
}

fn evaluate_operations(s: &Basic) -> R {
    match s.head() {
        Head::Union => {
            let parts: Vec<Basic> = s.args().iter().map(evaluate_operations).collect::<PolyResult<_>>()?;
            st::union(&parts)
        }
        Head::Complement => st::complement(&evaluate_operations(&s.args()[0])?, &evaluate_operations(&s.args()[1])?),
        Head::Intersection => {
            let parts: Vec<Basic> = s.args().iter().map(evaluate_operations).collect::<PolyResult<_>>()?;
            let mut result: Basic = parts[0].clone();
            for other in &parts[1..] {
                result = intersect_two(&result, other)?;
            }
            Ok(result)
        }
        _ => Ok(s.clone()),
    }
}

fn intersect_two(a: &Basic, b: &Basic) -> R {
    let plain: Basic = st::intersection(&[a.clone(), b.clone()])?;
    if !matches!(plain.head(), Head::Intersection) {
        return Ok(plain);
    }
    for (first, second) in [(a, b), (b, a)] {
        if let Some(kept) = numbers_under_inequations(first, second)? {
            return intersect_two(&first.args()[2], &kept);
        }
        if matches!(first.head(), Head::ConditionSet) {
            let base: Basic = intersect_two(&first.args()[2], second)?;
            return condition_set(&first.args()[0], &first.args()[1], &base);
        }
        if matches!(first.head(), Head::FiniteSet) {
            return filtered_elements(first, second, &plain);
        }
        if matches!(first.head(), Head::ImageSet) && matches!(second.head(), Head::Interval) {
            if let Some(found) = image_in(first, second)? {
                return Ok(found);
            }
        }
    }
    Ok(plain)
}

/// The numbers of the finite set `numbers` at which the condition of the
/// condition set `conditional` holds, a conjunction of inequations
/// `Ne(x + 1, 0)` (of the poles of a rational equation) in its unknown alone,
/// decided by their values (the roots in radicals of
/// `2 + (-x**4 + 2*x**3 + 4*x - 5)/(x + 1) = 0` were left under the
/// condition); `None` for other sets or where one is not decided (a part of
/// `_intersect_two`).
fn numbers_under_inequations(conditional: &Basic, numbers: &Basic) -> PolyResult<Option<Basic>> {
    if !matches!(conditional.head(), Head::ConditionSet) || !matches!(numbers.head(), Head::FiniteSet) {
        return Ok(None);
    }
    let (unknown, condition) = (&conditional.args()[0], &conditional.args()[1]);
    if !unknown.is_symbol()
        || condition.free_symbols() != BTreeSet::from([unknown.clone()])
        || !numbers.args().iter().all(crate::core::assumptions::is_number)
        || !conjuncts(condition).iter().all(|c| rel(c) == Some(RelOp::Ne))
    {
        return Ok(None);
    }
    let mut kept: Vec<Basic> = Vec::new();
    for e in numbers.args() {
        match numeric_instance(condition, unknown, e, None)? {
            None => return Ok(None),
            Some(true) => kept.push(e.clone()),
            Some(false) => {}
        }
    }
    Ok(Some(st::finite_set(&kept)))
}

fn membership_truth(e: &Basic, s: &Basic) -> PolyResult<Truth> {
    let found: Basic = st::contains(s, e)?;
    if is_true(&found) {
        return Ok(Some(true));
    }
    if is_false(&found) {
        return Ok(Some(false));
    }
    if matches!(s.head(), Head::FiniteSet) {
        for k in s.args() {
            if same_number(e, k)? {
                return Ok(Some(true));
            }
        }
        return Ok(None);
    }
    if matches!(s.head(), Head::Interval) && crate::core::assumptions::is_number(e) {
        use crate::solvers::isolation::compare_points;
        if clearly_not_real(e)? {
            return Ok(Some(false));
        }
        let (start, end, left_open, right_open) = st::interval_parts(s);
        // (an end which is not known to be finite, -a for a parameter which is not known to be real, is no
        // infinite end: both roots of x**2 = 4 were kept beside x < -a, for every a)
        let infinite = |v: &Basic| is(v, Predicate::infinite) == Some(true);
        let low: Option<i32> = if infinite(&start) {
            Some(1)
        } else {
            compare_points(e, &start)?
        };
        let high: Option<i32> = if infinite(&end) {
            Some(1)
        } else {
            compare_points(&end, e)?
        };
        let (Some(low), Some(high)) = (low, high) else {
            return Ok(None);
        };
        if low < 0 || high < 0 || (low == 0 && left_open) || (high == 0 && right_open) {
            return Ok(Some(false));
        }
        return Ok(Some(true));
    }
    Ok(None)
}

fn filtered_elements(elements: &Basic, other: &Basic, unevaluated_: &Basic) -> R {
    let mut kept: Vec<Basic> = Vec::new();
    for e in elements.args() {
        match membership_truth(e, other)? {
            None => return Ok(unevaluated_.clone()),
            Some(true) => kept.push(e.clone()),
            Some(false) => {}
        }
    }
    Ok(if kept.is_empty() {
        empty()
    } else {
        st::finite_set(&kept)
    })
}

const MAX_INTEGERS: i64 = 10000;

fn integer_bounds(low: &Basic, high: &Basic) -> Option<(i64, i64)> {
    let finite = |v: &Basic| is(v, Predicate::finite) == Some(true);
    let lo = if finite(low) {
        crate::numeric::reliable_complex(low, 30, &[])
    } else {
        None
    }?;
    let hi = if finite(high) {
        crate::numeric::reliable_complex(high, 30, &[])
    } else {
        None
    }?;
    let (m, n) = (lo.0.floor() as i64 - 1, hi.0.ceil() as i64 + 1);
    if n - m > MAX_INTEGERS {
        return None;
    }
    Some((m, n))
}

fn image_in(image: &Basic, region: &Basic) -> PolyResult<Option<Basic>> {
    // ImageSet(Tuple(variables), image, base_sets...)
    let variables: &[Basic] = image.args()[0].args();
    let expression: &Basic = &image.args()[1];
    let bases: &[Basic] = &image.args()[2..];
    if variables.len() != 1 || bases.len() != 1 || !matches!(bases[0].head(), Head::Integers) || is_boolean(expression)
    {
        return Ok(None);
    }
    let (start, end, _, _) = st::interval_parts(region);
    let finite = |v: &Basic| is(v, Predicate::finite) == Some(true);
    if !(finite(&start) && finite(&end)) {
        return Ok(None);
    }
    let k: &Basic = &variables[0];
    let a: Basic = crate::core::function::derivative(expression, k)?;
    if a.has(k)
        || !crate::core::assumptions::is_number(&a)
        || is(&a, Predicate::real) != Some(true)
        || is(&a, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    let b: Basic = crate::core::subs::subs(expression, k, &int(0))?;
    if !crate::core::assumptions::is_number(&b) || is(&b, Predicate::real) != Some(true) {
        return Ok(None);
    }
    let positive: bool = is(&a, Predicate::positive) == Some(true);
    let negative: bool = is(&a, Predicate::negative) == Some(true);
    if !positive && !negative {
        return Ok(None);
    }
    let mut low: Basic = crate::core::mul::div(&sub(&start, &b)?, &a)?;
    let mut high: Basic = crate::core::mul::div(&sub(&end, &b)?, &a)?;
    if negative {
        std::mem::swap(&mut low, &mut high);
    }
    let Some((m, n)) = integer_bounds(&low, &high) else {
        return Ok(None);
    };
    let mut kept: Vec<Basic> = Vec::new();
    for j in m..=n {
        let point: Basic = crate::core::subs::subs(expression, k, &int(j))?;
        match membership_truth(&point, region)? {
            None => return Ok(None),
            Some(true) => kept.push(point),
            Some(false) => {}
        }
    }
    Ok(Some(if kept.is_empty() {
        empty()
    } else {
        st::finite_set(&kept)
    }))
}

fn intersect(sets: &[Basic]) -> R {
    evaluated_set(&st::intersection(sets)?)
}

fn domain_set(facts: &Facts, symbols: &[Basic], domain: Option<&Basic>) -> PolyResult<Basic> {
    if let Some(d) = domain {
        let named: bool = matches!(
            d.head(),
            Head::Reals | Head::Integers | Head::Naturals | Head::Naturals0 | Head::Rationals | Head::Complexes
        );
        if named || is_subset_reals(d)? {
            return Ok(d.clone());
        }
    }
    if symbols.iter().all(|s| facts.real.contains(s)) {
        return Ok(reals());
    }
    Ok(complexes())
}

fn solveset_(formula: &Basic, x: &Basic, domain: &Basic) -> R {
    match formula.head() {
        Head::BooleanTrue => return Ok(domain.clone()),
        Head::BooleanFalse => return Ok(empty()),
        Head::And => {
            let inequations: Vec<Basic> = formula
                .args()
                .iter()
                .filter(|a| rel(a) == Some(RelOp::Ne) && a.free_symbols().contains(x))
                .cloned()
                .collect();
            let others: Vec<Basic> = formula
                .args()
                .iter()
                .filter(|a| !inequations.contains(a))
                .cloned()
                .collect();
            if !inequations.is_empty() && !others.is_empty() && formula.free_symbols().iter().any(|s| s != x) {
                // the inequations of the denominators at the solutions, as conditions on the parameters
                let solved: Vec<Basic> = others
                    .iter()
                    .map(|a| solveset_(a, x, domain))
                    .collect::<PolyResult<_>>()?;
                if let Some(apart) = apart_from(&intersect(&solved)?, &inequations, x)? {
                    return Ok(apart);
                }
            }
            let parts: Vec<Basic> = formula
                .args()
                .iter()
                .map(|a| solveset_(a, x, domain))
                .collect::<PolyResult<_>>()?;
            return intersect(&parts);
        }
        Head::Or => {
            let parts: Vec<Basic> = formula
                .args()
                .iter()
                .map(|a| solveset_(a, x, domain))
                .collect::<PolyResult<_>>()?;
            return st::union(&parts);
        }
        Head::Not => {
            let inner: Basic = solveset_(&formula.args()[0], x, domain)?;
            return evaluated_set(&st::complement(domain, &inner)?);
        }
        Head::Contains => {
            if formula.args()[0] == *x {
                return intersect(&[domain.clone(), formula.args()[1].clone()]);
            }
            return condition_set(x, formula, domain);
        }
        Head::Relational(_) => {
            if !formula.free_symbols().contains(x) {
                return condition_set(x, formula, domain);
            }
            if let Some(r) = rational_solutions(formula, x, domain)? {
                return Ok(r);
            }
            // (the generic solutions: the cases of the parameters are made
            // here, by vanishing_leading_coefficient and cases=True)
            return crate::solvers::solveset::solveset_with(formula, x, domain, true);
        }
        _ => {}
    }
    condition_set(x, formula, domain)
}

/// `Eq(lhs, rhs)`, the node.
fn eq_node(lhs: &Basic, rhs: &Basic) -> Basic {
    Basic::new(Head::Relational(RelOp::Eq), vec![lhs.clone(), rhs.clone()])
}

/// `Ne(lhs, rhs)`, the node.
fn ne_node(lhs: &Basic, rhs: &Basic) -> Basic {
    Basic::new(Head::Relational(RelOp::Ne), vec![lhs.clone(), rhs.clone()])
}

/// The factors of a product, the expression itself otherwise
/// (`Mul.make_args`).
fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

/// Whether `e` is zero at no finite value of its symbols at which it is
/// defined, as far as its form shows it: a quotient with a nonzero number
/// for its numerator (`1/a`, `a/(a - 1) - 1`), a product or a positive
/// rational power of such expressions (`sqrt(1/a)`) (`_never_zero`).
fn never_zero(e: &Basic) -> PolyResult<bool> {
    if is(e, Predicate::zero) == Some(false) {
        return Ok(true);
    }
    if e.is_mul() {
        for factor in e.args() {
            if !never_zero(factor)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if is(exponent, Predicate::negative) == Some(true)
            && !base.preorder().iter().any(|n| n.is_pow())
            && crate::core::assumptions::is_number(exponent)
        {
            return Ok(true);
        }
        if exponent.as_rational().is_some() && is(exponent, Predicate::positive) == Some(true) {
            return never_zero(base);
        }
    }
    let numerator: Basic = crate::core::function::expand_default(
        &crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)?.0,
    )?;
    Ok(crate::core::assumptions::is_number(&numerator) && is(&numerator, Predicate::zero) == Some(false))
}

/// `Ne(e, 0)` as inequations of the factors of `e` which can vanish, a
/// factor which is linear in its one symbol as the value the symbol is
/// not: `Ne(a, 0)` and `Ne(a, 1)` for `a**2 - a` (`_nonzero_statements`).
fn nonzero_statements(e: &Basic) -> PolyResult<Vec<Basic>> {
    let factored: Option<Basic> =
        crate::timeout::attempt_within(timeout(), || crate::polys::polytools::factor(e, &[], false, true))?;
    let mut statements: Vec<Basic> = Vec::new();
    for part in mul_args(factored.as_ref().unwrap_or(e)) {
        let mut base: Basic = part;
        while base.is_pow()
            && base.args()[1].is_integer_value()
            && is(&base.args()[1], Predicate::positive) == Some(true)
        {
            base = base.args()[0].clone();
        }
        if never_zero(&base)? {
            continue;
        }
        let statement: Basic = match pinned_value(&eq_node(&base, &int(0)))? {
            None => ne_node(&base, &int(0)),
            Some((parameter, value)) => ne_node(&parameter, &value),
        };
        if !statements.contains(&statement) {
            statements.push(statement);
        }
    }
    Ok(statements)
}

/// The elements of a set of solutions at which the inequations in the
/// unknown hold (those of the denominators of an equation): an element at
/// which they fail at no value of the parameters as it is (`1/a` for `1/x
/// = a`, which is never `0`), another one under the inequations written
/// at it (`a` under `Ne(a, 1)` for `(x**2 - a**2)/(x - 1) = 0`); for a
/// finite set, and for unions and sets under conditions on the parameters
/// of such sets, `None` for another set. (These were `ConditionSet(x,
/// Ne(x, 0), Intersection(Complexes, {1/a}))`: a condition on the
/// unknown.) (`_apart_from`)
fn apart_from(solved: &Basic, inequations: &[Basic], x: &Basic) -> PolyResult<Option<Basic>> {
    match solved.head() {
        Head::EmptySet => return Ok(Some(solved.clone())),
        Head::Union => {
            let mut parts: Vec<Basic> = Vec::new();
            for member in solved.args() {
                let Some(part) = apart_from(member, inequations, x)? else {
                    return Ok(None);
                };
                parts.push(part);
            }
            return Ok(Some(st::union(&parts)?));
        }
        Head::ConditionSet => {
            let (sym, condition, base) = (&solved.args()[0], &solved.args()[1], &solved.args()[2]);
            if sym != x || condition.free_symbols().contains(x) {
                return Ok(None);
            }
            let Some(inner) = apart_from(base, inequations, x)? else {
                return Ok(None);
            };
            return Ok(Some(condition_set(x, condition, &inner)?));
        }
        Head::FiniteSet => {}
        _ => return Ok(None),
    }
    let mut kept: Vec<Basic> = Vec::new();
    let mut conditional: Vec<(Basic, Basic)> = Vec::new();
    for solution in solved.args() {
        let mut statements: Vec<Basic> = Vec::new();
        let rule: HashMap<Basic, Basic> = [(x.clone(), solution.clone())].into_iter().collect();
        for inequation in inequations {
            let difference: Basic =
                match sub(&inequation.args()[0], &inequation.args()[1]).and_then(|d| xreplace_evaluated(&d, &rule)) {
                    Ok(d) => d,
                    Err(PolyError::Type(_)) => return Ok(None),
                    Err(error) => return Err(error),
                };
            if is_boolean(&difference) || difference.has(x) || is(&difference, Predicate::finite) == Some(false) {
                return Ok(None);
            }
            if difference == Basic::zero() {
                statements.push(boolean(false));
            } else if !never_zero(&difference)? {
                statements.extend(nonzero_statements(&difference)?);
            }
        }
        let where_: Basic = and_(&statements);
        if is_true(&where_) {
            kept.push(solution.clone());
        } else if !is_false(&where_) {
            conditional.push((where_, solution.clone()));
        }
    }
    let mut result: Basic = if kept.is_empty() {
        empty()
    } else {
        st::finite_set(&kept)
    };
    let mut seen: Vec<Basic> = Vec::new();
    for (where_, _) in &conditional {
        if seen.contains(where_) {
            continue;
        }
        seen.push(where_.clone());
        let members: Vec<Basic> = conditional
            .iter()
            .filter(|(w, _)| w == where_)
            .map(|(_, e)| e.clone())
            .collect();
        result = st::union(&[result, condition_set(x, where_, &st::finite_set(&members))?])?;
    }
    Ok(Some(result))
}

fn given_assumptions(x: &Basic) -> Vec<(Predicate, bool)> {
    match x.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d
            .given
            .iter()
            .filter(|(p, _)| *p != Predicate::commutative)
            .cloned()
            .collect(),
        _ => vec![],
    }
}

fn rational_solutions(formula: &Basic, x: &Basic, domain: &Basic) -> PolyResult<Option<Basic>> {
    if rel(formula) != Some(RelOp::Eq) || !matches!(domain.head(), Head::Complexes) || !given_assumptions(x).is_empty()
    {
        return Ok(None);
    }
    let f: Basic = sub(&formula.args()[0], &formula.args()[1])?;
    if !low_degree(&f, x)? {
        return Ok(None);
    }
    let found =
        crate::timeout::attempt_within(timeout(), || crate::polys::rationalsolve::solveset_rational(&f, x))?.flatten();
    let Some((solutions, excluded)) = found else {
        return Ok(None);
    };
    let mut result: Basic = st::finite_set(&solutions);
    if !excluded.is_empty() {
        result = st::complement(&result, &st::finite_set(&excluded))?;
        if !matches!(result.head(), Head::FiniteSet | Head::EmptySet) {
            return Ok(None);
        }
    }
    Ok(Some(result))
}

const NATIVE_DEGREE: i64 = 3;

fn low_degree(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let (numerator, _) = crate::core::expr::as_numer_denom(f)?;
    if crate::core::expr::polynomial_like(
        &numerator,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) != Some(true)
    {
        return Ok(false);
    }
    match crate::polys::polytools::degree(&numerator, x) {
        Ok(d) => Ok(d <= NATIVE_DEGREE),
        Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) => Ok(false),
        Err(PolyError::NotImplemented(m)) if !m.starts_with("not ported") => Ok(false),
        Err(e) => Err(e),
    }
}

fn holds_at(formula: &Basic, values: &HashMap<Basic, Basic>, facts: &Facts) -> PolyResult<Truth> {
    let Some(instance) = instance(formula, values, Some(facts))? else {
        return Ok(None);
    };
    evaluate(&instance, facts)
}

/// The formula at the values, in normal form. A value which is known not
/// to be real makes an inequality an error of the core (`I > 0`): an
/// inequality among the conjuncts which cannot be written at the values
/// does not hold there, and the formula is false; `None` when the
/// inequality is deeper in the formula (`_instance`).
fn instance(formula: &Basic, values: &HashMap<Basic, Basic>, facts: Option<&Facts>) -> PolyResult<Option<Basic>> {
    let values: HashMap<Basic, Basic> = with_real_memberships(formula, values, facts)?;
    match xreplace_evaluated(formula, &values).and_then(|b| normalize(&b)) {
        Ok(b) => return Ok(Some(b)),
        Err(PolyError::Type(_)) => {}
        Err(e) => return Err(e),
    }
    let mut parts: Vec<Basic> = Vec::new();
    for c in conjuncts(formula) {
        match xreplace_evaluated(&c, &values) {
            Ok(b) => parts.push(b),
            Err(PolyError::Type(_)) => {
                if matches!(rel(&c), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le)) {
                    return Ok(Some(boolean(false)));
                }
                return Ok(None);
            }
            Err(e) => return Err(e),
        }
    }
    Ok(Some(normalize(&and_(&parts))?))
}

fn is_reals(s: &Basic) -> bool {
    matches!(s.head(), Head::Reals)
}

fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

/// The substitution with the memberships `Contains(x, Reals)` of the
/// formula at the values added to it: `true` or `false` where the core
/// knows, the exact condition for the value to be real where one is
/// written (`a >= 0` for `sqrt(a)`), the membership of the value otherwise
/// (`_with_real_memberships`).
fn with_real_memberships(
    formula: &Basic,
    values: &HashMap<Basic, Basic>,
    facts: Option<&Facts>,
) -> PolyResult<HashMap<Basic, Basic>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in formula.preorder() {
        if !matches!(atom.head(), Head::Contains) || !is_reals(&atom.args()[1]) || rule.contains_key(&atom) {
            continue;
        }
        let element: Basic = xreplace_evaluated(&atom.args()[0], values)?;
        if element == atom.args()[0] || is_boolean(&element) {
            continue;
        }
        let value: Basic = if is(&element, Predicate::real) == Some(true) {
            boolean(true)
        } else if is(&element, Predicate::extended_real) == Some(false) {
            boolean(false)
        } else {
            let written: Option<Basic> = match facts {
                Some(f) => real_condition(&element, f)?,
                None => None,
            };
            written.unwrap_or_else(|| Basic::new(Head::Contains, vec![element.clone(), reals()]))
        };
        rule.insert(atom.clone(), value);
    }
    if rule.is_empty() {
        return Ok(values.clone());
    }
    rule.extend(values.iter().map(|(k, v)| (k.clone(), v.clone())));
    Ok(rule)
}

/// The exact condition on the parameters under which `e` is a real number,
/// where one root tells it (`radical_real_condition`), the symbols which
/// the facts make real taken for real numbers with the signs the facts
/// give them; `None` when none is written (`_real_condition`).
fn real_condition(e: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    let (forward, back) = signed_stand_ins(&e.free_symbols(), facts)?;
    let Some(found) = crate::solvers::solvers::radical_real_condition(&xreplace_evaluated(e, &forward)?)? else {
        return Ok(None);
    };
    // (the inequalities as statements which no value of the parameters makes an error of the core:
    // 1/a >= 0 for sqrt(1/a) was one at a = 0, zoo >= 0)
    let statement: Basic = crate::solvers::transcendental::parameter_statement(&found)?;
    Ok(Some(xreplace_evaluated(&statement, &back)?))
}

/// Real symbols to stand for the symbols which the facts make real, with
/// the signs the facts give them, and the way back (`_signed_stand_ins`).
fn signed_stand_ins(
    symbols: &BTreeSet<Basic>,
    facts: &Facts,
) -> PolyResult<(HashMap<Basic, Basic>, HashMap<Basic, Basic>)> {
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for symbol in sorted_symbols(symbols) {
        if !facts.real.contains(&symbol) || is(&symbol, Predicate::real) == Some(true) {
            continue;
        }
        let predicate: Predicate =
            if evaluate(&normalize(&crate::core::relational::gt(&symbol, &int(0))?)?, facts)? == Some(true) {
                Predicate::positive
            } else if evaluate(&normalize(&crate::core::relational::lt(&symbol, &int(0))?)?, facts)? == Some(true) {
                Predicate::negative
            } else {
                Predicate::real
            };
        let dummy: Basic = crate::core::symbol::Dummy::new(&symbol_name(&symbol), &[(predicate, true)]).0;
        forward.insert(symbol.clone(), dummy.clone());
        back.insert(dummy, symbol);
    }
    Ok((forward, back))
}

/// The condition on the parameters under which the candidate `e` is a
/// solution, for a candidate of which only the membership in the reals is
/// not decided (`_real_where`).
fn real_where(e: &Basic, x: &Basic, condition: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    let all: Vec<Basic> = conjuncts(condition);
    let is_membership = |c: &Basic| matches!(c.head(), Head::Contains) && c.args()[0] == *x && is_reals(&c.args()[1]);
    if !all.iter().any(is_membership) {
        return Ok(None);
    }
    let rest: Basic = and_(
        &all.iter()
            .filter(|c| !is_membership(c))
            .cloned()
            .collect::<Vec<Basic>>(),
    );
    let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
    if !is_true(&rest) && holds_at(&rest, &rule, facts)? != Some(true) {
        return Ok(None);
    }
    real_condition(e, facts)
}

/// A candidate for a real solution: `None` when `e` is known not to be
/// real for every value of its symbols under the facts, its real part when
/// it is known to be real in a form which does not show it, `e` itself
/// otherwise (`_real_form`).
fn real_form(e: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    if is(e, Predicate::extended_real) == Some(false) {
        return Ok(None);
    }
    let free: BTreeSet<Basic> = e.free_symbols();
    let symbols: Vec<Basic> = free.iter().filter(|s| s.is_symbol()).cloned().collect();
    if symbols.is_empty() || symbols.len() != free.len() || symbols.iter().any(|s| !facts.real.contains(s)) {
        return Ok(Some(e.clone()));
    }
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for s in &symbols {
        let predicate: Predicate = if is(s, Predicate::positive) == Some(true)
            || evaluate(&normalize(&crate::core::relational::gt(s, &int(0))?)?, facts)? == Some(true)
        {
            Predicate::positive
        } else if is(s, Predicate::negative) == Some(true)
            || evaluate(&normalize(&crate::core::relational::lt(s, &int(0))?)?, facts)? == Some(true)
        {
            Predicate::negative
        } else {
            return Ok(Some(e.clone()));
        };
        let d: Basic = crate::core::symbol::Dummy::new(&symbol_name(s), &[(predicate, true)]).0;
        forward.insert(s.clone(), d.clone());
        back.insert(d, s.clone());
    }
    let signed: Basic = xreplace_evaluated(e, &forward)?;
    if let Some(real) = is(&signed, Predicate::extended_real) {
        return Ok(if real { Some(e.clone()) } else { None });
    }
    let parts = crate::timeout::attempt_within(timeout(), || {
        crate::functions::elementary::complexes::as_real_imag(&signed, true, None)
    })?
    .flatten();
    let Some((re_part, im_part)) = parts else {
        return Ok(Some(e.clone()));
    };
    match is(&im_part, Predicate::zero) {
        Some(false) => Ok(None),
        Some(true) => Ok(Some(re_part.xreplace(&back))),
        None => Ok(Some(e.clone())),
    }
}

fn tiny(digits: usize) -> Rat {
    let k: usize = digits * 2 / 3;
    Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(k))
}

fn clearly_not_real(e: &Basic) -> PolyResult<bool> {
    let s = crate::settings::settings();
    if !s.numerical_checks || is_boolean(e) {
        return Ok(false);
    }
    let Some(value) = crate::numeric::reliable_value(e, s.precision, &[]) else {
        return Ok(false);
    };
    let im: Rat = crate::assumptions::ivarith::real_to_rat(&crate::core::evalf::parts(&value).1);
    let magnitude: Rat = if crate::numbers::rat_is_negative(&im) { -im } else { im };
    Ok(magnitude > tiny(s.precision))
}

fn same_number(first: &Basic, second: &Basic) -> PolyResult<bool> {
    if first == second {
        return Ok(true);
    }
    if is_boolean(first) || is_boolean(second) || !first.free_symbols().is_empty() || !second.free_symbols().is_empty()
    {
        return Ok(false);
    }
    let difference: Basic = sub(first, second)?;
    // two numbers which reliable values tell apart first: simplifying the
    // difference of two quartic roots in radicals took 10 s each (solve of a
    // rational equation of degree 5 over C took a minute)
    let apart: Option<(f64, f64)> = crate::numeric::reliable_complex(&difference, 60, &[]);
    let size: Option<(f64, f64)> = crate::numeric::reliable_complex(first, 60, &[]);
    if let (Some(apart), Some(size)) = (apart, size) {
        if apart.0.hypot(apart.1) > 1e-50 * size.0.hypot(size.1).max(1.0) {
            return Ok(false);
        }
    }
    let simplified: Option<Basic> = crate::timeout::attempt_within(timeout(), || {
        crate::simplify::simplify::simplify(&difference, &crate::simplify::simplify::Options::default())
    })?;
    if let Some(d) = &simplified {
        if *d == int(0) {
            return Ok(true);
        }
        if crate::core::assumptions::is_number(d) && is(d, Predicate::zero) == Some(false) {
            return Ok(false);
        }
    }
    if apart.is_none() || size.is_none() {
        return Ok(false);
    }
    if is(first, Predicate::algebraic) != Some(true) || is(second, Predicate::algebraic) != Some(true) {
        return Ok(false);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let polynomials = crate::timeout::attempt_within(timeout(), || {
        Ok((
            crate::polys::numberfields::minpoly::minimal_polynomial(first, &t)?,
            crate::polys::numberfields::minpoly::minimal_polynomial(second, &t)?,
        ))
    })?;
    Ok(polynomials.is_some_and(|(p, q)| p == q))
}

/// The real and imaginary parts of `e` when its symbols are all real
/// under the facts, `None` otherwise (`_real_and_imaginary_parts`).
fn real_and_imaginary_parts(e: &Basic, facts: &Facts) -> PolyResult<Option<(Basic, Basic)>> {
    let free = e.free_symbols();
    let symbols: Vec<Basic> = free
        .iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_) | Head::Dummy(_, _)))
        .cloned()
        .collect();
    if symbols.len() != free.len() || symbols.iter().any(|s| !facts.real.contains(s)) {
        return Ok(None);
    }
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for s in &symbols {
        let name: String = match s.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => s.to_string(),
        };
        let d: Basic = crate::core::symbol::Dummy::new(&name, &[(crate::core::assumptions::Predicate::real, true)]).0;
        forward.insert(s.clone(), d.clone());
        back.insert(d, s.clone());
    }
    let replaced: Basic = e.xreplace(&forward);
    let Some((re_part, im_part)) = crate::functions::elementary::complexes::as_real_imag(&replaced, true, None)? else {
        return Ok(None);
    };
    Ok(Some((re_part.xreplace(&back), im_part.xreplace(&back))))
}

/// Whether `e` is a real solution nowhere: real only where its imaginary
/// part vanishes, and there the condition fails
/// (`_not_real_where_condition_fails`; SymPy's `Q.real(I*y)` is `False`
/// for a real `y`, which forgot `y = 0`, sympy-extras#25).
fn not_real_where_condition_fails(e: &Basic, x: &Basic, condition: &Basic, facts: &Facts) -> PolyResult<bool> {
    if !e.has(&Basic::imaginary_unit()) {
        return Ok(false);
    }
    let Some((re_part, im_part)) = real_and_imaginary_parts(e, facts)? else {
        return Ok(false);
    };
    if im_part == Basic::zero() {
        return Ok(false);
    }
    let rule: HashMap<Basic, Basic> = [(x.clone(), re_part)].into_iter().collect();
    let formula: Basic = and_(&[
        condition.clone(),
        crate::core::relational::eq(&im_part, &Basic::zero())?,
    ]);
    Ok(holds_at(&formula, &rule, facts)? == Some(false))
}

/// The facts which hold whatever the values of the unknowns are: a statement
/// with an unknown and a parameter is a condition to ask of a solution, not
/// a fact about the parameter (the parameters which it makes real stay
/// real). Asked under itself it held for every value of the parameter:
/// `solve(y, y, y**2 <= 2*r)` was `{0}` for every real `r` (`y**2 <= 2*r`
/// says `r >= 0`), and `solve(p - r, p, p <= r)` was `{r}` for a positive
/// `p`, for a negative `r` too (`_without_mixed_statements`).
fn without_mixed_statements(facts: &Facts, unknowns: &[Basic]) -> PolyResult<Facts> {
    let mut kept: Vec<Basic> = facts
        .conjuncts
        .iter()
        .filter(|c| {
            let free: BTreeSet<Basic> = c.free_symbols();
            !(free.iter().any(|s| unknowns.contains(s)) && free.iter().any(|s| !unknowns.contains(s)))
        })
        .cloned()
        .collect();
    if kept.len() == facts.conjuncts.len() {
        return Ok(facts.clone());
    }
    let real: BTreeSet<Basic> = facts.real.iter().cloned().collect();
    for p in sorted_symbols(&real) {
        if is(&p, Predicate::real) != Some(true) {
            kept.push(st::contains_node(&p, &reals()));
        }
    }
    Facts::new(&kept, None, &[])
}

/// Keep the elements at which the condition holds, and put the undecided
/// ones in a `ConditionSet`. Elements at which the solved formula itself
/// provably fails (SymPy's solvers return extraneous roots of radical
/// equations), and elements which are clearly not real when `real`
/// solutions are wanted, are dropped (`_filter_finite`).
fn filter_finite(elements: &[Basic], x: &Basic, condition: &Basic, facts: &Facts, formula: &Basic, real: bool) -> R {
    let facts: &Facts = &without_mixed_statements(facts, std::slice::from_ref(x))?;
    let mut kept: Vec<Basic> = Vec::new();
    let mut undecided: Vec<Basic> = Vec::new();
    let mut conditional: Vec<(Basic, Basic)> = Vec::new();
    // (the roots of a polynomial equation are roots of it for every value of the parameters: asking the
    // facts whether the equation holds at a root with a parameter took 10 to 15 s for a complex cube root)
    let polynomial_equation: bool = rel(formula) == Some(RelOp::Eq)
        && crate::core::expr::polynomial_like(
            &sub(&formula.args()[0], &formula.args()[1])?,
            std::slice::from_ref(x),
            crate::core::expr::PolynomialKind::Polynomial,
        ) == Some(true);
    // (a number which is a root of the numerator of a rational equation fails it only at a pole, which the
    // evaluation with 30 digits sees: asking the facts whether -4 - (2*x**5 - 3*x**4 - 5*x**3 + x**2)/(2*x)
    // = 0 holds at each quartic root in radicals took a minute, through their minimal polynomials)
    let mut rational_equation: bool = conjuncts(formula).iter().any(|c| rel(c) == Some(RelOp::Eq));
    for c in conjuncts(formula) {
        rational_equation = rational_equation
            && matches!(rel(&c), Some(RelOp::Eq | RelOp::Ne))
            && crate::core::expr::polynomial_like(
                &sub(&c.args()[0], &c.args()[1])?,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Rational,
            ) == Some(true);
    }
    // (a candidate which contradicts the flags of the unknown is none, and the condition sets refuse it:
    // solve(3*x**2 - 1, x, Ne(x, b)) was a TypeError for an integer x)
    let flags_: Basic = if has_other_flags(x) { flags(x) } else { true_() };
    let exact = |e: Basic| -> PolyResult<(Option<Basic>, Basic)> {
        let mut e: Basic = e;
        let mut where_: Option<Basic> = real_where(&e, x, condition, facts)?;
        if where_.is_none() {
            // a root of unity times a principal root (the candidates of x**3 = a) on the half-line of
            // the parameter where it is real, written in real terms there: -(-a)**(1/3) under a < 0
            // for x < 0 (the condition was written on atan2(im(a), re(a))/3 and the candidate was
            // left as -a**(1/3)/2 + sqrt(3)*I*a**(1/3)/2)
            if let Some(rotated) = on_its_real_ray(condition, x, &e, facts)? {
                where_ = Some(rotated.where_);
                e = rotated.form;
            }
        }
        if where_.is_none() {
            // the assumptions on the unknown at the candidate, as a condition on the parameters (the
            // candidates were left under the condition on the unknown: ConditionSet(x, x > 0,
            // {-sqrt(a), sqrt(a)}) for x**2 = a, and -sqrt(a) is positive for no a), with a domain
            // given too (they were kept under the statements on the unknown there, for the definite
            // integrals, which read the conditions on the parameters now)
            where_ = condition_at(condition, x, &e, facts, &true_(), real, false)?;
        }
        Ok((where_, e))
    };
    for e in elements {
        let mut e: Basic = e.clone();
        if !is_true(&flags_) && crate::core::assumptions::is_number(&e) {
            let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
            if holds_at(&flags_, &rule, facts)? == Some(false) {
                continue;
            }
        }
        if real {
            if clearly_not_real(&e)? {
                continue;
            }
            let Some(real_form) = real_form(&e, facts)? else {
                continue;
            };
            e = real_form;
        }
        let numeric: Truth = if rational_equation && e.free_symbols().is_empty() {
            numeric_instance(formula, x, &e, Some(facts))?
        } else {
            None
        };
        if numeric == Some(false) {
            continue;
        }
        if !is_true(formula) && !(polynomial_equation && !e.free_symbols().is_empty()) && numeric != Some(true) {
            let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
            if let Some(at_point) = instance(formula, &rule, None)? {
                // (log(a) < I*pi, sqrt(x) - log(a) > 0 at x = -pi**2, is an error of ask: it holds for -1 < a < 0)
                let unreal: bool = at_point.preorder().iter().any(|c| {
                    matches!(rel(c), Some(RelOp::Gt | RelOp::Lt | RelOp::Ge | RelOp::Le))
                        && c.has(&Basic::imaginary_unit())
                });
                if !unreal && (evaluate(&at_point, facts)? == Some(false) || numeric_root(&at_point)? == Some(false)) {
                    continue;
                }
            }
        }
        let mut where_: Option<Basic> = None;
        let mut value: Truth = None;
        // a candidate with parameters of which the facts say nothing: the exact condition first (the facts
        // were asked first, 1 to 3 s for each complex candidate, and decided nothing)
        let quick: bool = !e.free_symbols().is_empty() && {
            let mut symbols: BTreeSet<Basic> = e.free_symbols();
            symbols.extend(condition.free_symbols());
            symbols.remove(x);
            silent_on(facts, &symbols, Some(x))
        };
        if quick {
            (where_, e) = exact(e)?;
        }
        if where_.is_none() {
            let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
            value = holds_at(condition, &rule, facts)?;
            if value.is_none() && real && not_real_where_condition_fails(&e, x, condition, facts)? {
                continue;
            }
        }
        if value == Some(true) {
            where_ = Some(true_());
        } else if value.is_none() && where_.is_none() && !quick {
            (where_, e) = exact(e)?;
        }
        if value == Some(false) {
            continue;
        }
        match where_ {
            None => undecided.push(e),
            Some(w) if is_true(&w) => {
                // the same number in two radical forms is one solution, and a
                // FiniteSet only merges structurally equal ones
                // (sympy-extras#50)
                let mut duplicate: bool = false;
                for k in &kept {
                    if same_number(&e, k)? {
                        duplicate = true;
                        break;
                    }
                }
                if !duplicate {
                    kept.push(e);
                }
            }
            Some(w) if matches!(w.head(), Head::Or) => {
                // (each interval and each value of the parameter as a condition of its own: sqrt(a) under
                // Eq(a, 0) | (a >= 1) for x <= a, and its value 0 at a = 0 is that of -sqrt(a) there)
                for part in w.args() {
                    conditional.push((part.clone(), e.clone()));
                }
            }
            Some(w) if is_false(&w) => {}
            Some(w) => conditional.push((w, e)),
        }
    }
    let conditional: Vec<(Basic, Basic)> = at_pinned_values(&conditional, &kept)?;
    let mut result: Basic = if kept.is_empty() {
        empty()
    } else {
        st::finite_set(&kept)
    };
    let mut seen: Vec<Basic> = Vec::new();
    for (where_, _) in &conditional {
        if seen.contains(where_) {
            continue;
        }
        seen.push(where_.clone());
        let members: Vec<Basic> = conditional
            .iter()
            .filter(|(w, _)| w == where_)
            .map(|(_, e)| e.clone())
            .collect();
        result = st::union(&[result, condition_set(x, where_, &st::finite_set(&members))?])?;
    }
    if !undecided.is_empty() {
        result = st::union(&[result, condition_set(x, condition, &st::finite_set(&undecided))?])?;
    }
    Ok(result)
}

/// The condition on the parameters under which a candidate is a real
/// solution, with the candidate in real terms under it
/// ([`on_its_real_ray`]).
struct OnItsRealRay {
    where_: Basic,
    form: Basic,
}

/// The condition on the parameters under which the candidate `e`, a number
/// which is not real times a principal root, is a real number at which the
/// assumptions `condition` on the unknown hold, and the candidate in real
/// terms under it ([`crate::solvers::solvers::real_root_form`]: exact, the
/// values of the parameter at the end of the half-line included). Only for
/// assumptions which make the unknown real; `None` for another candidate
/// (`_on_its_real_ray`).
fn on_its_real_ray(condition: &Basic, x: &Basic, e: &Basic, facts: &Facts) -> PolyResult<Option<OnItsRealRay>> {
    let makes_real = |c: &Basic| -> bool {
        (matches!(c.head(), Head::Contains) && c.args()[0] == *x && is_reals(&c.args()[1]))
            || (matches!(rel(c), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le)) && c.free_symbols().contains(x))
    };
    if !conjuncts(condition).iter().any(makes_real) && !facts.real.contains(x) {
        return Ok(None);
    }
    let (forward, back) = signed_stand_ins(&e.free_symbols(), facts)?;
    let Some(found) = crate::solvers::solvers::real_root_form(&xreplace_evaluated(e, &forward)?)? else {
        return Ok(None);
    };
    let on_ray: Basic = xreplace_evaluated(&found.on_ray, &back)?;
    let form: Basic = xreplace_evaluated(&found.form, &back)?;
    if is_false(&on_ray) {
        return Ok(None);
    }
    // (with the half-line itself, the two tidied together: a < -sqrt(2) for (a <= 0) & (a < -sqrt(2)))
    let Some(where_) = condition_at(condition, x, &form, facts, &on_ray, false, true)? else {
        return Ok(None);
    };
    Ok(Some(OnItsRealRay { where_, form }))
}

/// The parameter and its value for an equation which is linear in its one
/// symbol with numbers for coefficients: `(c, 0)` for `Eq(-sqrt(3)*c/2,
/// 0)` (`_pinned_value`).
fn pinned_value(where_: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if rel(where_) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let difference: Basic = sub(&where_.args()[0], &where_.args()[1])?;
    let free: BTreeSet<Basic> = difference.free_symbols();
    let symbols: Vec<Basic> = sorted_symbols(&free);
    if symbols.len() != 1 || free.len() != 1 {
        return Ok(None);
    }
    let parameter: Basic = symbols[0].clone();
    let expand = crate::core::function::expand_default;
    let constant: Basic = crate::core::subs::subs(&difference, &parameter, &int(0))?;
    let slope: Basic = expand(&sub(
        &crate::core::subs::subs(&difference, &parameter, &int(1))?,
        &constant,
    )?)?;
    if !crate::core::assumptions::is_number(&slope)
        || is(&slope, Predicate::zero) != Some(false)
        || constant.has(&parameter)
    {
        return Ok(None);
    }
    let rest: Basic = sub(
        &sub(
            &difference,
            &crate::core::mul::mul(&[slope.clone(), parameter.clone()])?,
        )?,
        &constant,
    )?;
    if expand(&rest)? != Basic::zero() {
        return Ok(None);
    }
    let value: Basic = expand(&crate::core::mul::neg(&crate::core::mul::div(&constant, &slope)?)?)?;
    Ok(Some((parameter, value)))
}

/// The candidates under conditions, those under a condition which is one
/// value of a parameter written at that value (`Eq(c, 0)` and `0` for
/// `c*(-1/2 + sqrt(3)*I/2)` under `Eq(sqrt(3)*c/2, 0)`), without those
/// which a candidate kept for every value of the parameters gives there
/// (`c` at `c = 0`: the real solutions of `x**3 = c**3` are `{c}`), or one
/// kept under a condition which holds at that value (`a**(1/3)` under `a
/// >= 0` beside `0` under `Eq(a, 0)`) (`_at_pinned_values`).
fn at_pinned_values(conditional: &[(Basic, Basic)], kept: &[Basic]) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for (where_, e) in conditional {
        let Some((parameter, value)) = pinned_value(where_)? else {
            found.push((where_.clone(), e.clone()));
            continue;
        };
        let substituted = || -> PolyResult<(Basic, Vec<Basic>)> {
            let there: Basic = crate::core::subs::subs(e, &parameter, &value)?;
            let mut others: Vec<Basic> = kept
                .iter()
                .map(|k| crate::core::subs::subs(k, &parameter, &value))
                .collect::<PolyResult<_>>()?;
            for (condition, k) in conditional {
                if pinned_value(condition)?.is_none()
                    && is_true(&crate::core::subs::subs(condition, &parameter, &value)?)
                {
                    others.push(crate::core::subs::subs(k, &parameter, &value)?);
                }
            }
            Ok((there, others))
        };
        let (there, others) = match substituted() {
            Ok(found_values) => found_values,
            Err(PolyError::Type(_) | PolyError::Value(_)) => {
                found.push((where_.clone(), e.clone()));
                continue;
            }
            Err(error) => return Err(error),
        };
        if is(&there, Predicate::finite) == Some(false) || others.contains(&there) {
            continue;
        }
        let statement: (Basic, Basic) = (eq_node(&parameter, &value), there);
        if !found.contains(&statement) {
            found.push(statement);
        }
    }
    Ok(found)
}

/// `Abs(value) > bound` for the float value of a number.
fn larger_than(value: &crate::core::evalf::Complex, bound: &Rat) -> bool {
    let (re, im) = crate::core::evalf::parts(value);
    let (re, im) = (
        crate::assumptions::ivarith::real_to_rat(&re),
        crate::assumptions::ivarith::real_to_rat(&im),
    );
    &re * &re + &im * &im > bound * bound
}

/// Whether a conjunction of rational equations and inequations in `x` holds
/// at the number `e`, a root of the numerator of the equations (exact by
/// construction): the equations by their residuals with 30 digits, the
/// inequations by a value which is clearly not zero, or else by the facts (if
/// given); `None` when this cannot be told. The formula is not normalized at
/// the number: bringing the polynomial at a quartic root in radicals together
/// took seconds (`_numeric_instance`).
fn numeric_instance(formula: &Basic, x: &Basic, e: &Basic, facts: Option<&Facts>) -> PolyResult<Truth> {
    let s = crate::settings::settings();
    if !s.numerical_checks {
        return Ok(None);
    }
    let small: Rat = tiny(s.precision);
    let clear: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(s.precision / 2));
    let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
    for c in conjuncts(formula) {
        let equation: bool = match rel(&c) {
            Some(RelOp::Eq) => true,
            Some(RelOp::Ne) => false,
            _ => return Ok(None),
        };
        let difference: Basic = crate::core::function::xreplace_evaluated(&sub(&c.args()[0], &c.args()[1])?, &rule)?;
        if !equation && difference == int(0) {
            return Ok(Some(false));
        }
        let value = crate::numeric::reliable_value(&difference, s.precision, &[]);
        if equation {
            match value {
                None => return Ok(None),
                Some(value) if larger_than(&value, &small) => return Ok(Some(false)),
                Some(_) => continue,
            }
        }
        if value.is_some_and(|value| larger_than(&value, &clear)) {
            continue;
        }
        let verdict: Truth = match facts {
            Some(facts) => evaluate(&normalize(&crate::core::relational::ne(&difference, &int(0))?)?, facts)?,
            None => None,
        };
        if verdict != Some(true) {
            return Ok(verdict);
        }
    }
    Ok(Some(true))
}

fn numeric_root(instance: &Basic) -> PolyResult<Truth> {
    let s = crate::settings::settings();
    if !s.numerical_checks {
        return Ok(None);
    }
    let equations: Vec<Basic> = conjuncts(instance)
        .into_iter()
        .filter(|c| rel(c) == Some(RelOp::Eq))
        .collect();
    if equations.is_empty() || equations.iter().any(|c| !c.free_symbols().is_empty()) {
        return Ok(None);
    }
    for c in &equations {
        let residual: Basic = sub(&c.args()[0], &c.args()[1])?;
        let Some(value) = crate::numeric::reliable_value(&residual, s.precision, &[]) else {
            return Ok(None);
        };
        // Abs(residual) > 10**-(2*digits/3), with Abs of the float value
        if larger_than(&value, &tiny(s.precision)) {
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}

fn restrict(result: &Basic, x: &Basic, condition: &Basic, facts: &Facts, formula: &Basic, real: bool) -> R {
    match result.head() {
        Head::FiniteSet => return filter_finite(result.args(), x, condition, facts, formula, real),
        Head::Union => {
            let parts: Vec<Basic> = result
                .args()
                .iter()
                .map(|a| restrict(a, x, condition, facts, formula, real))
                .collect::<PolyResult<_>>()?;
            return st::union(&parts);
        }
        Head::Intersection => {
            let parts: Vec<Basic> = result
                .args()
                .iter()
                .map(|a| restrict(a, x, condition, facts, formula, real))
                .collect::<PolyResult<_>>()?;
            return intersect(&parts);
        }
        Head::ConditionSet if result.args()[0] == *x && !result.args()[1].free_symbols().contains(x) => {
            // solutions under a condition on the parameters (those of an equation solved by cases, of a
            // rational equation beside the roots of its denominator): the condition stays, joined with
            // those of the solutions (ConditionSet(x, a >= 0, Intersection({sqrt(a)}, Interval.open(1,
            // oo))) was returned for x*Abs(x) = a under x > 1)
            let inner: Basic = restrict(&result.args()[2], x, condition, facts, formula, real)?;
            return joined(x, &result.args()[1], &inner, facts);
        }
        _ => {}
    }
    if is_true(condition) || matches!(result.head(), Head::EmptySet) {
        return Ok(result.clone());
    }
    if condition.free_symbols().iter().all(|s| s == x) && (facts.real.contains(x) || real) {
        let mut real_symbols: Vec<Basic> = facts.real.clone();
        if !real_symbols.contains(x) {
            real_symbols.push(x.clone());
        }
        if let Some(polynomial) = to_polynomial(condition, &real_symbols)? {
            let met: Basic = intersect(&[result.clone(), radicals(&solution_set(&polynomial, x)?)?])?;
            return by_interval_cases(x, &met, facts);
        }
    }
    condition_set(x, condition, result)
}

/// A set with every intersection of intervals with symbolic ends as
/// intervals under conditions on the parameters
/// ([`crate::solvers::transcendental::interval_cases`]:
/// `Intersection(Interval.open(a, oo), Interval.open(1, oo))` is
/// `Interval.open(a, oo)` under `a >= 1` and `Interval.open(1, oo)` under
/// `a < 1`), the symbols which the facts make real taken for real numbers
/// (`_by_interval_cases`).
fn by_interval_cases(x: &Basic, result: &Basic, facts: &Facts) -> R {
    if !result.preorder().iter().any(|n| matches!(n.head(), Head::Intersection)) {
        return Ok(result.clone());
    }
    let (forward, back) = signed_stand_ins(&result.free_symbols(), facts)?;
    let cases = crate::solvers::transcendental::interval_cases(&xreplace_evaluated(result, &forward)?)?;
    let mut parts: Vec<Basic> = Vec::new();
    for (where_, members) in &cases {
        parts.push(condition_set(
            x,
            &xreplace_evaluated(where_, &back)?,
            &xreplace_evaluated(members, &back)?,
        )?);
    }
    st::union(&parts)
}

/// A condition on the parameters tidied
/// ([`crate::solvers::transcendental::tidy`]: `a > 1` for `(a >= 0) & (a -
/// 1 > 0)`, `false` for a contradiction), the symbols which the facts make
/// real taken for real numbers (`_tidied`).
fn tidied(condition: &Basic, facts: &Facts) -> R {
    use crate::solvers::transcendental::{parameter_statement, tidy};
    let (forward, back) = signed_stand_ins(&condition.free_symbols(), facts)?;
    let found: Basic = match xreplace_evaluated(condition, &forward)
        .and_then(|c| parameter_statement(&c))
        .and_then(|c| tidy(&c))
    {
        Ok(found) => found,
        Err(PolyError::Type(_)) => return Ok(condition.clone()),
        Err(error) => return Err(error),
    };
    xreplace_evaluated(&found, &back)
}

/// `ConditionSet(x, outer, inner)` for a condition on the parameters,
/// joined with the conditions on the parameters of the parts of `inner`
/// and tidied ([`tidied`]), without the intervals which are empty wherever
/// the condition holds (`Interval.open(1, -a)` under `a > 0`), a condition
/// which is a union of intervals of the parameter one interval at a time
/// (`_joined`).
fn joined(x: &Basic, outer: &Basic, inner: &Basic, facts: &Facts) -> R {
    if matches!(inner.head(), Head::Union) {
        let parts: Vec<Basic> = inner
            .args()
            .iter()
            .map(|part| joined(x, outer, part, facts))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    if matches!(inner.head(), Head::ConditionSet)
        && inner.args()[0] == *x
        && !inner.args()[1].free_symbols().contains(x)
    {
        let both: Basic = tidied(&and_(&[outer.clone(), inner.args()[1].clone()]), facts)?;
        return joined(x, &both, &inner.args()[2], facts);
    }
    let mut outer: Basic = outer.clone();
    if matches!(inner.head(), Head::Interval) {
        let (start, end, _, _) = st::interval_parts(inner);
        if is(&start, Predicate::infinite) != Some(true)
            && is(&end, Predicate::infinite) != Some(true)
            && !outer.free_symbols().contains(x)
        {
            // (with the condition that the interval is not empty, where the two are a plain condition)
            let mut symbols: BTreeSet<Basic> = outer.free_symbols();
            symbols.extend(inner.free_symbols());
            let (forward, back) = signed_stand_ins(&symbols, facts)?;
            let found: PolyResult<Basic> = (|| {
                let nonempty: Basic = crate::solvers::transcendental::where_not_empty(
                    &xreplace_evaluated(&outer, &forward)?,
                    &xreplace_evaluated(inner, &forward)?,
                )?;
                xreplace_evaluated(&nonempty, &back)
            })();
            match found {
                Ok(found) => outer = found,
                Err(PolyError::Type(_)) => {}
                Err(error) => return Err(error),
            }
            if is_false(&outer) {
                return Ok(empty());
            }
        }
    }
    if matches!(outer.head(), Head::Or) && !outer.free_symbols().contains(x) {
        // (a condition which is a union of intervals of the parameter, one by one)
        let parts: Vec<Basic> = outer
            .args()
            .iter()
            .map(|part| condition_set(x, part, inner))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    condition_set(x, &outer, inner)
}

/// Whether the formula has a function of the unknown defined by cases
/// (`Abs`, `sign`, `Max`, `Min`, `Heaviside`, `Piecewise`), which the
/// transcendental solver solves on the regions of the real line
/// (`_by_cases_of`).
fn by_cases_of(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(crate::solvers::transcendental::case_function(formula, x)?.is_some())
}

fn solution_set(formula: &Basic, x: &Basic) -> R {
    crate::polys::cad::qe::solution_set(formula, x, &[], None, true)
}

fn radicals(result: &Basic) -> R {
    crate::polys::roots::in_radicals(result)
}

/// Whether the facts say nothing of the symbols but that they are real
/// numbers (the statements on the `unknown` apart: they are the condition
/// which is asked at a candidate) (`_silent_on`).
fn silent_on(facts: &Facts, symbols: &BTreeSet<Basic>, unknown: Option<&Basic>) -> bool {
    if symbols.iter().any(|s| facts.integer.contains(s)) {
        return false;
    }
    for c in &facts.conjuncts {
        let free: BTreeSet<Basic> = c.free_symbols();
        if !free.iter().any(|s| symbols.contains(s)) || unknown.is_some_and(|u| free.contains(u)) {
            continue;
        }
        if matches!(c.head(), Head::Contains)
            && matches!(c.args()[0].head(), Head::Symbol(_) | Head::Dummy(_, _))
            && is_reals(&c.args()[1])
        {
            continue;
        }
        return false;
    }
    true
}

/// The truth of a condition on the parameters under the facts (`with_real`
/// is the condition written with real symbols for the parameters which the
/// facts make real). A condition on one parameter of which the facts say
/// nothing is decided by solving it
/// ([`crate::solvers::transcendental::truth_alone`]): asking the facts for
/// it took a tenth of a second each time, most of the time of an inequality
/// solved by cases. The statements on the `unknown` are no statements on
/// the parameters here (`_decided_condition`).
fn decided_condition(
    with_real: &Basic,
    condition: &Basic,
    facts: &Facts,
    unknown: Option<&Basic>,
) -> PolyResult<Truth> {
    if silent_on(facts, &condition.free_symbols(), unknown) {
        let decided = crate::solvers::transcendental::truth_alone(with_real)?;
        if decided.solved {
            return Ok(decided.truth);
        }
    }
    evaluate(&normalize(&bounds_at_infinity_as_memberships(condition)?)?, facts)
}

/// The condition with its bounds at infinity, `-oo < e` and `e < oo` for a
/// finite `e`, written as the statement they make, `Contains(e, Reals)`.
/// (The bug: the condition that `1/a` is real, which the membership in
/// `Reals` evaluates to `(-oo < 1/a) & (1/a < oo)`, was decided `False`
/// under `a > 0` by the facts, whose normal form cleared the denominator `a`
/// into `a*(1 - oo*a) < 0`, and `solve(a*log(x) > 1, x, [a > 0])` was
/// `EmptySet`.) (`_bounds_at_infinity_as_memberships`)
fn bounds_at_infinity_as_memberships(condition: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in condition.preorder() {
        let (lower, upper) = match rel(&atom) {
            Some(RelOp::Lt | RelOp::Le) => (&atom.args()[0], &atom.args()[1]),
            Some(RelOp::Gt | RelOp::Ge) => (&atom.args()[1], &atom.args()[0]),
            _ => continue,
        };
        let bounded: &Basic = if matches!(lower.head(), Head::NegativeInfinity) {
            upper
        } else if matches!(upper.head(), Head::Infinity) {
            lower
        } else {
            continue;
        };
        if bounded.free_symbols().is_empty()
            || bounded.preorder().iter().any(|n| {
                matches!(
                    n.head(),
                    Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
                )
            })
            || crate::core::ask::may_be_infinite(bounded)
        {
            continue;
        }
        let membership: Basic = st::contains_node(bounded, &reals());
        rule.insert(atom.clone(), membership);
    }
    if rule.is_empty() {
        return Ok(condition.clone());
    }
    Ok(condition.xreplace(&rule))
}

/// Whether a symbol was given flags other than `real` and `commutative`
/// (`set(parameter.given_assumptions) - {'real', 'commutative'}`).
fn has_other_flags(symbol: &Basic) -> bool {
    match symbol.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d
            .given
            .iter()
            .any(|(p, _)| !matches!(p, Predicate::real | Predicate::commutative)),
        _ => false,
    }
}

/// A formula in a real unknown without its equations and inequations
/// between the unknown and a number which is not real: `Eq(x, I)` is false
/// and `Ne(x - 4 - I, 0)` true (`solve((x > 1) & Ne(x, I), x,
/// domain=Reals)` was `ConditionSet(x, Ne(x, I), Interval.open(1, oo))`)
/// (`_without_unreal_values`).
fn without_unreal_values(formula: &Basic, x: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in formula.preorder() {
        let Some(op @ (RelOp::Eq | RelOp::Ne)) = rel(&atom) else {
            continue;
        };
        let difference: Basic = sub(&atom.args()[0], &atom.args()[1])?;
        for value in [
            sub(&difference, x)?,
            crate::core::add::add(&[difference.clone(), x.clone()])?,
        ] {
            // (x - c or c - x)
            if value.free_symbols().is_empty()
                && is(&value, Predicate::real) == Some(false)
                && is(&value, Predicate::finite) == Some(true)
            {
                rule.insert(atom.clone(), boolean(op == RelOp::Ne));
            }
        }
    }
    if rule.is_empty() {
        return Ok(formula.clone());
    }
    xreplace_evaluated(formula, &rule)
}

/// Whether the relation is one of `>`, `>=`, `<`, `<=`.
fn is_ordering(b: &Basic) -> bool {
    matches!(rel(b), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le))
}

/// The symbols of the facts which are real, with the unknown
/// (`facts.real | {x}`).
fn real_with(facts: &Facts, x: &Basic) -> Vec<Basic> {
    let mut real: Vec<Basic> = facts.real.clone();
    if !real.contains(x) {
        real.push(x.clone());
    }
    real
}

/// Whether a formula in a real unknown is left to the cylindrical
/// decomposition together with the statements `on_x` on the unknown: a
/// formula with inequalities or inequations which is no single relation, an
/// inequation, or, beside such a statement, an inequality of degree at least
/// 3 which is not `k*x**n + c op 0` or beside an inequation with a parameter
/// (the other inequalities are solved in radicals:
/// [`crate::solvers::transcendental`]), and an equation of which a factor is
/// not solved by square roots and one other root ([`by_simple_roots`])
/// (`_needs_decomposition`).
fn needs_decomposition(formula: &Basic, on_x: &Basic, x: &Basic) -> PolyResult<bool> {
    if is_ordering(formula) {
        if is_true(on_x) {
            return Ok(false);
        }
        if conjuncts(on_x)
            .iter()
            .any(|c| rel(c) == Some(RelOp::Ne) && c.free_symbols().iter().any(|s| s != x))
        {
            return Ok(true);
        }
        let difference: Basic = sub(&formula.args()[0], &formula.args()[1])?;
        let Some(cs) = crate::solvers::transcendental::coefficients(&difference, x)? else {
            return Ok(false);
        };
        let degree: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
        return Ok(degree >= 3 && cs.iter().filter(|(k, _)| *k != 0).count() > 1);
    }
    if rel(formula) == Some(RelOp::Eq) {
        return Ok(!by_simple_roots(&sub(&formula.args()[0], &formula.args()[1])?, x)?);
    }
    Ok(
        (matches!(formula.head(), Head::And | Head::Or) || rel(formula) == Some(RelOp::Ne))
            && formula
                .preorder()
                .iter()
                .any(|atom| is_ordering(atom) || rel(atom) == Some(RelOp::Ne)),
    )
}

/// Whether the roots of a polynomial in `x` with parameters are written with
/// square roots and one other principal root: each factor over the rational
/// numbers is of degree at most 2 in a power of `x` (`x**4 - x**2 - a`). The
/// real roots of the other factors in Cardano's and Ferrari's formulas come
/// under the condition that a sum of roots of complex numbers is real, which
/// is not decided at the values of the parameters where the three roots of a
/// cubic are real: `solve(x**3 - x - a, x, domain=Reals)` at `a = 1/10`.
/// `true` for an expression which is no polynomial in `x` and its
/// parameters, or which is not factored (`_by_simple_roots`).
fn by_simple_roots(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let Some(cs) = crate::solvers::transcendental::coefficients(f, x)? else {
        return Ok(true);
    };
    let symbols: Vec<Basic> = sorted_symbols(&f.free_symbols());
    if cs.iter().map(|(k, _)| *k).max().unwrap_or(0) < 3
        || crate::core::expr::polynomial_like(f, &symbols, crate::core::expr::PolynomialKind::Polynomial) != Some(true)
    {
        return Ok(true);
    }
    let factored = crate::timeout::attempt_within(timeout(), || crate::polys::polytools::factor_list(f, &[]))?;
    let Some((_, factors)) = factored else {
        return Ok(true);
    };
    for (base, _) in &factors {
        let Some(of_factor) = crate::solvers::transcendental::coefficients(base, x)? else {
            continue;
        };
        let Some(degree) = of_factor.iter().map(|(k, _)| *k).max() else {
            continue;
        };
        let mut step: i64 = 0;
        for (k, _) in &of_factor {
            step = num_gcd(step, *k);
        }
        if degree / step.max(1) > 2 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The greatest common divisor of two natural numbers (`math.gcd`).
fn num_gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The part of the time limit which a decomposition may take
/// (`settings.timeout/DECOMPOSITION_SHARE`).
fn decomposition_limit() -> Option<f64> {
    timeout().map(|t| t / crate::solvers::transcendental::DECOMPOSITION_SHARE)
}

/// The real solutions of a formula of polynomial relations with rational
/// coefficients in a real unknown and real parameters, at which the
/// statements `on_x` hold, by the cases of the cylindrical decomposition
/// with the parameters first
/// ([`crate::polys::cad::cylindrical::cylindrical_cases`], as `cases=True`
/// writes them), without those which the facts on the parameters refute;
/// `None` for another formula, or where the decomposition takes more than a
/// part of the time limit. `solve((x**2 - a > 0) & (x < 1), x,
/// domain=Reals)` was `ConditionSet(x, a - x**2 < 0, Interval.open(-oo,
/// 1))` (`_by_decomposition`).
fn by_decomposition(formula: &Basic, on_x: &Basic, x: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    let Some(together) = to_polynomial(&and_(&[formula.clone(), on_x.clone()]), &real_with(facts, x))? else {
        return Ok(None);
    };
    if is_true(&together) || is_false(&together) {
        return Ok(None);
    }
    let mut free: BTreeSet<Basic> = together.free_symbols();
    let has_unknown: bool = free.remove(x);
    let parameters: Vec<Basic> = sorted_symbols(&free);
    if parameters.is_empty() || !has_unknown {
        return Ok(None);
    }
    let limit: Option<f64> = decomposition_limit();
    let mut cases: Option<Vec<ConditionedSet>> = crate::timeout::attempt_within(limit, || {
        crate::polys::cad::cylindrical::cylindrical_cases(&together, &parameters, std::slice::from_ref(x), None, true)
    })?;
    if cases.is_none() {
        cases = with_statements_at_the_roots(formula, on_x, x, facts, limit)?;
    }
    if cases.is_none() {
        cases = by_root_classification(formula, on_x, x, facts, limit)?;
    }
    let Some(cases) = cases else {
        return Ok(None);
    };
    let silent: bool = silent_on(facts, &parameters.iter().cloned().collect(), Some(x));
    let mut pieces: Vec<Basic> = Vec::new();
    for (condition, members) in cases {
        if is_false(&st::contains(&members, x)?) {
            // (no element has the flags of the unknown: {-9/16, 9/8} for an integer, TypeError)
            continue;
        }
        for part in crate::solvers::transcendental::alternatives(&condition) {
            let truth: Truth = if silent || part.free_symbols().is_empty() {
                None
            } else {
                evaluate_safely(&part, facts)?
            };
            match truth {
                Some(false) => {}
                Some(true) => pieces.push(members.clone()),
                None => pieces.push(condition_set(x, &part, &members)?),
            }
        }
    }
    Ok(Some(if pieces.is_empty() {
        empty()
    } else {
        st::union(&pieces)?
    }))
}

/// A condition on the parameters and the solutions under it.
type ConditionedSet = (Basic, Basic);

/// The cases of an equation without the statements on the unknown, whose
/// decomposition is much smaller (0.3 s instead of minutes for `x**3 + (a +
/// 1)*x**2 + (b**2 + 1)*x - 3 = 0` under `x <= b`: the resultant with `x -
/// b` is one more curve among the parameters), each root under the condition
/// that it satisfies the statements: an inequality of an indexed root, which
/// is decided at each value of the parameters. (Cardano's formulas came
/// under conditions on real and imaginary parts which were not decided at `a
/// = 1`, `b = -1/4`.) `None` when there are no statements, when the solutions
/// are not finitely many for some values of the parameters, or where this
/// takes more than `limit` (`_with_statements_at_the_roots`).
fn with_statements_at_the_roots(
    formula: &Basic,
    on_x: &Basic,
    x: &Basic,
    facts: &Facts,
    limit: Option<f64>,
) -> PolyResult<Option<Vec<ConditionedSet>>> {
    let real: Vec<Basic> = real_with(facts, x);
    let (Some(alone), Some(statements)) = (to_polynomial(formula, &real)?, to_polynomial(on_x, &real)?) else {
        return Ok(None);
    };
    let mut free: BTreeSet<Basic> = alone.free_symbols();
    if is_true(&statements) || is_false(&statements) || !free.remove(x) {
        return Ok(None);
    }
    let parameters: Vec<Basic> = sorted_symbols(&free);
    if parameters.is_empty() {
        return Ok(None);
    }
    let found = crate::timeout::attempt_within(limit, || {
        crate::polys::cad::cylindrical::cylindrical_cases(&alone, &parameters, std::slice::from_ref(x), None, true)
    })?;
    let Some(found) = found else {
        return Ok(None);
    };
    let mut cases: Vec<ConditionedSet> = Vec::new();
    for (condition, members) in found {
        if !matches!(members.head(), Head::FiniteSet) {
            return Ok(None);
        }
        for e in members.args() {
            let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
            let at_root: Basic = xreplace_evaluated(&statements, &rule)?;
            for part in crate::solvers::transcendental::alternatives(&condition) {
                let both: Basic = and_(&[part, at_root.clone()]);
                if !is_false(&both) {
                    cases.push((both, st::finite_set(std::slice::from_ref(e))));
                }
            }
        }
    }
    Ok(Some(cases))
}

/// The cases of a polynomial equation in `x` with parameters and no
/// statements on the unknown by the number of its distinct real roots
/// ([`crate::solvers::rootclassification::real_root_classification`],
/// conditions which are signs of polynomials in the parameters), the roots as
/// indexed real roots, where the cylindrical decomposition takes too long.
/// (The real roots of Ferrari's formula came under the conditions `Eq(im(r),
/// 0)`, true for some of them only, on huge nested radicals which SymPy took
/// minutes to evaluate, or crashed on, once numbers were substituted for the
/// parameters: `b + x**4 + x**3*(3*b - 2) + x**2*(a - 2) + 4*x - 4` at `a =
/// 0, b = -5`.) `None` for another formula, or where this takes more than
/// `limit` (`_by_root_classification`).
fn by_root_classification(
    formula: &Basic,
    on_x: &Basic,
    x: &Basic,
    facts: &Facts,
    limit: Option<f64>,
) -> PolyResult<Option<Vec<ConditionedSet>>> {
    if rel(formula) != Some(RelOp::Eq) || !is_true(on_x) {
        return Ok(None);
    }
    let Some(alone) = to_polynomial(formula, &real_with(facts, x))?.filter(|b| rel(b) == Some(RelOp::Eq)) else {
        return Ok(None);
    };
    let f: Basic = sub(&alone.args()[0], &alone.args()[1])?;
    let free: BTreeSet<Basic> = f.free_symbols();
    if !free.contains(x) || free.len() < 2 {
        return Ok(None);
    }
    let found = crate::timeout::attempt_within(limit, || {
        crate::solvers::rootclassification::real_root_classification(&f, x, 6)
    })?;
    let Some(found) = found else {
        return Ok(None);
    };
    let mut cases: Vec<ConditionedSet> = Vec::new();
    for (condition, count) in found {
        match count {
            None => cases.push((condition, reals())),
            Some(count) if count > 0 => {
                let roots: Vec<Basic> = (0..count as usize)
                    .map(|k| crate::polys::cad::indexedroot::indexed_root(&f, x, k))
                    .collect::<PolyResult<_>>()?;
                cases.push((condition, st::finite_set(&roots)));
            }
            Some(_) => {}
        }
    }
    Ok(Some(cases))
}

/// The most roots of a formula which are eliminated as new variables
/// ([`roots_eliminated`]).
const MAX_ROOT_VARIABLES: usize = 4;

/// A variable which stands for a real root of a formula, with the statement
/// which defines it: `Eq(u**q, base) & (u >= 0)` for the principal root
/// `base**(1/q)` (real where `base >= 0` only), and the variables met in its
/// base (one entry of `_RootVariables`).
struct RootVariable {
    variable: Basic,
    base: Basic,
    order: Int,
    definition: Basic,
    /// The indices of the variables which its base uses.
    depends: Vec<usize>,
}

/// The indices of the variables among `symbols` with those their bases use,
/// in the order of their creation (`_RootVariables.closure`).
fn root_closure(roots: &[RootVariable], symbols: &BTreeSet<Basic>) -> Vec<usize> {
    let mut found: BTreeSet<usize> = (0..roots.len())
        .filter(|i| symbols.contains(&roots[*i].variable))
        .collect();
    let mut pending: Vec<usize> = found.iter().copied().collect();
    while let Some(i) = pending.pop() {
        for d in &roots[i].depends {
            if found.insert(*d) {
                pending.push(*d);
            }
        }
    }
    found.into_iter().collect()
}

/// A power with an exponent which is a fraction (not an integer), whose base
/// is an expression in the `unknowns` or a positive rational number.
fn is_root_of(n: &Basic, unknowns: &BTreeSet<Basic>) -> bool {
    if !n.is_pow() {
        return false;
    }
    let (base, exponent) = (&n.args()[0], &n.args()[1]);
    exponent.is_rational_class()
        && !crate::core::expr::is_integer_class(exponent)
        && (base.free_symbols().iter().any(|s| unknowns.contains(s))
            || base.as_rational().is_some_and(|v| *v > Rat::ZERO))
}

/// A power of `e` with an exponent which is a fraction (not an integer) and
/// with no such power in its base, whose base is a polynomial in the
/// `unknowns` or a positive rational number (`sqrt(2)` in
/// `sqrt(2)*sqrt(-x)`) (`_innermost_root`).
fn innermost_root(e: &Basic, unknowns: &BTreeSet<Basic>) -> Option<Basic> {
    e.preorder()
        .into_iter()
        .find(|node| is_root_of(node, unknowns) && !node.args()[0].preorder().iter().any(|n| is_root_of(n, unknowns)))
}

/// A relation between rational functions written with polynomials with
/// rational coefficients in the variables `real`: `N*D op 0` with `Ne(D, 0)`
/// for `N/D op 0` (false at a pole), `None` when the relation is not of this
/// kind (`_cleared_relation`).
fn cleared_relation(relation: &Basic, real: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::assumptions::facts::is_rational_polynomial;
    use crate::core::function::expand_default;
    use crate::core::relational as r;
    let Some(op) = rel(relation) else {
        return Ok(None);
    };
    let difference: Basic = sub(&relation.args()[0], &relation.args()[1])?;
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(&difference, false, true)?)?;
    if !is_rational_polynomial(&numerator, real) || !is_rational_polynomial(&denominator, real) {
        return Ok(None);
    }
    let zero: Basic = int(0);
    let made = |e: &Basic| -> R {
        match op {
            RelOp::Eq => r::eq(e, &zero),
            RelOp::Ne => r::ne(e, &zero),
            RelOp::Lt => r::lt(e, &zero),
            RelOp::Le => r::le(e, &zero),
            RelOp::Gt => r::gt(e, &zero),
            RelOp::Ge => r::ge(e, &zero),
        }
    };
    let product: Basic = crate::core::mul::mul(&[numerator.clone(), denominator.clone()])?;
    if denominator.free_symbols().is_empty() {
        if denominator == zero {
            return Ok(None);
        }
        return Ok(Some(made(&expand_default(&product)?)?));
    }
    let pole: Basic = r::ne(&denominator, &zero)?;
    let cleared: Basic = if matches!(op, RelOp::Eq | RelOp::Ne) {
        made(&numerator)?
    } else {
        made(&expand_default(&product)?)?
    };
    Ok(Some(and_(&[cleared, pole])))
}

/// The negation normal form of a formula, each relation cleared of its
/// denominators with the statements of the roots it uses (`convert` in
/// `_roots_eliminated`).
fn with_root_statements(
    b: &Basic,
    positive: bool,
    roots: &[RootVariable],
    real: &[Basic],
) -> PolyResult<Option<Basic>> {
    if is_true(b) || is_false(b) {
        return Ok(Some(boolean(is_true(b) == positive)));
    }
    match b.head() {
        Head::Not => with_root_statements(&b.args()[0], !positive, roots, real),
        Head::And | Head::Or => {
            let mut parts: Vec<Basic> = Vec::new();
            for arg in b.args() {
                let Some(part) = with_root_statements(arg, positive, roots, real)? else {
                    return Ok(None);
                };
                parts.push(part);
            }
            Ok(Some(if matches!(b.head(), Head::And) == positive {
                and_(&parts)
            } else {
                crate::core::logic::or_(&parts)
            }))
        }
        Head::Relational(_) => {
            let relation: Basic = if positive {
                b.clone()
            } else {
                crate::core::relational::negated(b)
            };
            let Some(cleared) = cleared_relation(&relation, real)? else {
                return Ok(None);
            };
            let mut parts: Vec<Basic> = root_closure(roots, &relation.free_symbols())
                .into_iter()
                .map(|i| roots[i].definition.clone())
                .collect();
            parts.push(cleared);
            Ok(Some(and_(&parts)))
        }
        _ => Ok(None),
    }
}

/// A formula with real roots of polynomials in the real `unknowns`
/// (`sqrt(2*x - 2) - sqrt(3*x + 4) - 2 <= 0`, roots of roots, roots in
/// denominators) written as a polynomial formula with rational coefficients
/// in the unknowns and new variables, one for each root (`u = (2*x -
/// 2)**(1/2)` stated as `Eq(u**2, 2*x - 2) & (u >= 0)`), which holds for some
/// values of the new variables exactly where the formula does: each relation
/// in the negation normal form with the statements of the roots it uses, so
/// that it is false where they are not real numbers (a relation at a point
/// where it is undefined is false, its negation too: the domain rule
/// `'branch'`, which the pieces of the rule `'formula'` read the same way).
/// The new variables are to be eliminated by an existential quantifier: each
/// is determined by the unknowns, so that a conjunction of relations which
/// state the same root is that root stated once. `None` when the formula has
/// another function, a parameter, no root, or more than
/// [`MAX_ROOT_VARIABLES`] roots (`_roots_eliminated`).
fn roots_eliminated(formula: &Basic, unknowns: &[Basic]) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    use crate::core::power::pow;
    let known: BTreeSet<Basic> = unknowns.iter().cloned().collect();
    let free: BTreeSet<Basic> = formula.free_symbols();
    if free.is_empty() || !free.is_subset(&known) {
        return Ok(None);
    }
    let mut roots: Vec<RootVariable> = Vec::new();
    let mut replaced: Basic = formula.clone();
    while let Some(node) = innermost_root(&replaced, &known) {
        if roots.len() >= MAX_ROOT_VARIABLES {
            return Ok(None);
        }
        let base: Basic = node.args()[0].clone();
        let exponent: &Rat = node.args()[1].as_rational().expect("a rational exponent");
        let (p, q): (Int, Int) = (crate::numbers::numer(exponent), crate::numbers::denom(exponent));
        let found: Option<Basic> = roots
            .iter()
            .find(|r| r.base == base && r.order == q)
            .map(|r| r.variable.clone());
        let u: Basic = match found {
            Some(u) => u,
            None => {
                let name: String = format!("u{}", roots.len());
                let u: Basic = crate::core::symbol::Dummy::new(&name, &[(Predicate::real, true)]).0;
                let free: BTreeSet<Basic> = base.free_symbols();
                let depends: Vec<usize> = (0..roots.len())
                    .filter(|i| free.contains(&roots[*i].variable))
                    .collect();
                let difference: Basic = sub(&pow(&u, &Basic::integer(q.clone()))?, &base)?;
                roots.push(RootVariable {
                    variable: u.clone(),
                    base,
                    order: q,
                    definition: and_(&[
                        crate::core::relational::eq(&difference, &int(0))?,
                        crate::core::relational::ge(&u, &int(0))?,
                    ]),
                    depends,
                });
                u
            }
        };
        let rule: HashMap<Basic, Basic> = [(node.clone(), pow(&u, &Basic::integer(p))?)].into_iter().collect();
        replaced = xreplace_evaluated(&replaced, &rule)?;
    }
    if roots.is_empty() {
        return Ok(None);
    }
    let variables: Vec<Basic> = roots.iter().map(|r| r.variable.clone()).collect();
    let mut real: Vec<Basic> = unknowns.to_vec();
    real.extend(variables.iter().cloned());
    Ok(with_root_statements(&replaced, true, &roots, &real)?.map(|polynomial| (polynomial, variables)))
}

/// The variables bound by existential quantifiers.
fn existential(variables: &[Basic]) -> crate::polys::cad::qe::QuantifierPrefix {
    variables
        .iter()
        .map(|u| (crate::polys::cad::qe::Quantifier::Exists, u.clone()))
        .collect()
}

/// The real solutions of a formula with real roots of polynomials in `x` and
/// no parameter ([`roots_eliminated`]), from a decomposition of the unknown
/// and the roots, which are then projected away
/// ([`crate::polys::cad::qe::solution_set`]): the radicals isolated and
/// squared under the conditions of their signs, as by hand. `sqrt(2*x - 2) -
/// sqrt(3*x + 4) - 2 <= 0` was left as a `ConditionSet`; it is `Interval(1,
/// oo)`. `None` for another formula, or where this takes more than a part of
/// the time limit (`_by_eliminated_roots`).
fn by_eliminated_roots(formula: &Basic, on_x: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if on_x.free_symbols().iter().any(|s| s != x) {
        return Ok(None);
    }
    let together: Basic = and_(&[formula.clone(), on_x.clone()]);
    let Some((polynomial, variables)) = roots_eliminated(&together, std::slice::from_ref(x))? else {
        return Ok(None);
    };
    let prefix = existential(&variables);
    let found = crate::timeout::attempt_within(decomposition_limit(), || {
        crate::polys::cad::qe::solution_set(&polynomial, x, &prefix, None, true)
    })?;
    found.map(|s| radicals(&s)).transpose()
}

/// The real solutions of a system with real roots of polynomials in several
/// real unknowns and no parameter ([`roots_eliminated`]), described
/// cylindrically after the roots are projected away
/// ([`crate::polys::cad::cylindrical::cylindrical_set_quantified`] with an
/// existential quantifier over them). `sqrt(x*y - 1) - 3*x - 1 < 0` raised
/// `NotImplementedError`. `None` for another system, or where the
/// decomposition takes more than the time limit. The unknowns which are
/// integers, positive, ... by their flags or by a statement are so in the
/// solutions ([`Numbers`]) (`_multivariate_eliminated_roots`).
fn multivariate_eliminated_roots(
    statements: &[Basic],
    conditions: &[Basic],
    symbols: &[Basic],
    facts: &Facts,
) -> PolyResult<Option<Basic>> {
    let mut parts: Vec<Basic> = statements.to_vec();
    parts.extend_from_slice(conditions);
    let formula: Basic = and_(&parts);
    let fractional = |p: &Basic| {
        p.is_pow()
            && p.args()[1].is_rational_class()
            && !crate::core::expr::is_integer_class(&p.args()[1])
            && p.free_symbols().iter().any(|s| symbols.contains(s))
    };
    if !formula.preorder().iter().any(fractional) {
        return Ok(None);
    }
    let numbers: Numbers = Numbers::new(symbols, &conjuncts(&formula), facts)?;
    if !numbers.known {
        return Ok(None);
    }
    let Some((polynomial, variables)) = roots_eliminated(&numbers.relations, &numbers.names)? else {
        return Ok(None);
    };
    let prefix = existential(&variables);
    let found = crate::timeout::attempt_within(timeout(), || {
        crate::polys::cad::cylindrical::cylindrical_set_quantified(&polynomial, &numbers.names, None, true, &prefix)
    })?;
    found.map(|s| numbers.met_with(&s)).transpose()
}

/// The solutions of `formula` in `x`: over the reals, the relations which the
/// methods below do not solve (floor, ceiling, frac, Mod, Max and Min, functions
/// constant by pieces, powers of the unknown in its exponent, sums of
/// logarithms) are tried first by [`solve_unsolved_univariate`], and again when
/// the methods leave the formula unsolved (`_univariate`).
fn univariate(formula: &Basic, x: &Basic, facts: &Facts, domain: Option<&Basic>) -> R {
    let dom: Basic = domain_set(facts, std::slice::from_ref(x), domain)?;
    let mut whole: Option<Basic> = None;
    if is_reals(&dom) {
        let mut parts: Vec<Basic> = vec![formula.clone()];
        parts.extend(
            facts
                .conjuncts
                .iter()
                .filter(|c| {
                    c.free_symbols().contains(x)
                        && !(matches!(c.head(), Head::Contains) && c.args()[0] == *x && c.args()[1] == dom)
                })
                .cloned(),
        );
        let on_x: Basic = and_(&parts);
        if unsolved_by_solve(&on_x, x)? {
            if let Some(found) = solve_unsolved_univariate(&on_x, x)? {
                return Ok(found);
            }
        }
        whole = Some(on_x);
    }
    let result: Basic = univariate_by_methods(formula, x, facts, domain)?;
    if let Some(whole) = whole {
        let free: BTreeSet<Basic> = whole.free_symbols();
        if free.len() == 1 && free.contains(x) && !is_solved(&result) {
            if let Some(found) = solve_unsolved_univariate(&whole, x)?.filter(is_solved) {
                return Ok(found);
            }
        }
    }
    Ok(result)
}

/// (`_univariate_by_methods`).
fn univariate_by_methods(formula: &Basic, x: &Basic, facts: &Facts, domain: Option<&Basic>) -> R {
    let dom: Basic = domain_set(facts, std::slice::from_ref(x), domain)?;
    let without_unreal: Basic;
    let mut formula: &Basic = formula;
    if is_reals(&dom) {
        without_unreal = without_unreal_values(formula, x)?;
        formula = &without_unreal;
    }
    let on_x: Basic = and_(
        &facts
            .conjuncts
            .iter()
            .filter(|c| {
                c.free_symbols().contains(x)
                    && !(matches!(c.head(), Head::Contains) && c.args()[0] == *x && c.args()[1] == dom)
            })
            .cloned()
            .collect::<Vec<Basic>>(),
    );
    let others: Basic = and_(
        &facts
            .conjuncts
            .iter()
            .filter(|c| !c.free_symbols().contains(x))
            .cloned()
            .collect::<Vec<Basic>>(),
    );
    // (the unknown is real by the facts given: those about the parameters alone, kept below, do not say it
    // any more, and a statement x >= 0 beside a real parameter was not read as a region of the real line)
    let real_unknown: bool = facts.real.contains(x);
    let owned: Facts;
    let mut facts: &Facts = facts;
    if !is_true(&others) && !others.free_symbols().is_empty() {
        owned = Facts::new(std::slice::from_ref(&others), None, &[])?;
        facts = &owned;
    }
    let mut parameters: BTreeSet<Basic> = formula.free_symbols().into_iter().filter(|s| s != x).collect();
    let mut with_unknown: Vec<Basic> = facts.real.clone();
    if real_unknown && !with_unknown.contains(x) {
        with_unknown.push(x.clone());
    }
    let real_for_x: &[Basic] = if real_unknown { &with_unknown } else { &facts.real };
    let polynomial_on_x: Option<Basic> = if on_x.free_symbols().iter().all(|s| s == x) {
        to_polynomial(&on_x, real_for_x)?
    } else {
        None
    };
    let polynomial_formula: Option<Basic> = if parameters.is_empty() && facts.real.contains(x) {
        to_polynomial(formula, &facts.real)?
    } else {
        None
    };
    if let (Some(pox), Some(pf)) = (&polynomial_on_x, &polynomial_formula) {
        let real: Basic = radicals(&solution_set(&and_(&[pf.clone(), pox.clone()]), x)?)?;
        if matches!(dom.head(), Head::Reals) {
            return Ok(real);
        }
        return intersect(&[real, dom]);
    }
    // the statements on the unknown with a parameter in their bound beside an inequality (x < r): the
    // inequality is solved without them, and its solutions are met with their regions by cases on the
    // parameters (the whole was left unsolved: ConditionSet(x, (r > x) & (x**2 < 4), Reals))
    let is_ordered = |c: &Basic| matches!(rel(c), Some(RelOp::Gt | RelOp::Lt | RelOp::Ge | RelOp::Le));
    let mut bounds: Vec<Basic> = conjuncts(&on_x)
        .into_iter()
        .filter(|c| c.free_symbols().iter().any(|s| s != x))
        .collect();
    let mut plain_on_x: Basic = on_x.clone();
    let mut plain_polynomial: Option<Basic> = polynomial_on_x.clone();
    if !bounds.is_empty()
        && formula.preorder().iter().any(is_ordered)
        && bounds.iter().all(|c| {
            is_ordered(c)
                && c.free_symbols()
                    .iter()
                    .filter(|s| *s != x)
                    .all(|s| facts.real.contains(s))
        })
    {
        plain_on_x = and_(
            &conjuncts(&on_x)
                .into_iter()
                .filter(|c| !bounds.contains(c))
                .collect::<Vec<Basic>>(),
        );
        plain_polynomial = if plain_on_x.free_symbols().iter().all(|s| s == x) {
            to_polynomial(&plain_on_x, real_for_x)?
        } else {
            None
        };
        for c in &bounds {
            parameters.extend(c.free_symbols().into_iter().filter(|s| s != x));
        }
    } else {
        bounds = Vec::new();
    }
    if matches!(dom.head(), Head::Reals) && needs_decomposition(formula, &on_x, x)? {
        if let Some(decomposed) = by_decomposition(formula, &on_x, x, facts)? {
            return Ok(decomposed);
        }
    }
    if matches!(dom.head(), Head::Reals) && plain_polynomial.is_some() {
        // transcendental formulas reduced to polynomial ones through
        // their kernels (exp, log, sin and cos, roots); the parameters
        // carry their assumptions into the polynomial solving and the
        // inversion of the kernels
        let facts_: Facts = facts.clone();
        // (the parameters which the facts make real are real symbols while the kernels are inverted:
        // the condition for a value of a kernel to be real is written with them, a >= 0 for sqrt(a))
        let mut real_symbols: HashMap<Basic, Basic> = HashMap::new();
        let mut plain_symbols: HashMap<Basic, Basic> = HashMap::new();
        for parameter in sorted_symbols(&parameters) {
            if facts.real.contains(&parameter) && is(&parameter, Predicate::real) != Some(true) {
                let real_symbol: Basic =
                    crate::core::symbol::Dummy::new(&symbol_name(&parameter), &[(Predicate::real, true)]).0;
                real_symbols.insert(parameter.clone(), real_symbol.clone());
                plain_symbols.insert(real_symbol, parameter);
            }
        }
        let with_real: Basic = xreplace_evaluated(formula, &real_symbols)?;
        // (the facts without the statements on the unknown, for the formulas solved on the way)
        // (the parameters which the statements made real stay real)
        let inner_facts: Facts = if bounds.is_empty() {
            facts.clone()
        } else {
            let mut items: Vec<Basic> = facts
                .conjuncts
                .iter()
                .filter(|c| !c.free_symbols().contains(x))
                .cloned()
                .collect();
            for p in sorted_symbols(&parameters) {
                if facts.real.contains(&p) {
                    items.push(Basic::new(Head::Contains, vec![p, reals()]));
                }
            }
            Facts::new(&items, None, &[])?
        };
        let solver = |f: &Basic, v: &Basic| -> PolyResult<Option<Basic>> {
            // (a real number which stands for a function of the parameters, log(a), is real beside them)
            let standing: BTreeSet<Basic> = f
                .free_symbols()
                .into_iter()
                .filter(|s| s != v && !plain_symbols.contains_key(s) && is(s, Predicate::real) == Some(true))
                .collect();
            let stated: Facts = inner_facts.with_reals(&sorted_symbols(&standing))?;
            let plain: Basic = xreplace_evaluated(f, &plain_symbols)?;
            let solved: Basic = univariate(&plain, v, &stated, Some(&reals()))?;
            Ok(Some(xreplace_evaluated(&solved, &real_symbols)?))
        };
        let decide = |c: &Basic| -> PolyResult<Option<bool>> {
            decided_condition(c, &xreplace_evaluated(c, &plain_symbols)?, &facts_, Some(x))
        };
        let mut transcendental: Option<Basic> = crate::timeout::attempt_within(timeout(), || {
            crate::solvers::transcendental::solve_transcendental_by_rule(
                &with_real,
                x,
                Some(&solver),
                Some(&decide),
                true,
                None,
            )
        })?
        .flatten();
        if let Some(unrestricted) = transcendental.clone().filter(|_| !bounds.is_empty()) {
            let regions: Vec<Basic> = bounds
                .iter()
                .map(|c| xreplace_evaluated(c, &real_symbols))
                .collect::<PolyResult<_>>()?;
            transcendental = crate::timeout::attempt_within(timeout(), || {
                crate::solvers::transcendental::restricted_to(&unrestricted, &regions, x, Some(&solver), Some(&decide))
            })?
            .flatten();
        }
        if transcendental.as_ref().map_or(true, has_condition_set) && parameters.is_empty() && bounds.is_empty() {
            // (roots of several bases: the roots isolated and squared under their signs)
            if let Some(eliminated) = by_eliminated_roots(formula, &on_x, x)? {
                return Ok(eliminated);
            }
        }
        if let Some(t) = transcendental {
            let t: Basic = xreplace_evaluated(&t, &plain_symbols)?;
            let on_the_unknown = |c: &Basic| {
                matches!(rel(c), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le))
                    && c.free_symbols().iter().all(|s| s == x)
            };
            let statements: Vec<Basic> = crate::assumptions::facts::conjuncts(&on_x);
            if t.preorder().iter().any(|n| matches!(n.head(), Head::ConditionSet))
                && parameters.is_empty()
                && bounds.is_empty()
                && statements.iter().all(on_the_unknown)
            {
                // no closed form: the real roots are isolated on the region of the statements on the
                // unknown (tan(x) > x under 0 < x < 10 was a ConditionSet)
                if let Some(described) = statements_region(&statements, x)? {
                    let alone: Facts = Facts::new(&[], Some(&reals()), std::slice::from_ref(x))?;
                    let isolated: Option<Basic> =
                        crate::timeout::attempt_within(timeout(), || isolated_(formula, x, &alone, &described))?
                            .flatten();
                    if let Some(solved) = isolated {
                        return Ok(solved);
                    }
                }
            }
            // (the statements on the unknown at the solutions with parameters as conditions on them:
            // x*Abs(x) = a under x > 1 and a > 0 was Intersection({sqrt(a)}, Interval.open(1, oo)))
            return restrict(&t, x, &plain_on_x, facts, formula, true);
        }
    }
    if !bounds.is_empty() {
        parameters = formula.free_symbols().into_iter().filter(|s| s != x).collect();
    }
    let refiner = crate::assumptions::refine::Refiner::new(facts.clone());
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back_symbols: HashMap<Basic, Basic> = HashMap::new();
    for parameter in sorted_symbols(&parameters) {
        let mut only: BTreeSet<Basic> = BTreeSet::new();
        only.insert(parameter.clone());
        let found: Option<Basic> = if silent_on(facts, &only, None) && !has_other_flags(&parameter) {
            // (nothing to ask: the sign of a parameter the facts do not speak of is not decided)
            if facts.real.contains(&parameter) {
                refiner.real_dummy_for(&parameter)
            } else {
                None
            }
        } else {
            refiner.dummy_for(&parameter)?
        };
        if let Some(d) = found {
            forward.insert(parameter.clone(), d.clone());
            back_symbols.insert(d, parameter);
        }
    }
    let abstracted: Basic = xreplace_evaluated(formula, &forward)?;
    let mut condition: Basic = on_x.clone();
    let mut solving_domain: Basic = dom.clone();
    if !parameters.is_empty() && !matches!(dom.head(), Head::Complexes) {
        let ordered = |op: Option<RelOp>| matches!(op, Some(RelOp::Gt | RelOp::Lt | RelOp::Ge | RelOp::Le));
        let ordered_condition: bool = conjuncts(&condition).iter().any(|c| ordered(rel(c)));
        let ordered_formula: bool = formula.preorder().iter().any(|a| ordered(rel(a)));
        if matches!(dom.head(), Head::Reals) && (ordered_formula || by_cases_of(&abstracted, x)?) {
            // an inequality only makes sense between real numbers; an equation with Abs, sign, Max, Min of
            // the unknown is solved by cases over the reals (x*Abs(x) = a under x > 1 was a ConditionSet of
            // the equation)
            solving_domain = reals();
        } else {
            solving_domain = complexes();
            if matches!(dom.head(), Head::Reals) && !ordered_condition {
                // (the membership itself, not its truth by the flags of the unknown: Contains(x, Reals) is
                // true of a real symbol x, and the candidates -sqrt(a), sqrt(a) of x**2 = a were not asked
                // whether they are real. For an unknown with other flags, an integer k, and no domain
                // given, the rule of the flags stands)
                let other_flags: bool = match x.head() {
                    Head::Symbol(d) | Head::Dummy(d, _) => d
                        .given
                        .iter()
                        .any(|(p, _)| !matches!(p, Predicate::real | Predicate::commutative)),
                    _ => false,
                };
                let member: Basic = if domain.is_some() || !other_flags {
                    Basic::new(Head::Contains, vec![x.clone(), dom.clone()])
                } else {
                    membership(x, &dom)?
                };
                condition = and_(&[member, condition]);
            } else if !matches!(dom.head(), Head::Reals) {
                condition = and_(&[membership(x, &dom)?, condition]);
            }
        }
    }
    let real_dom: bool = is_subset_reals(&dom)?;
    if parameters.is_empty() && real_dom {
        let periodic: Option<Basic> =
            crate::timeout::attempt_within(timeout(), || periodic_(formula, x, facts, &dom))?.flatten();
        if let Some(p) = periodic {
            return restrict(&p, x, &condition, facts, formula, true);
        }
    }
    let result: Basic = solveset_(&abstracted, x, &solving_domain)?;
    let result: Basic = xreplace_evaluated(&result, &back_symbols)?;
    let restricted: Basic = restrict(&result, x, &condition, facts, formula, real_dom)?;
    let has_condition_set: bool = restricted
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::ConditionSet));
    if parameters.is_empty() && has_condition_set && real_dom && on_x.free_symbols().iter().all(|s| s == x) {
        // (not beside a statement on the unknown with a parameter in it, which the isolation does not read:
        // solve(x**2 - 1, x, x > r) was {-1, 1} for every r)
        let isolated: Option<Basic> =
            crate::timeout::attempt_within(timeout(), || isolated_(formula, x, facts, &dom))?.flatten();
        if let Some(i) = isolated {
            return Ok(i);
        }
    }
    Ok(restricted)
}

fn period_of(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut period: Option<Basic> = None;
    let mut seen: Vec<Basic> = Vec::new();
    for atom in formula.preorder() {
        if rel(&atom).is_none() || seen.contains(&atom) {
            continue;
        }
        seen.push(atom.clone());
        let difference: Basic = sub(&atom.args()[0], &atom.args()[1])?;
        if !difference.free_symbols().contains(x) {
            continue;
        }
        let value: Option<Basic> =
            crate::timeout::attempt_within(timeout(), || crate::calculus::util::periodicity(&difference, x, false))?
                .flatten();
        let Some(value) = value else { return Ok(None) };
        if is(&value, Predicate::positive) != Some(true) || is(&value, Predicate::finite) != Some(true) {
            return Ok(None);
        }
        if !value.free_symbols().is_empty() {
            return Ok(None);
        }
        period = match period {
            None => Some(value),
            Some(p) => match common_period(&p, &value)? {
                Some(c) => Some(c),
                None => return Ok(None),
            },
        };
    }
    Ok(period)
}

fn common_period(first: &Basic, second: &Basic) -> PolyResult<Option<Basic>> {
    let ratio: Basic = crate::simplify::simplify::simplify(
        &crate::core::mul::div(first, second)?,
        &crate::simplify::simplify::Options::default(),
    )?;
    if !ratio.is_rational_class() {
        return Ok(None);
    }
    let q: Int = Int::from(crate::numbers::denom(ratio.as_rational().expect("rational")));
    Ok(Some(crate::core::mul::mul(&[
        first.clone(),
        Basic::from_rational(Rat::from(q)),
    ])?))
}

fn region_of(x: &Basic, facts: &Facts, dom: &Basic) -> R {
    let mut described: Option<Basic> =
        crate::assumptions::analysis::domain_of(x, &facts.with_reals(std::slice::from_ref(x))?)?;
    if described.is_none() {
        let relations: Vec<Basic> = facts
            .conjuncts
            .iter()
            .filter(|c| rel(c).is_some() && c.free_symbols().iter().all(|s| s == x))
            .cloned()
            .collect();
        let restricted: Facts = Facts::new(&relations, Some(&reals()), std::slice::from_ref(x))?;
        described = crate::assumptions::analysis::domain_of(x, &restricted.with_reals(std::slice::from_ref(x))?)?;
    }
    match described {
        None => Ok(dom.clone()),
        Some(d) => intersect(&[d, dom.clone()]),
    }
}

fn has_rel(formula: &Basic, ops: &[RelOp]) -> bool {
    formula
        .preorder()
        .iter()
        .any(|n| rel(n).is_some_and(|o| ops.contains(&o)))
}

fn periodic_(formula: &Basic, x: &Basic, facts: &Facts, dom: &Basic) -> PolyResult<Option<Basic>> {
    let only_x: bool = formula.free_symbols().len() == 1 && formula.free_symbols().contains(x);
    if !only_x || !has_rel(formula, &[RelOp::Gt, RelOp::Lt, RelOp::Ge, RelOp::Le]) {
        return Ok(None);
    }
    if has_rel(formula, &[RelOp::Eq, RelOp::Ne]) {
        return Ok(None);
    }
    let Some(period) = period_of(formula, x)? else {
        return Ok(None);
    };
    let window: Basic = st::interval(&int(0), &period, false, true)?;
    let Some(base) = base_over_period(formula, x, &period)? else {
        return Ok(None);
    };
    let region: Basic = region_of(x, facts, dom)?;
    if matches!(base.head(), Head::EmptySet) || matches!(region.head(), Head::EmptySet) {
        return Ok(Some(empty()));
    }
    if base == window {
        return Ok(Some(region));
    }
    let Some(tiles) = tiles_of(crate::assumptions::analysis::pieces(&region).as_deref(), &period)? else {
        let m: Basic = crate::core::modulo::modulo(x, &period)?;
        return Ok(Some(condition_set(x, &membership(&m, &base)?, &region)?));
    };
    let mut copies: Vec<Basic> = Vec::new();
    for k in tiles {
        copies.push(translated(&base, &crate::core::mul::mul(&[int(k), period.clone()])?)?);
    }
    Ok(Some(intersect(&[st::union(&copies)?, region])?))
}

fn translated(s: &Basic, offset: &Basic) -> R {
    if *offset == int(0) {
        return Ok(s.clone());
    }
    let shift = |e: &Basic| crate::core::add::add(&[e.clone(), offset.clone()]);
    match s.head() {
        Head::Interval => {
            let (a, b, lo, hi) = st::interval_parts(s);
            st::interval(&shift(&a)?, &shift(&b)?, lo, hi)
        }
        Head::FiniteSet => Ok(st::finite_set(
            &s.args().iter().map(shift).collect::<PolyResult<Vec<Basic>>>()?,
        )),
        Head::Union => {
            let parts: Vec<Basic> = s
                .args()
                .iter()
                .map(|a| translated(a, offset))
                .collect::<PolyResult<_>>()?;
            st::union(&parts)
        }
        Head::EmptySet => Ok(s.clone()),
        _ => {
            let d: Basic = crate::core::symbol::Dummy::new("shift", &[]).0;
            crate::sets::fancysets::image_set(
                &Basic::new(Head::Tuple, vec![d.clone()]),
                &shift(&d)?,
                std::slice::from_ref(s),
            )
        }
    }
}

const TILES: i64 = 64;

fn ordering(point: &Basic) -> f64 {
    match crate::core::evalf::numeric_value(point, crate::numeric::dps_to_prec(20)) {
        Some(v) => {
            let (re, im) = crate::core::evalf::parts(&v);
            if im == crate::core::evalf::Real::ZERO {
                let f: f64 = re.to_f64().value();
                if f.is_finite() {
                    return f;
                }
            }
            if matches!(point.head(), Head::NegativeInfinity) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        }
        None => {
            if matches!(point.head(), Head::NegativeInfinity) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        }
    }
}

fn tiles_of(pieces: Option<&[Basic]>, period: &Basic) -> PolyResult<Option<std::ops::RangeInclusive<i64>>> {
    let Some(pieces) = pieces else { return Ok(None) };
    if pieces.is_empty() {
        return Ok(None);
    }
    let starts: Vec<Basic> = pieces.iter().map(|p| st::interval_parts(p).0).collect();
    let ends: Vec<Basic> = pieces.iter().map(|p| st::interval_parts(p).1).collect();
    let pick = |v: &[Basic], max: bool| -> Basic {
        let mut best: &Basic = &v[0];
        for p in v {
            let better: bool = if max {
                ordering(p) > ordering(best)
            } else {
                ordering(p) < ordering(best)
            };
            if better {
                best = p;
            }
        }
        best.clone()
    };
    let (low, high) = (pick(&starts, false), pick(&ends, true));
    if is(&low, Predicate::finite) != Some(true) || is(&high, Predicate::finite) != Some(true) {
        return Ok(None);
    }
    let floor = |e: &Basic| -> PolyResult<Basic> {
        crate::functions::elementary::integers::floor(&crate::core::mul::div(e, period)?)
    };
    let (first, last) = (floor(&low)?, floor(&high)?);
    let as_int = |e: &Basic| -> Option<i64> {
        if e.is_integer_value() {
            i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
        } else {
            None
        }
    };
    let (Some(f), Some(l)) = (as_int(&first), as_int(&last)) else {
        return Ok(None);
    };
    if l - f + 1 > TILES {
        return Ok(None);
    }
    Ok(Some(f..=l))
}

/// The solutions in `[0, T)` of a formula of the period `T`
/// (`_base_over_period`).
fn base_over_period(formula: &Basic, x: &Basic, period: &Basic) -> PolyResult<Option<Basic>> {
    let window: Basic = st::interval(&int(0), period, false, true)?;
    if matches!(formula.head(), Head::And | Head::Or) {
        let solved: Basic = solveset_(formula, x, &window)?;
        if !has_condition_set(&solved) {
            return Ok(Some(solved));
        }
        // (relation by relation over the common period)
        let mut parts: Vec<Basic> = Vec::new();
        for argument in formula.args() {
            let Some(part) = base_over_period(argument, x, period)? else {
                return Ok(None);
            };
            parts.push(part);
        }
        let met: Basic = if matches!(formula.head(), Head::And) {
            st::intersection(&parts)?
        } else {
            st::union(&parts)?
        };
        return Ok(Some(evaluated_set(&met)?));
    }
    if formula.preorder().iter().any(has_poles) || has_denominator(formula, x)? {
        // (the poles: the isolation of the zeros wants a function without them, and tan(x) > 2 was left unsolved)
        if let Some(arc) = tangent_arc(formula, x, period)? {
            return Ok(Some(arc));
        }
        return between_poles(formula, x, period);
    }
    let facts: Facts = Facts::new(&[], Some(&reals()), std::slice::from_ref(x))?;
    let full: Basic = st::interval(&int(0), period, false, false)?;
    let isolated: Option<Basic> =
        crate::timeout::attempt_within(timeout(), || isolated_(formula, x, &facts, &full))?.flatten();
    if let Some(i) = isolated {
        return Ok(Some(intersect(&[i, window])?));
    }
    let solved: Basic = solveset_(formula, x, &window)?;
    if has_condition_set(&solved) {
        return Ok(None);
    }
    Ok(Some(solved))
}

fn has_condition_set(s: &Basic) -> bool {
    s.preorder().iter().any(|n| matches!(n.head(), Head::ConditionSet))
}

/// Whether the node is a tangent, a cotangent, a secant or a cosecant.
fn has_poles(node: &Basic) -> bool {
    matches!(
        node.head(),
        Head::Function(Function::Tan | Function::Cot | Function::Sec | Function::Csc)
    )
}

/// Whether a relation has a quotient with the unknown below
/// (`_has_denominator`).
fn has_denominator(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    if rel(formula).is_none() {
        return Ok(false);
    }
    let difference: Basic = sub(&formula.args()[0], &formula.args()[1])?;
    let together: Basic = crate::polys::rationaltools::together(&difference, false, true)?;
    Ok(crate::core::expr::as_numer_denom(&together)?.1.has(x))
}

/// `(a, b)` when `e = a*v + b`, `a` not zero (`_coefficients` with the
/// powers 0 and 1 alone).
fn line_in(e: &Basic, v: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(found) = crate::solvers::transcendental::coefficients(e, v)? else {
        return Ok(None);
    };
    let mut line: (Option<Basic>, Basic) = (None, int(0));
    for (power, c) in found {
        match power {
            0 => line.1 = c,
            1 => line.0 = Some(c),
            _ => return Ok(None),
        }
    }
    Ok(line.0.map(|slope| (slope, line.1)))
}

/// The solutions in `[0, T)` of an inequality between a tangent or a
/// cotangent of `m*x + b` and a number `c`, `T = pi/Abs(m)`: the arc from
/// `atan(c)` to the pole `pi/2` for `tan(u) > c`, moved into the window.
/// `None` for another formula (`_tangent_arc`).
fn tangent_arc(formula: &Basic, x: &Basic, period: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::function::expand_default as expand;
    use crate::core::mul::{div, mul, neg};
    let Some(op) = rel(formula).filter(|op| matches!(op, RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le)) else {
        return Ok(None);
    };
    let difference: Basic = sub(&formula.args()[0], &formula.args()[1])?;
    let functions: Vec<Basic> = difference.atoms(Some(&|n: &Basic| {
        n.has(x) && (has_poles(n) || n.is_function(Function::Sin) || n.is_function(Function::Cos))
    }));
    let [function] = functions.as_slice() else {
        return Ok(None);
    };
    let tangent: bool = function.is_function(Function::Tan);
    if !tangent && !function.is_function(Function::Cot) {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::real, true)]).0;
    let rule: HashMap<Basic, Basic> = [(function.clone(), t.clone())].into_iter().collect();
    let Some((factor, constant)) = line_in(&xreplace_evaluated(&difference, &rule)?, &t)? else {
        return Ok(None);
    };
    let Some((slope, shift)) = line_in(&function.args()[0], x)? else {
        return Ok(None);
    };
    let c: Basic = expand(&neg(&div(&constant, &factor)?)?)?;
    let yes = |e: &Basic, p: Predicate| is(e, p) == Some(true);
    let signed = |e: &Basic| yes(e, Predicate::real) && (yes(e, Predicate::positive) || yes(e, Predicate::negative));
    let half_turn: Basic = div(&Basic::pi(), &crate::functions::elementary::complexes::abs_(&slope)?)?;
    if !signed(&factor)
        || !signed(&slope)
        || !yes(&shift, Predicate::real)
        || !yes(&c, Predicate::real)
        || expand(&sub(period, &half_turn)?)? != int(0)
    {
        return Ok(None);
    }
    let op: RelOp = if yes(&factor, Predicate::positive) {
        op
    } else {
        op.reversed()
    };
    let above: bool = matches!(op, RelOp::Gt | RelOp::Ge);
    let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
    let angle: Basic = crate::functions::elementary::inverse::atan(&c)?;
    let quarter: Basic = div(&Basic::pi(), &int(2))?;
    let ends: (Basic, Basic) = match (tangent, above) {
        (true, true) => (angle, quarter),
        (true, false) => (neg(&quarter)?, angle),
        (false, true) => (int(0), sub(&quarter, &angle)?),
        (false, false) => (sub(&quarter, &angle)?, Basic::pi()),
    };
    // (the end which is the pole is open)
    let mut is_open: (bool, bool) = if above == tangent {
        (strict, true)
    } else {
        (true, strict)
    };
    let moved = |end: &Basic| -> R { expand(&div(&sub(end, &shift)?, &slope)?) };
    let (mut low, mut high): (Basic, Basic) = (moved(&ends.0)?, moved(&ends.1)?);
    if yes(&slope, Predicate::negative) {
        std::mem::swap(&mut low, &mut high);
        is_open = (is_open.1, is_open.0);
    }
    let periods: Basic = crate::functions::elementary::integers::floor(&div(&low, period)?)?;
    if !(periods.is_rational_class() && periods.is_integer_value()) {
        return Ok(None);
    }
    let turns: Basic = mul(&[periods, period.clone()])?;
    low = expand(&sub(&low, &turns)?)?;
    high = expand(&sub(&high, &turns)?)?;
    let over: Basic = expand(&sub(&high, period)?)?;
    if yes(&over, Predicate::negative) {
        return Ok(Some(st::interval(&low, &high, is_open.0, is_open.1)?));
    }
    if over != int(0) && !yes(&over, Predicate::positive) {
        return Ok(None);
    }
    let mut parts: Vec<Basic> = vec![st::interval(&low, period, is_open.0, true)?];
    if over != int(0) {
        parts.push(st::interval(&int(0), &over, false, is_open.1)?);
    } else if !is_open.1 {
        parts.push(st::finite_set(&[int(0)]));
    }
    Ok(Some(st::union(&parts)?))
}

/// The solutions in `[0, T)` of an inequality with tangents, cotangents,
/// secants and cosecants or a quotient: `N/D > 0`, in sines and cosines, is
/// `N*D > 0`, whose zeros are isolated, without the zeros of `D` and the
/// points at which one of the functions has a pole (`_between_poles`).
fn between_poles(formula: &Basic, x: &Basic, period: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::mul::{div, mul};
    use crate::functions::elementary::trigonometric::{cos, sin};
    let Some(op) = rel(formula).filter(|op| matches!(op, RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le)) else {
        return Ok(None);
    };
    let window: Basic = st::interval(&int(0), period, false, true)?;
    let facts: Facts = Facts::new(&[], Some(&reals()), std::slice::from_ref(x))?;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    let mut poles: Vec<Basic> = Vec::new();
    for node in formula.atoms(Some(&has_poles)) {
        if !node.has(x) {
            continue;
        }
        let u: &Basic = &node.args()[0];
        if u.preorder().iter().any(has_poles) {
            return Ok(None);
        }
        let over_cosine: bool = node.is_function(Function::Tan) || node.is_function(Function::Sec);
        let zero: Basic = if over_cosine { cos(u)? } else { sin(u)? };
        let above: Basic = if node.is_function(Function::Tan) {
            sin(u)?
        } else if node.is_function(Function::Cot) {
            cos(u)?
        } else {
            int(1)
        };
        rule.insert(node, div(&above, &zero)?);
        if !poles.contains(&zero) {
            poles.push(zero);
        }
    }
    let quotient: Basic = xreplace_evaluated(&sub(&formula.args()[0], &formula.args()[1])?, &rule)?;
    let together: Basic = crate::polys::rationaltools::together(&quotient, false, true)?;
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&together)?;
    if denominator.has(x) && !poles.contains(&denominator) {
        poles.push(denominator.clone());
    }
    let product: Basic = mul(&[numerator, denominator])?;
    let relation: Basic = crate::core::relational::evaluate_relation(op, &product, &int(0))?;
    let whole: Basic = st::interval(&int(0), period, false, false)?;
    let isolated = |relation: &Basic| -> PolyResult<Option<Basic>> {
        Ok(crate::timeout::attempt_within(timeout(), || isolated_(relation, x, &facts, &whole))?.flatten())
    };
    if is_false(&relation) {
        return Ok(Some(empty()));
    }
    let mut solved: Option<Basic> = if is_true(&relation) {
        Some(window.clone())
    } else {
        isolated(&relation)?
    };
    for zero in &poles {
        let Some(before) = solved else {
            return Ok(None);
        };
        let Some(at) = isolated(&crate::core::relational::eq(zero, &int(0))?)? else {
            return Ok(None);
        };
        solved = Some(evaluated_set(&st::complement(&before, &at)?)?);
    }
    match solved {
        None => Ok(None),
        Some(found) => Ok(Some(intersect(&[found, window])?)),
    }
}

/// An equation or inequality in one real unknown without parameters solved
/// through the isolated real roots of the difference of its sides; `None`
/// when the roots cannot be isolated (`_isolated`).
fn isolated_(formula: &Basic, x: &Basic, facts: &Facts, dom: &Basic) -> PolyResult<Option<Basic>> {
    use crate::solvers::isolation::{compare_points, isolate_real_roots, point_between};
    if !(formula.free_symbols().len() == 1 && formula.free_symbols().contains(x)) {
        return Ok(None);
    }
    let mut region: Basic = region_of(x, facts, dom)?;
    let mut formula: Basic = formula.clone();
    if matches!(formula.head(), Head::And) {
        // one relation beside statements which describe a region of the real line
        // (tan(x) > x & (x > 0) & (x < 10) was a ConditionSet)
        let mut statements: Vec<Basic> = Vec::new();
        let mut relations: Vec<Basic> = Vec::new();
        for c in crate::assumptions::facts::conjuncts(&formula) {
            if statements_region(std::slice::from_ref(&c), x)?.is_some() {
                statements.push(c);
            } else {
                relations.push(c);
            }
        }
        if relations.len() != 1 {
            return Ok(None);
        }
        let Some(described) = statements_region(&statements, x)? else {
            return Ok(None);
        };
        formula = relations.remove(0);
        region = intersect(&[described, region])?;
    }
    let Some(op) = rel(&formula) else { return Ok(None) };
    let f: Basic = sub(&formula.args()[0], &formula.args()[1])?;
    if crate::assumptions::analysis::pieces(&region).is_none() {
        return Ok(None);
    }
    if !crate::assumptions::analysis::continuous_on(&f, x, &region)? {
        if op == RelOp::Ne {
            // (log(x) != x - 2 holds at x = -1, where the logarithm is not real: no solution is left out)
            return Ok(None);
        }
        // (the points at which a function of the formula is not defined are no solutions: log(x) > x - 2 is
        // solved on (0, oo), tan(x) > x on (0, 10) between the poles of the tangent)
        let Some(defined) = defined_region(&f, x, &region)? else {
            return Ok(None);
        };
        region = defined;
    }
    let Some(pieces) = crate::assumptions::analysis::pieces(&region) else {
        return Ok(None);
    };
    let Some(roots) = isolate_real_roots(&f, x, &region, 4)? else {
        return Ok(None);
    };
    if op == RelOp::Eq {
        return Ok(Some(if roots.is_empty() {
            empty()
        } else {
            st::finite_set(&roots)
        }));
    }
    if op == RelOp::Ne {
        return Ok(Some(if roots.is_empty() {
            region
        } else {
            evaluated_set(&st::complement(&region, &st::finite_set(&roots))?)?
        }));
    }
    let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
    let wanted: i32 = if matches!(op, RelOp::Gt | RelOp::Ge) { 1 } else { -1 };
    let mut parts: Vec<Basic> = Vec::new();
    for piece in &pieces {
        let (a, b, left_open, right_open) = st::interval_parts(piece);
        let mut inner: Vec<Basic> = Vec::new();
        for r in &roots {
            if compare_points(r, &a)? == Some(1) && compare_points(&b, r)? == Some(1) {
                inner.push(r.clone());
            }
        }
        let mut points: Vec<Basic> = vec![a.clone()];
        points.extend(inner.iter().cloned());
        points.push(b.clone());
        for w in points.windows(2) {
            let Some(sample) = point_between(&w[0], &w[1])? else {
                return Ok(None);
            };
            let Some(s) = crate::assumptions::analysis::certified_sign(&crate::core::subs::subs(&f, x, &sample)?)?
            else {
                return Ok(None);
            };
            if s == wanted {
                parts.push(st::interval(&w[0], &w[1], true, true)?);
            }
        }
        if !strict {
            for r in &inner {
                parts.push(st::finite_set(std::slice::from_ref(r)));
            }
        }
        for (closed, point) in [(!left_open, &a), (!right_open, &b)] {
            if closed && is(point, Predicate::finite) == Some(true) {
                let s: Option<i32> =
                    crate::assumptions::analysis::certified_sign(&crate::core::subs::subs(&f, x, point)?)?;
                if s.is_none() {
                    // (an undecided endpoint was left out: sqrt(x**2 + 3*x - 2) >= x - 5 lost the ends of
                    // its domain, where the root is a hidden zero)
                    return Ok(None);
                }
                if s == Some(wanted) || (s == Some(0) && !strict) {
                    parts.push(st::finite_set(std::slice::from_ref(point)));
                }
            }
        }
    }
    Ok(Some(if parts.is_empty() { empty() } else { st::union(&parts)? }))
}

/// The region of the real line which statements on `x` alone describe, a
/// finite union of intervals, or `None` (`_statements_region`).
fn statements_region(statements: &[Basic], x: &Basic) -> PolyResult<Option<Basic>> {
    let only_x = |c: &Basic| c.free_symbols().len() == 1 && c.free_symbols().contains(x);
    if !statements.iter().all(|c| rel(c).is_some() && only_x(c)) {
        return Ok(None);
    }
    let unknown: &[Basic] = std::slice::from_ref(x);
    let facts: Facts = Facts::new(statements, Some(&reals()), unknown)?.with_reals(unknown)?;
    let described: Option<Basic> = crate::assumptions::analysis::domain_of(x, &facts)?;
    Ok(described.filter(|d| crate::assumptions::analysis::pieces(d).is_some()))
}

/// The part of `region` on which every function in `f` is defined and real:
/// the arguments of logarithms positive, those of even roots nonnegative
/// (positive under a negative exponent), the bases of negative integer powers
/// nonzero, no pole of a tangent, cotangent, secant or cosecant, the arguments
/// of `asin` and `acos` in `[-1, 1]`; `None` when one of these conditions is
/// not solved exactly, when the part is not a finite union of intervals or
/// when `f` is not continuous on it (`_defined_region`).
fn defined_region(f: &Basic, x: &Basic, region: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::basic::Function as F;
    use crate::functions::elementary::trigonometric::{cos, sin};
    let mut nodes: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        let looked: bool = node.is_pow()
            || matches!(
                node.head(),
                Head::Function(F::Log | F::Tan | F::Cot | F::Sec | F::Csc | F::Asin | F::Acos)
            );
        if looked && !nodes.contains(&node) {
            nodes.push(node.clone());
        }
    }
    nodes.sort_by_cached_key(|a| {
        let shown: String = a.to_string();
        (shown.chars().count(), shown)
    });
    let zero: Basic = Basic::zero();
    let one: Basic = Basic::one();
    let mut keep: Basic = region.clone();
    for node in &nodes {
        let argument: &Basic = &node.args()[0];
        if !argument.has(x) {
            continue;
        }
        // the condition which holds, or the equation of the points left out
        let (condition, holds): (Basic, bool) = if node.is_pow() {
            let Some(exponent) = node.args()[1].as_rational() else {
                return Ok(None);
            };
            let negative: bool = *exponent < Rat::ZERO;
            if crate::numbers::denom(exponent) % 2u8 == 0u8 {
                let relation: Basic = if negative {
                    crate::core::relational::gt(argument, &zero)?
                } else {
                    crate::core::relational::ge(argument, &zero)?
                };
                (relation, true)
            } else if negative {
                (crate::core::relational::eq(argument, &zero)?, false)
            } else {
                continue;
            }
        } else {
            match node.head() {
                Head::Function(F::Log) => (crate::core::relational::gt(argument, &zero)?, true),
                Head::Function(F::Tan | F::Sec) => (crate::core::relational::eq(&cos(argument)?, &zero)?, false),
                Head::Function(F::Cot | F::Csc) => (crate::core::relational::eq(&sin(argument)?, &zero)?, false),
                Head::Function(F::Asin | F::Acos) => (
                    and_(&[
                        crate::core::relational::ge(argument, &Basic::negative_one())?,
                        crate::core::relational::le(argument, &one)?,
                    ]),
                    true,
                ),
                _ => continue,
            }
        };
        let current: Basic = keep.clone();
        let found: Option<Basic> = crate::timeout::attempt_within(timeout(), || {
            solve_by_rule(
                std::slice::from_ref(&condition),
                Some(std::slice::from_ref(x)),
                &[],
                Some(&current),
                false,
                None,
            )
        })?;
        let Some(found) = found else {
            return Ok(None);
        };
        if holds {
            if found.preorder().iter().any(|n| matches!(n.head(), Head::ConditionSet))
                || crate::assumptions::analysis::pieces(&found).is_none()
            {
                return Ok(None);
            }
            keep = found;
        } else {
            if !matches!(found.head(), Head::FiniteSet | Head::EmptySet) {
                return Ok(None);
            }
            keep = evaluated_set(&st::complement(&keep, &found)?)?;
        }
        if crate::assumptions::analysis::pieces(&keep).is_none() {
            return Ok(None);
        }
    }
    Ok(if crate::assumptions::analysis::continuous_on(f, x, &keep)? {
        Some(keep)
    } else {
        None
    })
}

fn tuple(v: &[Basic]) -> Basic {
    Basic::new(Head::Tuple, v.to_vec())
}

/// Where an expression is a real number, the unknowns replaced by real
/// symbols by `real`: everywhere, or where the argument of its only logarithm
/// or square root is positive (nonnegative). The kernel must occur linearly
/// with a numeric coefficient: `log(m)**2` is real also at `m = -1`, and `(m +
/// 3)*log(m)` at `m = -3`. `None` when it is not decided
/// (`_real_where_defined`).
fn real_where_defined(e: &Basic, real: &HashMap<Basic, Basic>) -> PolyResult<Option<Basic>> {
    let is_real =
        |e: &Basic| -> PolyResult<bool> { Ok(is(&xreplace_evaluated(e, real)?, Predicate::real) == Some(true)) };
    if is_real(e)? {
        return Ok(Some(true_()));
    }
    let mut kernels: Vec<Basic> = Vec::new();
    for k in e.atoms(Some(&|n: &Basic| {
        n.is_function(Function::Log)
            || (n.is_pow()
                && n.args()[1]
                    .as_rational()
                    .is_some_and(|q| crate::numbers::denom(q) == Int::from(2)))
    })) {
        if !is_real(&k)? {
            kernels.push(k);
        }
    }
    let [kernel] = kernels.as_slice() else {
        return Ok(None);
    };
    let argument: &Basic = &kernel.args()[0];
    let stand_in: Basic = crate::core::symbol::Dummy::new("kernel", &[(Predicate::real, true)]).0;
    let abstracted: Basic = e.xreplace(&HashMap::from([(kernel.clone(), stand_in.clone())]));
    let coefficient: Basic = crate::core::function::derivative(&abstracted, &stand_in)?;
    if !crate::core::assumptions::is_number(&coefficient)
        || is(&coefficient, Predicate::zero) != Some(false)
        || is(&coefficient, Predicate::real) != Some(true)
        || !is_real(argument)?
        || !is_real(&abstracted)?
    {
        return Ok(None);
    }
    if kernel.is_pow() && is(&kernel.args()[1], Predicate::negative) != Some(true) {
        return Ok(Some(crate::core::relational::ge(argument, &int(0))?));
    }
    Ok(Some(crate::core::relational::gt(argument, &int(0))?))
}

/// The inequalities in one unknown solved over the reals, as a condition on
/// it (`m < log(10)` for `exp(m) < 10`), or as they are when their solutions
/// are not an interval or several, or have a root without a closed form
/// (which does not shorten the statement) (`_statement_on_one_unknown`).
fn statement_on_one_unknown(statements: &[Basic], x: &Basic) -> R {
    let together: Basic = and_(statements);
    let symbols: BTreeSet<Basic> = together.free_symbols();
    if symbols.len() != 1 || !symbols.contains(x) {
        return Ok(together);
    }
    let found: Basic = match solve(
        std::slice::from_ref(&together),
        Some(std::slice::from_ref(x)),
        &[],
        Some(&reals()),
        false,
    ) {
        Ok(found) => found,
        Err(e) if refused(&e) || crate::error::is_non_real_comparison(&e) => return Ok(together),
        Err(e) => return Err(e),
    };
    match found.head() {
        Head::EmptySet => return Ok(boolean(false)),
        Head::Reals => return Ok(true_()),
        _ => {}
    }
    if found
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::TranscendentalRoot))
    {
        return Ok(together);
    }
    let parts: Vec<Basic> = if matches!(found.head(), Head::Union) {
        found.args().to_vec()
    } else {
        vec![found]
    };
    let mut regions: Vec<Basic> = Vec::new();
    for part in parts {
        match part.head() {
            Head::Interval => {
                // (without the statements -oo < x and x < oo, which are true of every real number)
                let bounds: Vec<Basic> = conjuncts(&st::as_relational(&part, x)?)
                    .into_iter()
                    .filter(|c| {
                        !c.preorder()
                            .iter()
                            .any(|n| matches!(n.head(), Head::Infinity | Head::NegativeInfinity))
                    })
                    .collect();
                regions.push(and_(&bounds));
            }
            Head::FiniteSet | Head::PointSet => regions.push(st::as_relational(&part, x)?),
            _ => return Ok(together),
        }
    }
    Ok(crate::core::logic::or_(&regions))
}

/// A `NotImplementedError` of the Python, not a gap of the port.
fn refused(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// An inequality or `!=`.
fn order_or_unequal(c: &Basic) -> bool {
    rel(c).is_some_and(|op| op != RelOp::Eq)
}

fn dummy_named(s: &Basic, flags_: &[(Predicate, bool)]) -> Basic {
    let name: String = match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    };
    crate::core::symbol::Dummy::new(&name, flags_).0
}

/// The real solutions of a system of inequalities which are not polynomial,
/// when the unknowns but one are bounded by functions of the unknowns before
/// them: each of the inequalities in such an unknown is linear in it with a
/// numeric coefficient, and the rest is real. `exp(m) < n` and `n < 10` are
/// `exp(m) < n < 10` for `m < log(10)`: every lower bound is below every upper
/// one, which is a condition on the unknowns left. `None` for any other
/// system (`_by_bounds`).
fn by_bounds(conditions: &[Basic], symbols: &[Basic], facts: &Facts) -> PolyResult<Option<Basic>> {
    let wanted: Vec<Basic> = conditions.iter().filter(|c| informative(c)).cloned().collect();
    let numbers: Numbers = Numbers::new(symbols, &wanted, facts)?;
    let mut left: Vec<Basic> = conjuncts(&numbers.relations);
    if !numbers.known || !left.iter().all(order_or_unequal) {
        return Ok(None);
    }
    // (the parameters are real numbers, as in a polynomial system)
    let mut real: HashMap<Basic, Basic> = HashMap::new();
    for s in sorted_symbols(&numbers.relations.free_symbols()) {
        if !numbers.names.contains(&s) && is(&s, Predicate::real) != Some(true) {
            let stand_in: Basic = dummy_named(&s, &[(Predicate::real, true)]);
            real.insert(s, stand_in);
        }
    }
    for ((name, unknown), region) in numbers.names.iter().zip(symbols).zip(&numbers.sets) {
        let stand_in: Basic = if is(unknown, Predicate::real) == Some(true) {
            unknown.clone()
        } else if is_set_of_numbers(region) && st::is_subset(region, &Basic::atom(Head::Integers))? == Some(true) {
            dummy_named(name, &[(Predicate::integer, true)])
        } else {
            dummy_named(name, &[(Predicate::real, true)])
        };
        real.insert(name.clone(), stand_in);
    }
    let mut found: Vec<Basic> = Vec::new();
    let mut unknowns: Vec<Basic> = numbers.names.clone();
    while unknowns.len() > 1 {
        let mut bounded: Option<(usize, Bounds)> = None;
        for (index, y) in unknowns.iter().enumerate().rev() {
            if let Some(bounds) = bounds_of(y, &left, &real)? {
                bounded = Some((index, bounds));
                break;
            }
        }
        let Some((index, (mut bounds, implied))) = bounded else {
            return Ok(None);
        };
        let y: Basic = unknowns.remove(index);
        bounds.extend(found);
        found = bounds;
        left.retain(|c| !c.free_symbols().contains(&y));
        left.extend(implied);
        if left.iter().any(is_false) {
            return Ok(Some(empty()));
        }
    }
    let on_first: Basic = statement_on_one_unknown(&left, &unknowns[0])?;
    if is_false(&on_first) {
        return Ok(Some(empty()));
    }
    let mut all: Vec<Basic> = vec![on_first];
    all.extend(found);
    let space: Basic = st::product_set(&vec![reals(); symbols.len()])?;
    let solutions: Basic = condition_set(&tuple(&numbers.names), &and_(&all), &space)?;
    Ok(Some(numbers.met_with(&solutions)?))
}

/// A univariate solution set in `y` with parameters as pieces `(condition on
/// the parameters, set of y)`; `None` for a set which is not a union of
/// condition sets of sets free of `y` (`_solution_pieces`).
fn solution_pieces(solutions: &Basic, y: &Basic) -> Option<Vec<(Basic, Basic)>> {
    match solutions.head() {
        Head::EmptySet => Some(Vec::new()),
        Head::Union => {
            let mut found: Vec<(Basic, Basic)> = Vec::new();
            for part in solutions.args() {
                found.extend(solution_pieces(part, y)?);
            }
            Some(found)
        }
        Head::ConditionSet => {
            let (sym, condition, base) = (&solutions.args()[0], &solutions.args()[1], &solutions.args()[2]);
            if sym != y || condition.free_symbols().contains(y) {
                return None;
            }
            let inner: Vec<(Basic, Basic)> = solution_pieces(base, y)?;
            Some(
                inner
                    .into_iter()
                    .map(|(c, part)| (and_(&[condition.clone(), c]), part))
                    .collect(),
            )
        }
        _ if solutions.free_symbols().contains(y) => None,
        _ => Some(vec![(true_(), solutions.clone())]),
    }
}

/// `y` in `region`, made of intervals and finite sets of real numbers by
/// unions and intersections, as relations; `None` for another set
/// (`_membership_relations`).
fn membership_relations(y: &Basic, region: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::logic::or_;
    use crate::core::relational::{eq, ge, gt, le, lt};
    Ok(match region.head() {
        Head::EmptySet => Some(boolean(false)),
        Head::Reals => Some(true_()),
        Head::Union | Head::Intersection => {
            let mut parts: Vec<Basic> = Vec::new();
            for part in region.args() {
                let Some(member) = membership_relations(y, part)? else {
                    return Ok(None);
                };
                parts.push(member);
            }
            Some(if matches!(region.head(), Head::Union) {
                or_(&parts)
            } else {
                and_(&parts)
            })
        }
        Head::FiniteSet => {
            let equal: Vec<Basic> = region.args().iter().map(|e| eq(y, e)).collect::<PolyResult<_>>()?;
            Some(or_(&equal))
        }
        Head::Interval => {
            let (start, end, left_open, right_open) = st::interval_parts(region);
            let mut found: Vec<Basic> = Vec::new();
            if !matches!(start.head(), Head::NegativeInfinity) {
                found.push(if left_open { gt(y, &start)? } else { ge(y, &start)? });
            }
            if !matches!(end.head(), Head::Infinity) {
                found.push(if right_open { lt(y, &end)? } else { le(y, &end)? });
            }
            Some(and_(&found))
        }
        _ => None,
    })
}

/// `formula`, a statement on the real `unknowns`, as a disjunction of
/// cylinders: each a conjunction of the condition on the unknowns but the
/// last and of the membership of the last one in the set which the univariate
/// solver gives for it there (its cases on the others). `None` when the
/// univariate solver refuses or gives another set (`_cylinders`).
fn cylinders(formula: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    if is_false(formula) {
        return Ok(Some(Vec::new()));
    }
    let Some((y, others)) = unknowns.split_last() else {
        return Ok(None);
    };
    if !formula.free_symbols().contains(y) {
        if others.is_empty() {
            return Ok(if is_true(formula) { Some(vec![true_()]) } else { None });
        }
        return cylinders(formula, others);
    }
    let solutions: Basic = solve(
        std::slice::from_ref(formula),
        Some(std::slice::from_ref(y)),
        &[],
        Some(&reals()),
        false,
    )?;
    let Some(pieces) = solution_pieces(&solutions, y) else {
        return Ok(None);
    };
    let mut found: Vec<Basic> = Vec::new();
    for (condition, region) in pieces {
        let Some(member) = membership_relations(y, &region)? else {
            return Ok(None);
        };
        if is_false(&member) || is_false(&condition) {
            continue;
        }
        if others.is_empty() {
            if !is_true(&condition) {
                return Ok(None);
            }
            found.push(member);
            continue;
        }
        if condition.free_symbols().contains(y) {
            return Ok(None);
        }
        let Some(outer) = cylinders(&condition, others)? else {
            return Ok(None);
        };
        found.extend(outer.into_iter().map(|c| and_(&[c, member.clone()])));
    }
    Ok(Some(found))
}

/// The real solutions of a system of inequalities which are not polynomial,
/// one unknown solved after the other by the univariate solver with the
/// unknowns before it as real parameters, and the cases on them solved in
/// turn: `exp(m) + exp(n) < 30` is `m < log(30)` and `n < log(30 - exp(m))`.
/// The sets of numbers of the unknowns (the integers) are met afterwards, as
/// for [`by_bounds`]. `None` when a step is refused or gives a set which is no
/// union of cases (`_by_elimination`).
fn by_elimination(conditions: &[Basic], symbols: &[Basic], facts: &Facts) -> PolyResult<Option<Basic>> {
    let wanted: Vec<Basic> = conditions.iter().filter(|c| informative(c)).cloned().collect();
    let numbers: Numbers = Numbers::new(symbols, &wanted, facts)?;
    if !numbers.known || is_true(&numbers.relations) {
        return Ok(None);
    }
    let names: &[Basic] = &numbers.names;
    if sorted_symbols(&numbers.relations.free_symbols())
        .iter()
        .any(|s| !names.contains(s))
    {
        // (parameters: their cases are not discussed here)
        return Ok(None);
    }
    let stand_ins: Vec<Basic> = names
        .iter()
        .map(|name| dummy_named(name, &[(Predicate::real, true)]))
        .collect();
    let real: HashMap<Basic, Basic> = names.iter().cloned().zip(stand_ins.iter().cloned()).collect();
    let back: HashMap<Basic, Basic> = stand_ins.iter().cloned().zip(names.iter().cloned()).collect();
    let formula: Basic = xreplace_evaluated(&numbers.relations, &real)?;
    // the unknowns in another order when the univariate solver refuses one of the steps: exp(m) < n + exp(n)/5 is not
    // solved for n, but for m (m < log(n + exp(n)/5) where n + exp(n)/5 > 0); it was refused (not with a relation Ne,
    // which holds where a side is not real: Ne(log(m), n) for integers m < 1, which the univariate solver for m
    // leaves out)
    let mut orders: Vec<Vec<Basic>> = vec![stand_ins.clone()];
    if stand_ins.len() == 2 && !formula.preorder().iter().any(|n| rel(n) == Some(RelOp::Ne)) {
        orders.push(stand_ins.iter().rev().cloned().collect());
    }
    let mut described: Option<Vec<Basic>> = None;
    for order in &orders {
        described = match cylinders(&formula, order) {
            Ok(found) => found,
            Err(e) if refused(&e) => None,
            Err(e) => return Err(e),
        };
        if described.is_some() {
            break;
        }
    }
    let Some(found) = described else {
        return Ok(None);
    };
    if found.is_empty() {
        return Ok(Some(empty()));
    }
    let space: Basic = st::product_set(&vec![reals(); symbols.len()])?;
    let mut parts: Vec<Basic> = Vec::new();
    for c in found {
        parts.push(condition_set(&tuple(names), &xreplace_evaluated(&c, &back)?, &space)?);
    }
    Ok(Some(numbers.met_with(&st::union(&parts)?)?))
}

/// The bounds of an unknown, and the conditions on the others.
type Bounds = (Vec<Basic>, Vec<Basic>);

/// The inequalities in `y` as bounds `y > e`, and the conditions on the other
/// unknowns for the bounds to be real and to leave a number between them.
/// `None` when an inequality does not bound `y` (`_bounds_of`).
fn bounds_of(y: &Basic, statements: &[Basic], real: &HashMap<Basic, Basic>) -> PolyResult<Option<Bounds>> {
    use crate::core::add::add;
    use crate::core::function::expand_default as expand;
    use crate::core::mul::{div, mul, neg};
    use crate::core::relational::{ge, gt, le, lt, ne};
    let mut bounds: Vec<Basic> = Vec::new();
    let mut implied: Vec<Basic> = Vec::new();
    let mut lower: Vec<(Basic, bool)> = Vec::new();
    let mut upper: Vec<(Basic, bool)> = Vec::new();
    for c in statements {
        if !c.free_symbols().contains(y) {
            continue;
        }
        let Some(op) = rel(c).filter(|op| *op != RelOp::Eq) else {
            return Ok(None);
        };
        let difference: Basic = expand(&sub(&c.args()[0], &c.args()[1])?)?;
        let slope: Basic = crate::core::expr::coeff(&difference, y)?;
        let rest: Basic = expand(&add(&[difference, neg(&mul(&[slope.clone(), y.clone()])?)?])?)?;
        if rest.free_symbols().contains(y)
            || !crate::core::assumptions::is_number(&slope)
            || is(&slope, Predicate::real) != Some(true)
        {
            return Ok(None);
        }
        let Some(positive) = is(&slope, Predicate::positive) else {
            return Ok(None);
        };
        if is(&slope, Predicate::zero) != Some(false) {
            return Ok(None);
        }
        let bound: Basic = expand(&div(&neg(&rest)?, &slope)?)?;
        let Some(where_) = real_where_defined(&bound, real)? else {
            return Ok(None);
        };
        if op == RelOp::Ne {
            if !is_true(&where_) {
                // (a number which is not real is another number)
                return Ok(None);
            }
            bounds.push(ne(y, &bound)?);
            continue;
        }
        implied.extend(conjuncts(&where_));
        let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
        if matches!(op, RelOp::Gt | RelOp::Ge) == positive {
            bounds.push(if strict { gt(y, &bound)? } else { ge(y, &bound)? });
            lower.push((bound, strict));
        } else {
            bounds.push(if strict { lt(y, &bound)? } else { le(y, &bound)? });
            upper.push((bound, strict));
        }
    }
    for (below, strict_below) in &lower {
        for (above, strict_above) in &upper {
            implied.push(if *strict_below || *strict_above {
                lt(below, above)?
            } else {
                le(below, above)?
            });
        }
    }
    implied.retain(|c| !is_true(c));
    Ok(Some((bounds, implied)))
}

fn multivariate(statements: &[Basic], symbols: &[Basic], facts: &Facts, domain: Option<&Basic>) -> R {
    let mut equations: Vec<Basic> = Vec::new();
    let mut conditions: Vec<Basic> = Vec::new();
    for s in statements {
        for c in conjuncts(&normalize(s)?) {
            if rel(&c) == Some(RelOp::Eq) {
                let difference: Basic = sub(&c.args()[0], &c.args()[1])?;
                if difference != int(0) {
                    equations.push(difference);
                }
            } else {
                conditions.push(c);
            }
        }
    }
    let unknown_set: BTreeSet<Basic> = symbols.iter().cloned().collect();
    conditions.extend(
        facts
            .conjuncts
            .iter()
            .filter(|c| c.free_symbols().iter().any(|s| unknown_set.contains(s)))
            .cloned(),
    );
    let condition: Basic = and_(&conditions);
    let facts: &Facts = &without_mixed_statements(facts, symbols)?;
    let dom: Basic = domain_set(facts, symbols, domain)?;
    let real: bool = is_subset_reals(&dom)?;
    let is_reals: bool = matches!(dom.head(), Head::Reals);
    // a statement which is False leaves no solution, a system of identities every point of the domain (they
    // raised NotImplementedError for the inequalities of several unknowns, sympy/sympy#32176 SN8)
    if is_false(&condition) {
        return Ok(empty());
    }
    if equations.is_empty() && is_true(&condition) && matches!(dom.head(), Head::Complexes) {
        return st::product_set(&vec![dom; symbols.len()]);
    }
    if is_reals {
        if let Some(by_roots) = multivariate_eliminated_roots(statements, &conditions, symbols, facts)? {
            return Ok(by_roots);
        }
    }
    if equations.is_empty() {
        let mut region: Option<Basic> = None;
        if is_reals || is_set_of_numbers(&dom) {
            region = cylindrical(&equations, &conditions, symbols, facts)?;
            if region.is_none() {
                region =
                    crate::timeout::attempt_within(timeout(), || by_bounds(&conditions, symbols, facts))?.flatten();
            }
            if region.is_none() {
                // (exp(m) + exp(n) < 30, which bounds no unknown linearly)
                region = crate::timeout::attempt_within(timeout(), || by_elimination(&conditions, symbols, facts))?
                    .flatten();
            }
        }
        return region.ok_or_else(|| {
            PolyError::NotImplemented(
                "systems of inequalities in several unknowns are solved over the reals (domain=S.Reals, or real unknowns), for polynomial relations with rational coefficients, or relations which bound one unknown by the others, within the time limit"
                    .to_string(),
            )
        });
    }
    if domain.is_some_and(|d| matches!(d.head(), Head::Integers)) || symbols.iter().all(|s| facts.integer.contains(s)) {
        if let Some(integer) = integer_linear_system(&equations, &conditions, symbols, facts)? {
            return Ok(integer);
        }
    }
    let mut solutions: Option<Basic> = by_regular_chains(&equations, symbols, real, true)?;
    if solutions.is_none() && real && is_reals {
        if let Some(region) = cylindrical(&equations, &conditions, symbols, facts)? {
            return Ok(region);
        }
    }
    let mut unsolved: bool = false;
    let mut families: Basic = empty();
    let unchecked: bool = solutions.is_none();
    if solutions.is_none() {
        solutions = nonlinsolve(&equations, symbols)?;
        unsolved = solutions.is_none();
    }
    let refuted_now: bool = match &solutions {
        Some(s) if unchecked && matches!(s.head(), Head::PointSet) => refuted(s, &equations, symbols)?,
        _ => false,
    };
    if solutions.is_none() || refuted_now {
        solutions = by_regular_chains(&equations, symbols, real, false)?;
        if solutions.is_none() && matches!(dom.head(), Head::Complexes) {
            // (rational powers of the unknowns: an unknown for each base, then the principal roots; the system
            // [sqrt(x) + sqrt(y) - 3, sqrt(x) - sqrt(y) - 1] raised NotImplementedError)
            solutions =
                crate::timeout::attempt_within(timeout(), || by_radical_unknowns(&equations, symbols))?.flatten();
        }
        if solutions.is_none() {
            if unsolved {
                // the points go through the conditions below
                let Some((points, found)) = by_splitting(&equations, symbols, &dom, &condition, facts)? else {
                    // a system which no method solves is the set of its solutions as it is, a condition set, as
                    // the systems whose solutions are refuted below and the equations in one unknown
                    // ([x**y - 2, y**x - 3] raised NotImplementedError, "the system cannot be solved")
                    return system_as_it_is(&equations, &conditions, symbols, facts, &dom);
                };
                solutions = Some(points);
                families = found;
            } else {
                return system_as_it_is(&equations, &conditions, symbols, facts, &dom);
            }
        }
    }
    let solutions: Basic = solutions.expect("solutions");
    if solutions == empty() && families != empty() {
        return Ok(families);
    }
    if !matches!(solutions.head(), Head::PointSet) {
        let numbers: Numbers = Numbers::new(symbols, &conditions, facts)?;
        return condition_set(&tuple(&numbers.names), &numbers.condition, &solutions);
    }
    let mut kept: Vec<Basic> = Vec::new();
    let mut undecided: Vec<Basic> = Vec::new();
    let complex_dom: bool = matches!(dom.head(), Head::Complexes);
    for point in solutions.args() {
        if point.args().iter().any(infinite_or_nan) || (unchecked && undefined_at(&equations, symbols, point.args())?) {
            // (a solution is a point of numbers at which the equations are defined: y - cot(pi*x) = 0 beside
            // x**2 = 1 had the solutions (1, zoo) and (-1, zoo) of the substitution, sympy/sympy#32176 SN1)
            continue;
        }
        let values: HashMap<Basic, Basic> = symbols.iter().cloned().zip(point.args().iter().cloned()).collect();
        let membership_: Basic = if complex_dom {
            true_()
        } else {
            and_(
                &point
                    .args()
                    .iter()
                    .map(|v| membership(v, &dom))
                    .collect::<PolyResult<Vec<Basic>>>()?,
            )
        };
        match holds_at(&and_(&[condition.clone(), membership_]), &values, facts)? {
            Some(true) => kept.push(point.clone()),
            None => undecided.push(point.clone()),
            Some(false) => {}
        }
    }
    if kept.len() > 1 {
        // (a family inside another one: (1, 0, z) beside (1, y, z) for [(x - 1)*y, (x - 1)*z])
        let all: Vec<Basic> = std::mem::take(&mut kept);
        for (i, point) in all.iter().enumerate() {
            let mut contained: bool = false;
            for (j, other) in all.iter().enumerate() {
                if j != i && crate::solvers::solvers::contained_family(point.args(), other.args(), symbols)? {
                    contained = true;
                    break;
                }
            }
            if !contained {
                kept.push(point.clone());
            }
        }
    }
    let mut result: Basic = if kept.is_empty() {
        empty()
    } else {
        st::point_set(&kept)?
    };
    if !undecided.is_empty() {
        let inside: Basic = if complex_dom {
            true_()
        } else {
            and_(
                &symbols
                    .iter()
                    .map(|s| membership(s, &dom))
                    .collect::<PolyResult<Vec<Basic>>>()?,
            )
        };
        let cs: Basic = condition_set(
            &tuple(symbols),
            &and_(&[condition, inside]),
            &st::point_set(&undecided)?,
        )?;
        result = st::union(&[result, cs])?;
    }
    st::union(&[result, families])
}

/// The set of the solutions of a system which no method solves, a
/// `ConditionSet` of its equations and conditions over the domain.
fn system_as_it_is(equations: &[Basic], conditions: &[Basic], symbols: &[Basic], facts: &Facts, dom: &Basic) -> R {
    let mut all: Vec<Basic> = conditions.to_vec();
    for e in equations {
        all.push(crate::core::relational::eq(e, &int(0))?);
    }
    let numbers: Numbers = Numbers::new(symbols, &all, facts)?;
    let space: Basic = st::product_set(&vec![dom.clone(); symbols.len()])?;
    condition_set(&tuple(&numbers.names), &numbers.condition, &space)
}

/// A family of solutions of a system found by substitution: the values of
/// the unknowns solved for (in terms of the other unknowns and of the
/// `parameters`, which run through the `base_sets`), and the `condition`
/// which is left unsolved (`_Branch`).
struct SystemBranch {
    values: Vec<(Basic, Basic)>,
    parameters: Vec<Basic>,
    base_sets: Vec<Basic>,
    condition: Basic,
}

impl SystemBranch {
    /// A branch which is only a condition.
    fn unsolved(condition: Basic) -> SystemBranch {
        SystemBranch {
            values: Vec::new(),
            parameters: Vec::new(),
            base_sets: Vec::new(),
            condition,
        }
    }

    fn value(&self, v: &Basic) -> Option<&Basic> {
        self.values.iter().find(|(k, _)| k == v).map(|(_, value)| value)
    }

    /// The branch under one more condition.
    fn under(mut self, condition: &Basic) -> SystemBranch {
        self.condition = and_(&[self.condition, condition.clone()]);
        self
    }

    /// The branch of the system without `u` with `u = value` at it
    /// (`_lifted`).
    fn lifted(mut self, u: &Basic, value: &Basic) -> PolyResult<SystemBranch> {
        let at: Basic = crate::core::subs::subs_mapping(value, &self.values)?;
        self.values.push((u.clone(), at));
        Ok(self)
    }
}

fn equals_zero(e: &Basic) -> R {
    crate::core::relational::eq(e, &int(0))
}

fn all_zero(expressions: &[Basic]) -> R {
    Ok(and_(
        &expressions
            .iter()
            .map(equals_zero)
            .collect::<PolyResult<Vec<Basic>>>()?,
    ))
}

fn has_unknown(e: &Basic, symbols: &[Basic]) -> bool {
    e.free_symbols().iter().any(|s| symbols.contains(s))
}

/// Whether `e` has symbols, all of them among `symbols`.
fn only_in(e: &Basic, symbols: &[Basic]) -> bool {
    let free: BTreeSet<Basic> = e.free_symbols();
    !free.is_empty() && free.iter().all(|s| symbols.contains(s))
}

/// The value, `None` for the errors of the polynomials (`BasePolynomialError`),
/// `ValueError`, `TypeError` and `ArithmeticError`.
fn caught_arithmetic<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(
            PolyError::Type(_)
            | PolyError::Value(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_)
            | PolyError::Pole(_),
        ) => Ok(None),
        Err(error) if crate::polys::rootoftools::is_failure(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The factors of the numerator of `e`, as it is written, which have an
/// unknown, or only `integers` (the integer parameters of the families found so
/// far), and may vanish (an exponential does not); `None` when the numerator is
/// zero, an empty list when it is a constant which is not
/// (`_vanishing_factors`).
fn vanishing_factors(e: &Basic, symbols: &[Basic], integers: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let together: Basic = crate::polys::rationaltools::together(e, false, true)?;
    let mut numerator: Basic = crate::simplify::radsimp::fraction(&together)?.0;
    if numerator == int(0) || crate::core::function::expand_default(&numerator)? == int(0) {
        return Ok(None);
    }
    if only_in(&numerator, symbols) && polynomial_like(&numerator, symbols, PolynomialKind::Polynomial) == Some(true) {
        // (a polynomial in the unknowns by its irreducible factors: x**2 - y**2 beside x*y = z, sin(z) = 0 was
        // left unsolved, sympy/sympy#32176 SN3)
        if let Some(factored) = caught_arithmetic(crate::polys::polytools::factor(&numerator, &[], false, true))? {
            numerator = factored;
        }
    }
    let mut found: Vec<Basic> = Vec::new();
    for factor in mul_args(&numerator) {
        let power: bool = factor.is_pow()
            && is(&factor.args()[1], Predicate::positive) == Some(true)
            && !has_unknown(&factor.args()[1], symbols)
            && !has_unknown(&factor.args()[1], integers);
        let base: Basic = if power { factor.args()[0].clone() } else { factor };
        if (has_unknown(&base, symbols) || only_in(&base, integers))
            && !base.is_function(Function::Exp)
            && !found.contains(&base)
        {
            found.push(base);
        }
    }
    Ok(Some(found))
}

/// The solutions of one equation in one unknown as branches: the points and
/// the images of the integers of `solveset`, the equation itself as the
/// condition of a branch when it is not solved (`_one_unknown`).
fn one_unknown(equation: &Basic, v: &Basic, dom: &Basic) -> PolyResult<Vec<SystemBranch>> {
    let relation: Basic = equals_zero(equation)?;
    let solved: Option<Basic> =
        crate::timeout::attempt_within(timeout(), || crate::solvers::solveset::solveset(&relation, v, dom))?;
    let Some(solved) = solved else {
        return Ok(vec![SystemBranch::unsolved(relation)]);
    };
    let mut branches: Vec<SystemBranch> = Vec::new();
    for mut piece in union_parts(&solved) {
        if piece == empty() {
            continue;
        }
        // (a part under a condition on the other symbols, Ne(y, 0) for exp(x) = y: the condition of its
        // branches)
        let mut condition: Basic = true_();
        if matches!(piece.head(), Head::ConditionSet)
            && piece.args()[0] == *v
            && !piece.args()[1].free_symbols().contains(v)
        {
            condition = piece.args()[1].clone();
            piece = piece.args()[2].clone();
        }
        match piece.head() {
            Head::FiniteSet => {
                for value in piece.args() {
                    branches.push(SystemBranch {
                        values: vec![(v.clone(), value.clone())],
                        ..SystemBranch::unsolved(condition.clone())
                    });
                }
            }
            Head::ImageSet if !matches!(piece.args()[1].head(), Head::Tuple) => branches.push(SystemBranch {
                values: vec![(v.clone(), piece.args()[1].clone())],
                parameters: piece.args()[0].args().to_vec(),
                base_sets: piece.args()[2..].to_vec(),
                condition,
            }),
            _ => return Ok(vec![SystemBranch::unsolved(relation)]),
        }
    }
    Ok(branches)
}

/// The solutions of the system by the factors of its equations and by
/// substitution: an equation which is a product is the union of the systems
/// with each factor; an equation linear in an unknown, with a coefficient
/// free of the unknowns, gives its value in the others; an equation in one
/// unknown is solved for it. `None` when no equation is of these kinds.
///
/// `integers` are the parameters of the families found so far (`n` of `x =
/// 2*n*pi`): an equation left in them alone is a condition of the branch, which
/// [`by_splitting`] solves over the integers (it was taken for a nonzero
/// constant, and `[sin(x), cos(x/2) - 1, y - x]` had no solution,
/// sympy/sympy#32176 SN3) (`_split`).
fn split_system(
    equations: &[Basic],
    symbols: &[Basic],
    dom: &Basic,
    depth: usize,
    integers: &[Basic],
) -> PolyResult<Option<Vec<SystemBranch>>> {
    use crate::core::subs::subs;
    if depth > 2 * symbols.len() + 4 {
        return Ok(None);
    }
    let mut system: Vec<Vec<Basic>> = Vec::new();
    let mut pinned: Vec<Basic> = Vec::new();
    for e in equations {
        let Some(factors) = vanishing_factors(e, symbols, integers)? else {
            continue;
        };
        if factors.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if factors.len() == 1 && !has_unknown(&factors[0], symbols) {
            if !pinned.contains(&factors[0]) {
                pinned.push(factors[0].clone());
            }
            continue;
        }
        if !system.contains(&factors) {
            system.push(factors);
        }
    }
    if !pinned.is_empty() {
        let solved: Option<Vec<SystemBranch>> = if system.is_empty() {
            Some(vec![SystemBranch::unsolved(true_())])
        } else {
            let unpinned: Vec<Basic> = system
                .iter()
                .map(|f| crate::core::mul::mul(f))
                .collect::<PolyResult<_>>()?;
            split_system(&unpinned, symbols, dom, depth + 1, integers)?
        };
        let on_integers: Basic = all_zero(&pinned)?;
        return Ok(solved.map(|branches| branches.into_iter().map(|b| b.under(&on_integers)).collect()));
    }
    if system.is_empty() {
        return Ok(Some(vec![SystemBranch::unsolved(true_())]));
    }
    if let Some(index) = system.iter().position(|factors| factors.len() > 1) {
        let others: Vec<Basic> = system
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .map(|(_, f)| crate::core::mul::mul(f))
            .collect::<PolyResult<_>>()?;
        let mut found: Vec<SystemBranch> = Vec::new();
        for factor in &system[index] {
            let mut smaller: Vec<Basic> = others.clone();
            smaller.push(factor.clone());
            match split_system(&smaller, symbols, dom, depth + 1, integers)? {
                Some(branches) => found.extend(branches),
                None => found.push(SystemBranch::unsolved(all_zero(&smaller)?)),
            }
        }
        return Ok(Some(found));
    }
    let single: Vec<Basic> = system.into_iter().map(|mut factors| factors.remove(0)).collect();
    let unknowns: Vec<&Basic> = symbols.iter().filter(|v| single.iter().any(|e| e.has(v))).collect();
    if unknowns.len() == 1 && single.len() == 1 {
        return Ok(Some(one_unknown(&single[0], unknowns[0], dom)?));
    }
    let without = |i: usize, v: &Basic, value: &Basic| -> PolyResult<Vec<Basic>> {
        single
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, o)| subs(o, v, value))
            .collect()
    };
    let remaining = |v: &Basic| -> Vec<Basic> { symbols.iter().filter(|w| *w != v).cloned().collect() };
    // an equation linear in an unknown, those in the fewest unknowns first; one whose slope has an integer
    // parameter, which vanishes at some of its values, last
    let mut last: Option<(usize, Basic, Basic, Basic)> = None;
    let mut order: Vec<usize> = (0..single.len()).collect();
    order.sort_by_key(|i| {
        let free: BTreeSet<Basic> = single[*i].free_symbols();
        symbols.iter().filter(|s| free.contains(s)).count()
    });
    for i in order {
        let e: &Basic = &single[i];
        for u in symbols {
            if !e.has(u) {
                continue;
            }
            let slope: Basic = crate::core::function::diff(e, &[(u.clone(), 1)])?;
            if slope == int(0) || has_unknown(&slope, symbols) {
                continue;
            }
            let rest: Basic = subs(e, u, &int(0))?;
            let linear: Basic = crate::core::mul::mul(&[slope.clone(), u.clone()])?;
            if crate::core::function::expand_default(&sub(&sub(e, &linear)?, &rest)?)? != int(0) {
                continue;
            }
            if has_unknown(&slope, integers) {
                if last.is_none() {
                    last = Some((i, u.clone(), slope, rest));
                }
                continue;
            }
            let value: Basic = crate::core::mul::div(&crate::core::mul::neg(&rest)?, &slope)?;
            let Some(branches) = split_system(&without(i, u, &value)?, &remaining(u), dom, depth + 1, integers)? else {
                return Ok(None);
            };
            return Ok(Some(
                branches
                    .into_iter()
                    .map(|b| b.lifted(u, &value))
                    .collect::<PolyResult<_>>()?,
            ));
        }
    }
    // an equation in one unknown: its solutions in the others
    for (i, e) in single.iter().enumerate() {
        let present: Vec<&Basic> = symbols.iter().filter(|v| e.has(v)).collect();
        if present.len() != 1 {
            continue;
        }
        let v: &Basic = present[0];
        let first: Vec<SystemBranch> = one_unknown(e, v, dom)?;
        if first.iter().any(|b| !is_true(&b.condition)) {
            continue;
        }
        let mut found: Vec<SystemBranch> = Vec::new();
        for branch in first {
            let value: Basic = branch.value(v).expect("the unknown solved for").clone();
            let mut more: Vec<Basic> = integers.to_vec();
            more.extend(branch.parameters.iter().cloned());
            let Some(inner) = split_system(&without(i, v, &value)?, &remaining(v), dom, depth + 1, &more)? else {
                return Ok(None);
            };
            for mut b in inner {
                b.values.push((v.clone(), value.clone()));
                b.parameters.splice(0..0, branch.parameters.iter().cloned());
                b.base_sets.splice(0..0, branch.base_sets.iter().cloned());
                found.push(b);
            }
        }
        return Ok(Some(found));
    }
    if let Some((i, u, slope, rest)) = last {
        // the value where the slope is not zero, and the system where it is (y*(2*n*pi - 2*pi) = 0 for
        // x = 2*n*pi holds for every y at n = 1, sympy/sympy#32176 SN7)
        let value: Basic = crate::core::mul::div(&crate::core::mul::neg(&rest)?, &slope)?;
        let inner: Option<Vec<SystemBranch>> =
            split_system(&without(i, &u, &value)?, &remaining(&u), dom, depth + 1, integers)?;
        let mut others: Vec<Basic> = single.clone();
        others.remove(i);
        others.push(slope.clone());
        others.push(rest);
        let degenerate: Option<Vec<SystemBranch>> = split_system(&others, symbols, dom, depth + 1, integers)?;
        let (Some(inner), Some(degenerate)) = (inner, degenerate) else {
            return Ok(None);
        };
        let nonzero: Basic = crate::core::relational::ne(&slope, &int(0))?;
        let mut found: Vec<SystemBranch> = inner
            .into_iter()
            .map(|b| b.under(&nonzero).lifted(&u, &value))
            .collect::<PolyResult<_>>()?;
        found.extend(degenerate);
        return Ok(Some(found));
    }
    Ok(None)
}

/// Symbols with a value each, in their order (a dictionary of the Python).
pub type Assignment = Vec<(Basic, Basic)>;

/// An alternative of the integer parameters of a family: the values of some of
/// them (numbers, or affine functions of new integer parameters), and the new
/// parameters with their base sets (`_IntegerCase`).
pub type IntegerCase = (Assignment, Assignment);

/// An arithmetic progression `(step, start)` of integers, the single integer
/// `start` for `step = 0`.
pub type Progression = (Int, Int);

/// The largest denominator of a slope for which [`integer_lattice`] lists the
/// residues (`_MAX_LATTICE_DENOMINATOR`).
const MAX_LATTICE_DENOMINATOR: i64 = 10000;

fn assigned<'a>(values: &'a Assignment, s: &Basic) -> Option<&'a Basic> {
    values.iter().find(|(k, _)| k == s).map(|(_, v)| v)
}

fn as_rule(values: &Assignment) -> HashMap<Basic, Basic> {
    values.iter().cloned().collect()
}

fn is_integers(s: &Basic) -> bool {
    matches!(s.head(), Head::Integers)
}

/// `(re(e), im(e))` of the expanded expression.
fn expanded_parts(e: &Basic) -> PolyResult<[Basic; 2]> {
    use crate::functions::elementary::complexes::{as_real_imag, im, re};
    let e: Basic = crate::core::function::expand_default(e)?;
    Ok(match as_real_imag(&e, true, None)? {
        Some((a, b)) => [a, b],
        None => [re(&e)?, im(&e)?],
    })
}

/// The terms of a polynomial in the generators with rational coefficients,
/// `None` for another expression.
type RationalTerms = Vec<(Vec<u32>, Rat)>;

fn rational_terms(e: &Basic, generators: &[Basic]) -> PolyResult<Option<RationalTerms>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if polynomial_like(e, generators, PolynomialKind::Polynomial) != Some(true) {
        return Ok(None);
    }
    let poly = crate::polys::polytools::Poly::new(e, generators)?;
    Ok(poly
        .terms()?
        .into_iter()
        .map(|(m, c)| {
            c.as_rational()
                .filter(|_| c.is_rational_class())
                .map(|r| (m, r.clone()))
        })
        .collect())
}

/// The polynomials with rational coefficients in `variables` which vanish
/// together exactly where `e` does at integer values of the variables, when `e`
/// is a polynomial in them whose coefficients are polynomials in `pi` with
/// Gaussian rational coefficients: the real and imaginary parts of the
/// coefficient of each power of `pi` (`pi` is transcendental, and these parts
/// are rational at integers). `None` for another `e` (`_pi_parts`).
fn pi_parts(e: &Basic, variables: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let stands: Vec<Basic> = variables
        .iter()
        .map(|v| dummy_named(v, &[(Predicate::integer, true)]))
        .collect();
    let integer: HashMap<Basic, Basic> = variables.iter().cloned().zip(stands.iter().cloned()).collect();
    let t: Basic = plain_dummy("t");
    let mut generators: Vec<Basic> = vec![t.clone()];
    generators.extend(stands.iter().cloned());
    let found = || -> PolyResult<Option<Vec<Basic>>> {
        let mut found: Vec<Basic> = Vec::new();
        for part in expanded_parts(&xreplace_evaluated(e, &integer)?)? {
            let written: Basic = at_pi(&part, &t)?;
            if written == int(0) {
                continue;
            }
            let Some(terms) = rational_terms(&written, &generators)? else {
                return Ok(None);
            };
            let mut by_power: Vec<(u32, Vec<Basic>)> = Vec::new();
            for (monomial, c) in terms {
                let mut factors: Vec<Basic> = vec![Basic::from_rational(c)];
                for (v, k) in variables.iter().zip(&monomial[1..]) {
                    factors.push(crate::core::power::pow(v, &int(i64::from(*k)))?);
                }
                let term: Basic = crate::core::mul::mul(&factors)?;
                match by_power.iter_mut().find(|(k, _)| *k == monomial[0]) {
                    Some((_, terms)) => terms.push(term),
                    None => by_power.push((monomial[0], vec![term])),
                }
            }
            for (_, terms) in by_power {
                let value: Basic = crate::core::add::add(&terms)?;
                if value != int(0) {
                    found.push(value);
                }
            }
        }
        Ok(Some(found))
    };
    Ok(caught_arithmetic(found())?.flatten())
}

/// `e` with `t` for `pi`.
fn at_pi(e: &Basic, t: &Basic) -> R {
    xreplace_evaluated(e, &[(Basic::pi(), t.clone())].into_iter().collect())
}

fn plain_dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}

/// A number of `Q(i)[pi]` as its rational coefficients, keyed by the power of
/// `pi` and `false` for the real part, `true` for the imaginary one.
type NumberParts = std::collections::BTreeMap<(u32, bool), Rat>;

/// (`None` for another number, `_number_parts`).
fn number_parts(c: &Basic) -> PolyResult<Option<NumberParts>> {
    let t: Basic = plain_dummy("t");
    let found = || -> PolyResult<Option<NumberParts>> {
        let mut found: NumberParts = NumberParts::new();
        for (imaginary, part) in [false, true].into_iter().zip(expanded_parts(c)?) {
            let written: Basic = at_pi(&part, &t)?;
            if written == int(0) {
                continue;
            }
            if written.free_symbols().iter().any(|s| *s != t) {
                return Ok(None);
            }
            let Some(terms) = rational_terms(&written, std::slice::from_ref(&t))? else {
                return Ok(None);
            };
            for (monomial, coefficient) in terms {
                found.insert((monomial[0], imaginary), coefficient);
            }
        }
        Ok(Some(found))
    };
    Ok(caught_arithmetic(found())?.flatten())
}

/// The integers among the numbers `slope*k + offset`, `k` an integer, as
/// arithmetic progressions `(step, start)` (`step = 0`: the single integer
/// `start`), for a slope and an offset in `Q(i)[pi]`; `None` for other numbers.
/// As `pi` is transcendental, the coefficients of its powers and the imaginary
/// part must vanish, and the rational real part `r*k + s` be an integer
/// (`_integer_lattice`).
pub fn integer_lattice(slope: &Basic, offset: &Basic) -> PolyResult<Option<Vec<Progression>>> {
    use crate::numbers::{denom, mod_floor, numer};
    let (Some(a), Some(b)) = (number_parts(slope)?, number_parts(offset)?) else {
        return Ok(None);
    };
    let coefficient = |parts: &NumberParts, key: (u32, bool)| -> Rat { parts.get(&key).cloned().unwrap_or(Rat::ZERO) };
    let single = |value: Rat| -> Option<Vec<Progression>> {
        Some(if value.is_int() {
            vec![(Int::ZERO, numer(&value))]
        } else {
            vec![]
        })
    };
    let mut forced: Option<Rat> = None;
    for key in a.keys().chain(b.keys()) {
        if *key == (0, false) {
            continue;
        }
        let (c, e) = (coefficient(&a, *key), coefficient(&b, *key));
        if c.is_zero() {
            if !e.is_zero() {
                return Ok(Some(vec![]));
            }
            continue;
        }
        let k: Rat = -e / c;
        if forced.as_ref().is_some_and(|known| *known != k) {
            return Ok(Some(vec![]));
        }
        forced = Some(k);
    }
    let (r, s) = (coefficient(&a, (0, false)), coefficient(&b, (0, false)));
    if let Some(k) = forced {
        if !k.is_int() {
            return Ok(Some(vec![]));
        }
        return Ok(single(r * k + s));
    }
    if r.is_zero() {
        return Ok(single(s));
    }
    let Some(d) = i64::try_from(&denom(&r)).ok().filter(|d| *d <= MAX_LATTICE_DENOMINATOR) else {
        return Ok(None);
    };
    let step: Int = crate::numbers::abs(&numer(&r));
    let starts: BTreeSet<Int> = (0..d)
        .map(|k| &r * Rat::from(k) + &s)
        .filter(|value| value.is_int())
        .map(|value| mod_floor(&numer(&value), &step))
        .collect();
    Ok(Some(starts.into_iter().map(|start| (step.clone(), start)).collect()))
}

/// The integers `p` at which `e`, a function of `p` alone, is zero, as
/// arithmetic progressions (see [`integer_lattice`]): the solutions over the
/// complex numbers of `solveset` (points and images `a*k + b` of the integers)
/// met with the integers; `None` when they are not of this kind
/// (`_integer_zeros`).
fn integer_zeros(e: &Basic, p: &Basic) -> PolyResult<Option<Vec<Progression>>> {
    let z: Basic = plain_dummy("z");
    let at = |e: &Basic, s: &Basic, v: Basic| -> R { xreplace_evaluated(e, &[(s.clone(), v)].into_iter().collect()) };
    let solved: Basic = crate::solvers::solveset::solveset(&equals_zero(&at(e, p, z.clone())?)?, &z, &complexes())?;
    let mut found: Vec<Progression> = Vec::new();
    for piece in union_parts(&solved) {
        let progressions: Option<Vec<Progression>> = match piece.head() {
            Head::EmptySet => continue,
            Head::FiniteSet => {
                let mut all: Vec<Progression> = Vec::new();
                for value in piece.args() {
                    let Some(single) = integer_lattice(&int(0), value)? else {
                        return Ok(None);
                    };
                    all.extend(single);
                }
                Some(all)
            }
            Head::ImageSet
                if piece.args()[0].args().len() == 1
                    && crate::core::expr::is_expr(&piece.args()[1])
                    && is_integers(&piece.args()[2]) =>
            {
                let (k, image): (&Basic, &Basic) = (&piece.args()[0].args()[0], &piece.args()[1]);
                let start: Basic = at(image, k, int(0))?;
                let slope: Basic = sub(&at(image, k, int(1))?, &start)?;
                let line: Basic = crate::core::mul::mul(&[slope.clone(), k.clone()])?;
                if crate::core::function::expand_default(&sub(&sub(image, &line)?, &start)?)? != int(0) {
                    return Ok(None);
                }
                integer_lattice(&slope, &start)?
            }
            _ => return Ok(None),
        };
        let Some(progressions) = progressions else {
            return Ok(None);
        };
        for q in progressions {
            if !found.contains(&q) {
                found.push(q);
            }
        }
    }
    // (a single integer on a progression found too)
    let on_another = |start: &Int| {
        found
            .iter()
            .any(|(s, t)| !s.is_zero() && crate::numbers::mod_floor(&(start - t), s).is_zero())
    };
    Ok(Some(
        found
            .iter()
            .filter(|(step, start)| !step.is_zero() || !on_another(start))
            .cloned()
            .collect(),
    ))
}

/// The values of an integer parameter `p` running through `base` on the
/// progression `step*j + start` (a new parameter `j`), `None` when this is not
/// decided (`_placed`).
fn placed(p: &Basic, (step, start): &Progression, base: &Basic) -> PolyResult<Option<Vec<(Basic, Assignment)>>> {
    use crate::numbers::{div_floor, mod_floor, numer};
    let first: Basic = Basic::integer(start.clone());
    if step.is_zero() {
        let inside: Basic = st::contains(base, &first)?;
        return Ok(if is_true(&inside) {
            Some(vec![(first, vec![])])
        } else if is_false(&inside) {
            Some(vec![])
        } else {
            None
        });
    }
    let j: Basic = dummy_named(p, &[]);
    let scaled: Basic = crate::core::mul::mul(&[Basic::integer(step.clone()), j.clone()])?;
    let value: Basic = crate::core::add::add(&[scaled, first])?;
    if is_integers(base) {
        return Ok(Some(vec![(value, vec![(j, integers())])]));
    }
    if matches!(base.head(), Head::Complement)
        && is_integers(&base.args()[0])
        && matches!(base.args()[1].head(), Head::FiniteSet)
    {
        let mut excluded: Vec<Basic> = Vec::new();
        for v in base.args()[1].args() {
            if !v.is_integer_value() {
                if is(v, Predicate::integer) == Some(false) {
                    continue;
                }
                return Ok(None);
            }
            let shifted: Int = numer(v.as_rational().expect("an integer")) - start;
            if mod_floor(&shifted, step).is_zero() {
                excluded.push(Basic::integer(div_floor(&shifted, step)));
            }
        }
        let rest: Basic = if excluded.is_empty() {
            integers()
        } else {
            st::complement(&integers(), &st::finite_set(&excluded))?
        };
        return Ok(Some(vec![(value, vec![(j, rest)])]));
    }
    Ok(None)
}

/// The values of the integer `parameters` (each running through its base set) at
/// which the `equations` in them hold: an equation in one parameter by
/// [`integer_zeros`], its values put into the others; polynomial equations with
/// coefficients in `Q(i)[pi]` by their rational parts ([`pi_parts`]), solved
/// over the integers. `None` when they are not solved (`_integer_solutions`).
pub fn integer_solutions(
    equations: &[Basic],
    parameters: &Assignment,
    depth: usize,
) -> PolyResult<Option<Vec<IntegerCase>>> {
    if depth > 2 * parameters.len() + 4 {
        return Ok(None);
    }
    let names: Vec<Basic> = parameters.iter().map(|(p, _)| p.clone()).collect();
    let base_of = |p: &Basic| -> Basic { assigned(parameters, p).expect("a parameter").clone() };
    let mut pending: Vec<Basic> = Vec::new();
    for e in equations {
        if !has_unknown(e, &names) {
            if !e.free_symbols().is_empty() {
                return Ok(None);
            }
            match crate::solvers::solvers::zero_truth(e)? {
                Some(false) => return Ok(Some(vec![])),
                None => return Ok(None),
                Some(true) => continue,
            }
        }
        if crate::core::function::expand_default(e)? != int(0) {
            pending.push(e.clone());
        }
    }
    if pending.is_empty() {
        return Ok(Some(vec![(vec![], vec![])]));
    }
    for (index, e) in pending.iter().enumerate() {
        let free: BTreeSet<Basic> = e.free_symbols();
        let present: Vec<Basic> = names.iter().filter(|p| free.contains(p)).cloned().collect();
        if present.len() != 1 || pi_parts(e, &present)?.is_some() {
            continue;
        }
        let p: &Basic = &present[0];
        let Some(progressions) = integer_zeros(e, p)? else {
            return Ok(None);
        };
        let mut others: Vec<Basic> = pending.clone();
        others.remove(index);
        let mut found: Vec<IntegerCase> = Vec::new();
        for progression in &progressions {
            let Some(values) = placed(p, progression, &base_of(p))? else {
                return Ok(None);
            };
            for (value, fresh) in values {
                let mut remaining: Assignment = parameters.iter().filter(|(q, _)| q != p).cloned().collect();
                remaining.extend(fresh.iter().cloned());
                let rule: HashMap<Basic, Basic> = [(p.clone(), value.clone())].into_iter().collect();
                let reduced: Vec<Basic> = others
                    .iter()
                    .map(|o| xreplace_evaluated(o, &rule))
                    .collect::<PolyResult<_>>()?;
                let Some(inner_cases) = integer_solutions(&reduced, &remaining, depth + 1)? else {
                    return Ok(None);
                };
                for (inner, new) in inner_cases {
                    let mut values: Assignment = inner.iter().filter(|(q, _)| names.contains(q)).cloned().collect();
                    values.push((p.clone(), xreplace_evaluated(&value, &as_rule(&inner))?));
                    let mut kept: Assignment = fresh
                        .iter()
                        .filter(|(j, _)| assigned(&inner, j).is_none())
                        .cloned()
                        .collect();
                    for (j, base) in new {
                        match kept.iter_mut().find(|(known, _)| *known == j) {
                            Some(entry) => entry.1 = base,
                            None => kept.push((j, base)),
                        }
                    }
                    found.push((values, kept));
                }
            }
        }
        return Ok(Some(found));
    }
    let involved: Vec<Basic> = names
        .iter()
        .filter(|p| pending.iter().any(|e| e.free_symbols().contains(p)))
        .cloned()
        .collect();
    let mut system: Vec<Basic> = Vec::new();
    for e in &pending {
        let Some(parts) = pi_parts(e, &involved)? else {
            return Ok(None);
        };
        system.extend(parts);
    }
    let solved: Option<Basic> = crate::timeout::attempt_within(timeout(), || {
        solve(&system, Some(&involved), &[], Some(&integers()), false)
    })?;
    let Some(solved) = solved else { return Ok(None) };
    let points: Vec<Vec<Basic>> = match solved.head() {
        Head::EmptySet => return Ok(Some(vec![])),
        Head::FiniteSet if involved.len() == 1 => solved.args().iter().map(|v| vec![v.clone()]).collect(),
        Head::PointSet => solved.args().iter().map(|point| point.args().to_vec()).collect(),
        Head::ImageSet if solved.args()[2..].iter().all(is_integers) => {
            let image: &Basic = &solved.args()[1];
            let coordinates: Vec<Basic> = if matches!(image.head(), Head::Tuple) {
                image.args().to_vec()
            } else {
                vec![image.clone()]
            };
            if coordinates.len() != involved.len()
                || involved
                    .iter()
                    .zip(&coordinates)
                    .any(|(p, c)| !is_integers(&base_of(p)) && !c.free_symbols().is_empty())
            {
                return Ok(None);
            }
            let renamed: Assignment = solved.args()[0]
                .args()
                .iter()
                .map(|v| (v.clone(), dummy_named(v, &[])))
                .collect();
            let mut values: Assignment = Vec::new();
            for (p, c) in involved.iter().zip(&coordinates) {
                let c: Basic = xreplace_evaluated(c, &as_rule(&renamed))?;
                if c.free_symbols().is_empty() && !is_true(&st::contains(&base_of(p), &c)?) {
                    return Ok(None);
                }
                values.push((p.clone(), c));
            }
            let bases: Assignment = renamed.into_iter().map(|(_, d)| (d, integers())).collect();
            return Ok(Some(vec![(values, bases)]));
        }
        _ => return Ok(None),
    };
    let mut cases: Vec<IntegerCase> = Vec::new();
    for point in points {
        let memberships: Vec<Basic> = involved
            .iter()
            .zip(&point)
            .map(|(p, c)| st::contains(&base_of(p), c))
            .collect::<PolyResult<_>>()?;
        if memberships.iter().any(is_false) {
            continue;
        }
        if !memberships.iter().all(is_true) {
            return Ok(None);
        }
        cases.push((involved.iter().cloned().zip(point).collect(), vec![]));
    }
    Ok(Some(cases))
}

/// The branch with the equations and inequations of its condition in its
/// integer parameters alone solved ([`integer_solutions`]): one branch for each
/// alternative of the parameters of the equations, none when they have no
/// solution, and the values at which an inequation fails taken out of the base
/// set of its parameter; for a single parameter whose relations are not solved,
/// the branch over the parameters which satisfy them (a condition set as its
/// base set); `None` otherwise (`_integer_branches`).
fn integer_branches(branch: SystemBranch) -> PolyResult<Option<Vec<SystemBranch>>> {
    if branch.parameters.is_empty() {
        return Ok(Some(vec![branch]));
    }
    let of_parameters = |c: &Basic| matches!(rel(c), Some(RelOp::Eq | RelOp::Ne)) && only_in(c, &branch.parameters);
    let (pinned, rest): (Vec<Basic>, Vec<Basic>) = conjuncts(&branch.condition).into_iter().partition(of_parameters);
    if pinned.is_empty() {
        return Ok(Some(vec![branch]));
    }
    let rest: Basic = and_(&rest);
    let differences = |op: RelOp| -> PolyResult<Vec<Basic>> {
        pinned
            .iter()
            .filter(|c| rel(c) == Some(op))
            .map(|c| sub(&c.args()[0], &c.args()[1]))
            .collect()
    };
    let (equations, inequations) = (differences(RelOp::Eq)?, differences(RelOp::Ne)?);
    let parameters: Assignment = branch
        .parameters
        .iter()
        .cloned()
        .zip(branch.base_sets.iter().cloned())
        .collect();
    let cases: Option<Vec<IntegerCase>> =
        crate::timeout::attempt_within(timeout(), || integer_solutions(&equations, &parameters, 0))?.flatten();
    if let Some(cases) = cases {
        let mut found: Option<Vec<SystemBranch>> = Some(Vec::new());
        for (rule, fresh) in cases {
            let at: HashMap<Basic, Basic> = as_rule(&rule);
            let mut kept: Assignment = parameters
                .iter()
                .filter(|(p, _)| !at.contains_key(p))
                .cloned()
                .collect();
            kept.extend(fresh);
            let Some((holds, bases)) = excluded(&inequations, &at, &kept)? else {
                found = None;
                break;
            };
            if !holds {
                continue;
            }
            let values: Assignment = branch
                .values
                .iter()
                .map(|(v, value)| Ok((v.clone(), xreplace_evaluated(value, &at)?)))
                .collect::<PolyResult<_>>()?;
            let (names, sets): (Vec<Basic>, Vec<Basic>) = bases.into_iter().unzip();
            if let Some(found) = &mut found {
                found.push(SystemBranch {
                    values,
                    parameters: names,
                    base_sets: sets,
                    condition: rest.clone(),
                });
            }
        }
        if found.is_some() {
            return Ok(found);
        }
    }
    if branch.parameters.len() != 1 {
        return Ok(None);
    }
    let base: Basic = condition_set(&branch.parameters[0], &and_(&pinned), &branch.base_sets[0])?;
    Ok(Some(vec![SystemBranch {
        values: branch.values,
        parameters: branch.parameters,
        base_sets: vec![base],
        condition: rest,
    }]))
}

/// Whether the `inequations` (with the values `at` put in) hold anywhere, and
/// the base sets of the integer `parameters` without the values at which one of
/// them is zero; `None` when this is not decided (several parameters in one
/// inequation, a progression of zeros) (`_excluded`).
fn excluded(
    inequations: &[Basic],
    at: &HashMap<Basic, Basic>,
    parameters: &Assignment,
) -> PolyResult<Option<(bool, Assignment)>> {
    let mut bases: Assignment = parameters.clone();
    for e in inequations {
        let written: Basic = xreplace_evaluated(e, at)?;
        let free: BTreeSet<Basic> = written.free_symbols();
        let present: Vec<usize> = (0..bases.len()).filter(|i| free.contains(&bases[*i].0)).collect();
        if present.is_empty() {
            if !free.is_empty() {
                return Ok(None);
            }
            match crate::solvers::solvers::zero_truth(&written)? {
                Some(true) => return Ok(Some((false, bases))),
                None => return Ok(None),
                Some(false) => continue,
            }
        }
        if present.len() != 1 {
            return Ok(None);
        }
        let own: (Basic, Basic) = bases[present[0]].clone();
        let Some(zeros) = integer_solutions(&[written], &vec![own.clone()], 0)? else {
            return Ok(None);
        };
        let mut values: Vec<Basic> = Vec::new();
        for (rule, fresh) in zeros {
            if rule.len() != 1 || rule[0].0 != own.0 || !rule[0].1.free_symbols().is_empty() || !fresh.is_empty() {
                return Ok(None);
            }
            values.push(rule[0].1.clone());
        }
        if !values.is_empty() {
            bases[present[0]].1 = st::complement(&own.1, &st::finite_set(&values))?;
        }
    }
    Ok(Some((true, bases)))
}

/// The solutions of a system which the chains and the substitution of
/// polynomial equations do not solve (an equation is transcendental), by
/// [`split_system`]: the set of the points, and the union of the images of
/// the integers (the branches of a periodic inverse or of Lambert's
/// function) and, for what stays unsolved, of the condition sets of the
/// remaining equations with the values of the unknowns already solved for.
/// The points are not yet under the `condition` of the system; the other
/// sets are. `None` when nothing is solved (`_by_splitting`).
///
/// The system `[4*y*(2*x + 2*exp(y) + 1)*exp(2*x), 4*x*exp(2*x) +
/// 4*y*exp(2*x + y) + 4*exp(2*x + y) + 1]` of sympy/sympy#22413 has the
/// points `(LambertW(-exp(2)/2, n)/2 - 1, 0)` and the solutions with `x =
/// -exp(y) - 1/2` of an equation in `y` alone.
fn by_splitting(
    equations: &[Basic],
    symbols: &[Basic],
    dom: &Basic,
    condition: &Basic,
    facts: &Facts,
) -> PolyResult<Option<(Basic, Basic)>> {
    let complex: bool = matches!(dom.head(), Head::Complexes);
    if !complex && !matches!(dom.head(), Head::Reals) {
        return Ok(None);
    }
    // (the zeros at the poles of a denominator are those of a numerator: 1/tan(u) is cot(u), whose factors
    // have the zeros of the cosine; -C1/tan(C1*C2) had the factor C1 alone)
    let written: Vec<Basic> = equations
        .iter()
        .map(|e| crate::solvers::solvers::poles_as_zeros(e, symbols))
        .collect::<PolyResult<_>>()?;
    let split = crate::timeout::attempt_within(timeout(), || split_system(&written, symbols, dom, 0, &[]))?.flatten();
    let Some(split) = split else {
        return Ok(None);
    };
    let mut branches: Vec<SystemBranch> = Vec::new();
    for branch in split {
        // (the equations left in the integer parameters of a family alone: x = 2*n*pi of sin(x) = 0 in
        // cos(x/2) = 1 is cos(n*pi) = 1, n even; they were taken for nonzero constants, sympy/sympy#32176 SN3, SN4)
        let Some(expanded) = integer_branches(branch)? else {
            return Ok(None);
        };
        branches.extend(expanded);
    }
    if !branches.is_empty() && branches.iter().all(|b| b.values.is_empty()) {
        return Ok(None);
    }
    let mut conjuncts_: Vec<Basic> = vec![condition.clone()];
    if !complex {
        for v in symbols {
            conjuncts_.push(membership(v, dom)?);
        }
    }
    let required: Basic = and_(&conjuncts_);
    let space: Basic = st::product_set(&vec![dom.clone(); symbols.len()])?;
    let unknown: Basic = tuple(symbols);
    let holds = |statement: &Basic, point: &[Basic]| -> PolyResult<Truth> {
        if is_true(statement) {
            return Ok(Some(true));
        }
        let at: HashMap<Basic, Basic> = symbols.iter().cloned().zip(point.iter().cloned()).collect();
        holds_at(statement, &at, facts)
    };
    let mut points: Vec<Basic> = Vec::new();
    let mut pieces: Vec<Basic> = Vec::new();
    for branch in branches {
        let point: Vec<Basic> = symbols.iter().map(|v| branch.value(v).unwrap_or(v).clone()).collect();
        if undefined_at(equations, symbols, &point)? {
            // (a root of a factor at a pole of another one or of a denominator: C1 = 0 for -C1/tan(C1*C2),
            // where the equation is nan, made (0, C2) a solution)
            continue;
        }
        let family =
            || crate::sets::fancysets::image_set(&tuple(&branch.parameters), &tuple(&point), &branch.base_sets);
        let conditional: bool = !is_true(&branch.condition);
        if conditional && !branch.parameters.is_empty() && !has_unknown(&branch.condition, symbols) {
            // (a family under a condition on the parameters alone, Ne(a, 0) for exp(x) = a)
            // (the memberships of the unknowns in the complex numbers hold for every point of the family)
            let asked: Vec<Basic> = conjuncts(&required)
                .into_iter()
                .filter(|c| {
                    !(matches!(c.head(), Head::Contains)
                        && symbols.contains(&c.args()[0])
                        && matches!(c.args()[1].head(), Head::Complexes))
                })
                .collect();
            let asked: Basic = and_(&asked);
            let under: Basic = match holds(&asked, &point)? {
                Some(false) => continue,
                Some(true) => branch.condition.clone(),
                None => and_(&[asked, branch.condition.clone()]),
            };
            pieces.push(condition_set(&unknown, &under, &family()?)?);
        } else if conditional {
            if !branch.parameters.is_empty() {
                return Ok(None);
            }
            let mut parts: Vec<Basic> = vec![required.clone(), branch.condition.clone()];
            for (v, value) in &branch.values {
                parts.push(crate::core::relational::eq(v, value)?);
            }
            pieces.push(condition_set(&unknown, &and_(&parts), &space)?);
        } else if !branch.parameters.is_empty() {
            match holds(&required, &point)? {
                Some(false) => {}
                Some(true) => pieces.push(family()?),
                None => pieces.push(condition_set(&unknown, &required, &family()?)?),
            }
        } else {
            let point: Basic = tuple(&point);
            if !points.contains(&point) {
                points.push(point);
            }
        }
    }
    let points: Basic = if points.is_empty() {
        empty()
    } else {
        st::point_set(&points)?
    };
    let pieces: Basic = if pieces.is_empty() {
        empty()
    } else {
        st::union(&pieces)?
    };
    Ok(Some((points, pieces)))
}

/// Whether `e` is `nan` or an infinity.
fn infinite_or_nan(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity | Head::NaN
    )
}

/// Whether an equation at the point (whose coordinates may have parameters and
/// free unknowns) evaluates exactly to `nan` or to an infinity: the point is no
/// solution (`_undefined_at`).
fn undefined_at(equations: &[Basic], symbols: &[Basic], point: &[Basic]) -> PolyResult<bool> {
    let values: HashMap<Basic, Basic> = symbols
        .iter()
        .zip(point)
        .filter(|(v, c)| c != v)
        .map(|(v, c)| (v.clone(), c.clone()))
        .collect();
    if values.is_empty() {
        return Ok(false);
    }
    for e in equations {
        match xreplace_evaluated(e, &values) {
            Ok(value) if infinite_or_nan(&value) => return Ok(true),
            Ok(_)
            | Err(
                PolyError::ZeroDivision(_)
                | PolyError::Arithmetic(_)
                | PolyError::Pole(_)
                | PolyError::Type(_)
                | PolyError::Value(_),
            ) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(false)
}

/// The most bases of rational powers which [`by_radical_unknowns`] makes
/// unknowns (`_MAX_RADICAL_UNKNOWNS`).
const MAX_RADICAL_UNKNOWNS: usize = 4;

/// The solutions over the complex numbers of a system of equations rational in
/// the unknowns and in rational powers of rational functions of them (`sqrt(x) +
/// sqrt(y) = 3`, `sqrt(x) - sqrt(y) = 1`), with rational coefficients and
/// finitely many solutions, the powers taking their principal values; `None`
/// otherwise.
///
/// Each base `b_i = n_i/d_i` gets an unknown `u_i` with `d_i*u_i**q_i = n_i`
/// (`q_i` the least common denominator of its exponents), and the polynomial
/// system in the unknowns and the `u_i` is solved by regular chains: exactly,
/// with all its solutions. A solution of it is one of the system where `u_i` is
/// the principal root of `b_i`: as `u_i` is one of the `q_i` roots, it is the
/// principal one exactly when it is nearer to its reliable value
/// ([`crate::numeric::reliable_complex`], which refuses a value on a cut decided
/// by a rounding error) than a quarter of the distance between two roots. A
/// point where a base or a denominator of the system is zero (proved) is no
/// solution; one at which a value is not decided leaves the system unsolved
/// (`None`) (`_by_radical_unknowns`).
fn by_radical_unknowns(equations: &[Basic], symbols: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    use crate::core::power::pow;
    use crate::numbers::{denom, numer};
    use crate::numeric::reliable_complex;
    let fractional = |p: &Basic| p.is_pow() && p.args()[1].is_rational_class() && !p.args()[1].is_integer_value();
    if equations
        .iter()
        .any(|e| e.free_symbols().iter().any(|s| !symbols.contains(s)))
    {
        return Ok(None);
    }
    let mut roots: Vec<Basic> = Vec::new();
    for e in equations {
        for p in e.atoms(Some(&|p: &Basic| fractional(p) && has_unknown(&p.args()[0], symbols))) {
            if !roots.contains(&p) {
                roots.push(p);
            }
        }
    }
    if roots.is_empty() {
        return Ok(None);
    }
    let mut bases: Vec<Basic> = Vec::new();
    let mut indices: Vec<Int> = Vec::new();
    for p in &roots {
        let base: &Basic = &p.args()[0];
        let nested: bool = base
            .preorder()
            .iter()
            .any(|a| a.is_pow() && !a.args()[1].is_integer_value());
        if nested || polynomial_like(base, symbols, PolynomialKind::Rational) != Some(true) {
            return Ok(None);
        }
        let q: Int = denom(p.args()[1].as_rational().expect("a rational exponent"));
        match bases.iter().position(|b| b == base) {
            Some(i) => indices[i] = crate::numbers::lcm(&indices[i], &q),
            None => {
                bases.push(base.clone());
                indices.push(q);
            }
        }
    }
    if bases.len() > MAX_RADICAL_UNKNOWNS {
        return Ok(None);
    }
    let variables: Vec<Basic> = (0..bases.len()).map(|i| plain_dummy(&format!("u{}", i))).collect();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for p in &roots {
        let Some(i) = bases.iter().position(|b| *b == p.args()[0]) else {
            return Ok(None);
        };
        let k: Rat = p.args()[1].as_rational().expect("a rational exponent") * Rat::from(indices[i].clone());
        if !k.is_int() {
            return Ok(None);
        }
        rule.insert(p.clone(), pow(&variables[i], &Basic::integer(numer(&k)))?);
    }
    let fraction_of =
        |e: &Basic| crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?);
    let mut system: Vec<Basic> = Vec::new();
    let mut denominators: Vec<Basic> = Vec::new();
    for e in equations {
        let (top, bottom) = fraction_of(&xreplace_evaluated(e, &rule)?)?;
        if roots.iter().any(|p| top.has(p) || bottom.has(p)) {
            return Ok(None);
        }
        system.push(top);
        denominators.push(bottom);
    }
    let mut base_denominators: Vec<Basic> = Vec::new();
    for ((base, u), q) in bases.iter().zip(&variables).zip(&indices) {
        let (n, d) = fraction_of(base)?;
        let power: Basic = pow(u, &Basic::integer(q.clone()))?;
        system.push(sub(&crate::core::mul::mul(&[d.clone(), power])?, &n)?);
        base_denominators.push(d);
    }
    let mut generators: Vec<Basic> = symbols.to_vec();
    generators.extend(variables.iter().cloned());
    for e in system.iter().chain(&denominators) {
        // (the domains ZZ and QQ)
        let terms = (|| crate::polys::polytools::Poly::new(e, &generators)?.terms())();
        match caught_arithmetic(terms)? {
            Some(terms) if terms.iter().all(|(_, c)| c.is_rational_class()) => {}
            _ => return Ok(None),
        }
    }
    let Some(found) = by_regular_chains(&system, &generators, false, true)? else {
        return Ok(None);
    };
    if !matches!(found.head(), Head::PointSet | Head::EmptySet) {
        return Ok(None);
    }
    let digits: usize = crate::settings::settings().precision.max(30);
    let mut kept: Vec<Basic> = Vec::new();
    for point in found.args() {
        let values: HashMap<Basic, Basic> = generators.iter().cloned().zip(point.args().iter().cloned()).collect();
        let mut pole: bool = false;
        let mut undecided: bool = false;
        for d in base_denominators.iter().chain(&denominators) {
            match reliable_complex(&xreplace_evaluated(d, &values)?, digits, &[]) {
                None => undecided = true,
                Some((re, im)) => pole = pole || (re == 0.0 && im == 0.0),
            }
        }
        if pole {
            continue;
        }
        if undecided {
            return Ok(None);
        }
        let mut principal: bool = true;
        for ((base, u), q) in bases.iter().zip(&variables).zip(&indices) {
            let power: Basic = Basic::rational(Int::ONE, q.clone())?;
            let root = reliable_complex(&pow(&xreplace_evaluated(base, &values)?, &power)?, digits, &[]);
            let (Some((a, b)), Some((c, d))) = (root, reliable_complex(&values[u], digits, &[])) else {
                return Ok(None);
            };
            // the roots of the base are root*w**j, two of them abs(root)*abs(1 - w) apart at least (all zero
            // where the base is: the bug dropped (0, 1) of sqrt(x) + y = 1, sqrt(y) + x = 1)
            let angle: f64 = 2.0 * std::f64::consts::PI / Rat::from(q.clone()).to_f64().value();
            let apart: f64 = (1.0 - angle.cos()).hypot(angle.sin());
            if (a != 0.0 || b != 0.0) && (c - a).hypot(d - b) >= a.hypot(b) * apart / 4.0 {
                principal = false;
                break;
            }
        }
        if principal {
            let projected: Basic = tuple(&point.args()[..symbols.len()]);
            if !kept.contains(&projected) {
                kept.push(projected);
            }
        }
    }
    Ok(Some(if kept.is_empty() {
        empty()
    } else {
        st::point_set(&kept)?
    }))
}

fn nonlinsolve(equations: &[Basic], symbols: &[Basic]) -> PolyResult<Option<Basic>> {
    let found =
        crate::timeout::attempt_within(timeout(), || crate::solvers::solvers::solve_system(equations, symbols))?
            .flatten();
    let Some(found) = found else { return Ok(None) };
    let points: Vec<Basic> = found
        .iter()
        .map(|solution| {
            tuple(
                &symbols
                    .iter()
                    .map(|s| {
                        solution
                            .iter()
                            .find(|(k, _)| k == s)
                            .map(|(_, v)| v.clone())
                            .unwrap_or_else(|| s.clone())
                    })
                    .collect::<Vec<Basic>>(),
            )
        })
        .collect();
    Ok(Some(if points.is_empty() {
        empty()
    } else {
        st::point_set(&points)?
    }))
}

fn informative(c: &Basic) -> bool {
    !(matches!(c.head(), Head::Contains) && matches!(c.args()[1].head(), Head::Reals))
}

fn parametric(
    statements: &[Basic],
    symbols: &[Basic],
    facts: &Facts,
    domain: Option<&Basic>,
) -> PolyResult<Option<Basic>> {
    let mut relations: Vec<Basic> = Vec::new();
    for s in statements {
        relations.extend(conjuncts(&normalize(s)?));
    }
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    for c in &relations {
        found.extend(c.free_symbols());
    }
    let unknown_set: BTreeSet<Basic> = symbols.iter().cloned().collect();
    let hypotheses: Vec<Basic> = facts.conjuncts.iter().filter(|c| informative(c)).cloned().collect();
    for c in &hypotheses {
        // (the parameters of the statements on the unknowns are parameters of the system: x > b beside
        // x**2 = a was left out of the cases, which gave both roots for every b)
        let free: BTreeSet<Basic> = c.free_symbols();
        if free.iter().any(|s| unknown_set.contains(s)) {
            found.extend(free);
        }
    }
    let parameters: Vec<Basic> = sorted_symbols(&found.difference(&unknown_set).cloned().collect());
    if parameters.is_empty() {
        return Ok(None);
    }
    let mut unknown: Basic = if symbols.len() == 1 {
        symbols[0].clone()
    } else {
        tuple(symbols)
    };
    let dom: Basic = domain_set(facts, symbols, domain)?;
    let mut pieces: Vec<Basic> = Vec::new();
    if matches!(dom.head(), Head::Reals)
        || (symbols.len() > 1 && is_set_of_numbers(&dom) && !relations.iter().any(|c| rel(c) == Some(RelOp::Eq)))
    {
        let allowed: BTreeSet<Basic> = parameters.iter().cloned().chain(symbols.iter().cloned()).collect();
        let mut parts: Vec<Basic> = relations.clone();
        parts.extend(
            hypotheses
                .iter()
                .filter(|c| c.free_symbols().iter().all(|s| allowed.contains(s)) && !is_membership(c, &parameters))
                .cloned(),
        );
        let mut system: Basic = and_(&parts);
        let mut names: Vec<Basic> = symbols.to_vec();
        let mut numbers: Option<Numbers> = None;
        if symbols.len() > 1 {
            let found_numbers: Numbers = Numbers::new(symbols, &conjuncts(&system), facts)?;
            if !found_numbers.known {
                return Ok(None);
            }
            names = found_numbers.names.clone();
            system = found_numbers.relations.clone();
            unknown = tuple(&names);
            numbers = Some(found_numbers);
        }
        let discussed = crate::timeout::attempt_within(timeout(), || {
            crate::polys::cad::cylindrical::cylindrical_cases(&system, &parameters, &names, None, true)
        })?;
        let Some(discussed) = discussed else { return Ok(None) };
        for (condition, solutions) in discussed {
            let met: Basic = match &numbers {
                None => solutions,
                Some(numbers) => numbers.met_with(&solutions)?,
            };
            pieces.push(under(&unknown, &condition, &met, facts)?);
        }
        return Ok(Some(if pieces.is_empty() {
            empty()
        } else {
            st::union(&pieces)?
        }));
    }
    if !matches!(dom.head(), Head::Complexes)
        || !relations.iter().all(|c| matches!(rel(c), Some(RelOp::Eq | RelOp::Ne)))
    {
        return Ok(None);
    }
    let mut equations: Vec<Basic> = Vec::new();
    let mut inequations: Vec<Basic> = Vec::new();
    for c in &relations {
        let d: Basic = sub(&c.args()[0], &c.args()[1])?;
        if rel(c) == Some(RelOp::Eq) {
            equations.push(d);
        } else {
            inequations.push(d);
        }
    }
    if equations.is_empty() {
        return Ok(None);
    }
    let found_cases = crate::timeout::attempt_within(timeout(), || {
        crate::solvers::parametric::parametric_cases(&equations, symbols, Some(&parameters), &inequations)
    })?;
    let Some(found_cases) = found_cases else {
        return Ok(None);
    };
    let space: Basic = if symbols.len() == 1 {
        complexes()
    } else {
        st::product_set(&vec![complexes(); symbols.len()])?
    };
    for case in found_cases {
        let solutions: Basic = match &case.solutions {
            None => {
                let eqs: Vec<Basic> = case
                    .equations
                    .iter()
                    .map(|e| crate::core::relational::eq(e, &int(0)))
                    .collect::<PolyResult<_>>()?;
                condition_set(&unknown, &and_(&eqs), &space)?
            }
            Some(s) if symbols.len() == 1 => {
                let values: Vec<Basic> = s
                    .args()
                    .iter()
                    .filter(|p| matches!(p.head(), Head::Tuple))
                    .map(|p| p.args()[0].clone())
                    .collect();
                if values.contains(&symbols[0]) {
                    space.clone()
                } else {
                    st::finite_set(&values)
                }
            }
            Some(s) => s.clone(),
        };
        let mut parts: Vec<Basic> = vec![case.condition.clone()];
        parts.extend(
            hypotheses
                .iter()
                .filter(|c| c.free_symbols().iter().any(|s| unknown_set.contains(s)))
                .cloned(),
        );
        pieces.push(under(&unknown, &and_(&parts), &solutions, facts)?);
    }
    Ok(Some(if pieces.is_empty() {
        empty()
    } else {
        st::union(&pieces)?
    }))
}

fn under(unknown: &Basic, condition: &Basic, solutions: &Basic, facts: &Facts) -> R {
    let holds: Truth = if condition.free_symbols().is_empty() {
        None
    } else {
        evaluate(&normalize(condition)?, facts)?
    };
    if is_true(condition) || holds == Some(true) {
        return Ok(solutions.clone());
    }
    if is_false(condition) || holds == Some(false) {
        return Ok(empty());
    }
    condition_set(unknown, condition, solutions)
}

fn cylindrical(
    equations: &[Basic],
    conditions: &[Basic],
    symbols: &[Basic],
    facts: &Facts,
) -> PolyResult<Option<Basic>> {
    use crate::polys::cad::cylindrical::{cylindrical_formula, cylindrical_set};
    let mut parts: Vec<Basic> = conditions.iter().filter(|c| informative(c)).cloned().collect();
    for e in equations {
        parts.push(crate::core::relational::eq(e, &int(0))?);
    }
    let numbers: Numbers = Numbers::new(symbols, &parts, facts)?;
    if !numbers.known {
        return Ok(None);
    }
    let (system, names): (&Basic, &[Basic]) = (&numbers.relations, &numbers.names);
    let unknown_set: BTreeSet<Basic> = names.iter().cloned().collect();
    let parameters: Vec<Basic> = sorted_symbols(&system.free_symbols().difference(&unknown_set).cloned().collect());
    let parameter_set: BTreeSet<Basic> = parameters.iter().cloned().collect();
    let hypotheses: Vec<Basic> = facts
        .conjuncts
        .iter()
        .filter(|c| {
            informative(c)
                && !c.free_symbols().is_empty()
                && c.free_symbols().iter().all(|s| parameter_set.contains(s))
                && !is_membership(c, &parameters)
        })
        .cloned()
        .collect();
    let found: Option<Basic> = crate::timeout::attempt_within(timeout(), || {
        if parameters.is_empty() {
            return pinned_points(&cylindrical_set(system, names, None, true)?, names);
        }
        let mut all: Vec<Basic> = vec![system.clone()];
        all.extend(hypotheses.iter().cloned());
        let mut gens: Vec<Basic> = parameters.clone();
        gens.extend(names.iter().cloned());
        let formula: Basic = cylindrical_formula(&and_(&all), &gens, &[], None, true)?;
        if is_false(&formula) {
            return Ok(empty());
        }
        condition_set(&tuple(names), &formula, &st::product_set(&vec![reals(); names.len()])?)
    })?;
    match found {
        None => Ok(None),
        Some(found) => Ok(Some(numbers.met_with(&found)?)),
    }
}

/// `found` with the alternatives of its condition sets over the `names` which
/// give every unknown a value (`Eq(x, 1) & Eq(y, 1) & Eq(z, 2 - y)`, the values of
/// the later ones in terms of the earlier ones) written as points: the real
/// solutions of `x**2 + y**2 + z**2 = 3`, `x + y + z = 3`, `x*y + y*z + z*x = 3`
/// were such a condition set, for the point `(1, 1, 1)` (`_pinned_points`).
fn pinned_points(found: &Basic, names: &[Basic]) -> R {
    if matches!(found.head(), Head::Union) {
        let parts: Vec<Basic> = found
            .args()
            .iter()
            .map(|part| pinned_points(part, names))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    if !matches!(found.head(), Head::ConditionSet)
        || !matches!(found.args()[0].head(), Head::Tuple)
        || found.args()[0].args() != names
    {
        return Ok(found.clone());
    }
    let condition: &Basic = &found.args()[1];
    let alternatives: Vec<Basic> = if matches!(condition.head(), Head::Or) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let mut points: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for alternative in alternatives {
        match pinned_point(&alternative, names)? {
            Some(point) => points.push(point),
            None => rest.push(alternative),
        }
    }
    if points.is_empty() {
        return Ok(found.clone());
    }
    let pinned: Basic = st::point_set(&points)?;
    if rest.is_empty() {
        return Ok(pinned);
    }
    let remaining: Basic = condition_set(&found.args()[0], &crate::core::logic::or_(&rest), &found.args()[2])?;
    st::union(&[pinned, remaining])
}

/// The point which a conjunction of equations `Eq(name, value)` gives the
/// `names`, each value in terms of the names already given, `None` for another
/// formula (`_pinned_point`).
fn pinned_point(alternative: &Basic, names: &[Basic]) -> PolyResult<Option<Basic>> {
    let mut given: HashMap<Basic, Basic> = HashMap::new();
    for c in conjuncts(alternative) {
        if rel(&c) != Some(RelOp::Eq) {
            return Ok(None);
        }
        let (lhs, rhs): (&Basic, &Basic) = (&c.args()[0], &c.args()[1]);
        if names.contains(lhs) && !given.contains_key(lhs) {
            given.insert(lhs.clone(), rhs.clone());
        } else if names.contains(rhs) && !given.contains_key(rhs) {
            given.insert(rhs.clone(), lhs.clone());
        } else {
            return Ok(None);
        }
    }
    if names.iter().any(|n| !given.contains_key(n)) {
        return Ok(None);
    }
    let mut values: HashMap<Basic, Basic> = HashMap::new();
    while values.len() < names.len() {
        let ready: Vec<&Basic> = names
            .iter()
            .filter(|n| !values.contains_key(n) && given[n].free_symbols().iter().all(|s| values.contains_key(s)))
            .collect();
        if ready.is_empty() {
            return Ok(None);
        }
        for n in ready {
            let value: Basic = xreplace_evaluated(&given[n], &values)?;
            values.insert(n.clone(), value);
        }
    }
    Ok(Some(tuple(
        &names.iter().map(|n| values[n].clone()).collect::<Vec<Basic>>(),
    )))
}

fn complex_f64(e: &Basic) -> Option<(f64, f64)> {
    let v = crate::core::evalf::numeric_value(e, crate::numeric::dps_to_prec(15))?;
    let (a, b) = crate::core::evalf::parts(&v);
    Some((a.to_f64().value(), b.to_f64().value()))
}

fn refuted(solutions: &Basic, equations: &[Basic], symbols: &[Basic]) -> PolyResult<bool> {
    let mut rng = crate::random::PyRandom::from_int(&Int::ZERO);
    let found = crate::timeout::attempt_within(timeout(), || -> PolyResult<bool> {
        for point in solutions.args() {
            let values: HashMap<Basic, Basic> = symbols.iter().cloned().zip(point.args().iter().cloned()).collect();
            for e in equations {
                let residual: Basic = xreplace_evaluated(e, &values)?;
                let free: Vec<Basic> = sorted_symbols(&residual.free_symbols());
                let rounds: usize = if free.is_empty() { 1 } else { 2 };
                for _ in 0..rounds {
                    let mut sample: HashMap<Basic, Basic> = HashMap::new();
                    for s in &free {
                        let p: i64 = rng.randint(2, 40);
                        let q: i64 = rng.randint(2, 9);
                        sample.insert(
                            s.clone(),
                            Basic::from_rational(Rat::from(Int::from(p)) / Rat::from(Int::from(q))),
                        );
                    }
                    let expanded: Basic = crate::core::function::expand_method(e)?;
                    let mut scale: f64 = 0.0;
                    for term in crate::core::printing::ordered_terms(&crate::core::expr::terms_of(&expanded)) {
                        let t: Basic = xreplace_evaluated(&xreplace_evaluated(&term, &values)?, &sample)?;
                        let (a, b) = complex_f64(&t).ok_or_else(|| PolyError::Type("not a number".to_string()))?;
                        scale += a.hypot(b);
                    }
                    let r: Basic = xreplace_evaluated(&residual, &sample)?;
                    let (a, b) = complex_f64(&r).ok_or_else(|| PolyError::Type("not a number".to_string()))?;
                    if a.hypot(b) > 1e-8 * (1.0 + scale) {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    });
    match found {
        Ok(v) => Ok(v == Some(true)),
        Err(PolyError::ZeroDivision(_)) => Ok(false),
        Err(e) => Err(e),
    }
}

fn by_regular_chains(equations: &[Basic], symbols: &[Basic], real: bool, isolated: bool) -> PolyResult<Option<Basic>> {
    use crate::core::power::pow;
    let chains = crate::timeout::attempt_within(timeout(), || {
        crate::polys::regularchains::regularchain::triangularize(equations, symbols, &[], false)
    })?;
    let Some(chains) = chains else { return Ok(None) };
    if isolated && chains.iter().any(|c| c.dimension() > 0) {
        return Ok(None);
    }
    let mut points: Vec<Basic> = Vec::new();
    for chain in &chains {
        if chain.dimension() == 0 {
            let found = crate::timeout::attempt_within(timeout(), || chain.solutions(real))?;
            let Some(found) = found else { return Ok(None) };
            for solution in found {
                points.push(tuple(
                    &symbols
                        .iter()
                        .map(|s| {
                            solution
                                .iter()
                                .find(|(k, _)| k == s)
                                .map(|(_, v)| v.clone())
                                .expect("a coordinate")
                        })
                        .collect::<Vec<Basic>>(),
                ));
            }
            continue;
        }
        let mut families: Vec<HashMap<Basic, Basic>> = vec![HashMap::new()];
        for (p, v) in chain.polys()?.iter().zip(chain.main_variables().iter()) {
            let poly = crate::polys::polytools::Poly::new(p, std::slice::from_ref(v))?;
            if poly.degree(0)? > 2 {
                return Ok(None);
            }
            let mut extended: Vec<HashMap<Basic, Basic>> = Vec::new();
            for family in &families {
                let coefficients: Vec<Basic> = poly
                    .all_coeffs()?
                    .iter()
                    .map(|c| xreplace_evaluated(c, family))
                    .collect::<PolyResult<_>>()?;
                let values: Vec<Basic> = if coefficients.len() == 2 {
                    vec![crate::polys::polytools::cancel(
                        &crate::core::mul::div(&crate::core::mul::neg(&coefficients[1])?, &coefficients[0])?,
                        &[],
                    )?]
                } else {
                    let (a, b, c) = (&coefficients[0], &coefficients[1], &coefficients[2]);
                    // sqrt(cancel(b**2 - 4*a*c)); (-b -+ root) / (2*a)
                    let disc: Basic = crate::polys::polytools::cancel(
                        &sub(
                            &pow(b, &int(2))?,
                            &crate::core::mul::mul(&[crate::core::mul::mul(&[int(4), a.clone()])?, c.clone()])?,
                        )?,
                        &[],
                    )?;
                    let root: Basic = pow(
                        &disc,
                        &Basic::from_rational(Rat::from(Int::ONE) / Rat::from(Int::from(2))),
                    )?;
                    let two_a: Basic = crate::core::mul::mul(&[int(2), a.clone()])?;
                    let minus_b: Basic = crate::core::mul::neg(b)?;
                    vec![
                        crate::core::mul::div(&sub(&minus_b, &root)?, &two_a)?,
                        crate::core::mul::div(&crate::core::add::add(&[minus_b, root])?, &two_a)?,
                    ]
                };
                for value in values {
                    let mut longer: HashMap<Basic, Basic> = family.clone();
                    longer.insert(v.clone(), value);
                    extended.push(longer);
                }
            }
            families = extended;
        }
        let found_: Vec<Basic> = families
            .iter()
            .map(|f| {
                tuple(
                    &symbols
                        .iter()
                        .map(|s| f.get(s).cloned().unwrap_or_else(|| s.clone()))
                        .collect::<Vec<Basic>>(),
                )
            })
            .collect();
        let candidates: Basic = st::point_set(&found_)?;
        if matches!(candidates.head(), Head::PointSet) && refuted(&candidates, equations, symbols)? {
            return Ok(None);
        }
        points.extend(found_);
    }
    Ok(Some(st::point_set(&points)?))
}

fn integer_linear_system(
    equations: &[Basic],
    conditions: &[Basic],
    symbols: &[Basic],
    facts: &Facts,
) -> PolyResult<Option<Basic>> {
    use crate::solvers::integers::{linear_diophantine_system, linear_system_pub, minimal_nonnegative_solutions};
    let Some((a, b)) = linear_system_pub(equations, symbols)? else {
        return Ok(None);
    };
    let Some((values, parameters)) = linear_diophantine_system(equations, symbols)? else {
        return Ok(Some(empty()));
    };
    // the memberships in the integers are satisfied by construction, the signs and the other flags of the
    // unknowns are not (k + m = 3 for a positive integer k had every integer k)
    let numbers: Numbers = Numbers::new(symbols, conditions, facts)?;
    let names: &[Basic] = &numbers.names;
    let mut parts: Vec<Basic> = vec![numbers.relations.clone()];
    parts.extend(numbers.others.iter().cloned());
    let condition: Basic = and_(&parts);
    if parameters.is_empty() {
        let point: Basic = tuple(&values);
        let rule: HashMap<Basic, Basic> = names.iter().cloned().zip(values.iter().cloned()).collect();
        return Ok(Some(match holds_at(&condition, &rule, facts)? {
            Some(false) => empty(),
            Some(true) => st::point_set(&[point])?,
            None => condition_set(&tuple(names), &condition, &st::point_set(&[point])?)?,
        }));
    }
    let mut nonnegative: bool = true;
    for s in symbols {
        if evaluate(&crate::core::relational::ge(s, &int(0))?, facts)? != Some(true) {
            nonnegative = false;
            break;
        }
    }
    if nonnegative {
        let (particular, homogeneous) = match minimal_nonnegative_solutions(&a, &b, 10000) {
            Ok(v) => v,
            Err(PolyError::Arithmetic(_)) => (vec![], vec![vec![Int::ZERO]]),
            Err(e) => return Err(e),
        };
        if homogeneous.is_empty() {
            let mut kept: Vec<Basic> = Vec::new();
            for p in particular {
                let point: Vec<Basic> = p.iter().map(|c| Basic::from_rational(Rat::from(c.clone()))).collect();
                let rule: HashMap<Basic, Basic> = names.iter().cloned().zip(point.iter().cloned()).collect();
                if holds_at(&condition, &rule, facts)? != Some(false) {
                    kept.push(tuple(&point));
                }
            }
            return Ok(Some(if kept.is_empty() {
                empty()
            } else {
                st::point_set(&kept)?
            }));
        }
    }
    // one base set per parameter (a product set for two parameters raised 'Incompatible signature')
    let bases: Vec<Basic> = vec![Basic::atom(Head::Integers); parameters.len()];
    let solutions: Basic = crate::sets::fancysets::image_set(&tuple(&parameters), &tuple(&values), &bases)?;
    if is_true(&condition) {
        return Ok(Some(solutions));
    }
    Ok(Some(condition_set(&tuple(names), &condition, &solutions)?))
}

/// Equations and inequalities solved under assumptions (`solve` with its
/// default domain rule, `'formula'`).
///
/// Only exact solutions are returned: never a decimal approximation of a
/// root, and a problem may stay unsolved (an error, an unevaluated set) even
/// when numerical solutions exist. The integer solutions of a homogeneous
/// quadratic equation in three unknowns (`2*x**2 + y**2 = 2*z**2`) are
/// infinitely many unless 0 is the only one: they are written as a union of
/// families `k*(X(p, q), Y(p, q), Z(p, q))` over every integers `k, p, q`
/// ([`crate::solvers::conics::cone_families`]).
///
/// A system of identities (`[True]`, `[0]`) is solved by the product of the
/// domain, one which is false by the empty set. A point with an infinite
/// coordinate, or where an equation is undefined, is no solution (`[x**2 - 1, y -
/// cot(pi*x)]` has none). When a family of one equation (`x = k*pi`) is put into
/// the others, the equations left in its integer parameters are solved over the
/// integers (`cos(k*pi/2) = 1` at `k = 4*m`), and a slope in them gets its case
/// (`y*(2*n*pi - 2*pi) = 0` holds for every `y` at `n = 1`); where they are not
/// decided the system is left unsolved (docs/conventions.md, "Systems and single
/// equations (SymPy #32176, group B)").
///
/// A coefficient which is zero without being written `0` (`(1 + I)**2 - 2*I`,
/// `sin(1)**2 + cos(1)**2 - 1`) is no coefficient: `((1 + I)**2 - 2*I)*x = 1` has
/// no solution, and an equation is left unsolved where this is not decided.
/// Symbols which do not commute are an error (`NotImplementedError`)
/// (docs/conventions.md, "Coefficients which are zero without being written 0",
/// "Symbols which do not commute, in the solvers").
pub fn solve(
    items: &[Basic],
    symbols: Option<&[Basic]>,
    assumptions: &[Basic],
    domain: Option<&Basic>,
    cases: bool,
) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    solve_by_rule(items, symbols, assumptions, domain, cases, Some(DomainRule::Formula))
}

/// The floats of an expression.
fn floats_of(b: &Basic) -> BTreeSet<Basic> {
    b.atoms(Some(&|e: &Basic| e.is_float())).into_iter().collect()
}

/// The largest precision, in decimal digits, of the floats of the
/// statements, `None` without floats (`_float_digits`).
fn float_digits(statements: &[Basic]) -> Option<usize> {
    statements
        .iter()
        .flat_map(floats_of)
        .filter_map(|atom| match atom.head() {
            Head::Float { prec, .. } => usize::try_from(crate::core::float::prec_to_dps(*prec)).ok(),
            _ => None,
        })
        .max()
}

/// The node with every float replaced by the rational number it stores
/// (`_without_floats`).
fn without_floats(b: &Basic) -> R {
    let rule: std::collections::HashMap<Basic, Basic> = floats_of(b)
        .into_iter()
        .filter_map(|atom| match atom.head() {
            Head::Float { value, .. } => Some((atom.clone(), Basic::from_rational(value.clone()))),
            _ => None,
        })
        .collect();
    if rule.is_empty() {
        return Ok(b.clone());
    }
    crate::core::function::xreplace_evaluated(b, &rule)
}

/// The node with the numbers of its expressions as floats of `digits`
/// decimal digits (an exact zero and the exponents stay)
/// (`_with_floats`).
fn with_floats(b: &Basic, digits: usize) -> R {
    if crate::core::expr::is_expr(b) {
        return crate::core::evalf::evalf(b, digits, &[]);
    }
    if b.args().is_empty() {
        return Ok(b.clone());
    }
    let args: Vec<Basic> = b
        .args()
        .iter()
        .map(|a| with_floats(a, digits))
        .collect::<PolyResult<_>>()?;
    Ok(Basic::new(b.head().clone(), args))
}

/// [`solve`] with a domain rule: where a Boolean combination over the reals (a
/// domain in the reals, real unknowns or an inequality in an unknown) holds
/// when one of its relations is undefined ([`crate::solvers::domainrule`]).
/// `None` takes the formula as it is, for the callers which applied a rule
/// already (`solve`).
pub fn solve_by_rule(
    items: &[Basic],
    symbols: Option<&[Basic]>,
    assumptions: &[Basic],
    domain: Option<&Basic>,
    cases: bool,
    domain_rule: Option<DomainRule>,
) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let mut found: Basic = solve_before_enumeration(items, symbols, assumptions, domain, cases, domain_rule)?;
    if let Some(unknowns) = symbols {
        if domain.is_some_and(is_integers)
            && matches!(found.head(), Head::ConditionSet)
            && !cases
            && assumptions.is_empty()
            && unknowns.len() > 1
            && unknowns.iter().all(Basic::is_symbol)
            && items.iter().all(is_boolean)
        {
            // several unknowns over the integers: the strict relations with rational coefficients made non-strict,
            // whose real solutions may be bounded where those of the formula are not
            let statements: Basic = and_(items);
            let tight: Option<Basic> = tightened_over_integers(&statements, unknowns)?;
            if tight.is_some_and(|tight| tight != statements) {
                if let Some(better) = solve_over_integers(&statements, unknowns)? {
                    found = better;
                }
            }
        }
    }
    // bounded sets of integers listed, unbounded ones with closed integer ends
    finite_bases_enumerated(integer_points(&found)?)
}

/// The most integers of a bounded base set over which a `ConditionSet` is
/// enumerated (`_MAX_ENUMERATED`).
const MAX_ENUMERATED: i64 = 1000;

/// `found` with each `ConditionSet` of one unknown over a bounded set of
/// integers (`Intersection(Integers, Interval(2, 100))`) replaced by the
/// integers of the set at which its condition is true, when it is decided true
/// or false at every one: the integer solutions of `Mod(2*s + 3, s - 3) = 0`
/// for `2 <= s <= 100` are `{2, 4, 6, 12}` (sympy/sympy#26632; `s = 3`, where
/// the modulus is `0`, is no solution: the equation is undefined there). A
/// condition which is undecided at one of them (an undefined function) leaves
/// the set as it is (`_finite_bases_enumerated`).
fn finite_bases_enumerated(found: Basic) -> R {
    if matches!(found.head(), Head::Union) {
        let parts: Vec<Basic> = found
            .args()
            .iter()
            .map(|part| finite_bases_enumerated(part.clone()))
            .collect::<PolyResult<_>>()?;
        return if parts.iter().zip(found.args()).any(|(a, b)| a != b) {
            st::union(&parts)
        } else {
            Ok(found)
        };
    }
    if !matches!(found.head(), Head::ConditionSet) || !found.args()[0].is_symbol() {
        return Ok(found);
    }
    let (unknown, condition, base) = (&found.args()[0], &found.args()[1], &found.args()[2]);
    let pieces: Vec<Basic> = if matches!(base.head(), Head::Intersection) {
        base.args().to_vec()
    } else {
        vec![base.clone()]
    };
    let bounds: Vec<&Basic> = pieces
        .iter()
        .filter(|piece| matches!(piece.head(), Head::Interval | Head::Reals))
        .collect();
    if !pieces.iter().any(|piece| matches!(piece.head(), Head::Integers))
        || bounds.len() + 1 != pieces.len()
        || bounds.is_empty()
    {
        return Ok(found);
    }
    let mut first: Option<Int> = None;
    let mut last: Option<Int> = None;
    for bound in bounds {
        let (start, end, _, _) = st::interval_parts(bound);
        let (Some(start), Some(end)) = (start.as_rational(), end.as_rational()) else {
            return Ok(found);
        };
        let (start, end): (Int, Int) = (crate::numbers::rat_ceil(start), crate::numbers::rat_floor(end));
        first = Some(first.map_or(start.clone(), |known| known.max(start)));
        last = Some(last.map_or(end.clone(), |known| known.min(end)));
    }
    let (Some(first), Some(last)) = (first, last) else {
        return Ok(found);
    };
    if &last - &first > Int::from(MAX_ENUMERATED) {
        return Ok(found);
    }
    let mut members: Vec<Basic> = Vec::new();
    let mut value: Int = first;
    while value <= last {
        let point: Basic = Basic::from_rational(crate::numbers::rat_from_int(&value));
        value += Int::ONE;
        let inside: Basic = st::contains(base, &point)?;
        if is_false(&inside) {
            continue;
        }
        if !is_true(&inside) {
            return Ok(found);
        }
        let holds: Basic = match crate::core::subs::subs(condition, unknown, &point) {
            Ok(holds) => holds,
            Err(PolyError::ZeroDivision(_)) => continue, // undefined there (Mod(9, 0)): no solution
            Err(e) => return Err(e),
        };
        if is_true(&holds) {
            members.push(point);
        } else if !is_false(&holds) {
            return Ok(found);
        }
    }
    Ok(if members.is_empty() {
        empty()
    } else {
        st::finite_set(&members)
    })
}

/// [`solve_by_rule`] before the bounded integer bases are enumerated
/// (`_solve`).
fn solve_before_enumeration(
    items: &[Basic],
    symbols: Option<&[Basic]>,
    assumptions: &[Basic],
    domain: Option<&Basic>,
    cases: bool,
    domain_rule: Option<DomainRule>,
) -> R {
    let statements: Vec<Basic> = items.iter().map(as_statement).collect::<PolyResult<_>>()?;
    let mut all_symbols: BTreeSet<Basic> = BTreeSet::new();
    for s in &statements {
        all_symbols.extend(s.free_symbols());
    }
    let unknowns: Vec<Basic> = match symbols {
        None => sorted_symbols(&all_symbols),
        Some(v) => v.to_vec(),
    };
    if unknowns.is_empty() {
        return Err(crate::error::value_error("no unknown to solve for".to_string()));
    }
    // (the symbols of the items as given: x - A = 0 is no statement in A)
    let given: BTreeSet<Basic> = items.iter().flat_map(Basic::free_symbols).collect();
    if unknowns
        .iter()
        .chain(&given)
        .any(|s| is(s, Predicate::commutative) == Some(false))
    {
        // (the products of non-commutative symbols were taken for numbers: A*X*B = 1 had no solution,
        // sympy/sympy#32176 SL8)
        return Err(PolyError::NotImplemented(
            "symbols which do not commute are not supported".to_string(),
        ));
    }
    if let Some(digits) = float_digits(&statements) {
        // a float is the rational number it stores (the policy of the matrices): the exact statements
        // are solved, the numbers of the solutions are written as floats. The float roots were refuted
        // by the rounding error they leave in the equation: y**2 = 2.0 had no solution
        // (sympy/sympy#31275 V254)
        let exact: Vec<Basic> = statements.iter().map(without_floats).collect::<PolyResult<_>>()?;
        let solutions: Basic = solve_by_rule(&exact, Some(&unknowns), assumptions, domain, cases, domain_rule)?;
        return with_floats(&solutions, digits);
    }
    let mut given: BTreeSet<Basic> = all_symbols.clone();
    given.extend(unknowns.iter().cloned());
    let facts: Facts = match facts_of(assumptions, domain, &given.into_iter().collect::<Vec<Basic>>()) {
        Ok(f) => f,
        Err(PolyError::Value(_)) => return Ok(empty()),
        Err(e) => return Err(e),
    };
    if let Some(listed) = integer_points_of_ellipse(&statements, &unknowns, domain, assumptions)? {
        return respecting_flags(&listed, &unknowns, &facts);
    }
    if let Some(listed) = integer_points_of_cone(&statements, &unknowns, domain, assumptions)? {
        return respecting_flags(&listed, &unknowns, &facts);
    }
    if let Some(listed) = diophantine_set(&statements, &unknowns, domain, &facts)? {
        return respecting_flags(&listed, &unknowns, &facts);
    }
    if let Some(pieces) = by_domain_rule(&statements, &unknowns, &facts, domain, domain_rule)? {
        // (the alternatives of a disjunction one by one, each read the same way by every solving path)
        let parts: Vec<Basic> = pieces
            .into_iter()
            .map(|piece| solve_by_rule(&[piece], Some(&unknowns), assumptions, domain, cases, None))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    if unknowns.iter().any(|u| is(u, Predicate::finite) == Some(false)) {
        // a solution is a number (the unknown was refused by the sets: TypeError)
        return Ok(empty());
    }
    if unknowns.len() == 1 && (cases || domain.is_some() || all_symbols.iter().all(|s| facts.real.contains(s))) {
        // (with a parameter which is not known to be real and no domain, the cases of a real parameter
        // come first, inequality_over_the_reals)
        let formula: Basic = conjunction(&statements)?;
        if let Some(in_numbers) = inequality_in_a_set_of_numbers(&formula, &unknowns[0], &facts, cases)? {
            return respecting_flags(&in_numbers, &unknowns, &facts);
        }
    }
    if cases {
        if let Some(discussed) = parametric(&statements, &unknowns, &facts, domain)? {
            return respecting_flags(&discussed, &unknowns, &facts);
        }
    }
    if unknowns.len() == 1 {
        let x: &Basic = &unknowns[0];
        let formula: Basic = conjunction(&statements)?;
        if is_true(&formula)
            && facts.real.contains(x)
            && facts
                .conjuncts
                .iter()
                .any(|c| rel(c).is_some() && c.free_symbols().contains(x))
        {
            // (an identity: the real numbers at which the statements hold, solved as a formula)
            return respecting_flags(&whole_region(x, &facts.conjuncts, domain)?, &unknowns, &facts);
        }
        if domain.is_none() {
            if let Some(over_reals) = inequality_over_the_reals(&formula, x, &facts, &statements, assumptions)? {
                return Ok(over_reals);
            }
            // (the alternatives of the statements as they are, where they have some: the normal form clears the
            // denominators, which keeps the sign of a relation between real numbers only, and the alternative
            // x/(x - a) + 1/2 < 0 of a disjunction, cleared, had the solution re(a)/2 at the values of a which are
            // not real)
            let written: Basic = and_(&statements);
            let has_or: bool = written.preorder().iter().any(|n| matches!(n.head(), Head::Or));
            let alternatives: &Basic = if has_or { &written } else { &formula };
            if let Some(by_disjuncts) = by_disjuncts(alternatives, x, &facts, assumptions)? {
                return Ok(by_disjuncts);
            }
        }
        if let Some((condition, mut rest)) = conditions_on_the_parameters(&formula, x) {
            for c in conjuncts(&condition) {
                // (at the value which the condition gives a parameter)
                if let Some((parameter, value)) = pinned_value(&c)? {
                    rest = crate::core::subs::subs(&rest, &parameter, &value)?;
                }
            }
            let given: Vec<Basic> = with_statements(assumptions, std::slice::from_ref(&condition));
            let inner: Basic = solve_by_rule(&[rest], Some(std::slice::from_ref(x)), &given, domain, false, None)?;
            return joined(x, &tidied(&condition, &facts)?, &inner, &facts);
        }
        if let Some((equations, inequalities)) = equations_under_inequalities(&formula, x, &facts, domain)? {
            let given: Vec<Basic> = with_statements(assumptions, &inequalities);
            return solve_by_rule(&[equations], Some(std::slice::from_ref(x)), &given, domain, false, None);
        }
        if let Some(by_cases) = vanishing_leading_coefficient(&formula, x, &facts, domain)? {
            return respecting_flags(&by_cases, &unknowns, &facts);
        }
        if matches!(formula.head(), Head::Or) {
            let mut may_vanish: bool = false;
            for c in formula.args().iter().flat_map(conjuncts) {
                if coefficient_which_may_vanish(&c, x, &facts, domain)?.is_some() {
                    may_vanish = true;
                    break;
                }
            }
            if may_vanish {
                // (the alternatives one by one: the candidates of all of them together were the generic
                // ones, {-2, 0} for Eq(a*x, 0) | Eq(x + 2, 0) over the reals, without the case a = 0)
                let parts: Vec<Basic> = formula
                    .args()
                    .iter()
                    .map(|d| {
                        solve_by_rule(
                            std::slice::from_ref(d),
                            Some(std::slice::from_ref(x)),
                            assumptions,
                            domain,
                            false,
                            None,
                        )
                    })
                    .collect::<PolyResult<_>>()?;
                return st::union(&parts);
            }
        }
        let mut generic: Basic = univariate(&formula, x, &facts, domain)?;
        if matches!(domain_set(&facts, std::slice::from_ref(x), domain)?.head(), Head::Reals) {
            generic = narrowed_to_domain(&generic, x)?;
        }
        let found: Basic = with_pinned_cases(&formula, x, &facts, domain, generic)?;
        return respecting_flags(&found, &unknowns, &facts);
    }
    if domain.is_none() && real_by_their_inequalities(&statements, &unknowns, &facts)? {
        // (inequalities in several unknowns raised NotImplementedError without a domain: an inequality is a
        // statement between real numbers, and the unknowns met in the inequalities are real, as for one unknown
        // and as Mathematica's Solve has it)
        return solve_by_rule(&statements, Some(&unknowns), assumptions, Some(&reals()), cases, None);
    }
    let found: Basic = multivariate(&statements, &unknowns, &facts, domain)?;
    respecting_flags(&found, &unknowns, &facts)
}

/// Whether a system in several unknowns, without equations, is one of
/// inequalities in real numbers: each unknown is met in an inequality
/// (outside `re`, `im`, `Abs`, `arg` and `conjugate`, see [`makes_real`]),
/// which the domain of the facts does not make real already, and each
/// parameter is real by its flags or the facts
/// (`_real_by_their_inequalities`).
fn real_by_their_inequalities(statements: &[Basic], unknowns: &[Basic], facts: &Facts) -> PolyResult<bool> {
    let formula: Basic = conjunction(statements)?;
    let nodes: Vec<Basic> = formula.preorder();
    if nodes.iter().any(|n| rel(n) == Some(RelOp::Eq)) || !nodes.iter().any(is_ordering) {
        return Ok(false);
    }
    if !matches!(domain_set(facts, unknowns, None)?.head(), Head::Complexes) {
        return Ok(false);
    }
    if !unknowns.iter().all(|u| makes_real(&formula, u)) {
        return Ok(false);
    }
    Ok(formula
        .free_symbols()
        .iter()
        .filter(|p| !unknowns.contains(p))
        .all(|p| is(p, Predicate::real) == Some(true) || facts.real.contains(p)))
}

/// A set of real numbers outside which `condition` is undefined, so false
/// ([`crate::solvers::domainrule::defined_where`]): the intersection of the
/// sets of the members of a conjunction, the union of those of a disjunction,
/// for a relation the real numbers at which the conditions in `x` alone and
/// polynomial hold (the others are not used: the set may be larger than the
/// domain) (`_defined_set`).
fn defined_set(condition: &Basic, x: &Basic) -> R {
    match condition.head() {
        Head::Not => defined_set(&condition.args()[0], x),
        Head::And | Head::Or => {
            let parts: Vec<Basic> = condition
                .args()
                .iter()
                .map(|arg| defined_set(arg, x))
                .collect::<PolyResult<_>>()?;
            if matches!(condition.head(), Head::And) {
                st::intersection(&parts)
            } else {
                st::union(&parts)
            }
        }
        Head::Relational(_) => {
            let only: BTreeSet<Basic> = [x.clone()].into_iter().collect();
            let mut found: Basic = reals();
            for side in condition.args() {
                for c in crate::solvers::domainrule::defined_where(side, &only)? {
                    if c.free_symbols() != only {
                        continue;
                    }
                    if let Some(polynomial) = to_polynomial(&c, std::slice::from_ref(x))? {
                        found = st::intersection(&[found, solution_set(&polynomial, x)?])?;
                    }
                }
            }
            Ok(found)
        }
        _ => Ok(reals()),
    }
}

/// The condition sets of a set of real solutions with their base sets met
/// with the real numbers at which their conditions are defined
/// ([`defined_set`]): a relation is false where it is undefined, by either
/// domain rule. `ConditionSet(x, -sqrt(x + 2) + ... < 0, Interval.open(-oo,
/// -3))` stood where `sqrt(x + 2)` is not real (`_narrowed_to_domain`).
fn narrowed_to_domain(result: &Basic, x: &Basic) -> R {
    if matches!(result.head(), Head::Union) {
        let parts: Vec<Basic> = result
            .args()
            .iter()
            .map(|part| narrowed_to_domain(part, x))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    if !matches!(result.head(), Head::ConditionSet) || result.args()[0] != *x {
        return Ok(result.clone());
    }
    let (condition, base) = (&result.args()[1], &result.args()[2]);
    let defined = crate::timeout::attempt_within(timeout(), || defined_set(condition, x))?;
    match defined.filter(|d| !matches!(d.head(), Head::Reals)) {
        None => Ok(result.clone()),
        Some(defined) => condition_set(x, condition, &st::intersection(&[base.clone(), defined])?),
    }
}

/// The largest number of values of the first unknown which are tried by
/// [`integer_points_of_ellipse`] (`_ELLIPSE_COLUMNS`).
const ELLIPSE_COLUMNS: i64 = 10000;

/// The points with integer coordinates of the ellipse `a*x**2 + b*x*y + c*y**2 +
/// d*x + e*y + f = 0` with rational coefficients and `b**2 < 4*a*c`, which are
/// finitely many: `x` runs over the integers where the discriminant in `y` is
/// not negative (`x**2 + y**2 + 3*x = 5`, sympy/sympy#31275 V235, was left as a
/// condition). `None` for another problem (`_integer_points_of_ellipse`).
fn integer_points_of_ellipse(
    statements: &[Basic],
    unknowns: &[Basic],
    domain: Option<&Basic>,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    use crate::numbers::{denom, div_floor, isqrt, lcm, numer};
    let ([equation], [x, y]) = (statements, unknowns) else {
        return Ok(None);
    };
    if !assumptions.is_empty() || rel(equation) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let free: BTreeSet<Basic> = equation.free_symbols();
    if free.len() != 2 || !free.contains(x) || !free.contains(y) {
        return Ok(None);
    }
    match domain {
        None => {
            if is(x, Predicate::integer) != Some(true) || is(y, Predicate::integer) != Some(true) {
                return Ok(None);
            }
        }
        Some(d) => {
            if !matches!(d.head(), Head::Integers) {
                return Ok(None);
            }
        }
    }
    let difference: Basic = sub(&equation.args()[0], &equation.args()[1])?;
    let terms = crate::polys::polytools::Poly::new(&difference, &[x.clone(), y.clone()]).and_then(|p| p.terms());
    let terms = match terms {
        Ok(terms) => terms,
        Err(PolyError::Polys(..) | PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_)) => {
            return Ok(None)
        }
        Err(e) => return Err(e),
    };
    let mut values: Vec<((u32, u32), Rat)> = Vec::new();
    let mut scale: Int = Int::ONE;
    for (monomial, coefficient) in &terms {
        let Some(value) = coefficient.as_rational().filter(|_| monomial.iter().sum::<u32>() <= 2) else {
            return Ok(None);
        };
        scale = lcm(&scale, &denom(value));
        values.push(((monomial[0], monomial[1]), value.clone()));
    }
    let at = |i: u32, j: u32| -> Int {
        values
            .iter()
            .find(|(m, _)| *m == (i, j))
            .map_or(Int::ZERO, |(_, v)| numer(v) * (&scale / denom(v)))
    };
    let (a, b, c, d, e, f) = (at(2, 0), at(1, 1), at(0, 2), at(1, 0), at(0, 1), at(0, 0));
    let (two, four) = (Int::from(2), Int::from(4));
    // the discriminant in y, -p*x**2 + 2*q*x + r >= 0 with p > 0
    let p: Int = &four * &a * &c - &b * &b;
    if p <= Int::ZERO {
        return Ok(None);
    }
    let q: Int = &b * &e - &two * &c * &d;
    let r: Int = &e * &e - &four * &c * &f;
    let inside: Int = &q * &q + &p * &r;
    if inside < Int::ZERO {
        return Ok(Some(empty()));
    }
    let half: Int = isqrt(&inside) + Int::ONE;
    let low: Int = div_floor(&(&q - &half), &p);
    let high: Int = div_floor(&(&q + &half), &p) + Int::ONE;
    if &high - &low > Int::from(ELLIPSE_COLUMNS) {
        return Ok(None);
    }
    let mut points: Vec<Basic> = Vec::new();
    let mut u: Int = low;
    let divisor: Int = &two * &c;
    while u <= high {
        let discriminant: Int = &two * &q * &u + &r - &p * &u * &u;
        if discriminant >= Int::ZERO {
            let s: Int = isqrt(&discriminant);
            if &s * &s == discriminant {
                let middle: Int = -(&b * &u + &e);
                let mut numerators: Vec<Int> = vec![&middle - &s];
                if s != Int::ZERO {
                    numerators.push(&middle + &s);
                }
                for numerator in numerators {
                    if &numerator % &divisor == Int::ZERO {
                        points.push(Basic::new(
                            Head::Tuple,
                            vec![Basic::integer(u.clone()), Basic::integer(numerator / &divisor)],
                        ));
                    }
                }
            }
        }
        u += Int::ONE;
    }
    if points.is_empty() {
        return Ok(Some(empty()));
    }
    st::point_set(&points).map(Some)
}

/// The integer solutions of a homogeneous quadratic equation in three unknowns
/// with rational coefficients, `2*x**2 + y**2 = 2*z**2` (sympy/sympy#31275
/// V236, left as a condition), as a union of parametrised families `k*(X(p, q),
/// Y(p, q), Z(p, q))` over every integers `k, p, q`
/// ([`crate::solvers::conics::cone_families`]): `{(0, 0, 0)}` when it is the
/// only one. `None` for another problem (`_integer_points_of_cone`).
fn integer_points_of_cone(
    statements: &[Basic],
    unknowns: &[Basic],
    domain: Option<&Basic>,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    use crate::core::add::add;
    use crate::core::mul::mul;
    use crate::core::power::pow;
    use crate::numbers::{denom, lcm, numer};
    use crate::solvers::conics::{cone_families, BinaryForm, TernaryForm};
    let ([equation], [_, _, _]) = (statements, unknowns) else {
        return Ok(None);
    };
    if !assumptions.is_empty() || rel(equation) != Some(RelOp::Eq) {
        return Ok(None);
    }
    if !equation.free_symbols().iter().all(|s| unknowns.contains(s)) {
        return Ok(None);
    }
    match domain {
        None => {
            if unknowns.iter().any(|u| is(u, Predicate::integer) != Some(true)) {
                return Ok(None);
            }
        }
        Some(d) => {
            if !matches!(d.head(), Head::Integers) {
                return Ok(None);
            }
        }
    }
    let difference: Basic = sub(&equation.args()[0], &equation.args()[1])?;
    let terms = match crate::polys::polytools::Poly::new(&difference, unknowns).and_then(|p| p.terms()) {
        Ok(terms) => terms,
        Err(PolyError::Polys(..) | PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_)) => {
            return Ok(None)
        }
        Err(e) => return Err(e),
    };
    let mut values: Vec<(Vec<u32>, Rat)> = Vec::new();
    let mut scale: Int = Int::ONE;
    for (monomial, coefficient) in &terms {
        let Some(value) = coefficient.as_rational().filter(|_| monomial.iter().sum::<u32>() == 2) else {
            return Ok(None);
        };
        scale = lcm(&scale, &denom(value));
        values.push((monomial.to_vec(), value.clone()));
    }
    if values.is_empty() {
        return Ok(None);
    }
    let monomials: [[u32; 3]; 6] = [[2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1]];
    let form: TernaryForm = monomials.map(|m| {
        values
            .iter()
            .find(|(monomial, _)| *monomial == m)
            .map_or(Int::ZERO, |(_, v)| numer(v) * (&scale / denom(v)))
    });
    let Some(families) = cone_families(&form) else {
        return Ok(None);
    };
    if families.is_empty() {
        return st::point_set(&[tuple(&[int(0), int(0), int(0)])]).map(Some);
    }
    let taken: Vec<String> = unknowns.iter().map(symbol_name).collect();
    let names: [&str; 3] = if taken.iter().any(|n| ["k", "p", "q"].contains(&n.as_str())) {
        ["t0", "t1", "t2"]
    } else {
        ["k", "p", "q"]
    };
    let [k, p, q] = names.map(|name| crate::core::symbol::Symbol::new(name, &[(Predicate::integer, true)]).0);
    let written = |g: &BinaryForm| -> R {
        add(&[
            mul(&[Basic::integer(g[0].clone()), pow(&p, &int(2))?])?,
            mul(&[Basic::integer(g[1].clone()), p.clone(), q.clone()])?,
            mul(&[Basic::integer(g[2].clone()), pow(&q, &int(2))?])?,
        ])
    };
    let parameters: Basic = tuple(&[k.clone(), p.clone(), q.clone()]);
    let integers = || Basic::atom(Head::Integers);
    let mut images: Vec<Basic> = Vec::new();
    for family in &families {
        let point: Vec<Basic> = family
            .iter()
            .map(|g| mul(&[k.clone(), written(g)?]))
            .collect::<PolyResult<_>>()?;
        images.push(crate::sets::fancysets::image_set(
            &parameters,
            &tuple(&point),
            &[integers(), integers(), integers()],
        )?);
    }
    st::union(&images).map(Some)
}

/// The solutions of a system of polynomial equations and inequalities with rational
/// coefficients in two unknowns or more which are integers (by the domain `Integers`,
/// `Naturals` or `Naturals0`, or by their flags and the assumptions), by
/// [`crate::solvers::diophantine_systems::diophantine_system`]: the points as a finite
/// set, the families as images of the integers, those on which the inequalities are not
/// resolved under them (a `ConditionSet`); linear equations with parameters in the
/// right-hand sides by cases on the parameters
/// ([`crate::solvers::diophantine_systems::linear_system_cases`]). `None` for another
/// problem, one which is not solved, or linear equations alone without parameters
/// ([`integer_linear_system`]) (`_diophantine_set`).
fn diophantine_set(
    statements: &[Basic],
    unknowns: &[Basic],
    domain: Option<&Basic>,
    facts: &Facts,
) -> PolyResult<Option<Basic>> {
    // task DD: the integer and natural domains of the systems which diophantine_systems solves
    use crate::solvers::diophantine_systems as ds;
    use crate::timeout::attempt_within;
    if unknowns.len() < 2 {
        return Ok(None);
    }
    match domain {
        None => {
            if !unknowns.iter().all(|u| facts.integer.contains(u)) {
                return Ok(None);
            }
        }
        Some(d) => {
            if !matches!(d.head(), Head::Integers | Head::Naturals | Head::Naturals0) {
                return Ok(None);
            }
        }
    }
    let mut constraints: Vec<Basic> = Vec::new();
    for c in &facts.conjuncts {
        let free: BTreeSet<Basic> = c.free_symbols();
        if !unknowns.iter().any(|u| free.contains(u)) {
            continue;
        }
        if matches!(c.head(), Head::Contains) && unknowns.contains(&c.args()[0]) {
            let element: &Basic = &c.args()[0];
            match c.args()[1].head() {
                Head::Naturals => constraints.push(crate::core::relational::ge(element, &int(1))?),
                Head::Naturals0 => constraints.push(crate::core::relational::ge(element, &int(0))?),
                Head::Integers => {}
                _ => return Ok(None),
            }
        } else if rel(c).is_some() && free.iter().all(|s| unknowns.contains(s)) {
            constraints.push(c.clone());
        } else {
            return Ok(None);
        }
    }
    let mut items: Vec<Basic> = Vec::new();
    for s in statements {
        items.extend(conjuncts(&normalize(s)?));
    }
    if !items.iter().all(|c| rel(c).is_some()) {
        return Ok(None);
    }
    let has_parameters: bool = items
        .iter()
        .any(|c| c.free_symbols().iter().any(|s| !unknowns.contains(s)));
    let mut linear: bool = true;
    for c in &items {
        linear = linear && rel(c) == Some(RelOp::Eq) && is_linear_in(&sub(&c.args()[0], &c.args()[1])?, unknowns)?;
    }
    // what the Diophantine methods may take before the other paths of solve (_half_timeout)
    let half: Option<f64> = timeout().map(|t| t / 2.0);
    if has_parameters {
        if !constraints.is_empty() || !linear {
            return Ok(None);
        }
        let known: Vec<Basic> = sorted_symbols(&facts.integer.iter().cloned().collect());
        let Some(found) = attempt_within(half, || ds::linear_system_cases(&items, unknowns, &known))? else {
            return Ok(None);
        };
        // (the conditions say that the parameters known to be integers are integers: dropped)
        let is_known = |c: &Basic| {
            matches!(c.head(), Head::Contains)
                && known.contains(&c.args()[0])
                && matches!(c.args()[1].head(), Head::Integers)
        };
        // (a family which is not exact: its points at which the unknowns are integers)
        let memberships: Vec<Basic> = unknowns
            .iter()
            .map(|u| st::contains_node(u, &Basic::atom(Head::Integers)))
            .collect();
        let integral: Basic = and_(&memberships);
        let mut cases: Vec<Basic> = Vec::new();
        for (condition, families) in found {
            let kept: Vec<Basic> = conjuncts(&condition).into_iter().filter(|c| !is_known(c)).collect();
            cases.push(condition_set(
                &tuple(unknowns),
                &and_(&kept),
                &ds::families_as_set(&families, unknowns, &integral)?,
            )?);
        }
        return st::union(&cases).map(Some);
    }
    if linear && constraints.is_empty() {
        return Ok(None);
    }
    let mut system: Vec<Basic> = items;
    system.extend(constraints);
    let Some(solved) = attempt_within(half, || ds::diophantine_system(&system, Some(unknowns)))? else {
        return Ok(None);
    };
    if solved.iter().any(|f| !f.exact && f.values == f.parameters) {
        // (inequalities alone on all the unknowns: the cylindrical description says more)
        return Ok(None);
    }
    ds::families_as_set(&solved, unknowns, &ds::statements_condition(&system, unknowns)?).map(Some)
}

/// Whether `e` is a polynomial of degree at most one in the unknowns (`_linear_in`).
fn is_linear_in(e: &Basic, unknowns: &[Basic]) -> PolyResult<bool> {
    match crate::polys::polytools::Poly::new(e, unknowns) {
        Ok(poly) => Ok(poly.total_degree() <= 1),
        Err(PolyError::Polys(..) | PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_)) => {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

/// The conjunctions to solve one by one for the domain rule
/// ([`pieces_by_domain_rule`]), for statements over the reals: a domain in the
/// reals (the parameters are then real numbers too), real unknowns, or an
/// inequality in an unknown; `None` otherwise, or when the statements are read
/// the same way by both rules (`_pieces_by_domain_rule`).
fn by_domain_rule(
    statements: &[Basic],
    unknowns: &[Basic],
    facts: &Facts,
    domain: Option<&Basic>,
    rule: Option<DomainRule>,
) -> PolyResult<Option<Vec<Basic>>> {
    if rule.is_none() {
        return Ok(None);
    }
    let formula: Basic = and_(statements);
    let symbols: BTreeSet<Basic> = formula.free_symbols();
    // (a single relation when terms with conditions of definition cancelled in its difference, or a side is infinite:
    // 1/x < 1 + 1/x was all the real numbers, tan(x) < oo too, sympy/sympy#32063 IT2)
    let own: BTreeSet<Basic> = unknowns.iter().cloned().collect();
    if symbols.is_empty()
        || !matches!(
            formula.head(),
            Head::And
                | Head::Or
                | Head::Not
                | Head::Xor
                | Head::Implies
                | Head::Equivalent
                | Head::Ite
                | Head::Relational(RelOp::Ne)
        ) && lost_conditions(&formula, &own)?.is_empty()
    {
        return Ok(None);
    }
    let mut real: BTreeSet<Basic> = unknowns.iter().chain(facts.real.iter()).cloned().collect();
    if let Some(domain) = domain {
        if st::is_subset(domain, &reals())? != Some(true) {
            return Ok(None);
        }
        real.extend(symbols.iter().cloned());
    } else if !unknowns.iter().all(|u| facts.real.contains(u)) {
        let inequalities: Vec<Basic> = formula.atoms(Some(&|n: &Basic| {
            matches!(
                n.head(),
                Head::Relational(RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge)
            )
        }));
        if !inequalities.iter().any(|a| unknowns.iter().any(|u| a.has(u))) {
            return Ok(None);
        }
    }
    real.extend(
        symbols
            .iter()
            .filter(|s| is(s, Predicate::extended_real) == Some(true))
            .cloned(),
    );
    pieces_by_domain_rule(&formula, rule, &real)
}

/// The statements as one formula in normal form, a formula between numbers
/// as its truth value (`Eq(0, 0)` for `Eq(0*n, 0)`) (`_conjunction`).
fn conjunction(statements: &[Basic]) -> R {
    let formula: Basic = normalize(&and_(statements))?;
    if formula.free_symbols().is_empty() {
        return crate::core::function::doit(&formula);
    }
    Ok(formula)
}

/// Whether the set is one of the sets of numbers a membership of the unknown
/// in which is applied to the real solutions of an inequality
/// (`_SETS_OF_NUMBERS`).
fn is_set_of_numbers(s: &Basic) -> bool {
    matches!(
        s.head(),
        Head::Integers | Head::Naturals | Head::Naturals0 | Head::Rationals
    )
}

/// Whether the equation is `k*x**n + c = 0` with `n >= 3` and a parameter
/// (`_is_higher_binomial`).
fn is_higher_binomial(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    let difference: Basic = sub(&formula.args()[0], &formula.args()[1])?;
    let Some(cs) = crate::solvers::transcendental::coefficients(&difference, x)? else {
        return Ok(false);
    };
    Ok(formula.free_symbols().len() > 1
        && cs.iter().any(|(k, _)| *k >= 3)
        && cs.iter().filter(|(k, _)| *k != 0).count() == 1)
}

/// Whether a statement is the membership of one of the symbols in a set of
/// numbers (`Integers`, ...) (`_is_membership`).
fn is_membership(c: &Basic, symbols: &[Basic]) -> bool {
    matches!(c.head(), Head::Contains) && symbols.contains(&c.args()[0]) && is_set_of_numbers(&c.args()[1])
}

/// What the flags of a real unknown say of a symbol which has none: the
/// signs (inequalities with zero), the sets of numbers it is in, and the
/// other statements (`Contains(x/2, Integers)`, `Q.prime(x)`).
#[derive(Clone, Debug, Default)]
struct StatedFlags {
    signs: Vec<Basic>,
    sets: Vec<Basic>,
    others: Vec<Basic>,
}

/// What the flags of a real unknown say of the symbol `unknown`; `None` when
/// a flag is no statement (`_statements_of_flags`).
fn statements_of_flags(given: &[(String, bool)], unknown: &Basic) -> PolyResult<Option<StatedFlags>> {
    let number: Basic = crate::core::symbol::Dummy::new(&symbol_name(unknown), &[(Predicate::real, true)]).0;
    let rule: HashMap<Basic, Basic> = [(number.clone(), unknown.clone())].into_iter().collect();
    let mut stated: StatedFlags = StatedFlags::default();
    for (name, value) in given {
        let Some(statement) = flag_statement(&number, name, *value)? else {
            return Ok(None);
        };
        for c in conjuncts(&xreplace_evaluated(&statement, &rule)?) {
            if is_true(&c) {
                continue;
            }
            if is_ordering(&c) || rel(&c) == Some(RelOp::Ne) {
                stated.signs.push(c);
            } else if matches!(c.head(), Head::Contains) && c.args()[0] == *unknown && st::is_set(&c.args()[1]) {
                stated.sets.push(c.args()[1].clone());
            } else {
                stated.others.push(c);
            }
        }
    }
    Ok(Some(stated))
}

/// The independent flags of an unknown but those which say that it is real.
fn flags_of_a_real_unknown(x: &Basic) -> Vec<(String, bool)> {
    independent_flags(x)
        .into_iter()
        .filter(|(name, _)| name != "real" && name != "extended_real")
        .collect()
}

/// The unknowns of a system which are integers, rational numbers, positive,
/// ... by their flags, by a statement or by the domain (`_Numbers`).
///
/// A relation forgets a flag: `p > 0` is true of a positive symbol, and the
/// solutions of `p + q < 1` for positive `p` and `q` were `q < 1 - p` over
/// all the real numbers, those of `m + n < 4` for integers all the real
/// points. The relations are written on `names`, symbols without the flags,
/// with the signs which the flags state, and the solutions are met with the
/// sets of numbers. `known` is `false` when a flag is no statement on a real
/// number.
struct Numbers {
    names: Vec<Basic>,
    known: bool,
    /// The statements of the flags which are neither signs nor memberships.
    others: Vec<Basic>,
    /// The memberships said by statements and by the domain.
    stated: Vec<Basic>,
    /// The set of numbers of each unknown.
    sets: Vec<Basic>,
    /// The conditions and the signs, without the memberships in the sets of
    /// numbers.
    relations: Basic,
    /// All that is known of the unknowns.
    condition: Basic,
}

impl Numbers {
    fn new(symbols: &[Basic], conditions: &[Basic], facts: &Facts) -> PolyResult<Numbers> {
        let mut present: BTreeSet<Basic> = symbols.iter().cloned().collect();
        for c in conditions {
            present.extend(c.free_symbols());
        }
        let plain = |name: &str| crate::core::symbol::Symbol::new(name, &[]).0;
        let mut names: Vec<Basic> = Vec::new();
        let mut known: bool = true;
        let mut others: Vec<Basic> = Vec::new();
        let mut stated: Vec<Basic> = Vec::new();
        let mut sets: Vec<Basic> = Vec::new();
        let mut signs: Vec<Basic> = Vec::new();
        let mut memberships: Vec<Basic> = Vec::new();
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for x in symbols {
            let given: Vec<(String, bool)> = if is(x, Predicate::real) == Some(true) {
                flags_of_a_real_unknown(x)
            } else {
                Vec::new()
            };
            let mut name: Basic = if given.is_empty() {
                x.clone()
            } else {
                plain(&symbol_name(x))
            };
            while present.iter().any(|s| s != x && symbol_name(s) == symbol_name(&name)) || names.contains(&name) {
                // (the decomposition takes two symbols of one name for one: m + n < m' for an integer m and
                // a parameter m' was n < 0)
                name = plain(&format!("{}_", symbol_name(&name)));
            }
            if name != *x {
                rule.insert(x.clone(), name.clone());
            }
            let found: StatedFlags = match statements_of_flags(&given, &name)? {
                Some(found) => found,
                None => {
                    known = false;
                    StatedFlags::default()
                }
            };
            signs.extend(found.signs);
            others.extend(found.others);
            let met = |region: &Basic, s: &Basic| -> R {
                if matches!(region.head(), Head::Reals) {
                    Ok(s.clone())
                } else {
                    intersect(&[region.clone(), s.clone()])
                }
            };
            let mut region: Basic = reals();
            for s in &found.sets {
                region = met(&region, s)?;
            }
            for c in &facts.conjuncts {
                if !is_membership(c, std::slice::from_ref(x)) {
                    continue;
                }
                let member_of: &Basic = &c.args()[1];
                stated.push(st::contains_node(&name, member_of));
                region = met(&region, member_of)?;
                match member_of.head() {
                    Head::Naturals => signs.push(crate::core::relational::gt(&name, &int(0))?),
                    Head::Naturals0 => signs.push(crate::core::relational::ge(&name, &int(0))?),
                    _ => {}
                }
            }
            if !matches!(region.head(), Head::Reals) {
                memberships.push(st::contains_node(&name, &region));
            }
            names.push(name);
            sets.push(region);
        }
        let mut parts: Vec<Basic> = Vec::new();
        for c in conditions {
            if informative(c) && !is_membership(c, symbols) {
                parts.push(if rule.is_empty() {
                    c.clone()
                } else {
                    xreplace_evaluated(c, &rule)?
                });
            }
        }
        parts.extend(signs);
        let relations: Basic = and_(&parts);
        let mut all: Vec<Basic> = vec![relations.clone()];
        all.extend(memberships);
        all.extend(others.iter().cloned());
        Ok(Numbers {
            names,
            known,
            others,
            stated,
            sets,
            relations,
            condition: and_(&all),
        })
    }

    /// The solutions of the `relations` over the reals at which the unknowns
    /// are in their sets of numbers. The flags are asked of the isolated
    /// points afterwards ([`respecting_flags`]) (`met_with`).
    fn met_with(&self, solutions: &Basic) -> R {
        let with = |first: &Basic, more: &[Basic]| -> Basic {
            let mut parts: Vec<Basic> = vec![first.clone()];
            parts.extend(more.iter().cloned());
            and_(&parts)
        };
        match solutions.head() {
            Head::Union => {
                let parts: Vec<Basic> = solutions
                    .args()
                    .iter()
                    .map(|part| self.met_with(part))
                    .collect::<PolyResult<_>>()?;
                st::union(&parts)
            }
            Head::PointSet => condition_set(&tuple(&self.names), &and_(&self.stated), solutions),
            Head::ConditionSet => {
                let (sym, condition, base) = (&solutions.args()[0], &solutions.args()[1], &solutions.args()[2]);
                if matches!(base.head(), Head::PointSet) {
                    return condition_set(sym, &with(condition, &self.stated), base);
                }
                condition_set(sym, &with(condition, &self.others), &st::product_set(&self.sets)?)
            }
            Head::EmptySet => Ok(solutions.clone()),
            // the whole space
            _ => condition_set(&tuple(&self.names), &and_(&self.others), &st::product_set(&self.sets)?),
        }
    }
}

/// The solutions of a formula with an inequality or an inequation in an
/// unknown which is an integer, a rational number, positive, ... by its
/// flags, by a statement or by the domain: the solutions over the reals,
/// under the signs which the flags state, met with the set of numbers
/// (`Intersection(Integers, Interval.open(r, oo))` for `n > r`), each
/// interval and each case of the parameters apart. The flags which are no
/// such set (even, prime, irrational) are the condition of a condition set,
/// whose bound symbol has none. `None` for another formula, or an unknown of
/// which nothing of the kind is known.
///
/// The flags were not read here: `solve(n**2 < 9, n)` was `Interval.open(-3,
/// 3)` for an integer `n`, `solve(p > r, p)` was `Interval.open(r, oo)` for a
/// positive `p` (with negative numbers for a negative `r`), and `solve(p**2 >
/// r, p)` was a `TypeError`; with `domain=Integers` an inequality with a
/// parameter was left as it was (`_inequality_in_a_set_of_numbers`).
fn inequality_in_a_set_of_numbers(formula: &Basic, x: &Basic, facts: &Facts, cases: bool) -> PolyResult<Option<Basic>> {
    if !facts.real.contains(x) && is(x, Predicate::real) != Some(true) {
        return Ok(None);
    }
    let equation: bool = rel(formula) == Some(RelOp::Eq);
    let higher_binomial: bool = equation && is_higher_binomial(formula, x)?;
    // (so are the integer roots of an equation of which the real roots are solved by cases: those of a*x**3
    // + a*x + a came under Cardano's formulas, after 25 s)
    // (and those of a binomial: x**3 = 2*a had the three complex cube roots, each under the condition that
    // it is an integer, which was not decided at a = -4)
    let by_cases: bool =
        cases || (equation && (higher_binomial || !by_simple_roots(&sub(&formula.args()[0], &formula.args()[1])?, x)?));
    if !is_true(formula)
        && !by_cases
        && !formula
            .preorder()
            .iter()
            .any(|atom| (is_ordering(atom) || rel(atom) == Some(RelOp::Ne)) && atom.free_symbols().contains(x))
    {
        return Ok(None);
    }
    let memberships: Vec<Basic> = facts
        .conjuncts
        .iter()
        .filter(|c| is_membership(c, std::slice::from_ref(x)))
        .cloned()
        .collect();
    let given: Vec<(String, bool)> = if is(x, Predicate::real) != Some(false) {
        flags_of_a_real_unknown(x)
    } else {
        Vec::new()
    };
    if memberships.is_empty() && given.is_empty() {
        return Ok(None);
    }
    let unknown: Basic = crate::core::symbol::Dummy::new(&symbol_name(x), &[]).0;
    let Some(stated) = statements_of_flags(&given, &unknown)? else {
        return Ok(None);
    };
    let mut sets: Vec<Basic> = Vec::new();
    for s in memberships.iter().map(|c| c.args()[1].clone()).chain(stated.sets) {
        if !sets.contains(&s) {
            sets.push(s);
        }
    }
    let rule: HashMap<Basic, Basic> = [(x.clone(), unknown.clone())].into_iter().collect();
    // (the membership in the reals is the domain of what follows: at the stand-in it is (-oo < x) & (x < oo),
    // which the decomposition refused)
    let in_the_reals: Basic = st::contains_node(x, &reals());
    let mut statements: Vec<Basic> = Vec::new();
    for c in &facts.conjuncts {
        if !memberships.contains(c) && *c != in_the_reals {
            statements.push(xreplace_evaluated(c, &rule)?);
        }
    }
    let of_unknown: Basic = xreplace_evaluated(formula, &rule)?;
    let mut with_signs: Vec<Basic> = statements.clone();
    with_signs.extend(stated.signs);
    let real: Basic = if equation && !cases && !higher_binomial {
        // (where the decomposition takes too long Cardano's formulas stay, asked to be integers: asking first
        // where they are real took more than 200 s for b**2*x**3 - b + x**2 + x*(1 - a))
        let on_unknown: Vec<Basic> = with_signs
            .iter()
            .filter(|c| c.free_symbols().contains(&unknown))
            .cloned()
            .collect();
        let on_parameters: Vec<Basic> = statements
            .iter()
            .filter(|c| !c.free_symbols().contains(&unknown))
            .cloned()
            .collect();
        let mut symbols: BTreeSet<Basic> = of_unknown.free_symbols();
        for c in &on_unknown {
            symbols.extend(c.free_symbols());
        }
        let known: Facts = facts_of(
            &[and_(&on_parameters)],
            Some(&reals()),
            &symbols.into_iter().collect::<Vec<Basic>>(),
        )?;
        match by_decomposition(&of_unknown, &and_(&on_unknown), &unknown, &known)? {
            None => return Ok(None),
            Some(decomposed) => decomposed,
        }
    } else {
        solve_by_rule(
            &[of_unknown],
            Some(std::slice::from_ref(&unknown)),
            &with_signs,
            Some(&reals()),
            cases,
            None,
        )?
    };
    let found: Basic = met_with(&real, &unknown, &sets, &and_(&stated.others), facts)?;
    // (the bound symbol of a condition on the unknown has no flags: Contains(n/2, Integers) is true of an
    // even n)
    let bound: Basic = if given.is_empty() {
        x.clone()
    } else {
        crate::core::symbol::Symbol::new(&symbol_name(x), &[]).0
    };
    Ok(Some(with_bound_symbol(&found, &unknown, x, &bound)?))
}

/// The solutions which are in each of the `sets` of numbers and satisfy the
/// `condition` on them, part by part, the candidates of the finite sets by
/// [`filter_finite`] (the flags are asked of them afterwards,
/// [`respecting_flags`]) (`_met_with`).
fn met_with(solutions: &Basic, x: &Basic, sets: &[Basic], condition: &Basic, facts: &Facts) -> R {
    match solutions.head() {
        Head::EmptySet => return Ok(solutions.clone()),
        Head::Union => {
            let parts: Vec<Basic> = solutions
                .args()
                .iter()
                .map(|part| met_with(part, x, sets, condition, facts))
                .collect::<PolyResult<_>>()?;
            return st::union(&parts);
        }
        Head::ConditionSet if solutions.args()[0] == *x => {
            let outer: &Basic = &solutions.args()[1];
            let inner: Basic = met_with(&solutions.args()[2], x, sets, condition, facts)?;
            if outer.free_symbols().contains(x) {
                return condition_set(x, outer, &inner);
            }
            return under_condition(x, outer, &inner);
        }
        Head::FiniteSet => {
            let mut memberships: Vec<Basic> = Vec::new();
            for s in sets {
                let naturals: bool = matches!(s.head(), Head::Naturals | Head::Naturals0);
                memberships.push(st::contains_node(x, &if naturals { integers() } else { s.clone() }));
                match s.head() {
                    Head::Naturals => memberships.push(crate::core::relational::gt(x, &int(0))?),
                    Head::Naturals0 => memberships.push(crate::core::relational::ge(x, &int(0))?),
                    _ => {}
                }
            }
            if memberships.is_empty() {
                return Ok(solutions.clone());
            }
            return filter_finite(solutions.args(), x, &and_(&memberships), facts, &true_(), false);
        }
        _ => {}
    }
    let mut met: Basic = solutions.clone();
    for s in sets {
        if matches!(met.head(), Head::Interval) {
            let (start, end, _, _) = st::interval_parts(&met);
            let infinite = |v: &Basic| is(v, Predicate::infinite) == Some(true);
            if infinite(&start) && infinite(&end) {
                met = reals();
            }
        }
        if !matches!(s.head(), Head::Rationals)
            && matches!(met.head(), Head::Interval | Head::Reals)
            && without_integers(&met)?
        {
            return Ok(empty());
        }
        met = if matches!(met.head(), Head::Reals) {
            s.clone()
        } else {
            intersect(&[met, s.clone()])?
        };
    }
    condition_set(x, condition, &met)
}

/// Whether no integer is in an interval between two numbers which is known
/// to be short (`_without_integers`).
fn without_integers(region: &Basic) -> PolyResult<bool> {
    let (start, end, _, _) = st::interval_parts(region);
    if !start.free_symbols().is_empty() || !end.free_symbols().is_empty() {
        return Ok(false);
    }
    let Some((low, high)) = integer_bounds(&start, &end) else {
        return Ok(false);
    };
    if high - low > 4 {
        return Ok(false);
    }
    for n in low..=high {
        if membership_truth(&int(n), region)? != Some(false) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The set with the unknown `x` in the place of its stand-in, and `plain` in
/// the condition sets whose condition has the unknown
/// (`_with_bound_symbol`).
fn with_bound_symbol(solutions: &Basic, stand_in: &Basic, x: &Basic, plain: &Basic) -> R {
    if matches!(solutions.head(), Head::Union) {
        let parts: Vec<Basic> = solutions
            .args()
            .iter()
            .map(|part| with_bound_symbol(part, stand_in, x, plain))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    let rule = |symbol: &Basic| -> HashMap<Basic, Basic> { [(stand_in.clone(), symbol.clone())].into_iter().collect() };
    if matches!(solutions.head(), Head::ConditionSet) && solutions.args()[0] == *stand_in {
        let condition: &Basic = &solutions.args()[1];
        let inner: Basic = with_bound_symbol(&solutions.args()[2], stand_in, x, plain)?;
        let symbol: &Basic = if condition.free_symbols().contains(stand_in) {
            plain
        } else {
            x
        };
        if is_false(&st::contains(&inner, symbol)?) {
            // (no element has the flags of the unknown)
            return Ok(empty());
        }
        return condition_set(symbol, &xreplace_evaluated(condition, &rule(symbol))?, &inner);
    }
    if solutions.has(stand_in) {
        return xreplace_evaluated(solutions, &rule(x));
    }
    Ok(solutions.clone())
}

/// The assumptions with more statements (`_with_statements`).
fn with_statements(assumptions: &[Basic], statements: &[Basic]) -> Vec<Basic> {
    assumptions.iter().chain(statements).cloned().collect()
}

/// The members of a conjunction which are relations free of the unknown,
/// and the rest of it: the first are a condition on the parameters under
/// which the rest is solved (`solve(Eq(r, 0) & (x**2 < s), x,
/// domain=Reals)` was `ConditionSet(x, Eq(r, 0) & (x**2 < s), Reals)`).
/// `None` for another formula (`_conditions_on_the_parameters`).
fn conditions_on_the_parameters(formula: &Basic, x: &Basic) -> Option<(Basic, Basic)> {
    if !matches!(formula.head(), Head::And) {
        return None;
    }
    let (free, rest): (Vec<Basic>, Vec<Basic>) = formula
        .args()
        .iter()
        .cloned()
        .partition(|c| rel(c).is_some() && !c.free_symbols().contains(x));
    if free.is_empty() || rest.is_empty() {
        return None;
    }
    Some((and_(&free), and_(&rest)))
}

/// The equations and the inequalities of a conjunction of both in a real
/// unknown, with a parameter: the equations are solved with the
/// inequalities for statements on the unknown, which gives each solution
/// under the condition on the parameters at which it satisfies them.
/// `solve(Eq(x**2, 4) & (x > r), x, domain=Reals)` was `Intersection({-2,
/// 2}, Interval.open(r, oo))` and is `{-2}` under `r < -2` beside `{2}`
/// under `r < 2`. `None` for another formula
/// (`_equations_under_inequalities`).
fn equations_under_inequalities(
    formula: &Basic,
    x: &Basic,
    facts: &Facts,
    domain: Option<&Basic>,
) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    if !matches!(formula.head(), Head::And) || !is_reals(&domain_set(facts, std::slice::from_ref(x), domain)?) {
        return Ok(None);
    }
    if formula.free_symbols().iter().all(|s| s == x) {
        return Ok(None);
    }
    let in_x = |c: &Basic| c.free_symbols().contains(x);
    let (inequalities, rest): (Vec<Basic>, Vec<Basic>) = formula
        .args()
        .iter()
        .cloned()
        .partition(|c| matches!(rel(c), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le)) && in_x(c));
    if inequalities.is_empty() || !rest.iter().any(|c| rel(c) == Some(RelOp::Eq) && in_x(c)) {
        return Ok(None);
    }
    Ok(Some((and_(&rest), inequalities)))
}

/// The largest number of disjuncts of a formula which is solved disjunct
/// by disjunct (`_MAX_DISJUNCTS`).
const MAX_DISJUNCTS: usize = 16;

/// The solutions of a formula with a disjunction in which some
/// alternatives only make the unknown real (an inequality in it), where no
/// domain is given: the union of the solutions of the alternatives of its
/// disjunctive normal form, each over the reals where it has an inequality
/// in the unknown and over the complex numbers otherwise. `solve((x > 1) |
/// Eq(x, 0), x)` was `Union(ConditionSet(x, x > 1, Complexes), {0})` and is
/// `Union(Interval.open(1, oo), {0})`; `solve((x > 1) | Eq(x, I), x)` was
/// an error (the union asked the condition `x > 1` at `I`) and is the ray
/// beside `{I}`. `None` for a formula without such a disjunction, or for an
/// unknown which the facts make real (`_by_disjuncts`).
fn by_disjuncts(formula: &Basic, x: &Basic, facts: &Facts, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    let nodes: Vec<Basic> = formula.preorder();
    let makes_real = |atom: &Basic| {
        matches!(rel(atom), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le))
            && crate::assumptions::facts::real_variables(atom).contains(x)
    };
    if facts.real.contains(x) || !nodes.iter().any(makes_real) || !nodes.iter().any(|n| matches!(n.head(), Head::Or)) {
        return Ok(None);
    }
    let alternatives: Basic = crate::logic::boolalg::to_dnf(formula, false, false)?;
    if !matches!(alternatives.head(), Head::Or) || alternatives.args().len() > MAX_DISJUNCTS {
        return Ok(None);
    }
    let parts: Vec<Basic> = alternatives
        .args()
        .iter()
        .map(|alternative| {
            solve_by_rule(
                std::slice::from_ref(alternative),
                Some(std::slice::from_ref(x)),
                assumptions,
                None,
                false,
                None,
            )
        })
        .collect::<PolyResult<_>>()?;
    Ok(Some(st::union(&parts)?))
}

/// The parts of a union, the set itself otherwise (`Union.sets`).
fn union_parts(s: &Basic) -> Vec<Basic> {
    if matches!(s.head(), Head::Union) {
        s.args().to_vec()
    } else {
        vec![s.clone()]
    }
}

/// `Im(p)`, the node.
fn im_node(p: &Basic) -> Basic {
    Basic::new(Head::Function(Function::Im), vec![p.clone()])
}

/// `Re(p)`, the node.
fn re_node(p: &Basic) -> Basic {
    Basic::new(Head::Function(Function::Re), vec![p.clone()])
}

/// Whether a formula holds at real values of `x` only: an inequality in
/// which `x` is met outside `re`, `im`, `Abs`, `arg` and `conjugate` (an
/// inequality is a statement between real numbers), a conjunction with
/// such a member, a disjunction of such members (`_makes_real`).
fn makes_real(formula: &Basic, x: &Basic) -> bool {
    match formula.head() {
        Head::Relational(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le) => {
            crate::assumptions::facts::real_variables(formula).contains(x)
        }
        Head::And => formula.args().iter().any(|c| is_boolean(c) && makes_real(c, x)),
        Head::Or => formula.args().iter().all(|c| is_boolean(c) && makes_real(c, x)),
        _ => false,
    }
}

/// The solutions of an inequality in an unknown for which no domain is
/// given: an inequality is a statement between real numbers, and its
/// solutions are real numbers, as for SymPy's `solve` (`(-1 < x) & (x <
/// 1)` for `x**2 - 1 < 0`). They are those which `domain=Reals` gives.
/// With parameters which are not known to be real, the cases of
/// `domain=Reals` are those of real parameters, and say so: each comes
/// under `Eq(im(a), 0)`, its inequalities written on `re(a)`. At the other
/// values of the parameters the inequality holds at the real `x` at which
/// its two sides differ by a real number ([`at_unreal_parameters`]).
/// `None` when the formula does not make the unknown real, or when the
/// unknown and the parameters are real by the facts already
/// (`_inequality_over_the_reals`).
fn inequality_over_the_reals(
    formula: &Basic,
    x: &Basic,
    facts: &Facts,
    statements: &[Basic],
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    if !makes_real(formula, x) {
        return Ok(None);
    }
    let mut free: BTreeSet<Basic> = formula.free_symbols();
    free.remove(x);
    let parameters: Vec<Basic> = sorted_symbols(&free);
    let unreal: Vec<Basic> = parameters
        .into_iter()
        .filter(|p| !facts.real.contains(p) && is(p, Predicate::real) != Some(true))
        .collect();
    if unreal.iter().any(|p| is(p, Predicate::real) == Some(false)) || (facts.real.contains(x) && unreal.is_empty()) {
        return Ok(None);
    }
    let real: Basic = solve_by_rule(
        statements,
        Some(std::slice::from_ref(x)),
        assumptions,
        Some(&reals()),
        false,
        None,
    )?;
    if unreal.is_empty() {
        return Ok(Some(real));
    }
    let mut pieces: Vec<Basic> = Vec::new();
    for member in union_parts(&real) {
        let mut part: Basic = member;
        if matches!(part.head(), Head::EmptySet) {
            continue;
        }
        let mut where_: Basic = true_();
        if matches!(part.head(), Head::ConditionSet) && part.args()[0] == *x {
            where_ = part.args()[1].clone();
            part = part.args()[2].clone();
        }
        pieces.push(condition_set(x, &for_real_parameters(&where_, &unreal)?, &part)?);
    }
    // the statements as they are: the normal form clears the denominators, which keeps the sign of a relation
    // between real numbers only (the bug: x/(x - a) + 1/2 < 0, cleared into (2*x - 2*a)*(3*x - a) < 0, had the
    // solution re(a)/2 at the values of a which are not real, where the left-hand side is not real)
    pieces.push(at_unreal_parameters(&and_(statements), x, facts, &unreal, assumptions)?);
    Ok(Some(st::union(&pieces)?))
}

/// A condition written for real parameters as a condition on parameters
/// which are not known to be real: with `Eq(im(a), 0)` for each (but
/// beside an equation `Eq(a, value)` with a real value), its inequalities
/// written on `re(a)` (`_for_real_parameters`).
fn for_real_parameters(condition: &Basic, unreal: &[Basic]) -> R {
    let on_parts: HashMap<Basic, Basic> = unreal.iter().map(|p| (p.clone(), re_node(p))).collect();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in condition.preorder() {
        if matches!(rel(&atom), Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le))
            && atom.free_symbols().iter().any(|s| unreal.contains(s))
            && !rule.contains_key(&atom)
        {
            let written: Basic = xreplace_evaluated(&atom, &on_parts)?;
            rule.insert(atom, written);
        }
    }
    let written: Basic = if rule.is_empty() {
        condition.clone()
    } else {
        xreplace_evaluated(condition, &rule)?
    };
    let pinned: Vec<Basic> = conjuncts(condition)
        .into_iter()
        .filter(|c| {
            rel(c) == Some(RelOp::Eq)
                && c.args()[0].is_symbol()
                && c.args()[1].free_symbols().is_empty()
                && is(&c.args()[1], Predicate::real) == Some(true)
        })
        .map(|c| c.args()[0].clone())
        .collect();
    let mut all: Vec<Basic> = Vec::new();
    for p in unreal {
        if !pinned.contains(p) {
            all.push(crate::core::relational::eq(&im_node(p), &int(0))?);
        }
    }
    all.push(written);
    Ok(and_(&all))
}

/// The real solutions of an inequality at the values of its parameters
/// which are not real numbers (see [`inequality_over_the_reals`]): for one
/// relation `A(x) + a*B(x) op 0` linear in one such parameter, with real
/// `A` and `B`, the solutions of `B(x) = 0` with `A(x) op 0`; for another
/// formula by the real and imaginary parts of the parameters
/// ([`with_complex_parameters`]), or a `ConditionSet` of the formula under
/// the statement that a parameter is not real (`_at_unreal_parameters`).
fn at_unreal_parameters(formula: &Basic, x: &Basic, facts: &Facts, unreal: &[Basic], assumptions: &[Basic]) -> R {
    let not_real: Basic = if unreal.len() == 1 {
        ne_node(&im_node(&unreal[0]), &int(0))
    } else {
        let mut parts: Vec<Basic> = Vec::new();
        for p in unreal {
            parts.push(crate::core::relational::eq(&im_node(p), &int(0))?);
        }
        Basic::new(Head::Not, vec![and_(&parts)])
    };
    if let (1, Some(op @ (RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le))) = (unreal.len(), rel(formula)) {
        let parameter: &Basic = &unreal[0];
        let difference: Basic = sub(&formula.args()[0], &formula.args()[1])?;
        if let Some(cs) = crate::solvers::transcendental::coefficients(&difference, parameter)? {
            if cs.iter().all(|(k, _)| *k == 0 || *k == 1) {
                let at = |k: i64| -> Basic {
                    cs.iter()
                        .find(|(d, _)| *d == k)
                        .map(|(_, c)| c.clone())
                        .unwrap_or_else(|| int(0))
                };
                let (free_part, factor) = (at(0), at(1));
                let mut others: BTreeSet<Basic> = formula.free_symbols();
                others.remove(parameter);
                let mut as_real: HashMap<Basic, Basic> = HashMap::new();
                for s in sorted_symbols(&others) {
                    if s == *x || facts.real.contains(&s) {
                        let stand_in: Basic =
                            crate::core::symbol::Dummy::new(&symbol_name(&s), &[(Predicate::real, true)]).0;
                        as_real.insert(s, stand_in);
                    }
                }
                let mut real: bool = true;
                for e in [&free_part, &factor] {
                    if is(&xreplace_evaluated(e, &as_real)?, Predicate::real) != Some(true) {
                        real = false;
                    }
                }
                if real {
                    // the imaginary part of the difference of the sides is im(a)*B(x)
                    let relation: Basic = crate::solvers::transcendental::relation(op, &free_part, &int(0))?;
                    let both: Basic = and_(&[crate::core::relational::eq(&factor, &int(0))?, relation]);
                    let inner: Basic = solve_by_rule(
                        &[both],
                        Some(std::slice::from_ref(x)),
                        assumptions,
                        Some(&reals()),
                        false,
                        None,
                    )?;
                    return joined(x, &not_real, &inner, facts);
                }
            }
        }
    }
    if !facts
        .conjuncts
        .iter()
        .any(|c| c.free_symbols().iter().any(|s| unreal.contains(s)))
    {
        let mut pieces: Vec<Basic> = Vec::new();
        for position in 0..unreal.len() {
            // (within the time limit, the formula itself otherwise: the cubic equation between the real and
            // imaginary parts for (x - a**2)*(x - 1)*(x - a**2 + 1) > 0 asked its conditions for minutes)
            let piece: Option<Basic> = crate::timeout::attempt_within(timeout(), || {
                with_complex_parameters(formula, x, facts, unreal, position, assumptions)
            })?
            .flatten();
            match piece {
                Some(piece) => pieces.push(piece),
                None => break,
            }
        }
        if pieces.len() == unreal.len() {
            return st::union(&pieces);
        }
    }
    let real_numbers: Basic = solve_by_rule(
        &[true_()],
        Some(std::slice::from_ref(x)),
        assumptions,
        Some(&reals()),
        false,
        None,
    )?;
    condition_set(x, &and_(&[not_real, formula.clone()]), &real_numbers)
}

/// Whether a real or imaginary part written on real symbols is a real
/// number wherever it is defined: no `re`, `im` or `I` left in it, and real,
/// or a rational function of its symbols, all real, whose values are real
/// away from the zeros of its denominator (the parts of `a/x` at `a = u +
/// I*v`, `u/x` and `v/x`, are not real at `x = 0`, where `a/x` is undefined
/// and a relation with it false) (`_part_real_where_defined`).
fn part_real_where_defined(part: &Basic) -> bool {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if has_parts(part) || part.has(&Basic::atom(Head::ImaginaryUnit)) {
        return false;
    }
    if is(part, Predicate::real) == Some(true) {
        return true;
    }
    let free: BTreeSet<Basic> = part.free_symbols();
    let symbols: Vec<Basic> = sorted_symbols(&free);
    symbols.len() == free.len()
        && symbols.iter().all(|s| is(s, Predicate::real) == Some(true))
        && polynomial_like(part, &symbols, PolynomialKind::Rational) == Some(true)
}

/// The real solutions of a formula at the values of its parameters at
/// which the parameter `unreal[position]` is not a real number and those
/// before it are (the cases exclude each other, and cover the values at
/// which one parameter is not real). The parameters which may not be real
/// are written `u + I*v` with real `u` and `v`: an inequality `d op 0`
/// between real numbers holds where `im(d) = 0` and `re(d) op 0`, an
/// equation where both parts vanish, and the formula in the real unknown
/// and the real parameters `u`, `v` is solved over the reals under `v != 0`
/// for the parameter of the case; the answer is written back on `re` and
/// `im` of the parameters. `b > a*x` with `im(a) != 0` holds at `x =
/// im(b)/im(a)` where `re(b) - re(a)*im(b)/im(a) > 0`, and at no `x` where
/// `a` is real and `b` is not. `None` when a side is not written on real
/// and imaginary parts so, or when the formula written so is not solved
/// (`_with_complex_parameters`).
fn with_complex_parameters(
    formula: &Basic,
    x: &Basic,
    facts: &Facts,
    unreal: &[Basic],
    position: usize,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    use crate::core::relational::eq;
    let real_dummy = |name: &str| crate::core::symbol::Dummy::new(name, &[(Predicate::real, true)]).0;
    let real_parts: Vec<Basic> = unreal
        .iter()
        .map(|p| real_dummy(&format!("re_{}", symbol_name(p))))
        .collect();
    // (of the parameters from `position` on; the imaginary part of the parameter of the case is not zero: the
    // squared modulus of a denominator x - a is then positive, and the parts of x/(x - a) + 1/2 are real numbers)
    let imaginary_parts: Vec<Basic> = unreal[position..]
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let name: String = format!("im_{}", symbol_name(p));
            if index == 0 {
                crate::core::symbol::Dummy::new(&name, &[(Predicate::real, true), (Predicate::nonzero, true)]).0
            } else {
                real_dummy(&name)
            }
        })
        .collect();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for (index, p) in unreal.iter().enumerate() {
        let written: Basic = if index < position {
            real_parts[index].clone()
        } else {
            let imaginary: Basic = crate::core::mul::mul(&[
                Basic::atom(Head::ImaginaryUnit),
                imaginary_parts[index - position].clone(),
            ])?;
            crate::core::add::add(&[real_parts[index].clone(), imaginary])?
        };
        rule.insert(p.clone(), written);
    }
    for symbol in sorted_symbols(&formula.free_symbols()) {
        if unreal.contains(&symbol) || is(&symbol, Predicate::real) == Some(true) {
            continue;
        }
        if symbol != *x && !facts.real.contains(&symbol) {
            return Ok(None);
        }
        let stand_in: Basic = real_dummy(&symbol_name(&symbol));
        rule.insert(symbol.clone(), stand_in.clone());
        back.insert(stand_in, symbol);
    }
    let mut written: HashMap<Basic, Basic> = HashMap::new();
    for atom in formula.preorder() {
        let Some(op) = rel(&atom) else {
            continue;
        };
        if written.contains_key(&atom) {
            continue;
        }
        let difference: Basic = crate::core::function::expand_default(&xreplace_evaluated(
            &sub(&atom.args()[0], &atom.args()[1])?,
            &rule,
        )?)?;
        let (re_part, im_part) = crate::functions::elementary::complexes::real_imag_parts(&difference)?;
        if !(part_real_where_defined(&re_part) && part_real_where_defined(&im_part)) {
            return Ok(None);
        }
        let (re_part, im_part) = (
            xreplace_evaluated(&re_part, &back)?,
            xreplace_evaluated(&im_part, &back)?,
        );
        let vanishing: Basic = eq(&im_part, &int(0))?;
        let statement: Basic = match op {
            RelOp::Eq => and_(&[eq(&re_part, &int(0))?, vanishing]),
            RelOp::Ne => crate::core::logic::not_(&and_(&[eq(&re_part, &int(0))?, vanishing])),
            _ => and_(&[
                vanishing,
                crate::solvers::transcendental::relation(op, &re_part, &int(0))?,
            ]),
        };
        written.insert(atom, statement);
    }
    let in_parts: Basic = xreplace_evaluated(formula, &written)?;
    let given: Vec<Basic> = with_statements(assumptions, &[ne_node(&imaginary_parts[0], &int(0))]);
    let inner: Basic = solve_by_rule(
        &[in_parts],
        Some(std::slice::from_ref(x)),
        &given,
        Some(&reals()),
        false,
        None,
    )?;
    let mut on_parameters: HashMap<Basic, Basic> = HashMap::new();
    for (index, p) in unreal.iter().enumerate() {
        if index < position {
            on_parameters.insert(real_parts[index].clone(), p.clone());
        } else {
            on_parameters.insert(real_parts[index].clone(), re_node(p));
            on_parameters.insert(imaginary_parts[index - position].clone(), im_node(p));
        }
    }
    let not_real: Basic = ne_node(&im_node(&unreal[position]), &int(0));
    let mut pieces: Vec<Basic> = Vec::new();
    for member in union_parts(&inner) {
        let mut part: Basic = member;
        if matches!(part.head(), Head::EmptySet) {
            continue;
        }
        let mut where_: Basic = true_();
        if matches!(part.head(), Head::ConditionSet) && part.args()[0] == *x {
            where_ = part.args()[1].clone();
            part = part.args()[2].clone();
        }
        if where_.free_symbols().contains(x) || part.preorder().iter().any(|n| matches!(n.head(), Head::ConditionSet)) {
            return Ok(None);
        }
        let where_: Basic = xreplace_evaluated(&where_, &on_parameters)?;
        let part: Basic = xreplace_evaluated(&part, &on_parameters)?;
        let condition: Basic = and_(&[not_real.clone(), for_real_parameters(&where_, &unreal[..position])?]);
        pieces.push(condition_set(x, &condition, &part)?);
    }
    Ok(Some(st::union(&pieces)?))
}

/// The parameter and its value where a coefficient vanishes, for a
/// coefficient which is linear in one parameter with numbers for
/// coefficients (`(a, 0)` for `2*a`, `(r, 1)` for `r - 1`); `None` for
/// another coefficient (`_pinned_parameter`).
fn pinned_parameter(leading: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let free: BTreeSet<Basic> = leading.free_symbols();
    let symbols: Vec<Basic> = free.iter().filter(|s| s.is_symbol()).cloned().collect();
    if symbols.len() != 1 || free.len() != 1 {
        return Ok(None);
    }
    let parameter: Basic = symbols[0].clone();
    let Some(cs) = crate::solvers::transcendental::coefficients(leading, &parameter)? else {
        return Ok(None);
    };
    if cs.iter().any(|(k, _)| *k != 0 && *k != 1) {
        return Ok(None);
    }
    let Some(slope) = cs.iter().find(|(k, _)| *k == 1).map(|(_, c)| c.clone()) else {
        return Ok(None);
    };
    let constant: Basic = cs
        .iter()
        .find(|(k, _)| *k == 0)
        .map(|(_, c)| c.clone())
        .unwrap_or_else(|| int(0));
    if !slope.free_symbols().is_empty()
        || !constant.free_symbols().is_empty()
        || is(&slope, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    let value: Basic = crate::core::mul::div(&crate::core::mul::neg(&constant)?, &slope)?;
    Ok(Some((parameter, value)))
}

/// The values of a parameter which the conditions of the solutions exclude,
/// `Ne(2*a, 0)` as `(a, 0)`: the conditions `Ne(c, 0)` for an expression `c`
/// linear in one parameter ([`pinned_parameter`]) (`_excluded_values`).
fn excluded_values(solutions: &Basic, x: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for part in union_parts(solutions) {
        if !matches!(part.head(), Head::ConditionSet)
            || part.args()[0] != *x
            || part.args()[1].free_symbols().contains(x)
        {
            continue;
        }
        for c in conjuncts(&part.args()[1]) {
            if rel(&c) == Some(RelOp::Ne) && c.args()[1] == int(0) {
                if let Some(pinned) = pinned_parameter(&c.args()[0])? {
                    if !found.contains(&pinned) {
                        found.push(pinned);
                    }
                }
            }
        }
    }
    Ok(found)
}

/// The conditions of definition in `x` alone of the sides of an equation at a
/// real value of a parameter, taken before the value is put in, where a factor
/// which vanishes there removes the term: `a*sqrt(x) = 0` is `0 = 0` at `a =
/// 0`, and `sqrt(x)` is still not real at a negative `x` there (every real
/// number was a solution, against the rule of the terms which cancel in a
/// relation, docs/conventions.md). `None` when a side is undefined at that
/// value for every `x` (`log(a)` at `a = 0`); empty for a value which is not
/// known real. Only the conditions with `x` are kept, the other parameters in
/// them taken real (`_definitions_at`).
fn definitions_at(formula: &Basic, x: &Basic, parameter: &Basic, value: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::solvers::domainrule::defined_where;
    if rel(formula).is_none() || is(value, Predicate::real) != Some(true) {
        return Ok(Some(Vec::new()));
    }
    let stand_in: Basic = crate::core::symbol::Dummy::new("p", &[(Predicate::real, true)]).0;
    let rule: HashMap<Basic, Basic> = HashMap::from([(parameter.clone(), stand_in.clone())]);
    let mut found: Vec<Basic> = Vec::new();
    for side in formula.args().iter().filter(|side| crate::core::expr::is_expr(side)) {
        let standing: Basic = side.xreplace(&rule);
        // (the other parameters taken real, as the generic solutions over the reals take them: log(x - b) at x > b)
        let mut real: BTreeSet<Basic> = standing.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
        real.insert(x.clone());
        real.insert(stand_in.clone());
        for c in defined_where(&standing, &real)? {
            let at: Basic = crate::core::subs::subs(&c, &stand_in, value)?;
            if is_false(&at) {
                return Ok(None);
            }
            if !is_true(&at) && at.free_symbols().contains(x) && !found.contains(&at) {
                found.push(at);
            }
        }
    }
    Ok(Some(found))
}

/// The real solutions of an equation with the cases of the values of a
/// parameter which the conditions of the generic solutions exclude
/// ([`excluded_values`]): there the equation is solved again, as
/// [`vanishing_leading_coefficient`] does for a polynomial.
/// `solve(a*exp(x) + b*exp(-x) - c, x, domain=Reals)` had the roots of the
/// quadratic in `exp(x)` under `Ne(2*a, 0)` alone, and no solution at
/// `a = 0`, where `log(b/c)` is one when `b/c > 0` (`_with_pinned_cases`).
fn with_pinned_cases(formula: &Basic, x: &Basic, facts: &Facts, domain: Option<&Basic>, generic: Basic) -> R {
    use crate::core::relational::eq;
    if rel(formula) != Some(RelOp::Eq)
        || !is_reals(&domain_set(facts, std::slice::from_ref(x), domain)?)
        || has_other_flags(x)
    {
        return Ok(generic);
    }
    let pins: Vec<(Basic, Basic)> = excluded_values(&generic, x)?;
    if pins.is_empty() {
        return Ok(generic);
    }
    let mut pieces: Vec<Basic> = vec![generic];
    for (parameter, value) in pins {
        if parameter == *x {
            continue;
        }
        let mut statements: Vec<Basic> = Vec::new();
        for c in &facts.conjuncts {
            statements.push(crate::core::subs::subs(c, &parameter, &value)?);
        }
        if statements.iter().any(is_false) {
            continue;
        }
        statements.retain(|c| !is_true(c));
        let Some(definitions) = definitions_at(formula, x, &parameter, &value)? else {
            continue;
        };
        for c in definitions {
            if !statements.contains(&c) {
                statements.push(c);
            }
        }
        let lower: Basic = normalize(&crate::core::subs::subs(formula, &parameter, &value)?)?;
        if is_false(&lower) {
            continue;
        }
        let where_: Basic = eq(&parameter, &value)?;
        let (outer, inner): (Basic, Basic) = if lower.free_symbols().contains(x) {
            (
                where_,
                solve_by_rule(
                    std::slice::from_ref(&lower),
                    Some(std::slice::from_ref(x)),
                    &statements,
                    domain,
                    false,
                    None,
                )?,
            )
        } else {
            (and_(&[where_, lower]), whole_region(x, &statements, domain)?)
        };
        pieces.push(joined(x, &tidied(&outer, facts)?, &inner, facts)?);
    }
    st::union(&pieces)
}

/// The real `x` at which the statements on it hold (the solutions of an
/// equation which is `0 = 0` at a value of the parameters)
/// (`_whole_region`).
fn whole_region(x: &Basic, statements: &[Basic], domain: Option<&Basic>) -> R {
    let on_x: Vec<Basic> = statements
        .iter()
        .filter(|c| {
            c.free_symbols().contains(x)
                && !(matches!(c.head(), Head::Contains) && c.args()[0] == *x && is_reals(&c.args()[1]))
        })
        .cloned()
        .collect();
    if on_x.is_empty() && !has_other_flags(x) {
        return Ok(reals());
    }
    let others: Vec<Basic> = statements
        .iter()
        .filter(|c| !c.free_symbols().contains(x))
        .cloned()
        .collect();
    let region: Basic = match domain {
        None => reals(),
        Some(d) => d.clone(),
    };
    solve_by_rule(
        &[and_(&on_x)],
        Some(std::slice::from_ref(x)),
        &others,
        Some(&region),
        false,
        None,
    )
}

/// The solutions written with the leading coefficient in a denominator,
/// under the condition that it is not zero, where their own conditions do
/// not say it (`a*b > 0` for `b/a` under `x > 0` does) (`_where_nonzero`).
fn where_nonzero(x: &Basic, leading: &Basic, solutions: &Basic, facts: &Facts) -> R {
    if matches!(solutions.head(), Head::Union) {
        let parts: Vec<Basic> = solutions
            .args()
            .iter()
            .map(|part| where_nonzero(x, leading, part, facts))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    if matches!(solutions.head(), Head::EmptySet) {
        return Ok(solutions.clone());
    }
    let nonzero: Basic = ne_node(leading, &int(0));
    if matches!(solutions.head(), Head::ConditionSet)
        && solutions.args()[0] == *x
        && !solutions.args()[1].free_symbols().contains(x)
    {
        let mut said: Vec<Basic> = Vec::new();
        for c in conjuncts(&solutions.args()[1]) {
            // (Ne(2*a, 0), which the roots of a quadratic carry, is Ne(a, 0))
            if rel(&c) == Some(RelOp::Ne)
                && c.args()[1] == Basic::zero()
                && crate::core::mul::div(&c.args()[0], leading)?.free_symbols().is_empty()
            {
                continue;
            }
            said.push(c);
        }
        let rest: Basic = and_(&said);
        let known: Vec<Basic> = facts
            .conjuncts
            .iter()
            .filter(|c| !c.free_symbols().contains(x))
            .cloned()
            .collect();
        let implied_: bool = !is_true(&rest) && implied(&nonzero, &rest, &known)?;
        let outer: Basic = if implied_ { rest } else { and_(&[nonzero, rest]) };
        return joined(x, &outer, &solutions.args()[2], facts);
    }
    condition_set(x, &nonzero, solutions)
}

/// A set of solutions by cases without the elements `listed` in its finite
/// sets (they are solutions under no condition, written apart)
/// (`_without_elements`).
fn without_elements(solutions: &Basic, listed: &[Basic], x: &Basic) -> R {
    match solutions.head() {
        Head::FiniteSet => {
            let rest: Vec<Basic> = solutions
                .args()
                .iter()
                .filter(|e| !listed.contains(e))
                .cloned()
                .collect();
            Ok(st::finite_set(&rest))
        }
        Head::Union => {
            let parts: Vec<Basic> = solutions
                .args()
                .iter()
                .map(|part| without_elements(part, listed, x))
                .collect::<PolyResult<_>>()?;
            st::union(&parts)
        }
        Head::ConditionSet if solutions.args()[0] == *x && !solutions.args()[1].free_symbols().contains(x) => {
            condition_set(
                x,
                &solutions.args()[1],
                &without_elements(&solutions.args()[2], listed, x)?,
            )
        }
        _ => Ok(solutions.clone()),
    }
}

/// The coefficients of a polynomial equation by degree, its degree and its
/// leading coefficient (up to the sign), which is zero at some values of the
/// parameters.
struct VanishingCoefficient {
    coefficients: Vec<(i64, Basic)>,
    degree: i64,
    leading: Basic,
}

/// The coefficients of a polynomial equation in `x` over the reals or a set
/// of real numbers, its degree and its leading coefficient (up to the sign),
/// where this is zero at some values of the parameters; `None` otherwise
/// (`_coefficient_which_may_vanish`).
fn coefficient_which_may_vanish(
    formula: &Basic,
    x: &Basic,
    facts: &Facts,
    domain: Option<&Basic>,
) -> PolyResult<Option<VanishingCoefficient>> {
    let dom: Basic = domain_set(facts, std::slice::from_ref(x), domain)?;
    if !(is_reals(&dom) || is_set_of_numbers(&dom)) || rel(formula) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let Some(cs) = crate::solvers::transcendental::coefficients(&sub(&formula.args()[0], &formula.args()[1])?, x)?
    else {
        return Ok(None);
    };
    let Some(degree) = cs.iter().map(|(k, _)| *k).max().filter(|d| *d >= 1) else {
        return Ok(None);
    };
    let mut leading: Basic = cs
        .iter()
        .find(|(k, _)| *k == degree)
        .map(|(_, c)| c.clone())
        .expect("the degree");
    let free: BTreeSet<Basic> = leading.free_symbols();
    if free.is_empty()
        || is(&leading, Predicate::zero) == Some(false)
        || free.contains(x)
        || free.iter().any(|s| !s.is_symbol())
    {
        return Ok(None);
    }
    if crate::core::printing::could_extract_minus_sign(&leading) {
        leading = crate::core::mul::neg(&leading)?;
    }
    let nonzero: Basic = normalize(&ne_node(&leading, &int(0)))?;
    if is_true(&nonzero) || evaluate(&nonzero, facts)? == Some(true) {
        return Ok(None);
    }
    Ok(Some(VanishingCoefficient {
        coefficients: cs,
        degree,
        leading,
    }))
}

/// The real solutions of a polynomial equation in `x` whose leading
/// coefficient vanishes at some values of the parameters, with these
/// values as cases of their own: the solutions written with the
/// coefficient in a denominator under the condition that it is not zero,
/// and under the condition that it is zero the solutions of the equation
/// of the lower degree (at the value of the parameter, where the
/// coefficient is linear in one parameter with numbers for coefficients);
/// an equation which is `0 = 0` there has every real number at which the
/// statements on the unknown hold for solution. A solution for every
/// value of the parameters is under no condition. `None` for another
/// formula, over another domain, or where the coefficient is known not to
/// vanish (`_vanishing_leading_coefficient`).
fn vanishing_leading_coefficient(
    formula: &Basic,
    x: &Basic,
    facts: &Facts,
    domain: Option<&Basic>,
) -> PolyResult<Option<Basic>> {
    use crate::core::relational::eq;
    let Some(VanishingCoefficient {
        coefficients: cs,
        degree,
        leading,
    }) = coefficient_which_may_vanish(formula, x, facts, domain)?
    else {
        return Ok(None);
    };
    // (where the equation is 0 = 0 every integer is a solution for an integer unknown, whole_region)
    let other_numbers: bool = !is_reals(&domain_set(facts, std::slice::from_ref(x), domain)?) || has_other_flags(x);
    let mut statements: Vec<Basic> = facts.conjuncts.clone();
    let generic: Basic = univariate(formula, x, facts, domain)?;
    let mut pieces: Vec<Basic> = vec![where_nonzero(x, &leading, &generic, facts)?];
    let where_: Basic;
    let lower: Basic;
    if let Some((parameter, value)) = pinned_parameter(&leading)? {
        where_ = eq(&parameter, &value)?;
        lower = normalize(&crate::core::subs::subs(formula, &parameter, &value)?)?;
        let mut substituted: Vec<Basic> = Vec::new();
        for c in &statements {
            substituted.push(crate::core::subs::subs(c, &parameter, &value)?);
        }
        if substituted.iter().any(is_false) {
            return Ok(Some(st::union(&pieces)?));
        }
        statements = substituted.into_iter().filter(|c| !is_true(c)).collect();
    } else {
        let mut terms: Vec<Basic> = Vec::new();
        for (k, c) in &cs {
            if *k != degree {
                terms.push(crate::core::mul::mul(&[
                    c.clone(),
                    crate::core::power::pow(x, &int(*k))?,
                ])?);
            }
        }
        lower = normalize(&eq(&crate::core::add::add(&terms)?, &int(0))?)?;
        where_ = tidied(&eq(&leading, &int(0))?, facts)?;
    }
    if is_false(&lower) {
        // (the condition that 1/a is an integer, or positive, says Ne(a, 0))
        return Ok(if other_numbers { None } else { Some(st::union(&pieces)?) });
    }
    if !lower.free_symbols().contains(x) {
        // (an equation between the parameters alone: every real number of the statements, where it holds)
        let condition: Basic = tidied(&and_(&[where_, lower]), facts)?;
        pieces.push(joined(x, &condition, &whole_region(x, &statements, domain)?, facts)?);
    } else {
        let mut degenerate: Basic = solve_by_rule(
            std::slice::from_ref(&lower),
            Some(std::slice::from_ref(x)),
            &statements,
            domain,
            false,
            None,
        )?;
        // a solution for every value of the parameters, with the coefficient zero or not, is under no
        // condition: {0} for a*x**2 - x, not {0} under Eq(a, 0) beside {0} under Ne(a, 0)
        let generic_parts: Vec<Basic> = union_parts(&generic);
        let plain: Vec<Basic> = generic_parts
            .iter()
            .filter(|part| matches!(part.head(), Head::FiniteSet))
            .cloned()
            .collect();
        let leading_symbols: BTreeSet<Basic> = leading.free_symbols();
        // (or which satisfies the equation of the lower degree for every value of the parameters, where its
        // solutions are sets by cases: 0 for a*x**2 + b*x, of which b*x = 0 has every real number at b = 0
        // and {0} elsewhere; {0} was listed under Eq(a, 0) & Ne(b, 0) and under Ne(a, 0))
        let mut always: Vec<Basic> = Vec::new();
        for part in &plain {
            for e in part.args() {
                if !e.free_symbols().is_disjoint(&leading_symbols) {
                    continue;
                }
                if (matches!(degenerate.head(), Head::FiniteSet) && degenerate.args().contains(e))
                    || is_true(&crate::core::subs::subs(&lower, x, e)?)
                {
                    always.push(e.clone());
                }
            }
        }
        if !always.is_empty() {
            let mut kept: Vec<Basic> = generic_parts
                .iter()
                .filter(|part| st::is_set(part) && !matches!(part.head(), Head::FiniteSet))
                .cloned()
                .collect();
            for part in &plain {
                let rest: Vec<Basic> = part.args().iter().filter(|e| !always.contains(e)).cloned().collect();
                kept.push(st::finite_set(&rest));
            }
            pieces = vec![
                st::finite_set(&always),
                where_nonzero(x, &leading, &st::union(&kept)?, facts)?,
            ];
            degenerate = without_elements(&degenerate, &always, x)?;
        }
        pieces.push(joined(x, &tidied(&where_, facts)?, &degenerate, facts)?);
    }
    Ok(Some(st::union(&pieces)?))
}

fn flags(x: &Basic) -> Basic {
    let mut given: Vec<(Predicate, bool)> = given_assumptions(x);
    given.sort_by_key(|(p, _)| p.name().to_string());
    let mut statements: Vec<Basic> = Vec::new();
    for (p, value) in given {
        let name: &str = p.name();
        let Some((_, arity)) = crate::core::ask::PREDICATES_OF_Q.iter().find(|(n, _)| *n == name) else {
            continue;
        };
        if *arity != 1 {
            continue;
        }
        let applied: Basic = crate::core::assume::applied(&crate::core::assume::q(name, 1), std::slice::from_ref(x));
        statements.push(if value {
            applied
        } else {
            Basic::new(Head::Not, vec![applied])
        });
    }
    and_(&statements)
}

/// The solution set without the finitely many solutions which contradict
/// the flags of the unknowns, as SymPy's `solve` drops those for which
/// `check_assumptions` is `False` (`1/pi` for `pi*k = 1` with an integer
/// `k`): the flags are decided at each solution by the native `ask` under
/// the facts. A solution of one unknown at which they are not decided is a
/// solution under the condition that it has them ([`flags_condition`]), and
/// so is a point of a system, for the flags of each unknown at its
/// coordinate (`_respecting_flags`).
fn respecting_flags(result: &Basic, unknowns: &[Basic], facts: &Facts) -> R {
    let all: Vec<Basic> = unknowns.iter().map(flags).collect();
    let f: Basic = and_(&all);
    if is_true(&f) {
        return Ok(result.clone());
    }
    drop_contradicting(
        result,
        unknowns,
        &f,
        &without_mixed_statements(facts, unknowns)?,
        &HashMap::new(),
    )
}

/// The relation to zero which a flag of a sign states (`_SIGN_FLAGS`).
fn sign_flag(name: &str) -> Option<SignOp> {
    Some(match name {
        "nonzero" | "extended_nonzero" => SignOp::Nonzero,
        "positive" | "extended_positive" => SignOp::Gt,
        "negative" | "extended_negative" => SignOp::Lt,
        "nonnegative" | "extended_nonnegative" => SignOp::Ge,
        "nonpositive" | "extended_nonpositive" => SignOp::Le,
        "real" | "extended_real" => SignOp::Real,
        _ => return None,
    })
}

/// The flags which say that the number is real (with the flags of a sign),
/// set to `True` (`_REAL_FLAGS`).
const REAL_FLAGS: &[&str] = &[
    "integer",
    "rational",
    "even",
    "odd",
    "prime",
    "composite",
    "irrational",
    "noninteger",
    "hermitian",
];

/// [`crate::solvers::solvers::sign_statement`]: `e op 0` (or "`e` is a
/// real number") as a statement which is exact for parameters which are
/// not known to be real (`_sign_statement`).
fn sign_statement(e: &Basic, op: SignOp) -> R {
    crate::solvers::solvers::sign_statement(e, op)
}

/// `-e` when a minus sign can be taken out of `e`, `e` otherwise.
fn unsigned(e: &Basic) -> R {
    if crate::core::printing::could_extract_minus_sign(e) {
        crate::core::mul::neg(e)
    } else {
        Ok(e.clone())
    }
}

fn integers() -> Basic {
    Basic::atom(Head::Integers)
}

fn rationals() -> Basic {
    Basic::atom(Head::Rationals)
}

/// The condition on the parameters under which the candidate `e` has the
/// flag `name` of the unknown set to `value`. The flags of a sign, `zero`,
/// `integer`, `rational`, `even` and `odd` are statements (relations and
/// memberships); so are `irrational` and `noninteger` (a real number which
/// is not rational, not an integer), `imaginary` (`I*e` is real and not
/// zero), `hermitian` and `antihermitian` (`e`, `I*e` is real). A solution
/// is a complex number: `finite` and `complex` hold, `infinite` does not.
/// `prime` and `composite` are the statements they imply (a positive
/// integer) with the predicate `Q.prime(e)`, `algebraic` and
/// `transcendental` the predicate alone (it is decided where the
/// parameters are numbers, see
/// [`crate::sets::conditionset::condition_set`]). `None` for a flag which
/// is none of these and no predicate of `Q` of one argument
/// (`_flag_statement`).
fn flag_statement(e: &Basic, name: &str, value: bool) -> PolyResult<Option<Basic>> {
    use crate::core::logic::not_;
    let positive_part: Basic = unsigned(e)?;
    let statement: Basic = if let Some(op) = sign_flag(name) {
        sign_statement(e, op)?
    } else {
        match name {
            "zero" => crate::core::relational::eq(e, &int(0))?,
            "integer" => membership(&positive_part, &integers())?,
            "rational" => membership(&positive_part, &rationals())?,
            "even" => membership(&crate::core::mul::div(&positive_part, &int(2))?, &integers())?,
            "odd" => membership(
                &crate::core::mul::div(&sub(&positive_part, &int(1))?, &int(2))?,
                &integers(),
            )?,
            "irrational" => and_(&[
                sign_statement(e, SignOp::Real)?,
                not_(&membership(&positive_part, &rationals())?),
            ]),
            "noninteger" => and_(&[
                sign_statement(e, SignOp::Real)?,
                not_(&membership(&positive_part, &integers())?),
            ]),
            "hermitian" => sign_statement(e, SignOp::Real)?,
            // I*t for a real t: the square is a real number which is not positive
            "antihermitian" => sign_statement(&crate::core::power::pow(e, &int(2))?, SignOp::Le)?,
            "imaginary" => sign_statement(&crate::core::power::pow(e, &int(2))?, SignOp::Lt)?,
            "finite" | "complex" => true_(),
            "infinite" => boolean(false),
            _ => {
                let arity: Option<usize> = crate::core::ask::PREDICATES_OF_Q
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, a)| *a);
                if arity != Some(1) {
                    return Ok(None);
                }
                let argument: Basic = if name == "algebraic" || name == "transcendental" {
                    positive_part.clone()
                } else {
                    e.clone()
                };
                let asked_: Basic = asked(&crate::core::assume::applied(
                    &crate::core::assume::q(name, 1),
                    std::slice::from_ref(&argument),
                ))?;
                if name == "prime" || name == "composite" {
                    and_(&[sign_statement(e, SignOp::Gt)?, membership(e, &integers())?, asked_])
                } else {
                    asked_
                }
            }
        }
    };
    Ok(Some(if value { statement } else { not_(&statement) }))
}

/// A predicate applied to an expression: its truth where the core decides
/// it (`Q.prime(2)`), the predicate otherwise (`_asked`).
fn asked(statement: &Basic) -> R {
    let truth: Truth = match crate::core::ask::ask_simple(statement) {
        Ok(t) => t,
        Err(PolyError::Type(_) | PolyError::Value(_) | PolyError::NotImplemented(_)) => None,
        Err(e) => return Err(e),
    };
    Ok(match truth {
        None => statement.clone(),
        Some(t) => boolean(t),
    })
}

/// The condition on the parameters under which the candidate `e` has the
/// flags of the unknown `x`, for a candidate at which the flags are not
/// decided: `Eq(im(a), 0) & (re(a) > 0)` for `sqrt(a)` and a positive `x`,
/// `Contains(1/a, Integers)` for `1/a` and an integer `x`, the statements a
/// prime implies with `Q.prime(e)` ([`flag_statement`]); `true` where no
/// flag is a statement or a predicate of `Q`. The symbols which the facts
/// make real are real numbers in it, with the signs the facts give them; so
/// are the symbols `real`, of which the condition the candidate comes under
/// says `Eq(im(a), 0)`, written `re(a)` in the statement (it is evaluated
/// together with that condition, and an inequality of a number which is
/// not real is an error of the core) (`_flags_condition`).
fn flags_condition(e: &Basic, x: &Basic, facts: &Facts, real: &HashMap<Basic, Basic>) -> R {
    use crate::core::relational::{gt, lt};
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    let mut stood_in: bool = false;
    for symbol in sorted_symbols(&e.free_symbols()) {
        if is(&symbol, Predicate::real) == Some(true) {
            continue;
        }
        if let Some(stand_in) = real.get(&symbol) {
            if !facts.real.contains(&symbol) {
                forward.insert(symbol.clone(), stand_in.clone());
                back.insert(
                    stand_in.clone(),
                    Basic::new(Head::Function(crate::core::basic::Function::Re), vec![symbol.clone()]),
                );
                stood_in = true;
                continue;
            }
        }
        if !facts.real.contains(&symbol) {
            continue;
        }
        let predicate: Predicate = if evaluate(&normalize(&gt(&symbol, &int(0))?)?, facts)? == Some(true) {
            Predicate::positive
        } else if evaluate(&normalize(&lt(&symbol, &int(0))?)?, facts)? == Some(true) {
            Predicate::negative
        } else {
            Predicate::real
        };
        let dummy: Basic = crate::core::symbol::Dummy::new(&symbol_name(&symbol), &[(predicate, true)]).0;
        forward.insert(symbol.clone(), dummy.clone());
        back.insert(dummy, symbol);
    }
    let signed: Basic = xreplace_evaluated(e, &forward)?;
    let given: Vec<(String, bool)> = independent_flags(x);
    let all_given: usize = match x.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.given.len(),
        _ => 0,
    };
    let implying = |n: &str| sign_flag(n).is_some() || REAL_FLAGS.contains(&n);
    let mut statements: Vec<Basic> = Vec::new();
    for (name, value) in &given {
        if (name == "real" || name == "extended_real")
            && (all_given == 1 || given.iter().any(|(other, v)| other != name && implying(other) && *v))
        {
            // (the only flag: the solvers asked the candidates whether they are real, see _univariate;
            // or said by another flag)
            continue;
        }
        if let Some(statement) = flag_statement(&signed, name, *value)? {
            let written: Basic = xreplace_evaluated(&statement, &back)?;
            statements.push(if stood_in {
                inequalities_of_real_parts(&written)?
            } else {
                written
            });
        }
    }
    Ok(and_(&statements))
}

/// The flags given to the symbol without those which the others imply (the
/// symbols which come from SymPy carry `integer=False`, `rational=False`,
/// `positive=False`, ... beside `imaginary=True`: each would be a statement
/// of the condition), sorted by name (`_independent_flags`).
fn independent_flags(x: &Basic) -> Vec<(String, bool)> {
    let mut flags: Vec<(Predicate, bool)> = given_assumptions(x);
    let mut order: Vec<(Predicate, bool)> = flags.clone();
    order.sort_by(|a, b| (a.1, a.0.name()).cmp(&(b.1, b.0.name())));
    let name: String = symbol_name(x);
    for (p, value) in order {
        let others: Vec<(Predicate, bool)> = flags.iter().filter(|(q, _)| *q != p).cloned().collect();
        if others.len() == flags.len() {
            // (already dropped)
            continue;
        }
        if !others.is_empty() && is(&crate::core::symbol::Dummy::new(&name, &others).0, p) == Some(value) {
            flags = others;
        }
    }
    let mut result: Vec<(String, bool)> = flags.into_iter().map(|(p, v)| (p.name().to_string(), v)).collect();
    result.sort();
    result
}

/// The statement with each inequality written between the real parts of
/// its sides: the same statement where the sides are real numbers (they
/// are where the condition it stands beside holds), and no error of the
/// core where they are not (`log(re(a)) > 0` at `a = -1`)
/// (`_inequalities_of_real_parts`).
fn inequalities_of_real_parts(statement: &Basic) -> R {
    use crate::solvers::solvers::part;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in statement.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(_)))) {
        let Some(op) = rel(&atom) else { continue };
        if !matches!(op, RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le) {
            continue;
        }
        let (lhs, rhs) = (part(&atom.args()[0], false)?, part(&atom.args()[1], false)?);
        if lhs != atom.args()[0] || rhs != atom.args()[1] {
            rule.insert(atom.clone(), crate::solvers::transcendental::relation(op, &lhs, &rhs)?);
        }
    }
    if rule.is_empty() {
        return Ok(statement.clone());
    }
    xreplace_evaluated(statement, &rule)
}

/// The symbol `a` of a conjunct `Eq(im(a), 0)`.
fn imaginary_part_zero(c: &Basic) -> Option<Basic> {
    if rel(c) == Some(RelOp::Eq) && c.args()[1] == int(0) && c.args()[0].is_function(crate::core::basic::Function::Im) {
        let symbol: &Basic = &c.args()[0].args()[0];
        if matches!(symbol.head(), Head::Symbol(_) | Head::Dummy(_, _)) {
            return Some(symbol.clone());
        }
    }
    None
}

/// Real symbols to stand for the parameters `a` of which the condition says
/// `Eq(im(a), 0)`, with the sign which it gives to `re(a)` (`re(a) > 0`,
/// `re(a) >= 0`, ...) (`_real_stand_ins`).
fn real_stand_ins(condition: &Basic) -> Vec<(Basic, Basic)> {
    let parts: Vec<Basic> = conjuncts(condition);
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for c in &parts {
        let Some(symbol) = imaginary_part_zero(c) else { continue };
        if found.iter().any(|(s, _)| *s == symbol) {
            continue;
        }
        let real_part: Basic = Basic::new(Head::Function(crate::core::basic::Function::Re), vec![symbol.clone()]);
        let node = |op: RelOp| Basic::new(Head::Relational(op), vec![real_part.clone(), int(0)]);
        let predicate: Predicate = if parts.contains(&node(RelOp::Gt)) {
            Predicate::positive
        } else if parts.contains(&node(RelOp::Lt)) {
            Predicate::negative
        } else if parts.contains(&node(RelOp::Ge)) {
            Predicate::nonnegative
        } else if parts.contains(&node(RelOp::Le)) {
            Predicate::nonpositive
        } else {
            Predicate::real
        };
        let dummy: Basic = crate::core::symbol::Dummy::new(&symbol_name(&symbol), &[(predicate, true)]).0;
        found.push((symbol, dummy));
    }
    found
}

/// `ConditionSet(sym, outer, inner)` with the conditions on the parameters
/// of the parts of `inner` joined to `outer`, without the conjuncts of
/// `outer` which they repeat or sharpen (`a >= 0` beside `a > 0`)
/// (`_under_condition`).
fn under_condition(sym: &Basic, outer: &Basic, inner: &Basic) -> R {
    if matches!(inner.head(), Head::Union) {
        let parts: Vec<Basic> = inner
            .args()
            .iter()
            .map(|part| under_condition(sym, outer, part))
            .collect::<PolyResult<_>>()?;
        return st::union(&parts);
    }
    if matches!(inner.head(), Head::ConditionSet)
        && inner.args()[0] == *sym
        && !inner.args()[1].free_symbols().contains(sym)
    {
        let sharper: Vec<Basic> = conjuncts(&inner.args()[1]);
        let strict =
            |c: &Basic, op: RelOp| Basic::new(Head::Relational(op), vec![c.args()[0].clone(), c.args()[1].clone()]);
        let mut kept: Vec<Basic> = conjuncts(outer)
            .into_iter()
            .filter(|c| {
                !sharper.contains(c)
                    && !(rel(c) == Some(RelOp::Ge) && sharper.contains(&strict(c, RelOp::Gt)))
                    && !(rel(c) == Some(RelOp::Le) && sharper.contains(&strict(c, RelOp::Lt)))
            })
            .collect();
        kept.push(inner.args()[1].clone());
        return condition_set(sym, &and_(&kept), &inner.args()[2]);
    }
    condition_set(sym, outer, inner)
}

/// A solution under the condition at which it has the flags.
type Conditional = (Basic, Basic);

fn drop_contradicting(
    result: &Basic,
    unknowns: &[Basic],
    flags_: &Basic,
    facts: &Facts,
    real: &HashMap<Basic, Basic>,
) -> R {
    match result.head() {
        Head::FiniteSet if unknowns.len() == 1 => {
            let x: &Basic = &unknowns[0];
            let mut kept: Vec<Basic> = Vec::new();
            let mut conditional: Vec<Conditional> = Vec::new();
            let mut changed: bool = false;
            for e in result.args() {
                let rule: HashMap<Basic, Basic> = [(x.clone(), e.clone())].into_iter().collect();
                let truth: Truth = holds_at(flags_, &rule, facts)?;
                if truth == Some(false) {
                    changed = true;
                    continue;
                }
                // a candidate at which the flags are not decided has them for some values of the parameters
                // only: it is a solution under the condition that it has them (it was kept for every value:
                // -sqrt(a) and sqrt(a) for a positive unknown)
                let condition: Basic = if truth == Some(true) {
                    true_()
                } else {
                    flags_condition(e, x, facts, real)?
                };
                if is_true(&condition) {
                    kept.push(e.clone());
                } else {
                    changed = true;
                    if !is_false(&condition) && evaluate_safely(&condition, facts)? != Some(false) {
                        conditional.push((condition, e.clone()));
                    }
                }
            }
            if !changed {
                return Ok(result.clone());
            }
            let mut filtered: Basic = if kept.is_empty() {
                empty()
            } else {
                st::finite_set(&kept)
            };
            let mut seen: Vec<Basic> = Vec::new();
            for (condition, _) in &conditional {
                if !seen.contains(condition) {
                    seen.push(condition.clone());
                    let members: Vec<Basic> = conditional
                        .iter()
                        .filter(|(c, _)| c == condition)
                        .map(|(_, e)| e.clone())
                        .collect();
                    filtered = st::union(&[filtered, condition_set(x, condition, &st::finite_set(&members))?])?;
                }
            }
            Ok(filtered)
        }
        Head::PointSet => {
            // the points of a system as the solutions of one unknown: a point at which the flags are not
            // decided is a solution under the condition that its coordinates have them (it was kept for
            // every value of the parameters)
            let mut sure: Vec<Basic> = Vec::new();
            let mut under: Vec<Conditional> = Vec::new();
            let mut same: bool = true;
            for point in result.args() {
                if point.args().len() != unknowns.len() {
                    sure.push(point.clone());
                    continue;
                }
                let values: HashMap<Basic, Basic> =
                    unknowns.iter().cloned().zip(point.args().iter().cloned()).collect();
                let decided: Truth = holds_at(flags_, &values, facts)?;
                if decided == Some(false) {
                    same = false;
                    continue;
                }
                let mut where_: Basic = true_();
                if decided.is_none() {
                    let mut parts: Vec<Basic> = Vec::new();
                    for (u, c) in unknowns.iter().zip(point.args().iter()) {
                        if !is_true(&flags(u)) {
                            parts.push(flags_condition(c, u, facts, real)?);
                        }
                    }
                    where_ = and_(&parts);
                }
                if is_true(&where_) {
                    sure.push(point.clone());
                    continue;
                }
                same = false;
                if !is_false(&where_) && evaluate_safely(&where_, facts)? != Some(false) {
                    under.push((where_, point.clone()));
                }
            }
            if same {
                return Ok(result.clone());
            }
            let mut points: Basic = if sure.is_empty() {
                empty()
            } else {
                st::point_set(&sure)?
            };
            let mut listed: Vec<Basic> = Vec::new();
            for (where_, _) in &under {
                if !listed.contains(where_) {
                    listed.push(where_.clone());
                    let members: Vec<Basic> = under
                        .iter()
                        .filter(|(w, _)| w == where_)
                        .map(|(_, q)| q.clone())
                        .collect();
                    points = st::union(&[
                        points,
                        condition_set(&tuple(unknowns), where_, &st::point_set(&members)?)?,
                    ])?;
                }
            }
            Ok(points)
        }
        Head::Union => {
            let parts: Vec<Basic> = result
                .args()
                .iter()
                .map(|a| drop_contradicting(a, unknowns, flags_, facts, real))
                .collect::<PolyResult<_>>()?;
            st::union(&parts)
        }
        Head::Intersection => {
            let parts: Vec<Basic> = result
                .args()
                .iter()
                .map(|a| drop_contradicting(a, unknowns, flags_, facts, real))
                .collect::<PolyResult<_>>()?;
            intersect(&parts)
        }
        Head::Complement => {
            let (a, b) = (&result.args()[0], &result.args()[1]);
            let kept_a: Basic = drop_contradicting(a, unknowns, flags_, facts, real)?;
            if kept_a.ptr_eq(a) {
                Ok(result.clone())
            } else {
                evaluated_set(&st::complement(&kept_a, b)?)
            }
        }
        Head::ConditionSet => {
            // (the parameters of which the condition says Eq(im(a), 0) are real numbers in the base set)
            let mut inner_real: HashMap<Basic, Basic> = real.clone();
            for (symbol, stand_in) in real_stand_ins(&result.args()[1]) {
                inner_real.entry(symbol).or_insert(stand_in);
            }
            let base: Basic = drop_contradicting(&result.args()[2], unknowns, flags_, facts, &inner_real)?;
            if base.ptr_eq(&result.args()[2]) {
                Ok(result.clone())
            } else {
                under_condition(&result.args()[0], &result.args()[1], &base)
            }
        }
        _ => Ok(result.clone()),
    }
}

/// The truth of a condition on the parameters under the facts, `None` when
/// it is not decided or not a statement the facts read
/// (`_evaluate_safely`).
fn evaluate_safely(condition: &Basic, facts: &Facts) -> PolyResult<Truth> {
    match crate::timeout::attempt_within(timeout(), || evaluate(&normalize(condition)?, facts)) {
        Ok(found) => Ok(found.flatten()),
        Err(PolyError::Type(_) | PolyError::Value(_) | PolyError::NotImplemented(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether a root of the expression has a root with a parameter in its
/// radicand (Cardano's formula) (`_has_nested_roots`).
fn has_nested_roots(e: &Basic) -> bool {
    let is_root = |n: &Basic| n.is_pow() && is(&n.args()[1], Predicate::integer) != Some(true);
    e.preorder().iter().filter(|outer| is_root(outer)).any(|outer| {
        outer.args()[0]
            .preorder()
            .iter()
            .any(|inner| is_root(inner) && !inner.free_symbols().is_empty())
    })
}

/// The condition on the parameters under which the assumptions `condition`
/// on the unknown `x` hold at the candidate `e`, for a conjunction of
/// relations and memberships of `x`: an inequality `f(x) > g(x)` is the
/// sign of `f(e) - g(e)` ([`crate::solvers::solvers::sign_statement`]:
/// exact for parameters which are not known to be real,
/// `Eq(im(a), 0) & (re(a) > 0)` for `sqrt(a) > 0`), an equation or an
/// inequation is itself at `e`, and so is a membership (that in the reals
/// is the statement that `e` is real). The symbols which the facts make
/// real are real numbers in it, with the signs the facts give them. `None`
/// for another condition, or when no conjunct becomes a statement free of
/// the unknown. The condition `under` on the parameters is joined with it
/// (that under which the candidate is written so: `a <= 0` for
/// `-(-a)**(1/3)`, and the two are tidied together). For `real` solutions
/// the statement that the candidate is a real number is part of it (the
/// statements on the unknown do not say it where their bound is not a
/// real number: `sqrt(s) > log(r)` holds at `s = -pi**2`, `r = -1/2`,
/// where both sides have the imaginary part `pi`). The inequations of the
/// facts on the parameters of the condition are part of it too (`Ne(r,
/// 0)`, which the statement `x <= 1/r` leaves beside `r*(r*x - 1) <= 0`
/// when its denominator is cleared). A candidate which `under` makes real
/// is one by `candidate_is_real` ([`between_real_numbers`])
/// (`_condition_at`).
fn condition_at(
    condition: &Basic,
    x: &Basic,
    e: &Basic,
    facts: &Facts,
    under: &Basic,
    real: bool,
    candidate_is_real: bool,
) -> PolyResult<Option<Basic>> {
    let mut symbols: BTreeSet<Basic> = e.free_symbols();
    symbols.extend(condition.free_symbols().into_iter().filter(|s| s != x));
    symbols.extend(under.free_symbols());
    let (forward, back) = signed_stand_ins(&symbols, facts)?;
    let signed: Basic = xreplace_evaluated(e, &forward)?;
    let mut rule: HashMap<Basic, Basic> = forward.clone();
    rule.insert(x.clone(), signed.clone());
    let mut statements: Vec<Basic> = if is_true(under) {
        Vec::new()
    } else {
        vec![xreplace_evaluated(under, &forward)?]
    };
    let mut parameters: BTreeSet<Basic> = e.free_symbols();
    parameters.extend(condition.free_symbols());
    parameters.remove(x);
    let mut inequations: Vec<Basic> = Vec::new();
    for c in &facts.conjuncts {
        let free: BTreeSet<Basic> = c.free_symbols();
        if rel(c) == Some(RelOp::Ne) && !free.is_empty() && free.is_subset(&parameters) {
            inequations.push(xreplace_evaluated(c, &forward)?);
        }
    }
    for c in conjuncts(condition) {
        if !c.free_symbols().contains(x) {
            statements.push(xreplace_evaluated(&c, &forward)?);
            continue;
        }
        let statement: Basic = match rel(&c) {
            Some(op @ (RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le)) => {
                let difference: Basic = xreplace_evaluated(&sub(&c.args()[0], &c.args()[1])?, &rule)?;
                if difference.has(x) {
                    return Ok(None);
                }
                let mut statement: Basic = sign_statement(&difference, SignOp::of(op).expect("an inequality"))?;
                // (where the sign is written on the parts of an expression, not of a parameter alone)
                let on_parts_of_an_expression: bool = (real || candidate_is_real)
                    && statement.preorder().iter().any(|n| {
                        (n.is_function(Function::Re) || n.is_function(Function::Im)) && !n.args()[0].is_symbol()
                    });
                let between_real: Option<Basic> = if on_parts_of_an_expression {
                    between_real_numbers(&c, x, &signed, &forward, candidate_is_real)?
                } else {
                    None
                };
                if let Some(between_real) = between_real {
                    statement = between_real;
                } else if real && is(&signed, Predicate::real) != Some(true) {
                    // (a bound which is not a real number for every value of the parameters does not make
                    // the candidate real: the statement that it is one beside it)
                    let mut beside: HashMap<Basic, Basic> = forward.clone();
                    beside.insert(
                        x.clone(),
                        crate::core::symbol::Dummy::new(&symbol_name(x), &[(Predicate::real, true)]).0,
                    );
                    let difference: Basic = sub(&c.args()[0], &c.args()[1])?;
                    if is(&xreplace_evaluated(&difference, &beside)?, Predicate::real) != Some(true)
                        || !real_only_at_real(&xreplace_evaluated(&difference, &forward)?, x)?
                    {
                        statement = and_(&[sign_statement(&signed, SignOp::Real)?, statement]);
                    }
                }
                statement
            }
            Some(RelOp::Eq | RelOp::Ne) => {
                let statement: Basic = match xreplace_evaluated(&c, &rule) {
                    Ok(b) => b,
                    Err(PolyError::Type(_)) => return Ok(None),
                    Err(error) => return Err(error),
                };
                if matches!(rel(&statement), Some(RelOp::Eq | RelOp::Ne)) {
                    // (a principal root equal to a number as the value of the parameter: Ne(a, 8) for
                    // Ne(a**(1/3), 2))
                    crate::solvers::transcendental::parameter_statement(&statement)?
                } else {
                    statement
                }
            }
            _ if matches!(c.head(), Head::Contains)
                && c.args()[0] == *x
                && st::is_set(&c.args()[1])
                && !c.args()[1].free_symbols().contains(x) =>
            {
                let base: &Basic = &c.args()[1];
                match base.head() {
                    Head::Reals => sign_statement(&signed, SignOp::Real)?,
                    Head::Integers | Head::Rationals => membership(&unsigned(&signed)?, base)?,
                    // (the sign of Cardano's formula on real and imaginary parts takes minutes: such a
                    // candidate stays under the condition on the unknown)
                    Head::Naturals | Head::Naturals0 if !has_nested_roots(&signed) => {
                        let op: SignOp = if matches!(base.head(), Head::Naturals) {
                            SignOp::Gt
                        } else {
                            SignOp::Ge
                        };
                        and_(&[membership(&signed, &integers())?, sign_statement(&signed, op)?])
                    }
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        if statement.has(x) {
            return Ok(None);
        }
        statements.push(statement);
    }
    statements.extend(inequations.iter().cloned());
    let mut found: Basic = and_(&statements);
    if !is_true(&found) && !is_false(&found) {
        // ((c > 0) & (c < 1) for (c > 0) & (c - 1 < 0), a > 1 for (a > 0) & (a*(1 - a) < 0))
        found = crate::solvers::transcendental::tidy(&found)?;
    }
    for c in &inequations {
        // (an inequation which the other statements imply is not written: Ne(a, 0) beside re(a) > 0)
        if matches!(found.head(), Head::And) && found.args().contains(c) {
            let rest: Basic = and_(
                &found
                    .args()
                    .iter()
                    .filter(|other| *other != c)
                    .cloned()
                    .collect::<Vec<Basic>>(),
            );
            if implied(c, &rest, &[])? {
                found = rest;
            }
        }
    }
    let found: Basic = xreplace_evaluated(&found, &back)?;
    if is_true(&found) || is_false(&found) {
        return Ok(Some(found));
    }
    // (the statements on real and imaginary parts are not read by the facts, and cost seconds there)
    let decided: Truth = if has_parts(&found) || open_in_a_parameter(&found, facts, x)? {
        None
    } else {
        evaluate_safely(&found, facts)?
    };
    Ok(Some(match decided {
        Some(t) => boolean(t),
        None => found,
    }))
}

/// Whether `re` or `im` occurs in `b` (`b.has(Re) or b.has(Im)`).
fn has_parts(b: &Basic) -> bool {
    b.preorder()
        .iter()
        .any(|n| n.is_function(Function::Re) || n.is_function(Function::Im))
}

/// The slope `k` and the constant `c` of an expression `k*x + c` with `k`
/// not zero; `None` for another expression.
fn linear_in(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(cs) = crate::solvers::transcendental::coefficients(e, x)? else {
        return Ok(None);
    };
    if cs.iter().any(|(k, _)| *k != 0 && *k != 1) {
        return Ok(None);
    }
    let at = |k: i64| cs.iter().find(|(d, _)| *d == k).map(|(_, c)| c.clone());
    Ok(at(1).map(|slope| (slope, at(0).unwrap_or_else(|| int(0)))))
}

/// Whether a condition on the parameters with a function of them
/// (`exp(r)`, `log(r)`) has, among the members of its conjunction, a
/// relation `k*p + c op 0` in a parameter `p` of which the facts say
/// nothing, with a number `k != 0` and `c` free of `p`: such a relation
/// fails at some real `p`, the condition is not true for every value of
/// the parameters, and asking the facts for it decides nothing (the
/// decomposition with the bounds of the functions ran to its time limit: `a
/// - exp(r) < 0` of `solve(x - a, x, x < exp(r), domain=Reals)`). The
/// condition is returned as it is (`_open_in_a_parameter`).
fn open_in_a_parameter(found: &Basic, facts: &Facts, x: &Basic) -> PolyResult<bool> {
    // (the nodes which are a DefinedFunction in Python)
    if !found.preorder().iter().any(|n| matches!(n.head(), Head::Function(_))) {
        return Ok(false);
    }
    for c in conjuncts(found) {
        if rel(&c).is_none() {
            continue;
        }
        let difference: Basic = sub(&c.args()[0], &c.args()[1])?;
        for p in sorted_symbols(&difference.free_symbols()) {
            let alone: BTreeSet<Basic> = [p.clone()].into_iter().collect();
            if !silent_on(facts, &alone, Some(x)) || has_other_flags(&p) {
                continue;
            }
            if let Some((slope, _)) = linear_in(&difference, &p)? {
                if slope.free_symbols().is_empty() && is(&slope, Predicate::zero) == Some(false) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// The statement `c`, `k*x + bound op 0` with a real `k` and a bound in
/// real parameters, at a real candidate, as a statement between real
/// numbers: the candidate is a real number, the bound is one, and the
/// relation holds between them. The sign of the difference was written on
/// its real and imaginary parts where both have a term which is not real
/// everywhere (`Eq(im(sqrt(s) - log(r)), 0) & (re(sqrt(s) - log(r)) > 0)`
/// for `x > log(r)` at `sqrt(s)`, which is `(s >= 0) & (r > 0) & (sqrt(s) -
/// log(r) > 0)`: the first two members decide the conjunction where the
/// third one compares numbers which are not real). A parameter of the
/// candidate which the statement that it is real makes real (`Eq(im(a), 0)
/// & (re(a) >= 0)` for `sqrt(a)`) is a real number in the relation, which
/// is written on `re(a)`. A candidate which is `known_real` (under the
/// condition of its half-line: `-(-s)**(1/3)` under `s <= 0`) needs no
/// statement of its own. `None` where a statement is not written without
/// real and imaginary parts so (`_between_real_numbers`).
fn between_real_numbers(
    c: &Basic,
    x: &Basic,
    candidate: &Basic,
    forward: &HashMap<Basic, Basic>,
    known_real: bool,
) -> PolyResult<Option<Basic>> {
    let op: RelOp = rel(c).expect("an inequality");
    let sides: Basic = xreplace_evaluated(&sub(&c.args()[0], &c.args()[1])?, forward)?;
    let Some((slope, bound)) = linear_in(&sides, x)? else {
        return Ok(None);
    };
    let not_real = |symbol: &Basic| is(symbol, Predicate::real) != Some(true);
    if not_real(&slope) || slope.free_symbols().iter().any(not_real) || bound.free_symbols().iter().any(not_real) {
        return Ok(None);
    }
    let candidate_real: Basic = if known_real {
        true_()
    } else {
        sign_statement(candidate, SignOp::Real)?
    };
    let said: Vec<Basic> = conjuncts(&candidate_real);
    let mut as_real: HashMap<Basic, Basic> = HashMap::new();
    let mut on_parts: HashMap<Basic, Basic> = HashMap::new();
    for symbol in sorted_symbols(&candidate.free_symbols()) {
        if !not_real(&symbol) {
            continue;
        }
        if !said.contains(&crate::core::relational::eq(&im_node(&symbol), &int(0))?) {
            return Ok(None);
        }
        let stand_in: Basic = crate::core::symbol::Dummy::new(&symbol_name(&symbol), &[(Predicate::real, true)]).0;
        as_real.insert(symbol.clone(), stand_in.clone());
        on_parts.insert(stand_in, re_node(&symbol));
    }
    let real_candidate: Basic = xreplace_evaluated(candidate, &as_real)?;
    let difference: Basic =
        crate::core::add::add(&[crate::core::mul::mul(&[slope, real_candidate.clone()])?, bound.clone()])?;
    let mut relation: Basic = sign_statement(&difference, SignOp::of(op).expect("an inequality"))?;
    if has_parts(&relation) {
        let bound_real: Basic = sign_statement(&bound, SignOp::Real)?;
        let real: Basic = if known_real {
            true_()
        } else {
            sign_statement(&real_candidate, SignOp::Real)?
        };
        relation = and_(&[
            real,
            bound_real,
            crate::solvers::transcendental::relation(op, &difference, &int(0))?,
        ]);
    }
    if has_parts(&relation) || (as_real.is_empty() && has_parts(&candidate_real)) {
        return Ok(None);
    }
    Ok(Some(and_(&[candidate_real, xreplace_evaluated(&relation, &on_parts)?])))
}

/// Whether `difference`, real at the real values of `x`, is real at them
/// only: `k*x + c` with real `k`, not zero, and `c`. The difference of the
/// sides of `x**2 < 4` is real at `x = sqrt(-r)` for a positive `r` too,
/// where the candidate is no real number (`solve(x**2 + r, x, x**2 < 4,
/// domain=Reals)` had both roots under `r > -4`) (`_real_only_at_real`).
fn real_only_at_real(difference: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(match linear_in(difference, x)? {
        None => false,
        Some((slope, constant)) => {
            is(&slope, Predicate::real) == Some(true)
                && is(&slope, Predicate::zero) == Some(false)
                && is(&constant, Predicate::real) == Some(true)
        }
    })
}

/// Whether the statements `rest` (and the `known` ones) imply the
/// statement `c` on the parameters, a parameter which they make real
/// (`Eq(im(a), 0)`) taken as a real symbol: `Ne(a, 0)` beside
/// `Eq(im(a), 0) & (re(a) > 0)` (`_implied`).
fn implied(c: &Basic, rest: &Basic, known: &[Basic]) -> PolyResult<bool> {
    let mut as_real: HashMap<Basic, Basic> = HashMap::new();
    for other in conjuncts(rest) {
        if rel(&other) == Some(RelOp::Eq)
            && other.args()[1] == Basic::zero()
            && other.args()[0].is_function(Function::Im)
            && other.args()[0].args()[0].is_symbol()
        {
            let symbol: Basic = other.args()[0].args()[0].clone();
            let stand_in: Basic = crate::core::symbol::Dummy::new(&symbol_name(&symbol), &[(Predicate::real, true)]).0;
            as_real.insert(
                Basic::new(Head::Function(Function::Re), vec![symbol.clone()]),
                stand_in.clone(),
            );
            as_real.insert(other.args()[0].clone(), int(0));
            as_real.insert(symbol, stand_in);
        }
    }
    let found: PolyResult<Truth> = (|| {
        let mut items: Vec<Basic> = vec![xreplace_evaluated(rest, &as_real)?];
        items.extend(known.iter().cloned());
        let given: Facts = Facts::new(&items, None, &[])?;
        evaluate(&normalize(&xreplace_evaluated(c, &as_real)?)?, &given)
    })();
    match found {
        Ok(truth) => Ok(truth == Some(true)),
        Err(PolyError::Type(_) | PolyError::Value(_)) => Ok(false),
        Err(error) => Err(error),
    }
}
