//! Port of `sympy_extras/solvers/domainrule.py`: the domain rule of the
//! solvers over the reals, where a Boolean combination of relations holds
//! when a part of it is not defined.
//!
//! A relation such as `1/x > 1`, `sqrt(x) > 1` or `log(x) < 0` is undefined
//! at some real numbers. On its own it is false there; in a Boolean
//! combination two rules are possible ([`DomainRule`]):
//!
//! - `Formula` (the default): a point where any part of the formula is
//!   undefined is no solution, as for Mathematica's `Reduce` over the reals.
//!   `(1/x > 1) | (x**2 < 1)` is `(-1, 0) U (0, 1)`, and
//!   `(sqrt(x) > 1) | (x < 0)` is `(1, oo)`.
//! - `Branch`: each relation on its own domain, false where it is undefined,
//!   and so is its negation; a disjunction keeps the point when another
//!   alternative holds. `(1/x > 1) | (x**2 < 1)` is `(-1, 1)`, and
//!   `(sqrt(x) > 1) | (x < 0)` is `(-oo, 0) U (1, oo)`.
//!
//! `Implies`, `Xor`, `Equivalent` and `ITE` are read through their
//! expansions into `And`, `Or` and negated relations.
//!
//! The rules differ on disjunctions only, and only when the alternatives are
//! not defined on the same set: [`pieces_by_domain_rule`] writes such a
//! formula as a list of conjunctions of relations, its disjunctive normal
//! form, each conjunction with the conditions under which the relations of
//! the others are defined for the rule `Formula`; the two rules agree on a
//! conjunction, and every solving path reads it the same way. The solutions
//! of the formula are the union of the solutions of the pieces. The
//! conditions of definition are those of [`defined_where`].

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, is_expr};
use crate::core::logic::{and_, not_, or_};
use crate::core::relational::{ge, gt, le, lt, ne};
use crate::error::{value_error, PolyError, PolyResult};

/// How a Boolean combination is read where one of its relations is
/// undefined (see the module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainRule {
    Formula,
    Branch,
}

/// The most conjunctions a disjunctive normal form is written with.
const MAX_PIECES: usize = 64;

/// The domain rule of a name, `ValueError` for another one
/// (`check_domain_rule`).
pub fn check_domain_rule(rule: Option<&str>) -> PolyResult<Option<DomainRule>> {
    match rule {
        None => Ok(None),
        Some("formula") => Ok(Some(DomainRule::Formula)),
        Some("branch") => Ok(Some(DomainRule::Branch)),
        Some(other) => Err(value_error(format!(
            "domain_rule must be 'formula' or 'branch', not '{}'",
            other
        ))),
    }
}

/// The conditions under which the outermost function of `e` is defined and
/// real, its arguments being real numbers (`_own_conditions`).
fn own_conditions(e: &Basic) -> PolyResult<Vec<Basic>> {
    let (zero, one, minus_one) = (Basic::zero(), Basic::one(), Basic::negative_one());
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if base.free_symbols().is_empty() && is(base, Predicate::positive) == Some(true) {
            return Ok(Vec::new());
        }
        if is(exponent, Predicate::integer) == Some(true) {
            return Ok(if is(exponent, Predicate::nonnegative) == Some(true) {
                Vec::new()
            } else {
                vec![ne(base, &zero)?]
            });
        }
        if is(exponent, Predicate::positive) == Some(true) {
            return Ok(vec![ge(base, &zero)?]);
        }
        return Ok(vec![gt(base, &zero)?]);
    }
    let Head::Function(f) = e.head() else {
        return Ok(Vec::new());
    };
    let Some(u) = e.args().first().filter(|u| is_expr(u)) else {
        return Ok(Vec::new());
    };
    use crate::functions::elementary::trigonometric::{cos, sin};
    // -1/E
    let branch_point = || -> PolyResult<Basic> {
        crate::core::mul::mul(&[
            Basic::negative_one(),
            crate::core::power::pow(&Basic::e(), &Basic::negative_one())?,
        ])
    };
    Ok(match f {
        Function::Log => vec![gt(u, &zero)?],
        Function::Tan | Function::Sec => vec![ne(&cos(u)?, &zero)?],
        Function::Cot | Function::Csc => vec![ne(&sin(u)?, &zero)?],
        Function::Asin | Function::Acos => vec![ge(u, &minus_one)?, le(u, &one)?],
        Function::Asec | Function::Acsc => vec![or_(&[le(u, &minus_one)?, ge(u, &one)?])],
        Function::Acosh => vec![ge(u, &one)?],
        Function::Atanh => vec![gt(u, &minus_one)?, lt(u, &one)?],
        Function::Acoth => vec![or_(&[lt(u, &minus_one)?, gt(u, &one)?])],
        Function::Asech => vec![gt(u, &zero)?, le(u, &one)?],
        Function::Acsch | Function::Coth | Function::Csch => vec![ne(u, &zero)?],
        Function::LambertW => {
            let branch: Basic = e.args().get(1).cloned().unwrap_or_else(Basic::zero);
            if branch == zero {
                vec![ge(u, &branch_point()?)?]
            } else if branch == minus_one {
                vec![ge(u, &branch_point()?)?, lt(u, &zero)?]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    })
}

fn push_new(found: &mut Vec<Basic>, c: Basic) {
    if !found.contains(&c) {
        found.push(c);
    }
}

fn collect(e: &Basic, real: &BTreeSet<Basic>, found: &mut Vec<Basic>) -> PolyResult<()> {
    if !is_expr(e) {
        return Ok(());
    }
    if !matches!(
        e.head(),
        Head::Add | Head::Mul | Head::Pow | Head::Function(_) | Head::Undefined(_) | Head::Hyper | Head::MeijerG
    ) {
        // (sums, integrals, piecewise functions, ...: taken as defined)
        return Ok(());
    }
    for a in e.args() {
        collect(a, real, found)?;
    }
    if !e.free_symbols().iter().all(|s| real.contains(s)) {
        // (a parameter which may be complex: no real condition is written for it)
        return Ok(());
    }
    for c in own_conditions(e)? {
        push_new(found, c);
    }
    Ok(())
}

/// The conditions under which `e` is defined and real, its symbols in `real`
/// being real numbers: the argument of a logarithm positive, the base of a
/// power with an exponent which is not an integer nonnegative (positive
/// under a negative exponent; principal roots: `x**(1/3)` is not real at a
/// negative `x`), the base of a negative integer power nonzero, no pole of a
/// tangent, secant, cotangent or cosecant, the arguments of the inverse
/// trigonometric and hyperbolic functions in their real domains, the
/// argument of Lambert's function at least `-1/e` (and negative on the
/// branch `-1`). The other functions (`exp`, `sin`, `Abs`, ...) are defined
/// on the real line; those with poles of their own (`gamma`) are taken as
/// defined. A subexpression with a symbol outside `real` gets no condition
/// (`defined_where`).
pub fn defined_where(e: &Basic, real: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    collect(e, real, &mut found)?;
    found.retain(|c| !matches!(c.head(), Head::BooleanTrue));
    Ok(found)
}

/// The conditions under which a relation (or a membership) is defined
/// (`_atom_conditions`).
fn atom_conditions(atom: &Basic, real: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let expressions: &[Basic] = match atom.head() {
        Head::Not => return atom_conditions(&atom.args()[0], real),
        Head::Relational(_) => atom.args(),
        Head::Contains => &atom.args()[..1],
        _ => &[],
    };
    let mut found: Vec<Basic> = Vec::new();
    for e in expressions {
        for c in defined_where(e, real)? {
            push_new(&mut found, c);
        }
    }
    Ok(found)
}

fn argument(b: &Basic) -> PolyResult<&Basic> {
    if crate::core::logic::is_boolean(b) {
        Ok(b)
    } else {
        Err(PolyError::Type(format!("a condition is expected, not {}", b)))
    }
}

fn mapped(args: &[Basic], f: fn(&Basic) -> PolyResult<Basic>) -> PolyResult<Vec<Basic>> {
    args.iter().map(|a| f(argument(a)?)).collect()
}

/// The negation normal form: `And` and `Or` of relations (negated ones
/// reversed) and of negated other atoms (`_nnf`).
fn nnf(formula: &Basic) -> PolyResult<Basic> {
    let args: &[Basic] = formula.args();
    Ok(match formula.head() {
        Head::And => and_(&mapped(args, nnf)?),
        Head::Or => or_(&mapped(args, nnf)?),
        Head::Implies => or_(&[negated(argument(&args[0])?)?, nnf(argument(&args[1])?)?]),
        Head::Xor => {
            let mut result: Basic = argument(&args[0])?.clone();
            for a in &args[1..] {
                let a: &Basic = argument(a)?;
                result = or_(&[and_(&[result.clone(), not_(a)]), and_(&[not_(&result), a.clone()])]);
            }
            nnf(&result)?
        }
        Head::Equivalent => or_(&[and_(&mapped(args, nnf)?), and_(&mapped(args, negated)?)]),
        Head::Ite => {
            let (c, a, b) = (argument(&args[0])?, argument(&args[1])?, argument(&args[2])?);
            or_(&[and_(&[nnf(c)?, nnf(a)?]), and_(&[negated(c)?, nnf(b)?])])
        }
        Head::Not => negated(argument(&args[0])?)?,
        _ => formula.clone(),
    })
}

/// The negation normal form of `~formula` (`_negated`).
fn negated(formula: &Basic) -> PolyResult<Basic> {
    let args: &[Basic] = formula.args();
    Ok(match formula.head() {
        Head::And => or_(&mapped(args, negated)?),
        Head::Or => and_(&mapped(args, negated)?),
        Head::Not => nnf(argument(&args[0])?)?,
        Head::Implies | Head::Xor | Head::Equivalent | Head::Ite => negated(&nnf(formula)?)?,
        _ => not_(formula),
    })
}

/// The literals of a formula in negation normal form (`_literals`).
fn literals(formula: &Basic, found: &mut Vec<Basic>) {
    match formula.head() {
        Head::And | Head::Or => {
            for a in formula.args() {
                literals(a, found);
            }
        }
        Head::BooleanTrue | Head::BooleanFalse => {}
        _ => push_new(found, formula.clone()),
    }
}

fn has_or(formula: &Basic) -> bool {
    match formula.head() {
        Head::Or => true,
        Head::And => formula.args().iter().any(has_or),
        _ => false,
    }
}

/// The conjunctions of literals of the disjunctive normal form of a formula
/// in negation normal form; `None` past [`MAX_PIECES`] (`_dnf`).
fn dnf(formula: &Basic) -> Option<Vec<Vec<Basic>>> {
    match formula.head() {
        Head::Or => {
            let mut terms: Vec<Vec<Basic>> = Vec::new();
            for a in formula.args() {
                terms.extend(dnf(a)?);
                if terms.len() > MAX_PIECES {
                    return None;
                }
            }
            Some(terms)
        }
        Head::And => {
            let mut product: Vec<Vec<Basic>> = vec![Vec::new()];
            for a in formula.args() {
                let inner: Vec<Vec<Basic>> = dnf(a)?;
                let mut next: Vec<Vec<Basic>> = Vec::new();
                for left in &product {
                    for right in &inner {
                        let mut term: Vec<Basic> = left.clone();
                        term.extend(right.iter().filter(|c| !left.contains(c)).cloned());
                        next.push(term);
                    }
                }
                product = next;
                if product.len() > MAX_PIECES {
                    return None;
                }
            }
            Some(product)
        }
        Head::BooleanTrue => Some(vec![Vec::new()]),
        Head::BooleanFalse => Some(Vec::new()),
        _ => Some(vec![vec![formula.clone()]]),
    }
}

/// The conditions of definition of the literals.
type Conditions = Vec<(Basic, Vec<Basic>)>;

fn conditions_of<'a>(conditions: &'a Conditions, literal: &Basic) -> &'a [Basic] {
    conditions
        .iter()
        .find(|(l, _)| l == literal)
        .map_or(&[], |(_, c)| c.as_slice())
}

/// The formulas whose solutions together are the solutions of `formula`
/// under the domain rule (see the module), each read the same way by either
/// rule; `None` when the formula is so already (no disjunction, or
/// alternatives defined on the same set, or no rule). `real` are the symbols
/// which are real numbers: the conditions of definition are written for the
/// expressions in them only.
///
/// The formulas are conjunctions (for the rule `Formula`, with the conditions
/// under which the relations of the other alternatives are defined; with
/// either rule, with the conditions under which its inequations are defined,
/// which the solving paths would take for true where they are not); a formula
/// whose rules agree but which has a negation of a conjunction, a
/// disjunction, an implication, ... is returned in negation normal form, as
/// one piece (the negation of a relation undefined at a point is false
/// there). With the rule `Formula` and a disjunctive normal form of more than
/// 64 conjunctions, the formula with the conditions of all its relations, as
/// one piece; with the rule `Branch`, `None` then (the formula is solved as
/// it is) (`pieces_by_domain_rule`).
pub fn pieces_by_domain_rule(
    formula: &Basic,
    rule: Option<DomainRule>,
    real: &BTreeSet<Basic>,
) -> PolyResult<Option<Vec<Basic>>> {
    let Some(rule) = rule else { return Ok(None) };
    let normal: Basic = nnf(formula)?;
    // (a negation over a conjunction or a disjunction is moved to the relations: ~(Ne(x, 1) | (1/(x - 1) < -1))
    // was {1}, its negated relation with the denominator cleared, (x - 1)*x >= 0 & Ne(x, 1), true at the pole)
    let as_it_is: Option<Vec<Basic>> = if normal == *formula {
        None
    } else {
        Some(vec![normal.clone()])
    };
    let mut all: Vec<Basic> = Vec::new();
    literals(&normal, &mut all);
    let mut conditions: Conditions = Vec::new();
    for literal in &all {
        conditions.push((literal.clone(), atom_conditions(literal, real)?));
    }
    let same: bool = conditions
        .iter()
        .all(|(_, c)| c.len() == conditions[0].1.len() && c.iter().all(|one| conditions[0].1.contains(one)));
    if !has_or(&normal) || same {
        let inequations: Vec<Basic> = inequation_conditions(&all, &conditions);
        // (the relations are defined on the same set, which the conditions of an inequation are)
        if inequations.is_empty() {
            return Ok(as_it_is);
        }
        let mut parts: Vec<Basic> = vec![normal];
        parts.extend(inequations);
        return Ok(Some(vec![and_(&parts)]));
    }
    let mut every: Vec<Basic> = Vec::new();
    for (_, own) in &conditions {
        for c in own {
            push_new(&mut every, c.clone());
        }
    }
    let Some(terms) = dnf(&normal) else {
        return Ok(match rule {
            DomainRule::Formula => {
                let mut parts: Vec<Basic> = vec![normal];
                parts.extend(every);
                Some(vec![and_(&parts)])
            }
            DomainRule::Branch => None,
        });
    };
    let mut pieces: Vec<Basic> = Vec::new();
    for term in &terms {
        let mut parts: Vec<Basic> = term.clone();
        if rule == DomainRule::Formula {
            let own = |c: &Basic| term.iter().any(|l| conditions_of(&conditions, l).contains(c));
            parts.extend(every.iter().filter(|c| !own(c)).cloned());
        }
        parts.extend(inequation_conditions(term, &conditions));
        let piece: Basic = and_(&parts);
        if !matches!(piece.head(), Head::BooleanFalse) {
            push_new(&mut pieces, piece);
        }
    }
    Ok(Some(pieces))
}

/// The conditions of definition of the inequations among the literals,
/// written beside them: the solving paths take an inequation for true where
/// its sides are not real numbers (`Ne(asin(x), 0)` at `x = 4`, where
/// `asin(4)` is not real: `Ne(asin(x), 0) & Eq(sqrt(x), 2)` was `{4}`)
/// (`_inequation_conditions`).
fn inequation_conditions(literals: &[Basic], conditions: &Conditions) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for literal in literals {
        if matches!(literal.head(), Head::Relational(RelOp::Ne)) {
            for c in conditions_of(conditions, literal) {
                push_new(&mut found, c.clone());
            }
        }
    }
    found
}
