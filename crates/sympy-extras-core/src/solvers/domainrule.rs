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
//!
//! A relation is read by the solving paths as `lhs - rhs op 0`, in which terms
//! may have cancelled (`1/x < 1 + 1/x` is `-1 < 0` there), or normalised away
//! (`tan(x) < oo` is true): under either rule the relation holds only where
//! its sides are defined (`x != 0`, `cos(x) != 0`), so the conditions which the
//! difference lost ([`lost_conditions`]) are written beside it, and the
//! relation is replaced by its difference.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, is_expr};
use crate::core::logic::{and_, not_, or_};
use crate::core::relational::{ge, gt, le, lt, ne};
use crate::error::{value_error, PolyError, PolyResult};
use crate::sets::sets::contains;

/// How a Boolean combination is read where one of its relations is
/// undefined (see the module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainRule {
    Formula,
    Branch,
}

/// The most conjunctions a disjunctive normal form is written with.
const MAX_PIECES: usize = 64;

/// The longest finite sum or product whose terms get their conditions one by
/// one.
const MAX_TERMS: i64 = 32;

/// Whether the outermost function of `e` has poles (or cases, or bound
/// variables) of its own, whose conditions are written beside the relations
/// with it (`_POLES`).
fn has_own_poles(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Piecewise
            | Head::Sum
            | Head::Product
            | Head::Integral
            | Head::Function(
                Function::Gamma
                    | Function::LogGamma
                    | Function::PolyGamma
                    | Function::Zeta
                    | Function::Beta
                    | Function::Atan2
            )
    )
}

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
    let integers: Basic = Basic::atom(Head::Integers);
    let second: Option<&Basic> = e.args().get(1).filter(|v| is_expr(v));
    Ok(match f {
        Function::Gamma => vec![not_a_pole(u)?],
        // (log(gamma(u)) on the principal branch is real for u > 0 only: loggamma(-1/2) is 1.27 - pi*I)
        Function::LogGamma => vec![gt(u, &zero)?],
        Function::PolyGamma => match second {
            Some(v) if crate::core::expr::is_integer_class(u) && is(u, Predicate::nonnegative) == Some(true) => {
                vec![not_a_pole(v)?]
            }
            _ => Vec::new(),
        },
        Function::Zeta => match second {
            None => vec![ne(u, &one)?],
            // (Hurwitz's zeta: a polynomial in a at an integer s <= 0; real at a < 0 for an integer s only)
            Some(a) => vec![
                ne(u, &one)?,
                or_(&[
                    gt(a, &zero)?,
                    and_(&[
                        contains(&integers, u)?,
                        or_(&[le(u, &zero)?, not_(&contains(&integers, a)?)]),
                    ]),
                ]),
            ],
        },
        Function::Beta => {
            let b: &Basic = second.unwrap_or(u);
            // (gamma(a)*gamma(b)/gamma(a + b): at a pole a = -m, finite for an integer b > 0 with a + b <= 0 only,
            // beta(-1, 1) = -1, beta(-1, 2) = zoo)
            let mut found: Vec<Basic> = Vec::new();
            for (p, q) in [(u, b), (b, u)] {
                let total: Basic = crate::core::add::add(&[p.clone(), q.clone()])?;
                found.push(or_(&[
                    not_a_pole(p)?,
                    and_(&[contains(&integers, q)?, gt(q, &zero)?, le(&total, &zero)?]),
                ]));
            }
            found
        }
        Function::Atan2 => match second {
            Some(v) => vec![or_(&[ne(u, &zero)?, ne(v, &zero)?])],
            None => Vec::new(),
        },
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

/// `u` is no pole of the gamma function: not an integer `<= 0` (written so
/// that the solvers over the reals take it apart: `u > 0 | ~Contains(u,
/// Integers)`) (`_not_a_pole`).
fn not_a_pole(u: &Basic) -> PolyResult<Basic> {
    let integers: Basic = Basic::atom(Head::Integers);
    Ok(or_(&[gt(u, &Basic::zero())?, not_(&contains(&integers, u)?)]))
}

/// The conditions which are not `true`, once each (`_add`).
fn add_conditions(found: &mut Vec<Basic>, conditions: impl IntoIterator<Item = Basic>) {
    for c in conditions {
        if !matches!(c.head(), Head::BooleanTrue) {
            push_new(found, c);
        }
    }
}

/// The conditions under which a piecewise expression is defined: the
/// conditions of the first pair defined, those of each later one where the
/// earlier ones are false, the expression of each pair defined where it is the
/// value, and a condition which holds (a piecewise expression with no pair for
/// a point is undefined there, `nan`) (`_piecewise_conditions`).
fn piecewise_conditions(e: &Basic, real: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    let mut earlier: Vec<Basic> = Vec::new();
    for pair in e.args() {
        let (value, condition): (&Basic, &Basic) = (&pair.args()[0], &pair.args()[1]);
        let reached: Basic = and_(&earlier);
        let mut of_condition: Vec<Basic> = Vec::new();
        literals(&nnf(condition)?, &mut of_condition);
        let mut own: Vec<Basic> = Vec::new();
        for literal in &of_condition {
            add_conditions(&mut own, atom_conditions(literal, real)?);
        }
        if !own.is_empty() {
            add_conditions(&mut found, [or_(&[not_(&reached), and_(&own)])]);
        }
        let chosen: Basic = and_(&[reached, condition.clone()]);
        let of_value: Vec<Basic> = defined_where(value, real)?;
        if !of_value.is_empty() && !matches!(chosen.head(), Head::BooleanFalse) {
            add_conditions(&mut found, [or_(&[not_(&chosen), and_(&of_value)])]);
        }
        earlier.push(not_(condition));
    }
    add_conditions(&mut found, [not_(&and_(&earlier))]);
    Ok(found)
}

/// The conditions under which a sum, a product or an integral is defined, as
/// far as they are written: its bounds defined, the parts of its function free
/// of the bound variables defined (`1/x` in `Integral(t/x, (t, 0, 1))`), and
/// the terms of a finite sum or product with numeric bounds of at most 32 terms
/// defined. Convergence is not examined: an infinite sum, a product or an
/// improper integral is taken as convergent (`_bound_conditions`).
fn bound_conditions(e: &Basic, real: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    let function: &Basic = &e.args()[0];
    let mut bound: BTreeSet<Basic> = BTreeSet::new();
    let mut bounds: Vec<Basic> = Vec::new();
    let mut terms: Vec<Basic> = Vec::new();
    if matches!(e.head(), Head::Integral) {
        let (_, variable, limits) = crate::integrals::integral::parts(e);
        bound.insert(variable.clone());
        if let Some((a, b)) = limits {
            bounds.extend([a.clone(), b.clone()]);
        }
    } else {
        let limits = crate::concrete::expr_with_limits::limits(e);
        for (v, lo, hi) in &limits {
            bound.insert(v.clone());
            bounds.extend([lo.clone(), hi.clone()]);
        }
        if let [(v, lo, hi)] = limits.as_slice() {
            if let (Some(lo), Some(hi)) = (integer(lo), integer(hi)) {
                if hi.saturating_sub(lo) < MAX_TERMS {
                    for k in lo..=hi {
                        let rule: std::collections::HashMap<Basic, Basic> =
                            [(v.clone(), Basic::int(k))].into_iter().collect();
                        let term: Basic = crate::core::function::xreplace_evaluated(function, &rule)?;
                        if is_expr(&term) {
                            terms.push(term);
                        }
                    }
                }
            }
        }
    }
    for b in &bounds {
        add_conditions(&mut found, defined_where(b, real)?);
    }
    let outside: BTreeSet<Basic> = real.difference(&bound).cloned().collect();
    let mut inner: Vec<Basic> = Vec::new();
    collect(function, &outside, &mut inner)?;
    inner.retain(|c| !c.free_symbols().iter().any(|s| bound.contains(s)));
    add_conditions(&mut found, inner);
    for t in &terms {
        add_conditions(&mut found, defined_where(t, real)?);
    }
    Ok(found)
}

fn integer(e: &Basic) -> Option<i64> {
    if !crate::core::expr::is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}

fn collect(e: &Basic, real: &BTreeSet<Basic>, found: &mut Vec<Basic>) -> PolyResult<()> {
    if !is_expr(e) {
        return Ok(());
    }
    if matches!(e.head(), Head::Piecewise | Head::Integral | Head::Sum | Head::Product) {
        if e.free_symbols().iter().all(|s| real.contains(s)) {
            let conditions: Vec<Basic> = if matches!(e.head(), Head::Piecewise) {
                piecewise_conditions(e, real)?
            } else {
                bound_conditions(e, real)?
            };
            add_conditions(found, conditions);
        }
        return Ok(());
    }
    if e.is_pow()
        && e.args()[0].is_function(Function::Gamma)
        && is(&e.args()[1], Predicate::integer) == Some(true)
        && is(&e.args()[1], Predicate::negative) == Some(true)
    {
        // (1/gamma(u) is an entire function, 0 at the poles of gamma(u), as the core evaluates it)
        for a in e.args()[0].args() {
            collect(a, real, found)?;
        }
        return Ok(());
    }
    if !matches!(
        e.head(),
        Head::Add | Head::Mul | Head::Pow | Head::Function(_) | Head::Undefined(_) | Head::Hyper | Head::MeijerG
    ) {
        return Ok(());
    }
    for a in e.args() {
        collect(a, real, found)?;
    }
    if !e.free_symbols().iter().all(|s| real.contains(s)) {
        // (a parameter which may be complex: no real condition is written for it)
        return Ok(());
    }
    add_conditions(found, own_conditions(e)?);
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
/// branch `-1`), no pole of `gamma`, `digamma` and `polygamma` (an integer `<=
/// 0`), the argument of `loggamma` positive, `zeta(s)` at `s != 1` (and
/// Hurwitz's `zeta(s, a)` real), `beta` finite, `atan2` not at `(0, 0)`, a
/// piecewise expression with a pair for the point and that pair defined, the
/// bounds of a sum, a product or an integral and the parts of its function free
/// of the bound variables defined (the terms of a short finite sum with numeric
/// bounds each; convergence is not examined). The other functions (`exp`,
/// `sin`, `Abs`, ...) are taken as defined on the real line. A subexpression
/// with a symbol outside `real` gets no condition (`defined_where`).
pub fn defined_where(e: &Basic, real: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    collect(e, real, &mut found)?;
    Ok(found)
}

/// The relation as `lhs - rhs op 0`, evaluated; a relation between an
/// expression and `oo` or `-oo` as its truth where the expression is a real
/// number (`tan(x) < oo` is true, `Eq(1/x, oo)` false); `None` for another
/// infinite side (`_difference`).
fn difference(relation: &Basic) -> PolyResult<Option<Basic>> {
    let Head::Relational(op) = relation.head() else {
        return Ok(None);
    };
    let mut op: RelOp = *op;
    let (mut lhs, mut rhs) = (&relation.args()[0], &relation.args()[1]);
    let infinite = |e: &Basic| is(e, Predicate::infinite) == Some(true);
    if infinite(lhs) && !infinite(rhs) {
        (lhs, rhs) = (rhs, lhs);
        op = match op {
            RelOp::Lt => RelOp::Gt,
            RelOp::Le => RelOp::Ge,
            RelOp::Gt => RelOp::Lt,
            RelOp::Ge => RelOp::Le,
            same => same,
        };
    }
    if infinite(rhs) {
        if infinite(lhs) || !matches!(rhs.head(), Head::Infinity | Head::NegativeInfinity) {
            return Ok(None);
        }
        let truth: bool = match op {
            RelOp::Eq => false,
            RelOp::Ne => true,
            _ => matches!(op, RelOp::Lt | RelOp::Le) == matches!(rhs.head(), Head::Infinity),
        };
        return Ok(Some(crate::core::logic::boolean(truth)));
    }
    crate::solvers::transcendental::relation(op, &crate::core::add::sub(lhs, rhs)?, &Basic::zero()).map(Some)
}

/// The conditions of definition of the sides of a relation which the solving
/// paths, which read the relation as `lhs - rhs op 0`, do not see: those which
/// the difference lost because terms cancelled in it (`1/x < 1 + 1/x` is `-1 <
/// 0` there, true at `x = 0`; `sqrt(x) + x > sqrt(x) - 1` is `x + 1 > 0`, true
/// at `x = -1/2`; sympy/sympy#32063 IT2), and all of them when a side is
/// infinite (`tan(x) < oo` holds wherever `tan(x)` is defined, and only there).
/// Empty for another formula (`lost_conditions`).
pub fn lost_conditions(relation: &Basic, real: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    if !matches!(relation.head(), Head::Relational(_)) || !relation.args().iter().all(is_expr) {
        return Ok(Vec::new());
    }
    let own: Vec<Basic> = atom_conditions(relation, real)?;
    if own.is_empty() || relation.args().iter().any(|e| is(e, Predicate::infinite) == Some(true)) {
        return Ok(own);
    }
    let difference: Basic = crate::core::add::sub(&relation.args()[0], &relation.args()[1])?;
    let kept: Vec<Basic> = defined_where(&difference, real)?;
    Ok(own.into_iter().filter(|c| !kept.contains(c)).collect())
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

/// `Implies`, `Xor`, `Equivalent` and `ITE` written with `And`, `Or` and
/// `Not`, none of them evaluated: no pair of complementary relations is taken
/// for `True` (`(log(x) <= 0) ^ (log(x) > 0)` was read as `True`, true at `x =
/// -1`, where neither relation is defined) (`_expanded`).
fn expanded(formula: &Basic) -> PolyResult<Basic> {
    let node = |head: Head, args: Vec<Basic>| Basic::new(head, args);
    let not = |a: &Basic| Basic::new(Head::Not, vec![a.clone()]);
    if !matches!(
        formula.head(),
        Head::And | Head::Or | Head::Not | Head::Implies | Head::Xor | Head::Equivalent | Head::Ite
    ) {
        return Ok(formula.clone());
    }
    let args: Vec<Basic> = mapped(formula.args(), expanded)?;
    Ok(match formula.head() {
        Head::Implies => node(Head::Or, vec![not(&args[0]), args[1].clone()]),
        Head::Xor => {
            let mut result: Basic = args[0].clone();
            for a in &args[1..] {
                result = node(
                    Head::Or,
                    vec![
                        node(Head::And, vec![result.clone(), not(a)]),
                        node(Head::And, vec![not(&result), a.clone()]),
                    ],
                );
            }
            result
        }
        Head::Equivalent => {
            let negations: Vec<Basic> = args.iter().map(not).collect();
            node(Head::Or, vec![node(Head::And, args), node(Head::And, negations)])
        }
        Head::Ite => node(
            Head::Or,
            vec![
                node(Head::And, vec![args[0].clone(), args[1].clone()]),
                node(Head::And, vec![not(&args[0]), args[2].clone()]),
            ],
        ),
        head => node(head.clone(), args),
    })
}

/// The conjunctions of literals of the disjunctive normal form of an expanded
/// formula ([`expanded`]), negated when `positive` is false, with no
/// simplification across literals; `None` past [`MAX_PIECES`] (`_polar_dnf`).
fn polar_dnf(formula: &Basic, positive: bool) -> Option<Vec<Vec<Basic>>> {
    let disjunction: bool = matches!(formula.head(), Head::Or) == positive;
    match formula.head() {
        Head::Not => polar_dnf(&formula.args()[0], !positive),
        Head::And | Head::Or => {
            let mut inner: Vec<Vec<Vec<Basic>>> = Vec::new();
            for a in formula.args() {
                inner.push(polar_dnf(a, positive)?);
            }
            if disjunction {
                let terms: Vec<Vec<Basic>> = inner.into_iter().flatten().collect();
                return if terms.len() <= MAX_PIECES { Some(terms) } else { None };
            }
            let mut product: Vec<Vec<Basic>> = vec![Vec::new()];
            for part in &inner {
                let mut next: Vec<Vec<Basic>> = Vec::new();
                for left in &product {
                    for right in part {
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
        Head::BooleanTrue | Head::BooleanFalse => Some(if matches!(formula.head(), Head::BooleanTrue) == positive {
            vec![Vec::new()]
        } else {
            Vec::new()
        }),
        _ => Some(vec![vec![literal_of(formula, positive)]]),
    }
}

fn literal_of(atom: &Basic, positive: bool) -> Basic {
    if positive {
        atom.clone()
    } else {
        not_(atom)
    }
}

/// The literals of the negation normal form of an expanded formula, with no
/// simplification across them (`_polar_literals`).
fn polar_literals(formula: &Basic, positive: bool, found: &mut Vec<Basic>) {
    match formula.head() {
        Head::Not => polar_literals(&formula.args()[0], !positive, found),
        Head::And | Head::Or => {
            for a in formula.args() {
                polar_literals(a, positive, found);
            }
        }
        Head::BooleanTrue | Head::BooleanFalse => {}
        _ => push_new(found, literal_of(formula, positive)),
    }
}

/// Whether the negation normal form of an expanded formula has a disjunction
/// (`_polar_has_or`).
fn polar_has_or(formula: &Basic, positive: bool) -> bool {
    match formula.head() {
        Head::Not => polar_has_or(&formula.args()[0], !positive),
        Head::And | Head::Or => {
            (matches!(formula.head(), Head::Or) == positive && formula.args().len() > 1)
                || formula.args().iter().any(|a| polar_has_or(a, positive))
        }
        _ => false,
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
    let expanded: Basic = expanded(formula)?;
    let mut all: Vec<Basic> = Vec::new();
    polar_literals(&expanded, true, &mut all);
    let mut conditions: Conditions = Vec::new();
    for literal in &all {
        conditions.push((literal.clone(), atom_conditions(literal, real)?));
    }
    let same: bool = conditions
        .iter()
        .all(|(_, c)| c.len() == conditions[0].1.len() && c.iter().all(|one| conditions[0].1.contains(one)));
    let mut every: Vec<Basic> = Vec::new();
    for (_, own) in &conditions {
        add_conditions(&mut every, own.iter().cloned());
    }
    let mut kept: Vec<Basic> = Vec::new();
    literals(&normal, &mut kept);
    // (the relations whose difference of the sides lost conditions, by that difference, the conditions beside them
    // (inequation_conditions): 1/(x - pi) > 1/(x - pi) - 1 is 1 > 0 where Ne(x - pi, 0), sympy/sympy#32063 IT2)
    let mut differences: HashMap<Basic, Basic> = HashMap::new();
    for literal in &all {
        if !lost_conditions(literal, real)?.is_empty() {
            if let Some(found) = difference(literal)? {
                differences.insert(literal.clone(), found);
            }
        }
    }
    let by_differences = |b: &Basic| -> PolyResult<Basic> {
        if differences.is_empty() {
            return Ok(b.clone());
        }
        crate::core::function::xreplace_evaluated(b, &differences)
    };
    // (relations whose conditions the negation normal form lost, a pair of complementary ones taken for True or
    // False)
    let lost: bool = conditions.iter().any(|(l, own)| !own.is_empty() && !kept.contains(l));
    if !polar_has_or(&expanded, true) || same {
        let inequations: Vec<Basic> = inequation_conditions(&all, &conditions, real)?;
        if lost {
            // (the relations are defined on the same set, or the formula is a conjunction: it is undefined where one
            // of them is, by either rule)
            let mut parts: Vec<Basic> = vec![by_differences(&normal)?];
            parts.extend(every);
            parts.extend(inequations);
            return Ok(Some(vec![and_(&parts)]));
        }
        // (the relations are defined on the same set, which the conditions of an inequation are)
        if inequations.is_empty() {
            return Ok(as_it_is);
        }
        let mut parts: Vec<Basic> = vec![by_differences(&normal)?];
        parts.extend(inequations);
        return Ok(Some(vec![and_(&parts)]));
    }
    let Some(terms) = polar_dnf(&expanded, true) else {
        return Ok(match rule {
            DomainRule::Formula => {
                let mut parts: Vec<Basic> = vec![by_differences(&normal)?];
                parts.extend(every);
                Some(vec![and_(&parts)])
            }
            DomainRule::Branch => None,
        });
    };
    let mut pieces: Vec<Basic> = Vec::new();
    for term in &terms {
        let mut parts: Vec<Basic> = term.iter().map(by_differences).collect::<PolyResult<_>>()?;
        if rule == DomainRule::Formula {
            let own = |c: &Basic| term.iter().any(|l| conditions_of(&conditions, l).contains(c));
            parts.extend(every.iter().filter(|c| !own(c)).cloned());
        }
        parts.extend(inequation_conditions(term, &conditions, real)?);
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
/// `asin(4)` is not real: `Ne(asin(x), 0) & Eq(sqrt(x), 2)` was `{4}`), and
/// those of the relations with a function with poles or cases of its own
/// ([`has_own_poles`]), which the core evaluates at a pole (`loggamma(0)` is
/// `oo`, `gamma(-1)` is `zoo`): `(loggamma(x) >= 0) | (sqrt(x) <= 1)` had `0`;
/// and the conditions which the difference of the sides of a relation lost
/// ([`lost_conditions`]: `1/x < 1 + 1/x` was true at `x = 0`,
/// sympy/sympy#32063 IT2) (`_inequation_conditions`).
fn inequation_conditions(
    literals: &[Basic],
    conditions: &Conditions,
    real: &BTreeSet<Basic>,
) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for literal in literals {
        if matches!(literal.head(), Head::Relational(RelOp::Ne)) || literal.preorder().iter().any(has_own_poles) {
            for c in conditions_of(conditions, literal) {
                push_new(&mut found, c.clone());
            }
        } else {
            let lost: Vec<Basic> = lost_conditions(literal, real)?;
            for c in conditions_of(conditions, literal) {
                if lost.contains(c) {
                    push_new(&mut found, c.clone());
                }
            }
        }
    }
    Ok(found)
}
