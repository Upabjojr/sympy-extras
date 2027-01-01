//! Port of `sympy_extras/solvers/inequalities_logarithmic.py`: relations in one
//! real unknown solved by taking logarithms.
//!
//! Two equivalences on the set `D` where the relation is defined
//! ([`super::domainrule::defined_where`]):
//!
//! * **Products of positive powers.** When both sides are products of factors
//!   which are positive wherever they are defined (positive constants,
//!   `exp(u)`, powers `b**e` whose exponent holds the unknown, which are defined
//!   for `b > 0` only), the logarithm, which is strictly increasing, keeps the
//!   relation, and the logarithm of each side is the sum of `e*log(b)` over its
//!   factors: `2**x > 3**x` is `x*log(2) > x*log(3)`, that is `x < 0`; `x**x > 1`
//!   is `x*log(x) > 0` with `x > 0`, that is `x > 1`. (The kernel reduction of
//!   [`super::transcendental`] takes one exponential base at a time, and left
//!   these as a `ConditionSet`.)
//!
//! * **Sums of logarithms.** When the relation is `sum(c_i*log(u_i)) + K op 0`
//!   with the `c_i` rational multiples `lambda*r_i` of one constant and `K` free
//!   of the unknown, on `D` (every `u_i > 0`) the sum is
//!   `lambda*log(prod(u_i**r_i))`, and the relation is the algebraic one
//!   `prod(u_i**r_i) op exp(-K/lambda)` (`op` reversed for a negative `lambda`,
//!   the negative powers moved to the other side): `log(x, 2) + log(x - 2, 2) <
//!   3` is `x*(x - 2) < 8` with `x > 2`, the interval `(2, 4)`, where the
//!   isolation of the roots of the transcendental function gave a
//!   `TranscendentalRoot` at 4.
//!
//! Each step is an equivalence on `D`, and `D` is written beside the new
//! relation, so that the solutions are exact; a relation of another form gives
//! `None`.

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use super::domainrule::defined_where;
use super::inequalities::{has_condition_set, reversed_op, solution_set};
use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_independent, factors_of, is_false, is_true, terms_of};
use crate::core::function::expand_default as expand;
use crate::core::logic::{and_, or_};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::relational::{eq, evaluate_relation, gt, lt, ne};
use crate::error::PolyResult;
use crate::functions::elementary::exponential::{exp, log};
use crate::numbers::{rat_is_negative, Rat};
use crate::sets::sets::reals;

/// `_solve`.
fn solve(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Some(found) = solution_set(formula, x, &reals())? else {
        return Ok(None);
    };
    if !has_condition_set(&found) {
        return Ok(Some(found));
    }
    let Some(split) = by_signs_of_factors(formula, x)? else {
        return Ok(None);
    };
    Ok(solution_set(&split, x, &reals())?.filter(|found| !has_condition_set(found)))
}

/// A relation `f*g op 0` (two factors with `x`, beside a constant one) by the
/// signs of the factors: `f*g > 0` is `(f > 0) & (g > 0)` or `(f < 0) & (g < 0)`,
/// with the conditions under which `f*g` is defined beside them (the formula is
/// false where a factor is not defined, also where the other one is 0). The other
/// conditions of the conjunction are kept; `None` for another formula
/// (`_by_signs_of_factors`).
fn by_signs_of_factors(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let zero: Basic = Basic::zero();
    let conjuncts: Vec<Basic> = if matches!(formula.head(), Head::And) {
        formula.args().to_vec()
    } else {
        vec![formula.clone()]
    };
    let (relations, others): (Vec<Basic>, Vec<Basic>) = conjuncts
        .into_iter()
        .partition(|c| matches!(c.head(), Head::Relational(_)) && c.args()[1] == zero && c.args()[0].is_mul());
    let [relation] = relations.as_slice() else {
        return Ok(None);
    };
    let Head::Relational(op) = relation.head() else {
        return Ok(None);
    };
    let (constant, product) = as_independent(&relation.args()[0], x, false)?;
    let factors: Vec<Basic> = factors_of(&product);
    let [f, g] = factors.as_slice() else {
        return Ok(None);
    };
    let positive_constant: bool = is_true(&constant, Predicate::positive);
    if !is_false(&constant, Predicate::zero) || !(positive_constant || is_true(&constant, Predicate::negative)) {
        return Ok(None);
    }
    let op: RelOp = if positive_constant { *op } else { reversed_op(*op) };
    let (f_above, f_below): (Basic, Basic) = (gt(f, &zero)?, lt(f, &zero)?);
    let (g_above, g_below): (Basic, Basic) = (gt(g, &zero)?, lt(g, &zero)?);
    let positive: Basic = or_(&[
        and_(&[f_above.clone(), g_above.clone()]),
        and_(&[f_below.clone(), g_below.clone()]),
    ]);
    let negative: Basic = or_(&[and_(&[f_above, g_below]), and_(&[f_below, g_above])]);
    let vanishing: Basic = or_(&[eq(f, &zero)?, eq(g, &zero)?]);
    let signs: Basic = match op {
        RelOp::Gt => positive,
        RelOp::Lt => negative,
        RelOp::Ge => or_(&[positive, vanishing]),
        RelOp::Le => or_(&[negative, vanishing]),
        RelOp::Eq => vanishing,
        RelOp::Ne => and_(&[ne(f, &zero)?, ne(g, &zero)?]),
    };
    let mut parts: Vec<Basic> = vec![signs];
    parts.extend(defined_where(&product, &BTreeSet::from([x.clone()]))?);
    parts.extend(others);
    Ok(Some(and_(&parts)))
}

/// The logarithm of a product of factors positive wherever they are defined, as a
/// sum of `e*log(b)`, and whether a factor is a power whose exponent holds `x` (or
/// an exponential of it); `None` for another expression
/// (`_logarithm_of_positive`).
fn logarithm_of_positive(side: &Basic, x: &Basic) -> PolyResult<Option<(Basic, bool)>> {
    let mut terms: Vec<Basic> = Vec::new();
    let mut exponential: bool = false;
    for f in factors_of(side) {
        if !f.has(x) {
            if !is_true(&f, Predicate::positive) {
                return Ok(None);
            }
            terms.push(log(&f)?);
            continue;
        }
        if f.is_function(Function::Exp) {
            terms.push(f.args()[0].clone());
            exponential = true;
            continue;
        }
        if f.is_pow() && f.args()[1].has(x) {
            let (base, exponent): (&Basic, &Basic) = (&f.args()[0], &f.args()[1]);
            // (positive wherever the power is defined: Abs(x)**(1/x) is defined where x != 0 and Abs(x) > 0)
            if !is_true(base, Predicate::positive)
                && !defined_where(&f, &BTreeSet::from([x.clone()]))?.contains(&gt(base, &Basic::zero())?)
            {
                return Ok(None);
            }
            terms.push(mul(&[exponent.clone(), log(base)?])?);
            exponential = true;
            continue;
        }
        return Ok(None);
    }
    Ok(Some((add(&terms)?, exponential)))
}

/// The real solutions of a relation between two products of factors positive
/// wherever they are defined, one of them a power with the unknown in its
/// exponent: the relation between their logarithms on the set where it is
/// defined. `None` for another formula. `2**x > 3**x` is `(-oo, 0)`, `Abs(x)**x >
/// 1` is `(-1, 0) | (1, oo)` (`solve_by_logarithms`).
pub fn solve_by_logarithms(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Head::Relational(op) = formula.head() else {
        return Ok(None);
    };
    if !formula.free_symbols().iter().eq([x]) {
        return Ok(None);
    }
    let (lhs, rhs): (&Basic, &Basic) = (&formula.args()[0], &formula.args()[1]);
    let (Some((left, left_power)), Some((right, right_power))) =
        (logarithm_of_positive(lhs, x)?, logarithm_of_positive(rhs, x)?)
    else {
        return Ok(None);
    };
    if !(left_power || right_power) {
        return Ok(None);
    }
    let unknown: BTreeSet<Basic> = BTreeSet::from([x.clone()]);
    let mut parts: Vec<Basic> = vec![evaluate_relation(*op, &expand(&left)?, &expand(&right)?)?];
    parts.extend(defined_where(lhs, &unknown)?);
    parts.extend(defined_where(rhs, &unknown)?);
    solve(&and_(&parts), x)
}

/// `sum(c_i*log(u_i)) + K`.
struct Logarithms {
    /// The pairs `(c_i, u_i)`, `c_i` constant.
    pairs: Vec<(Basic, Basic)>,
    /// `K`, free of the unknown.
    constant: Basic,
}

/// `e` as [`Logarithms`]; `None` when `x` occurs elsewhere (`_logarithms`).
fn logarithms(e: &Basic, x: &Basic) -> PolyResult<Option<Logarithms>> {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let mut constant: Basic = Basic::zero();
    for t in terms_of(&expand(e)?) {
        if !t.has(x) {
            constant = add(&[constant, t])?;
            continue;
        }
        let (c, rest) = as_independent(&t, x, false)?;
        if !rest.is_function(Function::Log) || c.has(x) {
            return Ok(None);
        }
        pairs.push((c, rest.args()[0].clone()));
    }
    Ok(Some(Logarithms { pairs, constant }))
}

/// The real solutions of a relation `sum(c_i*log(u_i)) + K op 0` with two
/// logarithms or more, their coefficients rational multiples of one constant:
/// `prod(u_i**r_i) op exp(-K/lambda)` with every `u_i > 0`. `None` for another
/// formula. `log(x, 2) + log(x - 2, 2) < 3` is `(2, 4)`
/// (`solve_by_combined_logarithms`).
pub fn solve_by_combined_logarithms(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Head::Relational(op) = formula.head() else {
        return Ok(None);
    };
    if !formula.free_symbols().iter().eq([x]) {
        return Ok(None);
    }
    let difference: Basic = sub(&formula.args()[0], &formula.args()[1])?;
    let Some(Logarithms { pairs, constant }) = logarithms(&difference, x)? else {
        return Ok(None);
    };
    if pairs.len() < 2 {
        return Ok(None);
    }
    let scale: &Basic = &pairs[0].0;
    let positive_scale: bool = is_true(scale, Predicate::positive);
    if !is_false(scale, Predicate::zero) || !(positive_scale || is_true(scale, Predicate::negative)) {
        return Ok(None);
    }
    let mut ratios: Vec<Rat> = Vec::new();
    for (c, _) in &pairs {
        match div(c, scale)?.head() {
            Head::Rational { value, .. } => ratios.push(value.clone()),
            _ => return Ok(None),
        }
    }
    let op: RelOp = if positive_scale { *op } else { reversed_op(*op) };
    let mut above: Basic = Basic::one();
    let mut below: Basic = exp(&div(&neg(&constant)?, scale)?)?;
    let mut conditions: Vec<Basic> = Vec::new();
    for (r, (_, u)) in ratios.iter().zip(&pairs) {
        if rat_is_negative(r) || r.is_zero() {
            below = mul(&[below, pow(u, &Basic::from_rational(-r.clone()))?])?;
        } else {
            above = mul(&[above, pow(u, &Basic::from_rational(r.clone()))?])?;
        }
        conditions.push(gt(u, &Basic::zero())?);
    }
    let unknown: BTreeSet<Basic> = BTreeSet::from([x.clone()]);
    for t in terms_of(&difference) {
        conditions.extend(defined_where(&t, &unknown)?);
    }
    let mut parts: Vec<Basic> = vec![evaluate_relation(op, &above, &below)?];
    parts.extend(conditions);
    solve(&and_(&parts), x)
}
