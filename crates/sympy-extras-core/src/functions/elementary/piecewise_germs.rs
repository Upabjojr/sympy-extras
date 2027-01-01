//! Port of `sympy_extras/functions/elementary/_piecewise_germs.py`: the germ
//! of a `Piecewise` at a point, what it is next to the point, for the series.
//!
//! The series of an expression at `x = 0` depends on its values next to 0
//! only. A `Piecewise` there is the branch whose condition holds for the small
//! positive `x` (the series driver brings every point and direction to `0` from
//! the right), the conditions before it failing there: the condition of each
//! branch is replaced by its truth next to 0, a condition on the parameters
//! alone (`y < 1`, `y > 0` for `x < y`) where that truth depends on them.
//! [`condition_near_zero`] decides a relation `p(x) op q(x)` from the leading
//! term of the part of `p - q` with `x` in it: a part which tends to 0 leaves
//! the sign of the rest, which decides the relation, and its own sign at the
//! boundary where the rest vanishes (`x < y` holds next to 0 for `y > 0`, and
//! fails at `y = 0`); a part which grows decides alone.
//!
//! SymPy's `Piecewise._eval_nseries` returns the `Piecewise` of the series of
//! the branches, a node which the series of a product, a power or a function
//! reads as one term: only its leading term was kept, and `Piecewise((exp(x), x
//! < 1), (cos(x), True))*sin(x)` had the series `x + O(x**3)` instead of `x +
//! x**2 + O(x**3)` (sympy/sympy#32181 PI2). [`piecewise_series`] replaces each
//! `Piecewise` by its germ and, when a `Piecewise` is left (conditions on the
//! parameters, or conditions in `x` not decided), brings it to the top
//! (`piecewise_fold`) and expands each branch on its own: the series is the
//! `Piecewise` of the series of the branches, under conditions which are free
//! of `x` where they are decided.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use super::piecewise::{piecewise, piecewise_fold};
use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_coeff_add, is, is_expr};
use crate::core::logic::{and_, false_, is_boolean, not_, or_, true_};
use crate::core::mul::neg;
use crate::core::relational::evaluate_relation;
use crate::core::subs::subs;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};

/// How often a part of the difference which tends to a nonzero constant is
/// moved to the other side (`_SHIFTS`).
const SHIFTS: usize = 2;

/// The most rounds of [`piecewise_germs`] (one per level of nesting)
/// (`_ROUNDS`).
const ROUNDS: usize = 8;

fn is_piecewise(e: &Basic) -> bool {
    matches!(e.head(), Head::Piecewise)
}

/// Whether `e` has a `Piecewise` with `x` in it (`has_piecewise_of`).
pub fn has_piecewise_of(e: &Basic, x: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|node| is_piecewise(node) && node.free_symbols().contains(x))
}

/// `1` or `-1` for a sign which the assumptions decide, else `0` (`_sign`).
fn sign_of(c: &Basic) -> i32 {
    if is(c, Predicate::positive) == Some(true) {
        1
    } else if is(c, Predicate::negative) == Some(true) {
        -1
    } else {
        0
    }
}

/// How a part behaves for the small positive `x` (`_behaviour`).
enum Behaviour {
    /// It tends to 0 with the sign (0: not decided).
    Vanishes(i32),
    /// It grows to the infinity of the sign.
    Grows(i32),
    /// It tends to the constant.
    Tends(Basic),
}

/// How `part` behaves for the small positive `x`, by its leading term
/// `c*x**k*log(x)**m`; `None` when the leading term is not found or not of that
/// form (`_behaviour`).
fn behaviour(part: &Basic, x: &Basic) -> PolyResult<Option<Behaviour>> {
    let leading: Basic = match crate::core::series::as_leading_term(part, std::slice::from_ref(x), None, &Basic::one())
    {
        Ok(v) => v,
        Err(PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => {
            return Ok(None)
        }
        Err(e) => return Err(e),
    };
    let big: Basic = Dummy::new("L", &[(Predicate::positive, true)]).0;
    let logarithm: Basic = Basic::new(Head::Function(Function::Log), vec![x.clone()]);
    let leading: Basic = subs(&leading, &logarithm, &neg(&big)?)?;
    if !is_expr(&leading) {
        return Ok(None);
    }
    let (c, k) = crate::solvers::solvers::as_coeff_exponent(&leading, x)?;
    if c.free_symbols().contains(x) || !k.is_number_class() || is(&k, Predicate::extended_real) != Some(true) {
        return Ok(None);
    }
    let logarithmic: bool = c.free_symbols().contains(&big);
    let sign: i32 = if logarithmic {
        let (coefficient, m) = crate::solvers::solvers::as_coeff_exponent(&c, &big)?;
        if coefficient.free_symbols().contains(&big)
            || !m.is_number_class()
            || is(&m, Predicate::positive) != Some(true)
        {
            return Ok(None);
        }
        sign_of(&coefficient)
    } else {
        sign_of(&c)
    };
    if is(&k, Predicate::positive) == Some(true) {
        return Ok(Some(Behaviour::Vanishes(sign)));
    }
    if is(&k, Predicate::negative) == Some(true) || logarithmic {
        return Ok(Some(Behaviour::Grows(sign)));
    }
    Ok(Some(Behaviour::Tends(c)))
}

/// The relation with its sides exchanged (`_REVERSED`).
fn reversed(op: RelOp) -> RelOp {
    match op {
        RelOp::Eq => RelOp::Eq,
        RelOp::Ne => RelOp::Ne,
        RelOp::Lt => RelOp::Gt,
        RelOp::Le => RelOp::Ge,
        RelOp::Gt => RelOp::Lt,
        RelOp::Ge => RelOp::Le,
    }
}

/// `fixed op 0`, with the number of `fixed` on the right and the rest written
/// without a leading minus sign (`y > 0` rather than `-y < 0`)
/// (`_versus_zero`).
fn versus_zero(op: RelOp, fixed: &Basic) -> PolyResult<Basic> {
    let (number, rest) = as_coeff_add(fixed);
    if crate::core::printing::could_extract_minus_sign(&rest) {
        return evaluate_relation(reversed(op), &neg(&rest)?, &number);
    }
    evaluate_relation(op, &rest, &neg(&number)?)
}

/// A relation in `x` for the small positive `x` (see [`condition_near_zero`])
/// (`_relation_near_zero`).
fn relation_near_zero(c: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Head::Relational(op) = c.head() else {
        return Ok(None);
    };
    let op: RelOp = *op;
    let difference: Basic = sub(&c.args()[0], &c.args()[1])?;
    let terms: Vec<Basic> = if difference.is_add() {
        difference.args().to_vec()
    } else {
        vec![difference]
    };
    let (with, without): (Vec<Basic>, Vec<Basic>) = terms.into_iter().partition(|t| t.free_symbols().contains(x));
    let (mut fixed, mut moving): (Basic, Basic) = (add(&without)?, add(&with)?);
    for _ in 0..=SHIFTS {
        if moving == Basic::zero() {
            return versus_zero(op, &fixed).map(Some);
        }
        let Some(found) = behaviour(&moving, x)? else {
            return Ok(None);
        };
        let (grows, sign): (bool, i32) = match found {
            Behaviour::Tends(constant) => {
                // the part tends to a constant: moved to the other side
                fixed = add(&[fixed, constant.clone()])?;
                moving = sub(&moving, &constant)?;
                continue;
            }
            Behaviour::Grows(sign) => (true, sign),
            Behaviour::Vanishes(sign) => (false, sign),
        };
        let parameters: bool = moving.free_symbols().iter().any(|s| s != x);
        if matches!(op, RelOp::Eq | RelOp::Ne) {
            if sign == 0 && parameters {
                // (a coefficient which vanishes for some values of the parameters: Eq(x*y, 0) at y = 0)
                return Ok(None);
            }
            // the part is not zero next to 0 (its leading term is not), and moves away from any value
            return Ok(Some(if op == RelOp::Eq { false_() } else { true_() }));
        }
        let smaller: bool = matches!(op, RelOp::Lt | RelOp::Le);
        if grows {
            if sign == 0 {
                return Ok(None);
            }
            return Ok(Some(if (sign < 0) == smaller { true_() } else { false_() }));
        }
        if parameters || sign == 0 {
            // the part tends to 0 whatever the parameters: the rest decides where it is not zero
            if is(&fixed, Predicate::zero) != Some(false) {
                return Ok(None);
            }
            return versus_zero(if smaller { RelOp::Lt } else { RelOp::Gt }, &fixed).map(Some);
        }
        // fixed + part < 0 next to 0: fixed < 0, or fixed = 0 and the part negative there
        let strict: RelOp = match (smaller, sign > 0) {
            (true, true) => RelOp::Lt,
            (true, false) => RelOp::Le,
            (false, true) => RelOp::Ge,
            (false, false) => RelOp::Gt,
        };
        return versus_zero(strict, &fixed).map(Some);
    }
    Ok(None)
}

/// The condition `c` for every small positive `x`: a condition without `x`
/// (`true`, `false` or one on the parameters), `None` when it is not decided (an
/// atom which is no relation, a leading term which is not found, a sign which
/// depends on the parameters at a boundary) (`condition_near_zero`).
pub fn condition_near_zero(c: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !c.free_symbols().contains(x) {
        return Ok(Some(c.clone()));
    }
    match c.head() {
        Head::And | Head::Or => {
            let mut parts: Vec<Basic> = Vec::new();
            for a in c.args() {
                if !(is_boolean(a) || a.is_symbol()) {
                    return Ok(None);
                }
                match condition_near_zero(a, x)? {
                    Some(part) => parts.push(part),
                    None => return Ok(None),
                }
            }
            Ok(Some(if matches!(c.head(), Head::And) {
                and_(&parts)
            } else {
                or_(&parts)
            }))
        }
        Head::Not => Ok(condition_near_zero(&c.args()[0], x)?.map(|decided| not_(&decided))),
        _ => relation_near_zero(c, x),
    }
}

/// The `Piecewise` `p` for the small positive `x`: its branches with the
/// conditions of [`condition_near_zero`], those which fail dropped and those
/// after one which holds too, so that a single branch is its expression; `None`
/// when a condition is not decided or no branch holds next to 0
/// (`piecewise_germ`).
pub fn piecewise_germ(p: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for pair in p.args() {
        let [expr, cond] = pair.args() else {
            return Ok(None);
        };
        let Some(condition) = condition_near_zero(cond, x)? else {
            return Ok(None);
        };
        if matches!(condition.head(), Head::BooleanFalse) {
            continue;
        }
        let last: bool = matches!(condition.head(), Head::BooleanTrue);
        pairs.push((expr.clone(), condition));
        if last {
            break;
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    piecewise(&pairs).map(Some)
}

/// `e` with each `Piecewise` in `x` replaced by its germ next to `0` on the
/// right ([`piecewise_germ`]) where it is found; a `Piecewise` inside a branch
/// which is kept is replaced in the next round (`piecewise_germs`).
pub fn piecewise_germs(e: &Basic, x: &Basic) -> PolyResult<Basic> {
    let mut e: Basic = e.clone();
    for _ in 0..ROUNDS {
        let mut rules: HashMap<Basic, Basic> = HashMap::new();
        for node in e.preorder() {
            if is_piecewise(&node) && node.free_symbols().contains(x) && !rules.contains_key(&node) {
                if let Some(germ) = piecewise_germ(&node, x)?.filter(|germ| *germ != node) {
                    rules.insert(node, germ);
                }
            }
        }
        if rules.is_empty() {
            return Ok(e);
        }
        let replaced: Basic = crate::core::function::xreplace_evaluated(&e, &rules)?;
        if !is_expr(&replaced) {
            return Ok(e);
        }
        e = replaced;
    }
    Ok(e)
}

/// The series of `e` at `x = 0` from the right for an `e` with a `Piecewise` in
/// `x` (the driver [`crate::core::series::series`] calls it there): the series
/// of the germs ([`piecewise_germs`]), or, when a `Piecewise` is left, the
/// `Piecewise` of the series of the branches of `e` brought to the top. `None`
/// when `e` cannot be brought to that form (`piecewise_series`).
pub fn piecewise_series(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let expand = |f: &Basic| crate::core::series::series(f, Some(x), &Basic::zero(), n, "+", logx, cdir);
    let germ: Basic = piecewise_germs(e, x)?;
    if !has_piecewise_of(&germ, x) {
        return expand(&germ).map(Some);
    }
    let folded: Basic = piecewise_fold(&germ, Some(true))?;
    if !is_piecewise(&folded) {
        return Ok(None);
    }
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for pair in folded.args() {
        let [expr, cond] = pair.args() else {
            return Ok(None);
        };
        if has_piecewise_of(expr, x) {
            return Ok(None);
        }
        pairs.push((expand(expr)?, cond.clone()));
    }
    piecewise(&pairs).map(Some)
}

/// `Piecewise._eval_nseries`: the series of the branch which holds next to 0 on
/// the side of `cdir`. An error when no single branch does: SymPy's `Piecewise`
/// of the series of the branches is one term for the series of a product, a
/// power or a function, which kept its leading term only (sympy/sympy#32181
/// PI2); the series driver brings such a `Piecewise` to the top and expands each
/// branch instead.
pub fn piecewise_nseries(p: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Basic> {
    let germ: Option<Basic> = if is(cdir, Predicate::negative) == Some(true) {
        // (from the left: x -> -x, the germ on the right)
        let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
        let flipped: Basic = subs(p, x, &neg(&t)?)?;
        let found: Option<Basic> = if is_piecewise(&flipped) {
            piecewise_germ(&flipped, &t)?
        } else {
            Some(flipped).filter(is_expr)
        };
        match found {
            Some(f) => Some(subs(&f, &t, &neg(x)?)?).filter(is_expr),
            None => None,
        }
    } else {
        piecewise_germ(p, x)?
    };
    match germ {
        Some(g) if !is_piecewise(&g) => crate::core::series::eval_nseries(&g, x, n, logx, cdir),
        _ => Err(PolyError::NotImplemented(format!(
            "the series of {} in {}: no branch holds next to the point",
            p, x
        ))),
    }
}
