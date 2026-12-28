//! Port of `sympy_extras/concrete/zetasums.py`: series of values of the
//! Riemann zeta function at integers, `sum_k c(k) zeta(alpha k + beta)`,
//! summed by exchanging the sums.
//!
//! For `alpha k + beta >= 2` on the range, `zeta(alpha k + beta) - 1 =
//! sum_{n >= 2} n**(-alpha k - beta)`, so that `sum_{k >= L} c(k)
//! (zeta(alpha k + beta) - 1) = sum_{n >= 2} n**(-beta) G(n**(-alpha))`,
//! `G(y) = sum_{k >= L} c(k) y**k`, when the power series `G` converges
//! absolutely at `y = 2**(-alpha)` (then the double series converges
//! absolutely and the sums may be exchanged). `G` is found by the summation
//! of the core (a geometric or a rational times geometric series for the
//! usual `c`), and the outer sum of `n**(-beta) G(n**(-alpha))` too (a
//! rational function of `n` for those): `sum_{k >= 2} (zeta(k) - 1) =
//! sum_{n >= 2} 1/(n(n - 1)) = 1`. The remaining `sum_k c(k)` (the `1` of
//! `zeta - 1`) is summed on its own and must converge.
//!
//! The coefficients `c(k)` here are free of other symbols: a parameter would
//! make the condition of convergence of `G` a condition of the answer, which
//! is not given.

use super::eulersums::{single_finite_value, sub_sum};
use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, terms_of};
use crate::core::function::{derivative, expand_method as expand};
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::orderedmap::OrderedMap;

use super::qhyper::integer_class;

/// `(alpha, beta)` with `e == alpha*k + beta`, integers, `alpha > 0`
/// (`_linear`).
fn linear(e: &Basic, k: &Basic) -> PolyResult<Option<(i64, i64)>> {
    let alpha: Basic = derivative(e, k)?;
    let beta: Basic = expand(&sub(e, &mul(&[alpha.clone(), k.clone()])?)?)?;
    Ok(match (integer_class(&alpha), integer_class(&beta)) {
        (Some(alpha), Some(beta)) if alpha > 0 => Some((alpha, beta)),
        _ => None,
    })
}

/// `G(y) = Sum(c*y**k, (k, start, oo))` with the branch of its value which
/// holds for `0 < y <= 2**-alpha`, and `y` (`_inner_series`).
fn inner_series(c: &Basic, k: &Basic, start: i64, alpha: i64) -> PolyResult<Option<(Basic, Basic)>> {
    let y: Basic = Dummy::new("y", &[(Predicate::positive, true)]).0;
    let Some(mut value) = sub_sum(&mul(&[c.clone(), pow(&y, k)?])?, k, start)? else {
        return Ok(None);
    };
    if matches!(value.head(), Head::Piecewise) {
        // the first branch, which must hold on the whole interval (a later one could be overridden at some points)
        let first: Basic = value.args()[0].clone();
        // the point 2**-alpha, and two small ones (an interval of convergence contains them)
        let points: [Basic; 3] = [
            pow(&Basic::int(2), &Basic::int(-alpha))?,
            Basic::rational(1.into(), 1000.into())?,
            Basic::rational(1.into(), 7.into())?,
        ];
        for point in &points {
            if crate::core::subs::subs(&first.args()[1], &y, point)? != crate::core::logic::true_() {
                return Ok(None);
            }
        }
        value = first.args()[0].clone();
    }
    if value
        .preorder()
        .iter()
        .any(|e| matches!(e.head(), Head::Sum | Head::Piecewise))
    {
        return Ok(None);
    }
    Ok(Some((value, y)))
}

/// Whether `e` has another symbol than `k`.
fn has_parameters(e: &Basic, k: &Basic) -> bool {
    e.free_symbols().iter().any(|s| s != k)
}

fn is_zeta(e: &Basic) -> bool {
    e.is_function(Function::Zeta)
}

/// `Sum(term, (k, lower, oo))` for a summand `sum(c_j(k)*zeta(alpha_j*k +
/// beta_j)) + d(k)` (integers `alpha_j > 0`, `beta_j`, `alpha_j*lower +
/// beta_j >= 2`, numeric coefficients), by `zeta(s) - 1 = Sum(n**-s, (n, 2,
/// oo))` and the exchange of the sums (see the module); `None` when a series
/// diverges or is not found (`zeta_value_series`).
#[allow(clippy::mutable_key_type)]
pub fn zeta_value_series(term: &Basic, k: &Basic, lower: &Basic) -> PolyResult<Option<Basic>> {
    let f: Basic = expand(term)?;
    let Some(start) = integer_class(lower) else {
        return Ok(None);
    };
    let mut families: OrderedMap<(i64, i64), Basic> = OrderedMap::new();
    let mut rest: Basic = Basic::zero();
    for t in terms_of(&f) {
        let factors: Vec<Basic> = factors_of(&t);
        let zetas: Vec<usize> = (0..factors.len())
            .filter(|i| is_zeta(&factors[*i]) && factors[*i].has(k))
            .collect();
        if zetas.is_empty() {
            rest = add(&[rest, t])?;
            continue;
        }
        if zetas.len() != 1 || factors[zetas[0]].args().len() != 1 {
            return Ok(None);
        }
        let line: Option<(i64, i64)> = linear(&factors[zetas[0]].args()[0], k)?;
        let others: Vec<Basic> = factors
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != zetas[0])
            .map(|(_, g)| g.clone())
            .collect();
        let c: Basic = mul(&others)?;
        let Some(line) = line else { return Ok(None) };
        if c.preorder().iter().any(is_zeta) || has_parameters(&c, k) || line.0 * start + line.1 < 2 {
            return Ok(None);
        }
        let sum: Basic = match families.get(&line) {
            Some(before) => add(&[before.clone(), c])?,
            None => c,
        };
        families.insert(line, sum);
    }
    if families.is_empty() {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for ((alpha, beta), c) in families.iter() {
        let Some((g, y)) = inner_series(c, k, start, *alpha)? else {
            return Ok(None);
        };
        let n: Basic = Dummy::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let rule: std::collections::HashMap<Basic, Basic> =
            std::iter::once((y, pow(&n, &Basic::int(-alpha))?)).collect();
        let outer: Basic = g.xreplace(&rule);
        let summand: Basic =
            crate::polys::polytools::cancel(&mul(&[pow(&n, &Basic::int(-beta))?, outer])?, &[])?;
        let Some(value) = single_finite_value(sub_sum(&summand, &n, 2)?) else {
            return Ok(None);
        };
        total = add(&[total, value])?;
        rest = add(&[rest, c.clone()])?;
    }
    rest = expand(&rest)?;
    if rest != Basic::zero() {
        if has_parameters(&rest, k) {
            return Ok(None);
        }
        let Some(value) = single_finite_value(sub_sum(&rest, k, start)?) else {
            return Ok(None);
        };
        total = add(&[total, value])?;
    }
    Ok(Some(expand(&total)?))
}
