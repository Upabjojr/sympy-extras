//! Port of `sympy_extras/functions/special/foxh.py`: the Fox H-function, the
//! Wright function and the Mittag-Leffler function: [`foxh_node`] and
//! [`foxh`], [`wright_phi`], [`mittag_leffler`]. The numerical values are in
//! [`super::foxh_numeric`].
//!
//! The Fox H-function is the Mellin-Barnes integral ([MSH] chapter 1; [KS]
//! chapter 1)
//!
//! ```text
//! H^{m,n}_{p,q}[z | (a_j, A_j); (b_j, B_j)] = 1/(2 pi i) int_L Theta(s) z**(-s) ds,
//!              prod_{j=1}^m gamma(b_j + B_j s) prod_{j=1}^n gamma(1 - a_j - A_j s)
//! Theta(s) = ---------------------------------------------------------------------------
//!            prod_{j=m+1}^q gamma(1 - b_j - B_j s) prod_{j=n+1}^p gamma(a_j + A_j s)
//! ```
//!
//! with positive scales `A_j`, `B_j` and a contour `L` separating the poles of
//! the `gamma(b_j + B_j s)` (the left poles) from those of the `gamma(1 - a_j
//! - A_j s)` (the right poles). With all the scales 1 it is the Meijer
//! G-function (`foxh` returns a `meijerg` then), with the lists `an`,
//! `aother`, `bm`, `bother` of `meijerg` written as lists of pairs
//! `(parameter, scale)`. The quantities of [KS] chapter 1 are functions of the
//! node: [`a_star`], [`delta`], [`radius`] (the radius of convergence when
//! `Delta = 0`) and [`mu`]. Commensurable scales are reduced to a G-function by
//! Gauss' multiplication theorem ([`as_meijerg`]; [DLMF] 5.5.6).
//!
//! The derivative is `z*H'(z)` = the H-function with `(0, 1)` put first in `an`
//! and `(1, 1)` last in `bother` (the factor `gamma(1 - s)/gamma(-s) = -s` of
//! the Mellin-Barnes integrand).
//!
//! The Wright function ([DLMF] 10.46.1) and the Mittag-Leffler function ([DLMF]
//! 10.46.3, [GKMR] chapter 4) are the H-functions (the residues of `gamma(s)`
//! at `s = -k` give the terms of the series; [KS] chapter 2, [MSH] chapter 1)
//!
//! ```text
//! phi(rho, beta; z) = sum_{k >= 0} z**k/(k! gamma(rho k + beta))
//!                   = H^{1,0}_{0,2}[-z | -; (0, 1), (1 - beta, rho)]    (rho > 0),
//! E_{alpha,beta}(z) = sum_{k >= 0} z**k/gamma(alpha k + beta)
//!                   = H^{1,1}_{1,2}[-z | (0, 1); (0, 1), (1 - beta, alpha)],
//! ```
//!
//! (for `-1 < rho < 0` the Wright function is `H^{1,0}_{1,1}[-z | (beta,
//! -rho); (0, 1)]`); [`wright_phi_as_foxh`], [`mittag_leffler_as_foxh`] and
//! [`as_wright`] convert.
//!
//! References
//! ==========
//!
//! - [MSH] A. M. Mathai, R. K. Saxena, H. J. Haubold, *The H-Function: Theory
//!   and Applications*, Springer, 2010.
//! - [KS] A. A. Kilbas, M. Saigo, *H-Transforms: Theory and Applications*,
//!   Chapman & Hall/CRC, 2004.
//! - [DLMF] NIST Digital Library of Mathematical Functions, section 10.46.
//! - [GKMR] R. Gorenflo, A. A. Kilbas, F. Mainardi, S. V. Rogosin,
//!   *Mittag-Leffler Functions, Related Topics and Applications*, Springer,
//!   2014.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::Complex;
use crate::core::expr::{is_false, is_true};
use crate::core::sorting::sort_key;
use crate::error::{value_error, PolyError, PolyResult};
use crate::integrals::expression::{ex, E};
use crate::numbers::{denom, lcm, Int, Rat};

use super::hyper::{meijerg, meijerg_lists};
use super::mb_common::mb_function;

type R = PolyResult<Basic>;

/// A parameter of an H-function and its scale.
pub type HPair = (Basic, Basic);

/// The four lists `an`, `aother`, `bm`, `bother` of an H-function.
pub type HLists = [Vec<HPair>; 4];

fn tuple(items: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, items)
}

/// `Tuple(a, A)` (`_pairs_node` of one pair).
fn pair_node(pair: &HPair) -> Basic {
    tuple(vec![pair.0.clone(), pair.1.clone()])
}

fn pairs_node(pairs: &[HPair]) -> Basic {
    tuple(pairs.iter().map(pair_node).collect())
}

/// The pairs of a tuple of pairs (`_pairs`).
fn pairs_of(list: &Basic) -> PolyResult<Vec<HPair>> {
    list.args()
        .iter()
        .map(|item| match (item.head(), item.args()) {
            (Head::Tuple, [a, scale]) if !matches!(a.head(), Head::Tuple) && !matches!(scale.head(), Head::Tuple) => {
                Ok((a.clone(), scale.clone()))
            }
            _ => Err(PolyError::Type(format!(
                "a parameter of an H-function is a pair (parameter, scale), not {}",
                item
            ))),
        })
        .collect()
}

/// The four lists of the first two arguments of a `FoxH` node (`_lists`).
fn parsed(args: &[Basic]) -> PolyResult<HLists> {
    let is_tuple = |a: &Basic| matches!(a.head(), Head::Tuple);
    if args.len() != 3 || !is_tuple(&args[0]) || !is_tuple(&args[1]) || is_tuple(&args[2]) {
        return Err(PolyError::Type(
            "foxh takes two pairs of tuples of pairs and an expression".to_string(),
        ));
    }
    match (args[0].args(), args[1].args()) {
        ([an, aother], [bm, bother]) if [an, aother, bm, bother].iter().all(|t| is_tuple(t)) => {
            Ok([pairs_of(an)?, pairs_of(aother)?, pairs_of(bm)?, pairs_of(bother)?])
        }
        _ => Err(PolyError::Type("foxh takes two pairs of tuples of pairs".to_string())),
    }
}

/// The unevaluated node `FoxH(an, aother, bm, bother, z)`.
pub fn foxh_node(lists: &HLists, z: &Basic) -> Basic {
    Basic::new(
        Head::FoxH,
        vec![
            tuple(vec![pairs_node(&lists[0]), pairs_node(&lists[1])]),
            tuple(vec![pairs_node(&lists[2]), pairs_node(&lists[3])]),
            z.clone(),
        ],
    )
}

/// The lists `an`, `aother`, `bm`, `bother` of a `FoxH` node.
pub fn foxh_lists(e: &Basic) -> HLists {
    let of = |list: &Basic| -> Vec<HPair> {
        list.args()
            .iter()
            .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
            .collect()
    };
    let (first, second) = (e.args()[0].args(), e.args()[1].args());
    [of(&first[0]), of(&first[1]), of(&second[0]), of(&second[1])]
}

/// All the `a` pairs, `an` then `aother`, and all the `b` pairs, `bm` then
/// `bother` (`ap`, `bq`).
fn ap_bq(lists: &HLists) -> (Vec<&HPair>, Vec<&HPair>) {
    (
        lists[0].iter().chain(&lists[1]).collect(),
        lists[2].iter().chain(&lists[3]).collect(),
    )
}

/// `foxh(an, aother, bm, bother, z)`, each list of pairs `(parameter, scale)`
/// ordered: the `meijerg` of the parameters when every scale is 1, the `FoxH`
/// node otherwise. A scale which is not positive is refused (`ValueError`).
pub fn foxh(lists: &HLists, z: &Basic) -> R {
    let mut sorted: HLists = lists.clone();
    for pairs in sorted.iter_mut() {
        pairs.sort_by_cached_key(|pair| sort_key(&pair_node(pair)));
    }
    for (_, scale) in sorted.iter().flatten() {
        if is_false(scale, Predicate::positive) || is_false(scale, Predicate::extended_real) {
            return Err(value_error(format!(
                "the scales of an H-function are positive, not {}",
                scale
            )));
        }
    }
    if sorted.iter().flatten().all(|(_, scale)| *scale == Basic::one()) {
        let plain = |i: usize| -> Vec<Basic> { sorted[i].iter().map(|p| p.0.clone()).collect() };
        return meijerg(&plain(0), &plain(1), &plain(2), &plain(3), z);
    }
    Ok(foxh_node(&sorted, z))
}

/// The node rebuilt from new arguments (`_evaluated`).
pub fn rebuild_foxh(args: &[Basic]) -> R {
    foxh(&parsed(args)?, &args[2])
}

/// The printed node: `foxh(((an), (aother)), ((bm), (bother)), z)`.
pub fn print_foxh(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    format!(
        "foxh({}, {}, {})",
        doprint(&e.args()[0]),
        doprint(&e.args()[1]),
        doprint(&e.args()[2])
    )
}

/// `a* = sum(A, an) - sum(A, aother) + sum(B, bm) - sum(B, bother)` ([KS]
/// chapter 1): the Mellin-Barnes integral along a vertical line converges
/// absolutely for `|arg z| < a* pi/2`.
pub fn a_star(e: &Basic) -> R {
    let mut total: E = ex(0);
    for (k, list) in foxh_lists(e).into_iter().enumerate() {
        for (_, scale) in list {
            total = if k % 2 == 0 { total + scale } else { total - scale };
        }
    }
    total.get()
}

/// `Delta = sum(B) - sum(A)` ([KS] chapter 1): the series of the residues at
/// the left poles converges for `Delta > 0`.
pub fn delta(e: &Basic) -> R {
    let lists: HLists = foxh_lists(e);
    let (ap, bq) = ap_bq(&lists);
    let mut total: E = ex(0);
    for (_, scale) in bq {
        total = total + scale;
    }
    for (_, scale) in ap {
        total = total - scale;
    }
    total.get()
}

/// `delta = prod(A**(-A))*prod(B**B)` ([KS] chapter 1): for `Delta = 0` the
/// left series converges for `|z| < delta`, the right one for `|z| > delta`.
pub fn radius(e: &Basic) -> R {
    let lists: HLists = foxh_lists(e);
    let (ap, bq) = ap_bq(&lists);
    let mut result: E = ex(1);
    for (_, scale) in ap {
        result = result * ex(scale).pow(-ex(scale));
    }
    for (_, scale) in bq {
        result = result * ex(scale).pow(scale);
    }
    result.get()
}

/// `mu = sum(b) - sum(a) + (p - q)/2` ([KS] chapter 1).
pub fn mu(e: &Basic) -> R {
    let lists: HLists = foxh_lists(e);
    let (ap, bq) = ap_bq(&lists);
    let mut total: E = ex(ap.len() as i64 - bq.len() as i64) / 2;
    for (b, _) in bq {
        total = total + b;
    }
    for (a, _) in ap {
        total = total - a;
    }
    total.get()
}

/// `dH/dz`: `(1/z)*H` with `(0, 1)` first in `an` and `(1, 1)` last in
/// `bother` (the factor `gamma(1 - s)/gamma(-s) = -s` of `z*d/dz z**(-s)`)
/// (`derivative_in_argument`).
pub fn derivative_in_argument(e: &Basic) -> R {
    let mut lists: HLists = foxh_lists(e);
    lists[0].insert(0, (Basic::zero(), Basic::one()));
    lists[3].push((Basic::one(), Basic::one()));
    let z: &Basic = &e.args()[2];
    (ex(foxh(&lists, z)) / z).get()
}

/// The derivative of a `FoxH` node in `s`; unevaluated when a parameter
/// depends on `s` (the derivatives in the parameters are not expressible).
pub fn foxh_derivative(e: &Basic, s: &Basic) -> R {
    use crate::core::function::{derivative, derivative_node};
    if e.args()[..2].iter().any(|t| t.free_symbols().contains(s)) {
        return Ok(derivative_node(e, &[(s.clone(), 1)]));
    }
    (ex(derivative_in_argument(e)) * derivative(&e.args()[2], s)).get()
}

/// The ratios of the scales to the first one when it is a positive number and
/// all of them are positive rationals, with the least common multiple of
/// their denominators.
fn commensurable(lists: &HLists) -> PolyResult<Option<([Vec<Rat>; 4], Int)>> {
    let Some(c) = lists.iter().flatten().next().map(|p| &p.1) else {
        return Ok(Some((Default::default(), Int::ONE)));
    };
    if !crate::core::assumptions::is_number(c) || !is_true(c, Predicate::positive) {
        return Ok(None);
    }
    let mut ratios: [Vec<Rat>; 4] = Default::default();
    let mut common: Int = Int::ONE;
    for (k, pairs) in lists.iter().enumerate() {
        for (_, scale) in pairs {
            let r: Basic = (ex(scale) / c).get()?;
            match r.as_rational() {
                Some(r) if *r > Rat::ZERO => {
                    common = lcm(&common, &denom(r));
                    ratios[k].push(r.clone());
                }
                _ => return Ok(None),
            }
        }
    }
    Ok(Some((ratios, common)))
}

/// The function as a constant times a G-function when the scales are
/// commensurable (rational multiples of one number `c`), by the substitution
/// `s = L*u/c` and Gauss' multiplication theorem `gamma(N*w) = (2*pi)**((1 -
/// N)/2)*N**(N*w - 1/2)*prod(gamma(w + k/N))` ([DLMF] 5.5.6); `None` for
/// incommensurable or symbolic scales. The argument of the G-function has the
/// power `z**(L/c)`, of the polar lift of `z` unless `z` is positive or the
/// power is 1.
pub fn as_meijerg(e: &Basic) -> PolyResult<Option<Basic>> {
    let lists: HLists = foxh_lists(e);
    let z: &Basic = &e.args()[2];
    let Some(c) = lists.iter().flatten().next().map(|p| &p.1) else {
        return meijerg(&[], &[], &[], &[], z).map(Some);
    };
    let Some((ratios, common)) = commensurable(&lists)? else {
        return Ok(None);
    };
    let exponent: Basic = (ex(Basic::integer(common.clone())) / c).get()?;
    let mut constant: E = ex(&exponent);
    let mut factor: E = ex(1);
    let two_pi: Basic = (ex(2) * Basic::pi()).get()?;
    let half: Basic = Basic::half();
    let mut parameters: [Vec<Basic>; 4] = Default::default();
    for (kind, pairs) in lists.iter().enumerate() {
        for ((a, _), r) in pairs.iter().zip(&ratios[kind]) {
            let n: i64 = i64::try_from(&crate::numbers::rat_floor(&(r.clone() * Rat::from(common.clone()))))
                .map_err(|_| crate::error::overflow("the scales of an H-function are too large".to_string()))?;
            for k in 0..n {
                crate::timeout::check()?;
                parameters[kind].push(((ex(a) + k) / n).get()?);
            }
            let base: Basic = ex(&two_pi)
                .pow(Basic::from_rational(crate::numbers::rat(1 - n, 2)))
                .get()?;
            match kind {
                2 => {
                    constant = constant * base * ex(n).pow(ex(a) - &half);
                    factor = factor * ex(n).pow(-n);
                }
                0 => {
                    constant = constant * base * ex(n).pow(ex(&half) - a);
                    factor = factor * ex(n).pow(n);
                }
                3 => {
                    constant = constant / (ex(base) * ex(n).pow(ex(&half) - a));
                    factor = factor * ex(n).pow(-n);
                }
                _ => {
                    constant = constant / (ex(base) * ex(n).pow(ex(a) - &half));
                    factor = factor * ex(n).pow(n);
                }
            }
        }
    }
    let power: Basic = if exponent == Basic::one() {
        z.clone()
    } else if is_true(z, Predicate::positive) {
        ex(z).pow(&exponent).get()?
    } else {
        ex(crate::functions::elementary::polar::polar_lift(z))
            .pow(&exponent)
            .get()?
    };
    let [an, aother, bm, bother] = &parameters;
    match meijerg(an, aother, bm, bother, &(factor * power).get()?) {
        Ok(g) => (constant * g).get().map(Some),
        // a left pole on a right one: the function is not defined
        Err(PolyError::Value(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The number of parameters of [`as_meijerg`], `None` when it gives none
/// (`_meijerg_size`).
pub(crate) fn meijerg_size(lists: &HLists) -> PolyResult<Option<Int>> {
    let Some((ratios, common)) = commensurable(lists)? else {
        return Ok(None);
    };
    let factor: Rat = Rat::from(common);
    Ok(Some(
        ratios
            .iter()
            .flatten()
            .map(|r| crate::numbers::rat_floor(&(r.clone() * factor.clone())))
            .fold(Int::ZERO, |a, b| a + b),
    ))
}

/// The function as a Wright function or a Mittag-Leffler function when it has
/// one of their forms, up to a power of `z`, a change of the scales and the
/// inversion of the argument (`z**c*H[z | (a + c*A, A); (b + c*B, B)]` is `H[z
/// | (a, A); (b, B)]`, `H[z | (a, A); (b, B)]` is `(1/k)*H[z**(1/k) | (a,
/// A/k); (b, B/k)]`, `H^{m,n}_{p,q}[z | (a, A); (b, B)]` is
/// `H^{n,m}_{q,p}[1/z | (1 - b, B); (1 - a, A)]`, [KS] chapter 1); `None`
/// otherwise, and when a power `z**c` or `z**(1/k)` with `z` not known
/// positive would leave the principal branch.
pub fn as_wright(e: &Basic) -> PolyResult<Option<Basic>> {
    let lists: HLists = foxh_lists(e);
    let z: &Basic = &e.args()[2];
    if let Some(found) = wright_form(&lists, z, false)? {
        return Ok(Some(found));
    }
    let [an, aother, bm, bother] = &lists;
    if bm.is_empty() && an.len() == 1 {
        let turned = |pairs: &[HPair]| -> PolyResult<Vec<HPair>> {
            pairs
                .iter()
                .map(|(p, scale)| Ok(((ex(1) - p).get()?, scale.clone())))
                .collect()
        };
        // (the inverse of z on the branch of -log(z): only for a positive z or integer powers)
        let inverse: Basic = (ex(1) / z).get()?;
        return wright_form(
            &[turned(bm)?, turned(bother)?, turned(an)?, turned(aother)?],
            &inverse,
            !is_true(z, Predicate::positive),
        );
    }
    Ok(None)
}

/// The Wright or Mittag-Leffler form of the H-function of the lists (one left
/// pole family), `None` without one; with `integer_powers` only when no power
/// of `z` but integer ones appears (`_wright_form`).
fn wright_form(lists: &HLists, z: &Basic, integer_powers: bool) -> PolyResult<Option<Basic>> {
    let [an, aother, bm, bother] = lists;
    let [(b1, scale)] = bm.as_slice() else {
        return Ok(None);
    };
    if !crate::core::assumptions::is_number(scale) || !is_true(scale, Predicate::positive) {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let shift: Basic = (ex(b1) / scale).get()?;
    let unit: bool = *scale == one;
    if integer_powers && (!unit || shift != Basic::zero()) {
        return Ok(None);
    }
    if !unit && !(is_true(z, Predicate::positive) || is_true(&(ex(scale) - 1).get()?, Predicate::nonnegative)) {
        return Ok(None);
    }
    // (a, A) -> (a - shift*A, A/B1): the power z**shift taken out, the scales divided by B1
    let normal = |pairs: &[HPair]| -> PolyResult<Vec<HPair>> {
        pairs
            .iter()
            .map(|(a, s)| Ok(((ex(a) - ex(&shift) * s).get()?, (ex(s) / scale).get()?)))
            .collect()
    };
    let (an, aother, bother) = (normal(an)?, normal(aother)?, normal(bother)?);
    let w: Basic = if unit {
        z.clone()
    } else {
        ex(z).pow(ex(1) / scale).get()?
    };
    let minus_w: Basic = (-ex(w)).get()?;
    let prefactor: Basic = (ex(z).pow(&shift) / scale).get()?;
    let found: Basic = match (an.as_slice(), aother.as_slice(), bother.as_slice()) {
        // H^{1,0}_{0,1}[w | (0, 1)] = exp(-w) = phi(0, 1; -w)
        ([], [], []) => crate::functions::elementary::exponential::exp(&minus_w)?,
        ([], [], [(c, rho)]) => wright_phi(rho, &(ex(1) - c).get()?, &minus_w)?,
        ([], [(beta, a)], []) if is_true(&(ex(1) - a).get()?, Predicate::positive) => {
            wright_phi(&(-ex(a)).get()?, beta, &minus_w)?
        }
        ([(a, s)], [], [(c, alpha)]) if *a == Basic::zero() && *s == one => {
            mittag_leffler(alpha, &(ex(1) - c).get()?, &minus_w)?
        }
        _ => return Ok(None),
    };
    (ex(prefactor) * found).get().map(Some)
}

/// The numerical value of a `FoxH` node (`_numeric_node`).
pub fn foxh_node_value(e: &Basic, prec: usize) -> Option<Complex> {
    super::foxh_numeric::node_value(e, prec)
}

// ---------------------------------------------------------------------------
// the Wright function and the Mittag-Leffler function
// ---------------------------------------------------------------------------

/// `eval` of the Wright and Mittag-Leffler functions.
pub(crate) fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::exponential::exp;
    use crate::functions::special::gamma_functions::gamma;
    let (first, beta, z) = (&args[0], &args[1], &args[2]);
    let reciprocal = |e: E| -> PolyResult<Option<Basic>> { (e / gamma(beta)).get().map(Some) };
    if is_true(z, Predicate::zero) {
        return reciprocal(ex(1));
    }
    if f == Function::WrightPhi {
        if is_true(first, Predicate::zero) {
            return reciprocal(ex(exp(z)));
        }
        return Ok(None);
    }
    let one: Basic = Basic::one();
    if *beta == one {
        if *first == one {
            return exp(z).map(Some);
        }
        if *first == Basic::int(2) {
            let root: Basic = ex(z).pow(Basic::half()).get()?;
            return crate::functions::elementary::hyperbolic::cosh(&root).map(Some);
        }
        if *first == Basic::half() {
            let minus_z: Basic = (-ex(z)).get()?;
            return (ex(exp(&ex(z).pow(2).get()?)) * super::error_functions::erfc(&minus_z))
                .get()
                .map(Some);
        }
    }
    Ok(None)
}

/// The derivative in the argument (`fdiff(3)`): `wright_phi(rho, rho + beta,
/// z)`; `(E(alpha, beta - 1, z) + (1 - beta)*E(alpha, beta, z))/(alpha*z)`
/// (differentiating the series), Mathematica's form, undefined at `z = 0` where
/// the function is differentiable (a decision, see `docs/conventions.md`).
pub(crate) fn fdiff(f: Function, e: &Basic) -> R {
    let (first, beta, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    if f == Function::WrightPhi {
        return wright_phi(first, &(ex(first) + beta).get()?, z);
    }
    let lowered: Basic = mittag_leffler(first, &(ex(beta) - 1).get()?, z)?;
    ((ex(lowered) + (ex(1) - beta) * mittag_leffler(first, beta, z)) / (ex(first) * z)).get()
}

/// The Wright function `phi(rho, beta; z)` ([DLMF] 10.46.1), evaluated:
/// `1/gamma(beta)` at `z = 0`, `exp(z)/gamma(beta)` for `rho = 0`.
pub fn wright_phi(rho: &Basic, beta: &Basic, z: &Basic) -> R {
    mb_function(Function::WrightPhi, &[rho.clone(), beta.clone(), z.clone()])
}

/// The Mittag-Leffler function `E(alpha, beta; z)` ([DLMF] 10.46.3),
/// evaluated: `1/gamma(beta)` at `z = 0`, `exp(z)`, `cosh(sqrt(z))` and
/// `exp(z**2)*erfc(-z)` for `(alpha, beta) = (1, 1), (2, 1), (1/2, 1)` ([GKMR]
/// chapter 3).
pub fn mittag_leffler(alpha: &Basic, beta: &Basic, z: &Basic) -> R {
    mb_function(Function::MittagLeffler, &[alpha.clone(), beta.clone(), z.clone()])
}

/// The H-function of a `wright_phi` node: `H^{1,0}_{0,2}[-z | -; (0, 1), (1 -
/// beta, rho)]` for `rho > 0`, `H^{1,0}_{1,1}[-z | (beta, -rho); (0, 1)]` for
/// `-1 < rho < 0` (the residues of `gamma(s)` give the series); `None` when
/// the sign of `rho` is not known or `rho` is 0 (`WrightPhi.as_foxh`).
pub fn wright_phi_as_foxh(e: &Basic) -> PolyResult<Option<Basic>> {
    let (rho, beta, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    let w: Basic = (-ex(z)).get()?;
    let unit: HPair = (Basic::zero(), Basic::one());
    if is_true(rho, Predicate::positive) {
        let second: HPair = ((ex(1) - beta).get()?, rho.clone());
        return Ok(Some(foxh_node(&[vec![], vec![], vec![unit], vec![second]], &w)));
    }
    if is_true(rho, Predicate::negative) && is_true(&(ex(rho) + 1).get()?, Predicate::positive) {
        let first: HPair = (beta.clone(), (-ex(rho)).get()?);
        return Ok(Some(foxh_node(&[vec![], vec![first], vec![unit], vec![]], &w)));
    }
    Ok(None)
}

/// The H-function `H^{1,1}_{1,2}[-z | (0, 1); (0, 1), (1 - beta, alpha)]` of a
/// `mittag_leffler` node (the residues of `gamma(s)` give the series) for
/// `alpha > 0`; `None` when the sign of `alpha` is not known
/// (`MittagLeffler.as_foxh`).
pub fn mittag_leffler_as_foxh(e: &Basic) -> PolyResult<Option<Basic>> {
    let (alpha, beta, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    if !is_true(alpha, Predicate::positive) {
        return Ok(None);
    }
    let unit: HPair = (Basic::zero(), Basic::one());
    let second: HPair = ((ex(1) - beta).get()?, alpha.clone());
    Ok(Some(foxh_node(
        &[vec![unit.clone()], vec![], vec![unit], vec![second]],
        &(-ex(z)).get()?,
    )))
}

/// `e` with its Wright and Mittag-Leffler functions (of known sign of the
/// first parameter) and its G-functions written as `FoxH` nodes (the
/// G-functions with unit scales, unevaluated).
pub fn to_foxh(e: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in e.preorder() {
        if rule.contains_key(&node) {
            continue;
        }
        let written: Option<Basic> = match node.head() {
            Head::Function(Function::WrightPhi) => wright_phi_as_foxh(&node)?,
            Head::Function(Function::MittagLeffler) => mittag_leffler_as_foxh(&node)?,
            Head::MeijerG => {
                let lists: HLists = meijerg_lists(&node).map(|l| l.iter().map(|a| (a.clone(), Basic::one())).collect());
                Some(foxh_node(&lists, &node.args()[2]))
            }
            _ => None,
        };
        if let Some(h) = written {
            rule.insert(node, h);
        }
    }
    Ok(e.xreplace(&rule))
}

/// The numerical value of a Wright or a Mittag-Leffler function at the values
/// of its arguments (`numeric`).
pub(crate) fn applied_value(f: Function, e: &Basic, values: &[Complex], prec: usize) -> Option<Complex> {
    super::foxh_numeric::applied_value(f, e, values, prec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn q(p: i64, d: i64) -> Basic {
        Basic::from_rational(rat(p, d))
    }

    fn z() -> Basic {
        crate::core::symbol::Symbol::new("z", &[]).0
    }

    #[test]
    fn unit_scales_give_a_g_function() {
        let one: Basic = Basic::one();
        let lists: HLists = [vec![], vec![], vec![(Basic::zero(), one)], vec![]];
        assert_eq!(
            foxh(&lists, &z()).unwrap().to_string(),
            "meijerg(((), ()), ((0,), ()), z)"
        );
        let refused: HLists = [vec![], vec![], vec![(Basic::zero(), Basic::zero())], vec![]];
        assert!(matches!(foxh(&refused, &z()), Err(PolyError::Value(_))));
    }

    #[test]
    fn commensurable_scales_are_reduced() {
        let t: Basic = crate::core::symbol::Symbol::new("z", &[(Predicate::positive, true)]).0;
        let lists: HLists = [
            vec![],
            vec![],
            vec![(Basic::zero(), Basic::one())],
            vec![(Basic::half(), Basic::half())],
        ];
        assert_eq!(
            as_meijerg(&foxh_node(&lists, &t)).unwrap().unwrap().to_string(),
            "meijerg(((), ()), ((0, 1/2), (1/2,)), z**2/4)/sqrt(pi)"
        );
    }

    #[test]
    fn the_wright_forms() {
        let unit: HPair = (Basic::zero(), Basic::one());
        let lists: HLists = [vec![unit.clone()], vec![], vec![unit], vec![(Basic::half(), q(1, 3))]];
        let h: Basic = foxh_node(&lists, &z());
        assert_eq!(
            as_wright(&h).unwrap().unwrap().to_string(),
            "mittag_leffler(1/3, 1/2, -z)"
        );
        let m: Basic = mittag_leffler(&Basic::half(), &Basic::int(2), &z()).unwrap();
        assert_eq!(
            to_foxh(&m).unwrap().to_string(),
            "foxh((((0, 1),), ()), (((0, 1),), ((-1, 1/2),)), -z)"
        );
    }
}
