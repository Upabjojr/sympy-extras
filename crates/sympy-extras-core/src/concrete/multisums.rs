//! Port of `sympy_extras/concrete/multisums.py`: multiple sums, the order of
//! summation exchanged, and the summands with cases in the index left by an
//! inner sum (not in SymPy).
//!
//! A double sum `sum_{k=a}^{b} sum_{j=c(k)}^{d(k)} F(k, j)` is evaluated by
//! summing over `j` first, then over `k`, each sum by all the methods of
//! [`eval_sum`](super::summations::eval_sum) (iterated summation: the
//! hypergeometric closed forms, Gosper's and Zeilberger's algorithms, creative
//! telescoping, whatever the inner sum needs). Two things stop it, and are
//! handled here:
//!
//! * **The inner sum has no closed form**, as the partial row sum `sum_{j=0}^{k}
//!   binomial(n, j)`, while the sum over `k` first has one: [`double_sum`]
//!   exchanges the order of summation for integer limits linear in the outer
//!   index with slopes `-1`, `0` or `1` (triangles, trapezoids and rectangles of
//!   lattice points; no infinite limit: a double series is not rearranged). The
//!   new limits are the projection of the region and its fibres; the exchange is
//!   made only where it is an identity of finite sums, that is when no range of
//!   the original sum or of the exchanged one is reversed (Karr's convention
//!   gives a reversed range a negative sum, which is no sum over the lattice
//!   points of a region), decided by [`ask`](crate::assumptions::ask::ask) under
//!   the assumptions of the symbols. The sum is evaluated in its given order
//!   first, and in the exchanged one only when the given one leaves a sum
//!   unevaluated. A summand symmetric in the two indices over a triangle `a <= j
//!   <= k <= b` is half the sum over the square `[a, b]**2` plus that over its
//!   diagonal ([GKP], (2.33)), and over `j < k` half their difference: neither
//!   order of `sum_k sum_{j <= k} binomial(n, j)*binomial(n, k)` has a closed
//!   form inside.
//! * **The inner sum has cases in the outer index**: the sum of
//!   `(-1)**j*binomial(n, k)*binomial(k, j)` over `j` is `Piecewise((1, Eq(k,
//!   0)), (0, True))`, and a sum over `j` from 0 to `n - k` holds on a condition
//!   `k <= n` which the range of `k` satisfies. [`piecewise_sum`] sums a
//!   `Piecewise` whose conditions depend on the index: a condition which holds
//!   (or fails) on the whole range keeps (or drops) its branch, and a branch at a
//!   single point `Eq(k, c)` is the sum of the other branches corrected at `c` by
//!   `chi(c)*(g(c) - h(c))`, with `chi(c) = 1` for `a <= c <= b`, `-1` for `b < c
//!   < a` (the reversed ranges, by Karr's convention) and 0 otherwise.
//!
//! [`sum_doit`](super::summations::sum_doit) tries [`multiple_sum`] first, for
//! the double sums and the sums of a `Piecewise` (`eval_sum` gives the methods of
//! [`super::sum_methods`] no `Piecewise` with conditions in the index);
//! [`piecewise_sum`] is also one of those methods, for a product with such a
//! `Piecewise`.
//!
//! [GKP] R. L. Graham, D. E. Knuth, O. Patashnik, Concrete Mathematics, 2nd ed.,
//! Addison-Wesley (1994), section 2.4; [Karr] M. Karr, Summation in finite terms,
//! J. ACM 28 (1981) 305-350 (the convention for reversed ranges).

#![allow(clippy::mutable_key_type)]

use std::cell::Cell;
use std::collections::HashMap;

use crate::concrete::expr_with_limits;
use crate::concrete::summations::{eval_sum, sum_doit_with};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, RelOp};
use crate::core::expr::is;
use crate::core::logic::{and_, not_, true_, truth};
use crate::core::relational::{ge, le, lt};
use crate::error::PolyResult;
use crate::functions::elementary::piecewise::{has_piecewise, piecewise, piecewise_fold};

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

/// A limit `(index, lower, upper)` (`Limit`).
pub type Limit = (Basic, Basic, Basic);

thread_local! {
    /// Whether a double sum is being evaluated by [`double_sum`]: the sums met
    /// during its evaluation (itself, renamed or in the other order, and the
    /// inner ones) are not exchanged again (`_EXCHANGING`).
    static EXCHANGING: Cell<bool> = const { Cell::new(false) };
}

/// The evaluation of a double sum, ended when it is dropped (the expiry of a
/// time limit may unwind).
struct Exchanging;

impl Exchanging {
    /// `None` while another double sum is evaluated.
    fn enter() -> Option<Exchanging> {
        if EXCHANGING.with(|e| e.replace(true)) {
            return None;
        }
        Some(Exchanging)
    }
}

impl Drop for Exchanging {
    fn drop(&mut self) {
        EXCHANGING.with(|e| e.set(false));
    }
}

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn doit(e: &Basic) -> R {
    crate::core::function::doit(e)
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[(Predicate::integer, true)]).0
}
fn renamed(e: &Basic, old: &Basic, new: &Basic) -> Basic {
    e.xreplace(&std::iter::once((old.clone(), new.clone())).collect())
}
fn is_piecewise(e: &Basic) -> bool {
    matches!(e.head(), Head::Piecewise)
}
fn is_sum(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum)
}
fn has_sum(e: &Basic) -> bool {
    e.preorder().iter().any(is_sum)
}
fn is_integer(e: &Basic) -> Option<bool> {
    is(e, Predicate::integer)
}
/// The pairs `(expression, condition)` of a `Piecewise`.
fn pairs_of(e: &Basic) -> Vec<(Basic, Basic)> {
    e.args()
        .iter()
        .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
        .collect()
}
/// Whether a condition of the `Piecewise` depends on `i`.
fn with_cases_in(e: &Basic, i: &Basic) -> bool {
    e.args().iter().any(|pair| pair.args()[1].free_symbols().contains(i))
}

/// Whether `condition` is proved under `premise` (and the assumptions of the
/// symbols) (`_holds`).
fn holds(condition: &Basic, premise: &Basic) -> PolyResult<bool> {
    if let Some(value) = truth(condition) {
        return Ok(value);
    }
    Ok(crate::assumptions::ask::ask(condition, std::slice::from_ref(premise), None)? == Some(true))
}

/// Whether `b - a + 1 >= 0` is proved under `premise`: the range from `a` to
/// `b` is not reversed.
fn ordered(a: &Basic, b: &Basic, premise: &Basic) -> PolyResult<bool> {
    holds(&ge(&add(&[sub(b, a)?, int(1)])?, &Basic::zero())?, premise)
}

/// Whether `condition` is proved for every `i` among the terms of the sum from
/// `a` to `b`: between them, or strictly between `b` and `a` for a reversed
/// range (Karr's convention), each part asked on its own unless it is known to
/// be empty (`_holds_on_range`).
fn holds_on_range(condition: &Basic, i: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let mut parts: Vec<Basic> = Vec::new();
    if !holds(&lt(b, a)?, &true_())? {
        parts.push(and_(&[le(a, i)?, le(i, b)?]));
    }
    if !holds(&ge(b, &sub(a, &int(1))?)?, &true_())? {
        parts.push(and_(&[lt(b, i)?, lt(i, a)?]));
    }
    for part in &parts {
        if !holds(condition, part)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `(e0, slope)` with `e = e0 + slope*k`, `slope` in -1, 0, 1 (`_linear`).
fn linear(e: &Basic, k: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let derivative: Basic = diff(e, k)?;
    let Some(slope) = [0i64, 1, -1].into_iter().find(|s| derivative == int(*s)) else {
        return Ok(None);
    };
    let rest: Basic = expand(&sub(e, &mul(&[derivative, k.clone()])?)?)?;
    Ok(if rest.has(k) { None } else { Some((rest, slope)) })
}

/// `c` when `condition` is `Eq(i, c)` (or `Eq(-i + c, 0)`, ...) with `c` free of
/// `i` (`_point`).
fn point_of(condition: &Basic, i: &Basic) -> R2 {
    if !matches!(condition.head(), Head::Relational(RelOp::Eq)) {
        return Ok(None);
    }
    let (lhs, rhs) = (&condition.args()[0], &condition.args()[1]);
    if !crate::core::expr::is_expr(lhs) || !crate::core::expr::is_expr(rhs) {
        return Ok(None);
    }
    match linear(&sub(lhs, rhs)?, i)? {
        Some((rest, 1)) => Ok(Some(neg(&rest)?)),
        Some((rest, -1)) => Ok(Some(rest)),
        _ => Ok(None),
    }
}

/// `condition`, or `true`/`false` when the assumptions of the symbols decide it
/// (`_decided`).
fn decided(condition: &Basic) -> R {
    if truth(condition).is_some() {
        return Ok(condition.clone());
    }
    if holds(condition, &true_())? {
        return Ok(true_());
    }
    if holds(&not_(condition), &true_())? {
        return Ok(crate::core::logic::false_());
    }
    Ok(condition.clone())
}

/// The sum of `f` from `a` to `b` over `i` when `f` is a `Piecewise` with
/// conditions in `i`, each of which holds or fails on the whole range, or is a
/// single point `Eq(i, c)` (`c` an integer); `None` otherwise, or when a branch
/// has no sum (`piecewise_sum`).
pub fn piecewise_sum(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    if !has_piecewise(f) {
        return Ok(None);
    }
    let mut f: Basic = f.clone();
    if !is_piecewise(&f) {
        if !f
            .preorder()
            .iter()
            .any(|node| is_piecewise(node) && with_cases_in(node, i))
        {
            return Ok(None);
        }
        f = piecewise_fold(&f, Some(true))?;
        if !is_piecewise(&f) {
            return Ok(None);
        }
    }
    if !with_cases_in(&f, i) {
        return Ok(None);
    }
    summed(&pairs_of(&f), i, a, b)
}

/// The sum of `Piecewise(*pairs)` from `a` to `b` (`_summed`).
fn summed(pairs: &[(Basic, Basic)], i: &Basic, a: &Basic, b: &Basic) -> R2 {
    let Some(((g, condition), rest)) = pairs.split_first() else {
        // (no branch left: the Piecewise is undefined there)
        return Ok(None);
    };
    let sum_of_branch = || eval_sum(g, &(i.clone(), a.clone(), b.clone()), true);
    if !condition.free_symbols().contains(i) {
        match truth(&decided(condition)?) {
            Some(true) => return sum_of_branch(),
            Some(false) => return summed(rest, i, a, b),
            None => {}
        }
        let value: Option<Basic> = sum_of_branch()?;
        let others: Option<Basic> = summed(rest, i, a, b)?;
        let (Some(value), Some(others)) = (value, others) else {
            return Ok(None);
        };
        return Ok(Some(piecewise(&[(value, condition.clone()), (others, true_())])?));
    }
    if let Some(c) = point_of(condition, i)? {
        if is_integer(&c) == Some(false) {
            return summed(rest, i, a, b);
        }
        if is_integer(&c) != Some(true) || rest.is_empty() {
            return Ok(None);
        }
        let Some(others) = summed(rest, i, a, b)? else {
            return Ok(None);
        };
        let correction: Basic = sub(&subs(g, i, &c)?, &subs(&piecewise(rest)?, i, &c)?)?;
        let undefined = |n: &Basic| {
            matches!(
                n.head(),
                Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
            )
        };
        if correction.preorder().iter().any(undefined) {
            // (the other branches undefined at the point: their sum is no sum of the Piecewise)
            return Ok(None);
        }
        let inside: Basic = decided(&and_(&[le(a, &c)?, le(&c, b)?]))?;
        let reversed: Basic = decided(&and_(&[lt(b, &c)?, lt(&c, a)?]))?;
        return Ok(Some(piecewise(&[
            (add(&[others.clone(), correction.clone()])?, inside),
            (sub(&others, &correction)?, reversed),
            (others, true_()),
        ])?));
    }
    let index: Basic = dummy("i");
    let held: Basic = renamed(condition, i, &index);
    if !crate::core::logic::is_boolean(&held) {
        return Ok(None);
    }
    if holds_on_range(&held, &index, a, b)? {
        return sum_of_branch();
    }
    if holds_on_range(&not_(&held), &index, a, b)? {
        return summed(rest, i, a, b);
    }
    Ok(None)
}

/// `f` with each `Piecewise` with conditions in `i` replaced by its branch for
/// the `i` of the range from `a` to `b`, where the conditions decide it on the
/// whole range (the closed form of an inner sum on the condition that its range
/// is not reversed) (`on_range`).
pub fn on_range(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    let index: Basic = dummy("i");
    let branch = |node: &Basic| -> R {
        if !with_cases_in(node, i) {
            return Ok(node.clone());
        }
        for (value, condition) in pairs_of(node) {
            if !condition.free_symbols().contains(i) {
                match truth(&decided(&condition)?) {
                    Some(true) => return Ok(value),
                    Some(false) => continue,
                    None => return Ok(node.clone()),
                }
            }
            let held: Basic = renamed(&condition, i, &index);
            if !crate::core::logic::is_boolean(&held) {
                return Ok(node.clone());
            }
            if holds_on_range(&held, &index, a, b)? {
                return Ok(value);
            }
            if !holds_on_range(&not_(&held), &index, a, b)? {
                return Ok(node.clone());
            }
        }
        Ok(node.clone())
    };
    crate::core::function::replace_where(f, &is_piecewise, &branch)
}

/// `(F, inner, outer)` of `Sum(F, inner, outer)` or of `Sum(Sum(F, inner),
/// outer)`, `None` for other sums (`_flattened`).
fn flattened(s: &Basic) -> Option<(Basic, Limit, Limit)> {
    let mut limits: Vec<Limit> = expr_with_limits::limits(s);
    let mut function: Basic = s.args()[0].clone();
    if limits.len() == 1 && is_sum(&function) {
        let inner: Vec<Limit> = expr_with_limits::limits(&function);
        if inner.len() == 1 {
            limits.splice(0..0, inner);
            function = function.args()[0].clone();
        }
    }
    let [inner, outer]: [Limit; 2] = limits.try_into().ok()?;
    if !inner.0.is_symbol() || !outer.0.is_symbol() || inner.0 == outer.0 {
        return None;
    }
    if outer.1.free_symbols().contains(&inner.0) || outer.2.free_symbols().contains(&inner.0) {
        return None;
    }
    Some((function, inner, outer))
}

/// The candidate which is the largest (or the smallest) under `premise`, `None`
/// when it is not decided (`_extreme`).
fn extreme(candidates: &[Basic], premise: &Basic, largest: bool) -> R2 {
    'candidates: for c in candidates {
        for o in candidates.iter().filter(|o| *o != c) {
            let relation: Basic = if largest { ge(c, o)? } else { le(c, o)? };
            if !holds(&relation, premise)? {
                continue 'candidates;
            }
        }
        return Ok(Some(c.clone()));
    }
    Ok(None)
}

/// The limits `(k, a(j), b(j)), (j, c, d)` of the sum over the same lattice
/// points as `(j, c(k), d(k)), (k, a, b)` in the other order, for limits `c(k)`,
/// `d(k)` with slopes -1, 0 or 1 in `k`; `None` when a range of either order may
/// be reversed (it is not decided that none is) or the new limits are not single
/// linear expressions (`exchanged_limits`).
pub fn exchanged_limits(inner: &Limit, outer: &Limit) -> PolyResult<Option<(Limit, Limit)>> {
    let (j, c, d) = inner;
    let (k, a, b) = outer;
    if a.free_symbols().contains(k) || b.free_symbols().contains(k) {
        return Ok(None);
    }
    let (Some((c0, c1)), Some((d0, d1))) = (linear(c, k)?, linear(d, k)?) else {
        return Ok(None);
    };
    if ![a, b, &c0, &d0].into_iter().all(|e| is_integer(e) == Some(true)) {
        // (the lattice points of a range up to a limit which is no integer are not those of the exchanged ranges)
        return Ok(None);
    }
    let (big_k, big_j) = (dummy("k"), dummy("j"));
    // no reversed range in the given order
    let on_outer: Basic = and_(&[le(a, &big_k)?, le(&big_k, b)?]);
    if !ordered(a, b, &true_())? || !ordered(&subs(c, k, &big_k)?, &subs(d, k, &big_k)?, &on_outer)? {
        return Ok(None);
    }
    // the projection on j
    let low: Basic = add(&[c0.clone(), mul(&[int(c1), if c1 >= 0 { a } else { b }.clone()])?])?;
    let high: Basic = add(&[d0.clone(), mul(&[int(d1), if d1 >= 0 { b } else { a }.clone()])?])?;
    if !ordered(&low, &high, &true_())? {
        return Ok(None);
    }
    // the fibre in k of each j: a <= k <= b, c0 + c1*k <= j <= d0 + d1*k
    let mut lowers: Vec<Basic> = vec![a.clone()];
    let mut uppers: Vec<Basic> = vec![b.clone()];
    if c1 == 1 {
        uppers.push(sub(j, &c0)?);
    } else if c1 == -1 {
        lowers.push(sub(&c0, j)?);
    }
    if d1 == 1 {
        lowers.push(sub(j, &d0)?);
    } else if d1 == -1 {
        uppers.push(sub(&d0, j)?);
    }
    let on_projection: Basic = and_(&[le(&low, &big_j)?, le(&big_j, &high)?]);
    let at_big_j = |bounds: &[Basic]| -> PolyResult<Vec<Basic>> { bounds.iter().map(|e| subs(e, j, &big_j)).collect() };
    let first: Option<Basic> = extreme(&at_big_j(&lowers)?, &on_projection, true)?;
    let last: Option<Basic> = extreme(&at_big_j(&uppers)?, &on_projection, false)?;
    let (Some(first), Some(last)) = (first, last) else {
        return Ok(None);
    };
    if !ordered(&first, &last, &on_projection)? {
        return Ok(None);
    }
    Ok(Some((
        (k.clone(), renamed(&first, &big_j, j), renamed(&last, &big_j, j)),
        (j.clone(), low, high),
    )))
}

/// `value` with each sum over one limit of a `Piecewise` with conditions in the
/// index evaluated by [`piecewise_sum`] where it can be (the summation methods
/// are not given such a summand) (`_cases_summed`).
fn cases_summed(value: &Basic) -> R {
    crate::core::function::replace_where(
        value,
        &|node| is_sum(node) && node.args().len() == 2 && is_piecewise(&node.args()[0]),
        &|node| {
            let (i, a, b) = expr_with_limits::limits(node).remove(0);
            Ok(piecewise_sum(&node.args()[0], &i, &a, &b)?.unwrap_or_else(|| node.clone()))
        },
    )
}

/// The value of `s` by the methods of this module, `None` when they do not
/// apply: a sum over one limit of a `Piecewise` with conditions in the index
/// ([`piecewise_sum`]), or a double sum ([`double_sum`]). It is tried first by
/// [`sum_doit`](super::summations::sum_doit) (the methods of
/// [`super::sum_methods`] are given neither) (`multiple_sum`).
pub fn multiple_sum(s: &Basic, special_values: bool) -> R2 {
    let limits: Vec<Limit> = expr_with_limits::limits(s);
    let function: &Basic = &s.args()[0];
    if let ([(i, a, b)], true) = (limits.as_slice(), is_piecewise(function)) {
        let (a, b) = (doit(a)?, doit(b)?);
        let terms: Basic = sub(&b, &a)?;
        if terms
            .as_rational()
            .is_some_and(|n| n.is_int() && *n < crate::numbers::rat(100, 1))
        {
            // (a few terms: added up by eval_sum)
            return Ok(None);
        }
        return piecewise_sum(function, i, &a, &b);
    }
    if limits.len() == 2 || is_sum(function) {
        return double_sum(s, special_values);
    }
    Ok(None)
}

/// The value of the double sum `s` (two limits, or a sum whose summand is a
/// sum): in the order of its limits, the cases in the outer index which the
/// inner sum leaves summed by [`piecewise_sum`], or in the exchanged order
/// ([`exchanged_limits`]) when the given one leaves a sum unevaluated and the
/// exchanged one does not. `None` for other sums, and for the double sums met
/// while one is evaluated here (their order is not exchanged again)
/// (`double_sum`).
pub fn double_sum(s: &Basic, special_values: bool) -> R2 {
    let Some(_guard) = Exchanging::enter() else {
        return Ok(None);
    };
    let Some((function, inner, outer)) = flattened(s) else {
        return Ok(None);
    };
    let evaluated = |sum: &Basic| -> R { cases_summed(&sum_doit_with(sum, true, special_values)?) };
    let value: Basic = evaluated(s)?;
    if !has_sum(&value) {
        return Ok(Some(value));
    }
    // (a symmetric summand first: its exchanged sum is the mirror image of the given one, as hard)
    if let Some((square, diagonal, sign)) = symmetric_triangle(&function, &inner, &outer)? {
        let whole: Basic = evaluated(&square)?;
        let line: Basic = evaluated(&diagonal)?;
        if !has_sum(&whole) && !has_sum(&line) {
            let total: Basic = add(&[whole, mul(&[int(sign), line])?])?;
            return Ok(Some(tidy(&mul(&[total, Basic::half()])?)?));
        }
    }
    if let Some((new_inner, new_outer)) = exchanged_limits(&inner, &outer)? {
        let swapped: Basic = evaluated(&expr_with_limits::node(Head::Sum, &function, &[new_inner, new_outer])?)?;
        if !has_sum(&swapped) {
            return Ok(Some(tidy(&swapped)?));
        }
    }
    Ok(Some(value))
}

/// The shortest of `value` and a few simplifications of it
/// (`factorial(n)/factorial(n - 1)` is `n`) (`_tidy`).
fn tidy(value: &Basic) -> R {
    use crate::timeout::attempt_within;
    if has_piecewise(value) {
        return Ok(value.clone());
    }
    let mut candidates: Vec<Basic> = vec![value.clone()];
    let simplified: Option<Basic> = attempt_within(Some(10.0), || crate::simplify::gammasimp::combsimp_generic(value))?;
    if let Some(simplified) = simplified {
        let factored: Option<Basic> = attempt_within(Some(10.0), || {
            crate::core::exprtools::factor_terms(&simplified, false, false, false, true)
        })?;
        candidates.push(simplified);
        candidates.extend(factored);
    }
    let mut best: Option<((i64, usize), Basic)> = None;
    for e in candidates {
        let size: (i64, usize) = (crate::core::function::count_ops(&e)?, e.to_string().chars().count());
        if best.as_ref().map_or(true, |(least, _)| size < *least) {
            best = Some((size, e));
        }
    }
    Ok(best.map_or_else(|| value.clone(), |(_, e)| e))
}

/// For a summand symmetric in its two indices summed over the triangle `a <= j
/// <= k <= b` (or `a <= k <= j <= b`, with `j < k` the sign -1): the sums over
/// the square `[a, b]**2` and over its diagonal, the triangle being half their
/// sum (with `sign` 1, or half their difference). `None` for other sums
/// (`_symmetric_triangle`).
fn symmetric_triangle(function: &Basic, inner: &Limit, outer: &Limit) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let (j, c, d) = inner;
    let (k, a, b) = outer;
    if is_integer(a) != Some(true) || is_integer(b) != Some(true) {
        // (finite sums only: the series of a square are not rearranged)
        return Ok(None);
    }
    let sign: i64 = if (c == a && d == k) || (c == k && d == b) {
        1
    } else if (c == a && *d == sub(k, &int(1))?) || (*c == add(&[k.clone(), int(1)])? && d == b) {
        -1
    } else {
        return Ok(None);
    };
    if !ordered(a, b, &true_())? {
        return Ok(None);
    }
    let swap: HashMap<Basic, Basic> = [(j.clone(), k.clone()), (k.clone(), j.clone())].into_iter().collect();
    let swapped: Basic = function.xreplace(&swap);
    if swapped != *function {
        let difference: Basic = crate::simplify::gammasimp::combsimp_generic(&sub(&swapped, function)?)?;
        if crate::polys::polytools::cancel(&difference, &[])? != Basic::zero() {
            return Ok(None);
        }
    }
    let over_k: Limit = (k.clone(), a.clone(), b.clone());
    let square: Basic = expr_with_limits::node(
        Head::Sum,
        function,
        &[(j.clone(), a.clone(), b.clone()), over_k.clone()],
    )?;
    let diagonal: Basic = expr_with_limits::node(Head::Sum, &renamed(function, j, k), &[over_k])?;
    Ok(Some((square, diagonal, sign)))
}

#[cfg(test)]
mod tests {
    use super::{double_sum, exchanged_limits, on_range, piecewise_sum, Limit};
    use crate::core::assumptions::Predicate;
    use crate::core::basic::{Basic, Head};
    use crate::core::parsing::parse;
    use crate::core::subs::subs_mapping;
    use crate::core::Symbol;

    fn read(text: &str) -> Basic {
        let mut rule: Vec<(Basic, Basic)> = Vec::new();
        for name in ["j", "k", "m", "n"] {
            let mut facts = vec![(Predicate::integer, true)];
            if name == "n" {
                facts.push((Predicate::nonnegative, true));
            }
            rule.push((Symbol::new(name, &[]).0, Symbol::new(name, &facts).0));
        }
        subs_mapping(&parse(text, true).unwrap(), &rule).unwrap()
    }
    fn limit(v: &str, a: &str, b: &str) -> Limit {
        (read(v), read(a), read(b))
    }
    fn cases(value: &str, relation: Basic) -> Basic {
        use crate::functions::elementary::piecewise::piecewise;
        piecewise(&[(read(value), relation), (read("0"), crate::core::logic::true_())]).unwrap()
    }

    #[test]
    fn sums_of_cases() {
        // Python: the doctests of piecewise_sum and on_range
        use crate::core::relational::{eq, ge, le};
        let k = read("k");
        let at = |value: &str| cases("1", eq(&k, &read(value)).unwrap());
        for (f, low, high, expected) in [
            (at("0"), "0", "n", "1"),
            (at("1"), "2", "m", "Piecewise((-1, m < 1), (0, True))"),
            (cases("binomial(n, k)", le(&k, &read("n")).unwrap()), "0", "n", "2**n"),
        ] {
            let found = piecewise_sum(&f, &k, &read(low), &read(high)).unwrap().unwrap();
            assert_eq!(found.to_string(), expected);
        }
        let f = cases("binomial(2*k, k)", ge(&k, &read("0")).unwrap());
        let found = on_range(&f, &k, &read("0"), &read("n")).unwrap();
        assert_eq!(found, read("binomial(2*k, k)"));
    }

    #[test]
    fn limits_of_the_exchanged_order() {
        // Python: test_double_sum_helpers
        for (inner, outer, expected) in [
            (("j", "0", "k"), "n", Some((("k", "j", "n"), ("j", "0", "n")))),
            (("j", "0", "n - k"), "n", Some((("k", "0", "n - j"), ("j", "0", "n")))),
            (("j", "0", "k"), "m", None),
            (("j", "0", "2*k"), "n", None),
        ] {
            let found = exchanged_limits(&limit(inner.0, inner.1, inner.2), &limit("k", "0", outer)).unwrap();
            let wanted = expected.map(|(x, y)| (limit(x.0, x.1, x.2), limit(y.0, y.1, y.2)));
            assert_eq!(found, wanted);
        }
    }

    #[test]
    fn double_sums() {
        // Python: the doctests of double_sum and multiple_sum, test_double_sum_symmetric_triangle
        for (f, value) in [
            ("binomial(n, j)", "2**n*(n + 2)/2"),
            ("binomial(n, k)*binomial(k, j)*(-1)**j", "1"),
            ("binomial(n, k)*binomial(n, j)", "4**n/2 + binomial(2*n, n)/2"),
        ] {
            let limits = [limit("j", "0", "k"), limit("k", "0", "n")];
            let s = crate::concrete::expr_with_limits::node(Head::Sum, &read(f), &limits).unwrap();
            let found = double_sum(&s, true).unwrap().unwrap();
            for v in 0..5 {
                let at = |e: &Basic| crate::core::subs::subs(e, &read("n"), &Basic::int(v)).unwrap();
                let difference = crate::core::add::sub(&at(&found), &at(&read(value))).unwrap();
                let difference = crate::simplify::gammasimp::combsimp_generic(&difference).unwrap();
                assert_eq!(difference, Basic::zero(), "{} at {}: {}", f, v, found);
            }
        }
    }
}
