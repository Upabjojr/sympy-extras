//! Port of `sympy_extras/series/oscillation.py`: the limits of bounded
//! oscillations, with the dependence between their terms.
//!
//! The limit of `sin(x)**2 + cos(x)**2` at infinity by the limits of its
//! terms is `AccumBounds(0, 1) + AccumBounds(0, 1) = AccumBounds(0, 2)`:
//! interval arithmetic forgets that the terms move together, and the limit
//! is 1. Here the trigonometric functions whose arguments tend to infinity
//! are written in one common phase `theta`,
//!
//! `sin(a_i(x)) = sin(n_i*theta + d_i(x))`, `n_i` integer, `d_i(x)` with a finite limit,
//!
//! and the limit in `x` is taken for a fixed `theta`. When it is uniform in
//! `theta` (sums and products of bounded terms, continuous functions on the
//! closed range of their argument) and the phase is continuous and tends to
//! infinity, the accumulation points of the expression are the values of the
//! limit `g(theta)` over one period. They are written exactly when `g` is
//!
//! - a constant (`sin(sqrt(x + 1)) - sin(sqrt(x))` tends to 0);
//! - a function of one quantity whose range is known (interval arithmetic is
//!   exact: a continuous image of an interval);
//! - one harmonic `A*sin(n*theta) + B*cos(n*theta) + C`: `C -+ sqrt(A**2 +
//!   B**2)`;
//! - a polynomial in `cos(theta)` or `sin(theta)`, by its critical points;
//! - a rational function of `sin(theta)` and `cos(theta)` with rational
//!   coefficients, without poles: its values at the critical points in `t =
//!   tan(theta/2)`, when these are rational or quadratic.
//!
//! The functions return `None` for everything else, and the caller keeps the
//! bounds of the interval arithmetic, which contain the accumulation points.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::core::accumbounds::{ab_add, ab_mul, accum_bounds, bounds_node, is_bounds};
use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, as_numer_denom, factors_of, is, is_expr, terms_of};
use crate::core::function::{derivative, expand_method, rebuild_evaluated, xreplace_evaluated};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::sorting::sort_key;
use crate::core::subs::subs;
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The largest multiple of the common phase (`_LARGEST_HARMONIC`).
const LARGEST_HARMONIC: i64 = 12;

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn as_int(e: &Basic) -> Option<i64> {
    if !e.is_integer_value() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}

fn has_any(e: &Basic, wanted: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(wanted)
}

/// `e.has(nan, zoo)`.
fn undefined_in(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}

fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

fn is_moo(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}

fn is_wave(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(Function::Sin | Function::Cos))
}

fn real_dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[(Predicate::real, true)]).0
}

fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}

fn unit_bounds() -> Basic {
    bounds_node(&int(-1), &int(1))
}

/// The limit of `e`, `None` when it is not found (`_limit`).
fn limit_of(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    if !e.has(z) {
        return Ok(Some(e.clone()));
    }
    let found: Basic = match super::branchcuts::soft(crate::core::limits::limit(e, z, z0, dir)) {
        Ok(Some(found)) => found,
        Ok(None) | Err(PolyError::Type(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if found.has(z) || undefined_in(&found) || has_any(&found, &|n| matches!(n.head(), Head::Limit)) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The trigonometric functions in `e` whose argument tends to an infinity
/// (`None` when the limit of an argument is not known or is not a number)
/// (`_oscillating`).
fn oscillating(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Vec<Basic> = Vec::new();
    for kind in [
        Function::Sin,
        Function::Cos,
        Function::Tan,
        Function::Cot,
        Function::Sec,
        Function::Csc,
    ] {
        for node in e.atoms(Some(&|n: &Basic| n.is_function(kind))) {
            if !node.args()[0].has(z) {
                continue;
            }
            let Some(at) = limit_of(&node.args()[0], z, z0, dir)? else {
                return Ok(None);
            };
            if has_any(&at, &is_bounds) {
                return Ok(None);
            }
            if is_oo(&at) || is_moo(&at) {
                if crate::core::limits::leaves_the_real_axis(&node.args()[0], z, z0, dir)? {
                    // (cos(log(x)) at 0 from the left is cos(log(-x) + I*pi), not within AccumBounds(-1, 1))
                    return Ok(None);
                }
                found.push(node);
            } else if !yes(&at, Predicate::finite) {
                return Ok(None);
            }
        }
    }
    found.sort_by_cached_key(sort_key);
    Ok(Some(found))
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `e` with the functions `nodes` written with `sin(n*theta)` and
/// `cos(n*theta)` (`_in_one_phase`).
fn in_one_phase(e: &Basic, nodes: &[Basic], z: &Basic, z0: &Basic, dir: &str, theta: &Basic) -> OptR {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let first: &Basic = &nodes[0].args()[0];
    let mut ratios: Vec<(i64, i64)> = Vec::new();
    for node in nodes {
        let quotient: Basic = crate::polys::polytools::cancel(&div(&node.args()[0], first)?, &[])?;
        let ratio: Option<Basic> = limit_of(&quotient, z, z0, dir)?;
        let Some(q) = ratio.as_ref().and_then(|r| r.as_rational()) else {
            return Ok(None);
        };
        let (Ok(p), Ok(q)) = (
            i64::try_from(&crate::numbers::numer(q)),
            i64::try_from(&crate::numbers::denom(q)),
        ) else {
            return Ok(None); // (above the largest harmonic)
        };
        if p == 0 {
            return Ok(None);
        }
        ratios.push((p, q));
    }
    let mut common: i64 = 1;
    for (_, q) in &ratios {
        match (common / gcd(common, *q)).checked_mul(*q) {
            Some(next) => common = next,
            None => return Ok(None),
        }
    }
    let mut multiples: Vec<i64> = Vec::new();
    for (p, q) in &ratios {
        match p.checked_mul(common / q) {
            Some(n) => multiples.push(n),
            None => return Ok(None),
        }
    }
    let divisor: i64 = multiples.iter().fold(0, |d, n| gcd(d, *n));
    let multiples: Vec<i64> = multiples.iter().map(|n| n / divisor).collect();
    if multiples.iter().any(|n| n.abs() > LARGEST_HARMONIC) {
        return Ok(None);
    }
    let phase: Basic = div(first, &int(multiples[0]))?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for (node, n) in nodes.iter().zip(&multiples) {
        let shift: Basic = expand_method(&sub(&node.args()[0], &mul(&[int(*n), phase.clone()])?)?)?;
        if !limit_of(&shift, z, z0, dir)?.is_some_and(|at| yes(&at, Predicate::finite)) {
            return Ok(None);
        }
        let turned: Basic = mul(&[int(*n), theta.clone()])?;
        let (s, c) = (sin(&turned)?, cos(&turned)?);
        let (ds, dc) = (sin(&shift)?, cos(&shift)?);
        let sine: Basic = add(&[mul(&[s.clone(), dc.clone()])?, mul(&[c.clone(), ds.clone()])?])?;
        let cosine: Basic = sub(&mul(&[c, dc])?, &mul(&[s, ds])?)?;
        let written: Basic = match node.head() {
            Head::Function(Function::Sin) => sine,
            Head::Function(Function::Cos) => cosine,
            Head::Function(Function::Sec) => div(&int(1), &cosine)?,
            Head::Function(Function::Csc) => div(&int(1), &sine)?,
            Head::Function(Function::Cot) => div(&cosine, &sine)?,
            _ => div(&sine, &cosine)?,
        };
        rules.insert(node.clone(), written);
    }
    Ok(Some(xreplace_evaluated(e, &rules)?))
}

/// Bounds which contain the values of `g` (interval arithmetic), a number
/// when `g` has no `theta` (`_enclosure`).
fn enclosure(g: &Basic, theta: &Basic) -> OptR {
    if !g.has(theta) {
        return Ok(Some(g.clone()));
    }
    if is_wave(g) {
        return Ok(Some(unit_bounds()));
    }
    if g == theta || g.args().is_empty() {
        return Ok(None);
    }
    let mut arguments: Vec<Basic> = Vec::new();
    for a in g.args() {
        if !is_expr(a) {
            return Ok(None);
        }
        let Some(inner) = enclosure(a, theta)? else {
            return Ok(None);
        };
        arguments.push(inner);
    }
    with_numbers(g, &arguments)
}

/// The operation `e` on bounds and real numbers (`AccumBounds(-1, 1) +
/// pi/2` is evaluated here, a sum for the core); `None` when no bounds or
/// number comes out (`_with_numbers`).
fn with_numbers(e: &Basic, arguments: &[Basic]) -> OptR {
    if arguments.iter().any(|a| !is_bounds(a) && has_any(a, &is_bounds)) {
        return Ok(None);
    }
    let value: Basic = if (e.is_add() || e.is_mul()) && !arguments.is_empty() {
        let mut value: Basic = arguments[0].clone();
        for a in &arguments[1..] {
            let (bounds, other) = if is_bounds(a) { (a, &value) } else { (&value, a) };
            value = match (is_bounds(bounds), e.is_add()) {
                (true, true) => ab_add(bounds, other)?,
                (true, false) => ab_mul(bounds, other)?,
                (false, true) => add(&[bounds.clone(), other.clone()])?,
                (false, false) => mul(&[bounds.clone(), other.clone()])?,
            };
        }
        value
    } else {
        rebuild_evaluated(e, arguments.to_vec())?
    };
    if is_bounds(&value) {
        return Ok(Some(value));
    }
    if has_any(&value, &is_bounds) || undefined_in(&value) || !yes(&value, Predicate::extended_real) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// The ends of bounds, a number being both.
fn ends(over: &Basic) -> (Basic, Basic) {
    if is_bounds(over) {
        (over.args()[0].clone(), over.args()[1].clone())
    } else {
        (over.clone(), over.clone())
    }
}

/// `_bounded`.
fn bounded(g: &Basic, theta: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(over) = enclosure(g, theta)? else {
        return Ok(None);
    };
    let (low, high) = ends(&over);
    Ok((yes(&low, Predicate::finite) && yes(&high, Predicate::finite)).then_some((low, high)))
}

/// `e` expanded as a sum of products (function of `z`)*(function of
/// `theta`), the terms with the same function of `theta` together
/// (`_by_waves`).
fn by_waves(e: &Basic, z: &Basic, theta: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut collected: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for term in terms_of(&expand_method(e)?) {
        let (constant, wave) = as_independent(&term, theta, false)?;
        if wave.has(z) {
            return Ok(None);
        }
        match collected.iter_mut().find(|(known, _)| *known == wave) {
            Some((_, constants)) => constants.push(constant),
            None => collected.push((wave, vec![constant])),
        }
    }
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for (wave, constants) in collected {
        found.push((add(&constants)?, wave));
    }
    Ok(Some(found))
}

fn is_continuous_function(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(
            Function::Exp
                | Function::Log
                | Function::Abs
                | Function::Sinh
                | Function::Cosh
                | Function::Tanh
                | Function::Asinh
                | Function::Atan
                | Function::Asin
                | Function::Acos
                | Function::Sin
                | Function::Cos
                | Function::Erf
                | Function::Erfc
                | Function::Max
                | Function::Min
        )
    )
}

/// The limit of `e` in `z` for every `theta` when it is bounded and proved
/// to be uniform in `theta`; `None` otherwise (`_uniform`).
fn uniform(e: &Basic, z: &Basic, z0: &Basic, dir: &str, theta: &Basic) -> OptR {
    // (a part which oscillates in another phase, the bound of its values no limit: x*(Si(x) - pi/2) + cos(x) at oo had
    // AccumBounds(-1, 1) + cos(theta), whose range AccumBounds(-2, 2) was its limit, which is 0)
    let finite_real = |at: &Basic| yes(at, Predicate::finite) && yes(at, Predicate::real) && !has_any(at, &is_bounds);
    if !e.has(z) {
        return Ok(bounded(e, theta)?.map(|_| e.clone()));
    }
    if !e.has(theta) {
        return Ok(limit_of(e, z, z0, dir)?.filter(finite_real));
    }
    if e.is_add() || e.is_mul() {
        let mut known: Vec<Basic> = Vec::new();
        for a in e.args() {
            if let Some(part) = uniform(a, z, z0, dir, theta)? {
                known.push(part);
            }
        }
        if known.len() == e.args().len() {
            return Ok(Some(if e.is_add() { add(&known)? } else { mul(&known)? }));
        }
        let Some(waves) = by_waves(e, z, theta)? else {
            return Ok(None);
        };
        let mut total: Vec<Basic> = Vec::new();
        for (constant, wave) in waves {
            let Some(at) = limit_of(&constant, z, z0, dir)?.filter(finite_real) else {
                return Ok(None);
            };
            if bounded(&wave, theta)?.is_none() {
                return Ok(None);
            }
            total.push(mul(&[at, wave])?);
        }
        return Ok(Some(add(&total)?));
    }
    if e.is_pow() {
        let exponent: &Basic = &e.args()[1];
        if exponent.has(z) || exponent.has(theta) || !yes(exponent, Predicate::real) {
            return Ok(None);
        }
        let Some(base) = uniform(&e.args()[0], z, z0, dir, theta)? else {
            return Ok(None);
        };
        let Some((low, high)) = bounded(&base, theta)? else {
            return Ok(None);
        };
        let integer: bool = yes(exponent, Predicate::integer);
        let continuous: bool = (integer && yes(exponent, Predicate::positive))
            || yes(&low, Predicate::positive)
            || (yes(&high, Predicate::negative) && integer);
        return if continuous {
            Ok(Some(pow(&base, exponent)?))
        } else {
            Ok(None)
        };
    }
    if is_continuous_function(e) {
        let mut arguments: Vec<Basic> = Vec::new();
        for a in e.args() {
            let Some(inner) = uniform(a, z, z0, dir, theta)? else {
                return Ok(None);
            };
            let Some((low, high)) = bounded(&inner, theta)? else {
                return Ok(None);
            };
            if e.is_function(Function::Log) && !yes(&low, Predicate::positive) {
                return Ok(None);
            }
            if matches!(e.head(), Head::Function(Function::Asin | Function::Acos))
                && !(yes(&add(&[low, int(1)])?, Predicate::positive) && yes(&sub(&int(1), &high)?, Predicate::positive))
            {
                return Ok(None);
            }
            arguments.push(inner);
        }
        return Ok(Some(rebuild_evaluated(e, arguments)?));
    }
    Ok(None)
}

type Harmonics = BTreeMap<i64, Basic>;

fn accumulate(total: &mut Harmonics, k: i64, c: Basic) -> PolyResult<()> {
    let sum: Basic = match total.get(&k) {
        Some(known) => add(&[known.clone(), c])?,
        None => c,
    };
    total.insert(k, sum);
    Ok(())
}

/// The coefficients `c_k` of `g = Sum(c_k*exp(I*k*theta))` for a polynomial
/// in `sin(n*theta)` and `cos(n*theta)` (`_harmonics`).
fn harmonics(g: &Basic, theta: &Basic) -> PolyResult<Option<Harmonics>> {
    if !g.has(theta) {
        return Ok(Some(BTreeMap::from([(0, g.clone())])));
    }
    if is_wave(g) {
        let Some(n) = as_int(&div(&g.args()[0], theta)?) else {
            return Ok(None);
        };
        if g.is_function(Function::Cos) {
            return Ok(Some(BTreeMap::from([(n, Basic::half()), (-n, Basic::half())])));
        }
        let up: Basic = mul(&[Basic::imaginary_unit(), Basic::half()])?;
        return Ok(Some(BTreeMap::from([(n, neg(&up)?), (-n, up)])));
    }
    if g.is_add() {
        let mut total: Harmonics = BTreeMap::new();
        for a in g.args() {
            let Some(part) = harmonics(a, theta)? else {
                return Ok(None);
            };
            for (k, c) in part {
                accumulate(&mut total, k, c)?;
            }
        }
        return Ok(Some(total));
    }
    let factors: Vec<Basic> = if g.is_mul() {
        g.args().to_vec()
    } else if g.is_pow() {
        match as_int(&g.args()[1]) {
            Some(n) if 0 < n && n <= LARGEST_HARMONIC => vec![g.args()[0].clone(); n as usize],
            _ => return Ok(None),
        }
    } else {
        return Ok(None);
    };
    let mut product: Harmonics = BTreeMap::from([(0, int(1))]);
    for a in &factors {
        let Some(part) = harmonics(a, theta)? else {
            return Ok(None);
        };
        let mut following: Harmonics = BTreeMap::new();
        for (k, c) in &product {
            for (m, d) in &part {
                accumulate(&mut following, k + m, expand_method(&mul(&[c.clone(), d.clone()])?)?)?;
            }
        }
        product = following;
    }
    Ok(Some(product))
}

/// The range of `A*sin(n*theta) + B*cos(n*theta) + C` (`_one_harmonic`).
fn one_harmonic(g: &Basic, theta: &Basic) -> OptR {
    let Some(found) = harmonics(g, theta)? else {
        return Ok(None);
    };
    let mut kept: Harmonics = BTreeMap::new();
    for (k, c) in found {
        if k < 0 {
            continue;
        }
        let mut value: Basic = expand_method(&c)?;
        if !yes(&value, Predicate::zero) && !value.is_integer_value() {
            value = simplify(&value)?;
        }
        if !yes(&value, Predicate::zero) {
            kept.insert(k, value);
        }
    }
    let constant: Basic = kept.remove(&0).unwrap_or_else(Basic::zero);
    if kept.len() > 1 {
        return Ok(None);
    }
    let Some(c) = kept.values().next() else {
        return Ok(Some(constant));
    };
    // c*exp(I*k*theta) and its conjugate: the amplitude is 2*|c|
    let (real, imaginary) = crate::functions::elementary::complexes::real_imag_parts(c)?;
    let square: Basic = expand_method(&add(&[pow(&real, &int(2))?, pow(&imaginary, &int(2))?])?)?;
    let amplitude: Basic = mul(&[int(2), pow(&simplify(&square)?, &Basic::half())?])?;
    if !yes(&amplitude, Predicate::nonnegative) {
        return Ok(None);
    }
    let low: Basic = simplify(&sub(&constant, &amplitude)?)?;
    let high: Basic = simplify(&add(&[constant, amplitude])?)?;
    if !yes(&low, Predicate::real) || !yes(&high, Predicate::real) {
        return Ok(None);
    }
    Ok(Some(accum_bounds(&low, &high)?))
}

/// The range of a polynomial in `cos(theta)` alone or in `sin(theta)` alone
/// with rational coefficients, when its critical points in this variable are
/// rational or quadratic (`_polynomial_range`).
fn polynomial_range(g: &Basic, theta: &Basic) -> OptR {
    let Some(found) = harmonics(g, theta)? else {
        return Ok(None);
    };
    let u: Basic = real_dummy("u");
    // the second time in theta = pi/2 - phi: exp(I*k*theta) = I**k*exp(-I*k*phi)
    for turned in [false, true] {
        let mut coefficients: Harmonics = BTreeMap::new();
        for (k, c) in &found {
            let c: Basic = if turned {
                mul(&[c.clone(), pow(&Basic::imaginary_unit(), &int(*k))?])?
            } else {
                c.clone()
            };
            coefficients.insert(*k, expand_method(&c)?);
        }
        if !coefficients
            .iter()
            .all(|(k, c)| c.as_rational().is_some() && coefficients.get(&-k) == Some(c))
        {
            continue;
        }
        // Sum(c_k*exp(I*k*theta)) = c_0 + Sum(2*c_k*T_k(u)), u = cos(theta)
        let mut previous: Basic = int(1);
        let mut current: Basic = u.clone();
        let mut value: Vec<Basic> = vec![coefficients.get(&0).cloned().unwrap_or_else(Basic::zero)];
        let largest: i64 = coefficients.keys().max().copied().unwrap_or(0);
        for k in 1..=largest {
            if let Some(c) = coefficients.get(&k) {
                value.push(mul(&[int(2), c.clone(), current.clone()])?);
            }
            let next: Basic = expand_method(&sub(&mul(&[int(2), u.clone(), current.clone()])?, &previous)?)?;
            (previous, current) = (current, next);
        }
        let value: Basic = expand_method(&add(&value)?)?;
        let Some(points) = critical_points(&derivative(&value, &u)?, &u)? else {
            return Ok(None);
        };
        let mut values: Vec<Basic> = vec![subs(&value, &u, &int(-1))?, subs(&value, &u, &int(1))?];
        for p in points {
            if yes(&sub(&int(1), &pow(&p, &int(2))?)?, Predicate::positive) {
                values.push(subs(&value, &u, &p)?);
            }
        }
        return between(&values);
    }
    Ok(None)
}

/// The real roots of a polynomial, `None` when one has no square root form
/// (`_critical_points`).
fn critical_points(derivative: &Basic, t: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if !derivative.has(t) {
        return Ok(Some(Vec::new()));
    }
    let roots: Vec<Basic> = crate::polys::complexrootof::real_roots(derivative, Some(t), true)?;
    let implicit = |n: &Basic| matches!(n.head(), Head::ComplexRootOf(_));
    Ok((!roots.iter().any(|r| has_any(r, &implicit))).then_some(roots))
}

/// The bounds from the least to the greatest of real numbers (`_between`).
fn between(values: &[Basic]) -> OptR {
    let mut sized: Vec<(f64, Basic)> = Vec::new();
    for value in values {
        let v: Basic = expand_method(&crate::simplify::radsimp::radsimp(value, true, 4)?)?;
        let Some((size, _)) = crate::numeric::reliable_complex(&v, 30, &[]) else {
            return Ok(None);
        };
        sized.push((size, v));
    }
    let least: f64 = sized.iter().map(|(s, _)| *s).fold(f64::INFINITY, f64::min);
    let most: f64 = sized.iter().map(|(s, _)| *s).fold(f64::NEG_INFINITY, f64::max);
    let simplest = |end: f64| -> Option<Basic> {
        sized
            .iter()
            .filter(|(s, _)| (s - end).abs() < 1e-12 * (1.0 + end.abs()))
            .map(|(_, v)| v.clone())
            .min_by_key(sort_key)
    };
    match (simplest(least), simplest(most)) {
        (Some(low), Some(high)) => Ok(Some(accum_bounds(&low, &high)?)),
        _ => Ok(None),
    }
}

/// The range of a rational function of `sin(n*theta)` and `cos(n*theta)` by
/// its critical points in `t = tan(theta/2)` (`_rational_range`).
fn rational_range(g: &Basic, theta: &Basic) -> OptR {
    let t: Basic = real_dummy("t");
    let square: Basic = pow(&t, &int(2))?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in g.atoms(Some(&is_wave)) {
        let Some(n) = as_int(&div(&node.args()[0], theta)?) else {
            return Ok(None);
        };
        // ((1 - t**2 + 2*I*t)/(1 + t**2))**n
        let (x, y) = (sub(&int(1), &square)?, mul(&[int(2), t.clone()])?);
        let (mut c, mut s): (Basic, Basic) = (int(1), int(0));
        for _ in 0..n.abs() {
            let next: Basic = expand_method(&sub(&mul(&[c.clone(), x.clone()])?, &mul(&[s.clone(), y.clone()])?)?)?;
            s = expand_method(&add(&[mul(&[c, y.clone()])?, mul(&[s, x.clone()])?])?)?;
            c = next;
        }
        if n < 0 {
            s = neg(&s)?;
        }
        let above: &Basic = if node.is_function(Function::Cos) { &c } else { &s };
        let below: Basic = pow(&add(&[int(1), square.clone()])?, &int(n.abs()))?;
        rules.insert(node.clone(), div(above, &below)?);
    }
    let quotient: Basic = xreplace_evaluated(g, &rules)?;
    if quotient.has(theta) {
        return Ok(None);
    }
    match rational_values(&quotient, &t) {
        Ok(Some(RationalValues::Constant(value))) => Ok(Some(value)),
        Ok(Some(RationalValues::Values(values))) => between(&values),
        Ok(None) | Err(PolyError::Polys(..)) => Ok(None), // (coefficients atan(3))
        Err(e) => Err(e),
    }
}

enum RationalValues {
    Constant(Basic),
    Values(Vec<Basic>),
}

/// The values of a rational function of `t` without poles at its critical
/// points and at infinity (a part of `_rational_range`).
fn rational_values(quotient: &Basic, t: &Basic) -> PolyResult<Option<RationalValues>> {
    use crate::polys::polytools::Poly;
    let (top, bottom) = as_numer_denom(&crate::polys::polytools::cancel(quotient, &[])?)?;
    let numerator: Poly = Poly::new(&top, std::slice::from_ref(t))?;
    let denominator: Poly = Poly::new(&bottom, std::slice::from_ref(t))?;
    let rational = |p: &Poly| -> PolyResult<bool> { Ok(p.all_coeffs()?.iter().all(|c| c.as_rational().is_some())) };
    if !rational(&numerator)? || !rational(&denominator)? {
        return Ok(None);
    }
    if denominator.degree(0)? > 0 && !crate::polys::complexrootof::real_roots(&bottom, Some(t), true)?.is_empty() {
        return Ok(None); // (a pole)
    }
    let slope: Basic = expand_method(&sub(
        &mul(&[derivative(&top, t)?, bottom.clone()])?,
        &mul(&[top.clone(), derivative(&bottom, t)?])?,
    )?)?;
    let whole: Basic = div(&top, &bottom)?;
    if slope == Basic::zero() {
        return Ok(Some(RationalValues::Constant(whole)));
    }
    let Some(points) = critical_points(&slope, t)? else {
        return Ok(None);
    };
    let mut values: Vec<Basic> = Vec::new();
    for p in &points {
        values.push(subs(&whole, t, p)?);
    }
    // the value at theta = pi, t = oo
    let difference: i64 = numerator.degree(0)? - denominator.degree(0)?;
    if difference > 0 {
        return Ok(None);
    }
    values.push(if difference == 0 {
        div(&numerator.LC()?, &denominator.LC()?)?
    } else {
        Basic::zero()
    });
    Ok(Some(RationalValues::Values(values)))
}

/// The exact range of `g` over a period of `theta` (`_range`).
fn range_of(g: &Basic, theta: &Basic) -> OptR {
    if !g.has(theta) {
        return Ok(Some(g.clone()));
    }
    if is_wave(g) && div(&g.args()[0], theta)?.is_integer_value() {
        return Ok(Some(unit_bounds()));
    }
    let moving: Vec<usize> = (0..g.args().len()).filter(|k| g.args()[*k].has(theta)).collect();
    if let [k] = moving.as_slice() {
        if is_expr(&g.args()[*k]) {
            // the range of a function of one quantity is the function over its range
            let Some(over) = range_of(&g.args()[*k], theta)? else {
                return Ok(None);
            };
            if !g.args().iter().all(is_expr) {
                return Ok(None);
            }
            let mut arguments: Vec<Basic> = g.args().to_vec();
            arguments[*k] = over;
            return with_numbers(g, &arguments);
        }
    }
    if g.is_add() || g.is_mul() {
        // a constant which is no rational number apart: cos(2*x) - cos(x) + atan(3) raised CoercionFailed
        let (constant, rest) = as_independent(g, theta, g.is_add())?;
        if constant.as_rational().is_none() && yes(&constant, Predicate::real) {
            let Some(over) = range_of(&rest, theta)? else {
                return Ok(None);
            };
            return with_numbers(g, &[constant, over]);
        }
    }
    if let Some(found) = one_harmonic(g, theta)? {
        return Ok(Some(found));
    }
    if let Some(found) = polynomial_range(g, theta)? {
        return Ok(Some(found));
    }
    rational_range(g, theta)
}

/// The limit of `c(z)*U` when `c` tends to 0 with one sign and `U` is an
/// unbounded oscillation without `z` outside its waves (`tan(x)/x`,
/// `log(sin(x) + 1)/x`): next to each pole `U` goes through all the values
/// from a bounded one to the infinity, so that the accumulation points are 0
/// and the half lines on which `U` is unbounded (`_vanishing_factor`).
fn vanishing_factor(e: &Basic, nodes: &[Basic], z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let theta: Basic = real_dummy("theta");
    let (waves, rest): (Vec<Basic>, Vec<Basic>) = factors_of(e)
        .into_iter()
        .partition(|factor| nodes.iter().any(|node| factor.has(node)));
    if waves.is_empty() || !rest.iter().any(|factor| factor.has(z)) {
        return Ok(None);
    }
    let (waves, rest): (Basic, Basic) = (mul(&waves)?, mul(&rest)?);
    let Some(written) = in_one_phase(&waves, nodes, z, z0, dir, &theta)?.filter(|w| !w.has(z)) else {
        return Ok(None);
    };
    let side: Option<Basic> = limit_of(&crate::functions::elementary::complexes::sign(&rest)?, z, z0, dir)?;
    let Some(positive) = side.and_then(|s| match as_int(&s) {
        Some(1) => Some(true),
        Some(-1) => Some(false),
        _ => None,
    }) else {
        return Ok(None);
    };
    if limit_of(&rest, z, z0, dir)? != Some(Basic::zero()) {
        return Ok(None);
    }
    let over: Option<Basic> = match range_of(&written, &theta)? {
        Some(over) => Some(over),
        None => limit_of(&waves, z, z0, dir)?,
    };
    let Some(over) = over.filter(is_bounds) else {
        return Ok(None);
    };
    let (min, max) = ends(&over);
    let (below, above) = (!yes(&min, Predicate::finite), !yes(&max, Predicate::finite));
    let (below, above) = if positive { (below, above) } else { (above, below) };
    let low: Basic = if below { Basic::negative_oo() } else { Basic::zero() };
    let high: Basic = if above { Basic::oo() } else { Basic::zero() };
    Ok(Some(accum_bounds(&low, &high)?))
}

/// The limit of `e` as `z` tends to `z0` when trigonometric functions of
/// one phase oscillate in it: the exact bounds of its accumulation points,
/// or a number when they are one; `None` when they are not found. With
/// `exact` false the bounds of interval arithmetic, which contain the
/// accumulation points, when the exact ones are not found
/// (`oscillation_limit`).
pub fn oscillation_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str, exact: bool) -> OptR {
    let nodes: Vec<Basic> = oscillating(e, z, z0, dir)?.unwrap_or_default();
    if nodes.is_empty() {
        return Ok(None);
    }
    let theta: Basic = real_dummy("theta");
    if e.is_mul() {
        if let Some(vanishing) = vanishing_factor(e, &nodes, z, z0, dir)? {
            return Ok(Some(vanishing));
        }
    }
    let Some(written) = in_one_phase(e, &nodes, z, z0, dir, &theta)? else {
        return Ok(None);
    };
    let g: Basic = if written.has(z) {
        match uniform(&written, z, z0, dir, &theta)? {
            Some(g) => g,
            None => return Ok(None),
        }
    } else {
        written
    };
    match range_of(&g, &theta)? {
        None if !exact => enclosure(&g, &theta),
        found => Ok(found),
    }
}

/// The largest number of terms of the auxiliary functions of `Si` and `Ci`
/// (`_AUXILIARY_TERMS`).
const AUXILIARY_TERMS: i64 = 4;

/// The first `terms` terms of the asymptotic expansions of the auxiliary
/// functions `f(u)` and `g(u)` of the sine and cosine integrals at infinity
/// (DLMF 6.12.3, 6.12.4) (`_auxiliary`).
fn auxiliary(u: &Basic, terms: i64) -> PolyResult<(Basic, Basic)> {
    use crate::functions::combinatorial::factorials::factorial;
    let term = |k: i64, n: i64| -> R {
        let sign: Basic = int(if k % 2 == 0 { 1 } else { -1 });
        div(&mul(&[sign, factorial(&int(n))?])?, &pow(u, &int(n + 1))?)
    };
    let mut f: Vec<Basic> = Vec::new();
    let mut g: Vec<Basic> = Vec::new();
    for k in 0..terms {
        f.push(term(k, 2 * k)?);
        g.push(term(k, 2 * k + 1)?);
    }
    Ok((add(&f)?, add(&g)?))
}

/// `e` with the sine and cosine integrals of real arguments which tend to
/// infinity (as `z` tends to `oo` or `-oo`) written in waves of their
/// arguments, `Si(u) = pi/2 - f(u)*cos(u) - g(u)*sin(u)` and `Ci(u) =
/// f(u)*sin(u) - g(u)*cos(u)` (DLMF 6.2.17, 6.2.18), the auxiliary functions
/// `f` and `g` cut after `N` terms; `None` when there is none, or when a
/// remainder is not proved to vanish in `e`.
///
/// For `u > 0` the remainders of `f` and `g` are less in absolute value than
/// their first omitted terms, `(2*N)!/u**(2*N + 1)` and `(2*N + 1)!/u**(2*N +
/// 2)` (DLMF 6.12(ii)); `e` is linear in the node, `A + B*Si(u)`, and the
/// remainder vanishes when `B/u**(2*N + 1)` tends to 0. `e` and the rewritten
/// expression then differ by a term which tends to 0, and have the same
/// limit, or the same points of accumulation: the oscillations of `Si` cancel
/// against those of the trigonometric functions of the same argument (known
/// bugs, batch 31: `x*(Si(x) - pi/2) + cos(x)` tends to 0, `-sin(x)/x`, where
/// the bounds of the terms, `AccumBounds(-1, 1)` each, cancel nothing)
/// (`sine_integrals_in_waves`).
pub fn sine_integrals_in_waves(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    use crate::functions::elementary::trigonometric::{cos, sin};
    if !is_oo(z0) && !is_moo(z0) {
        return Ok(None);
    }
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(Function::Si | Function::Ci)) && n.has(z)
    }));
    if nodes.is_empty() {
        return Ok(None);
    }
    nodes.sort_by_cached_key(sort_key);
    let positive: Basic = crate::core::symbol::Dummy::new("p", &[(Predicate::positive, true)]).0;
    let along: Basic = if is_oo(z0) { positive } else { neg(&positive)? };
    let ahead: HashMap<Basic, Basic> = [(z.clone(), along)].into_iter().collect();
    let mut e: Basic = e.clone();
    for node in nodes {
        let mut u: Basic = node.args()[0].clone();
        if !yes(&xreplace_evaluated(&u, &ahead)?, Predicate::extended_real) {
            return Ok(None);
        }
        let Some(at) = limit_of(&u, z, z0, dir)? else {
            return Ok(None);
        };
        let mut sign: Basic = int(1);
        if is_moo(&at) && node.is_function(Function::Si) {
            sign = int(-1);
            u = neg(&u)?;
        } else if !is_oo(&at) {
            return Ok(None);
        }
        let s: Basic = crate::core::symbol::Dummy::new("s", &[]).0;
        let apart: HashMap<Basic, Basic> = [(node.clone(), s.clone())].into_iter().collect();
        let linear: Basic = xreplace_evaluated(&e, &apart)?;
        if polynomial_like(&linear, std::slice::from_ref(&s), PolynomialKind::Polynomial) != Some(true) {
            return Ok(None);
        }
        let slope: Basic = derivative(&linear, &s)?;
        if slope.has(&s) {
            return Ok(None);
        }
        let mut enough: Option<i64> = None;
        for terms in 1..=AUXILIARY_TERMS {
            let remainder: Basic = div(&slope, &pow(&u, &int(2 * terms + 1))?)?;
            if limit_of(&remainder, z, z0, dir)?.is_some_and(|end| end == Basic::zero()) {
                enough = Some(terms);
                break;
            }
        }
        let Some(terms) = enough else {
            return Ok(None);
        };
        let (f, g) = auxiliary(&u, terms)?;
        let (sine, cosine) = (sin(&u)?, cos(&u)?);
        let waves: Basic = if node.is_function(Function::Si) {
            let half_turn: Basic = div(&Basic::pi(), &int(2))?;
            sub(&sub(&half_turn, &mul(&[f, cosine])?)?, &mul(&[g, sine])?)?
        } else {
            sub(&mul(&[f, sine])?, &mul(&[g, cosine])?)?
        };
        let rule: HashMap<Basic, Basic> = [(s, mul(&[sign, waves])?)].into_iter().collect();
        e = expand_method(&xreplace_evaluated(&linear, &rule)?)?;
    }
    Ok(Some(e))
}

/// Whether `e`, which oscillates in one phase next to `z0`, takes a positive
/// and a negative value in every period, with a limit uniform in the phase:
/// the values on which it accumulates contain an interval around 0, so that
/// its product with a factor which tends to an infinity accumulates on the
/// whole real line. Proved by the values of the limit at the points of a
/// period, whose signs are reliable (`takes_both_signs`).
pub fn takes_both_signs(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    use crate::core::evalf::{parts, Real};
    let nodes: Vec<Basic> = oscillating(e, z, z0, dir)?.unwrap_or_default();
    if nodes.is_empty() {
        return Ok(false);
    }
    let theta: Basic = real_dummy("theta");
    let Some(written) = in_one_phase(e, &nodes, z, z0, dir, &theta)? else {
        return Ok(false);
    };
    let g: Option<Basic> = if written.has(z) {
        uniform(&written, z, z0, dir, &theta)?
    } else {
        Some(written)
    };
    let Some(g) = g.filter(|g| !g.has(z)) else {
        return Ok(false);
    };
    if bounded(&g, &theta)?.is_none() {
        return Ok(false);
    }
    let (mut above, mut below) = (false, false);
    for k in 0..24 {
        let point: Basic = add(&[
            mul(&[Basic::from_rational(crate::numbers::rat(k, 12)), Basic::pi()])?,
            Basic::from_rational(crate::numbers::rat(1, 7)),
        ])?;
        let Some(value) = crate::numeric::reliable_value(&g, 30, &[(theta.clone(), point)]) else {
            continue;
        };
        let (real, imaginary) = parts(&value);
        if imaginary != Real::ZERO {
            continue;
        }
        above = above || real > Real::ZERO;
        below = below || real < Real::ZERO;
        if above && below {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the value `found` for the limit of `e` is not proved because a
/// pole of an oscillation is reached on the way:
///
/// - `e` has a negative power or a logarithm of a quantity which accumulates
///   on bounds with 0 at an end and is not proved to stay on their side of
///   0: `1/(sin(x)**2 - 1/x)` takes large negative values too, and its limit
///   was `AccumBounds(1, oo)`, the range of `1/y` over `[0, 1]`;
/// - an unbounded oscillation meets a term or a factor which tends to 0 or
///   to an infinity: `exp(-x)*tan(x)` takes every value next to each pole,
///   and its limit was 0 (`leaves_the_bounds`).
pub fn leaves_the_bounds(e: &Basic, found: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    let (below, above): (bool, bool) = if is_bounds(found) {
        (is_moo(&found.args()[0]), is_oo(&found.args()[1]))
    } else {
        (false, false)
    };
    if below && above {
        return Ok(false);
    }
    let nodes: Vec<Basic> = oscillating(e, z, z0, dir)?.unwrap_or_default();
    if nodes.is_empty() {
        return Ok(false);
    }
    let theta: Basic = real_dummy("theta");
    let mixed: bool = in_one_phase(e, &nodes, z, z0, dir, &theta)?.map_or(true, |written| written.has(z));
    let half: bool = below || above;
    let mut pending: Vec<Basic> = vec![e.clone()];
    while let Some(node) = pending.pop() {
        if !node.has(z) {
            continue;
        }
        let mut inner: Option<Basic> = None;
        let mut even: bool = false;
        match node.head() {
            Head::Function(Function::Tan | Function::Cot | Function::Sec | Function::Csc) => {
                if mixed && nodes.contains(&node) {
                    return Ok(true);
                }
                continue;
            }
            Head::Pow if !node.args()[1].has(z) => {
                let (base, exponent) = (&node.args()[0], &node.args()[1]);
                pending.push(base.clone());
                if !yes(exponent, Predicate::negative) {
                    continue;
                }
                even = yes(exponent, Predicate::even);
                inner = Some(base.clone());
            }
            Head::Function(Function::Log) => {
                pending.push(node.args()[0].clone());
                inner = Some(node.args()[0].clone());
            }
            Head::Add
            | Head::Mul
            | Head::Pow
            | Head::Function(Function::Exp | Function::Abs | Function::Sinh | Function::Cosh) => {
                pending.extend(node.args().iter().cloned());
            }
            _ => {}
        }
        let Some(inner) = inner.filter(|inner| inner.has(z)) else {
            continue;
        };
        let Some(at) = limit_of(&inner, z, z0, dir)?.filter(is_bounds) else {
            continue;
        };
        let (min, max) = ends(&at);
        if yes(&min, Predicate::extended_positive) || yes(&max, Predicate::extended_negative) {
            continue;
        }
        if mixed && !half {
            return Ok(true);
        }
        for (side, end) in [(1i64, &min), (-1, &max)] {
            if yes(end, Predicate::zero) && !even && !stays(&mul(&[int(side), inner.clone()])?, z, z0, dir)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether the values of `e`, an expression in `z` only, do not approach
/// the number `found`: next to 1/300 and 1/100000 from the point they stay
/// as far from it. The series of `atan(sin(x))` in Gruntz's algorithm is
/// that of logarithms of complex bounds, which cancel: `sqrt(atan(sin(x)) +
/// 2) - exp(-x)` tended to `sqrt(2)` (`misses_the_waves`).
pub fn misses_the_waves(e: &Basic, found: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    use super::branchcuts::{number_near, size};
    if e.free_symbols() != BTreeSet::from([z.clone()])
        || !is_number(found)
        || is(found, Predicate::finite) == Some(false)
        || z0.has(z)
    {
        return Ok(false);
    }
    let Some(target) = number_near(found, z, found)? else {
        return Ok(false);
    };
    if oscillating(e, z, z0, dir)?.map_or(true, |nodes| nodes.is_empty()) {
        return Ok(false);
    }
    let mut deviations: Vec<f64> = Vec::new();
    for far in [300i64, 100_000] {
        let mut largest: f64 = 0.0;
        for j in 0..12i64 {
            let t: Basic = div(&int(7 * far + 37 * j), &int(7))?;
            let point: Basic = if is_oo(z0) {
                t
            } else if is_moo(z0) {
                neg(&t)?
            } else if dir == "-" {
                sub(z0, &div(&int(1), &t)?)?
            } else {
                add(&[z0.clone(), div(&int(1), &t)?])?
            };
            let Some(value) = number_near(e, z, &point)? else {
                return Ok(false);
            };
            largest = largest.max(size(&(&value - &target)));
        }
        deviations.push(largest);
    }
    Ok(deviations[1] > 1e-9 && deviations[1] > 0.9 * deviations[0])
}

/// The bounds `found` of the limit of `e` when they are `(0, oo)` or `(-oo,
/// 0)`, the sign of a leading term `t*AccumBounds(0, b)`, and `e` is proved
/// to stay on their side of 0; the whole line otherwise: `x**2*(sin(x) + 1)
/// - x` is negative where `sin(x)` is next to -1 (`one_sided`).
pub fn one_sided(e: &Basic, found: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    let (min, max) = ends(found);
    let side: Basic = if yes(&min, Predicate::zero) && is_oo(&max) {
        e.clone()
    } else if yes(&max, Predicate::zero) && is_moo(&min) {
        neg(e)?
    } else {
        return Ok(found.clone());
    };
    Ok(if stays(&side, z, z0, dir)? {
        found.clone()
    } else {
        bounds_node(&Basic::negative_oo(), &Basic::oo())
    })
}

/// Whether `e >= 0` is proved on the way: the terms which do not oscillate
/// are nonnegative next to `z0`, the others have a nonnegative sum by
/// interval arithmetic (`_stays`).
fn stays(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    let factored: Basic = crate::core::exprtools::factor_terms(e, false, false, false, true)?;
    if factored.is_mul() {
        let mut negative: bool = false;
        for a in factored.args() {
            if !stays(a, z, z0, dir)? {
                if !stays(&neg(a)?, z, z0, dir)? {
                    return Ok(false);
                }
                negative = !negative;
            }
        }
        return Ok(!negative);
    }
    let distance: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let place: Basic = if is_oo(z0) {
        div(&int(1), &distance)?
    } else if is_moo(z0) {
        div(&int(-1), &distance)?
    } else if dir == "+" {
        add(&[z0.clone(), distance])?
    } else {
        sub(z0, &distance)?
    };
    if yes(&subs(e, z, &place)?, Predicate::nonnegative) {
        return Ok(true);
    }
    let nodes: Vec<Basic> = oscillating(e, z, z0, dir)?.unwrap_or_default();
    if nodes.is_empty() {
        return Ok(false);
    }
    let theta: Basic = real_dummy("theta");
    let Some(written) = in_one_phase(e, &nodes, z, z0, dir, &theta)? else {
        return Ok(false);
    };
    let mut still: Vec<Basic> = Vec::new();
    let mut waves: Vec<Basic> = Vec::new();
    for term in terms_of(&written) {
        if !term.has(z) {
            waves.push(term);
        } else if !term.has(&theta) {
            still.push(term);
        } else {
            return Ok(false);
        }
    }
    let Some(low) = range_of(&add(&waves)?, &theta)? else {
        return Ok(false);
    };
    if !yes(&ends(&low).0, Predicate::nonnegative) {
        return Ok(false);
    }
    if still.is_empty() {
        return Ok(true);
    }
    let rest: Basic = add(&still)?;
    if rest.is_function(Function::Sign) {
        return Ok(false);
    }
    let at: Option<Basic> = limit_of(&crate::functions::elementary::complexes::sign(&rest)?, z, z0, dir)?;
    Ok(at == Some(int(1)))
}

/// `e` with the sums and products of bounds and real numbers evaluated
/// (`AccumBounds(-1, 1) + pi/2`, `exp(log(2)*AccumBounds(-1, 1))`), as the
/// operators of the bounds do (`evaluated_bounds`).
pub fn evaluated_bounds(e: &Basic) -> R {
    if is_bounds(e) || !has_any(e, &is_bounds) || !e.args().iter().all(is_expr) {
        return Ok(e.clone());
    }
    let mut arguments: Vec<Basic> = Vec::new();
    for a in e.args() {
        arguments.push(evaluated_bounds(a)?);
    }
    if let Some(value) = with_numbers(e, &arguments)? {
        return Ok(value);
    }
    rebuild_evaluated(e, arguments)
}
