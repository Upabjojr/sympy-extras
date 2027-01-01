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
//!   tan(theta/2)`, in radicals or as roots of a resultant;
//! - the greatest or the least of such functions, and a function of one wave
//!   and its absolute value.
//!
//! The functions return `None` for everything else, and the caller keeps the
//! bounds of the interval arithmetic, which contain the accumulation points.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::core::accumbounds::{ab_add, ab_mul, accum_bounds, bounds_node, is_bounds};
use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::Real;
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

/// `g`, a rational function of `sin(n*theta)` and `cos(n*theta)`, written in
/// `t = tan(theta/2)`; `None` when a sine or cosine is not of an integer
/// multiple of `theta` or `theta` remains (`_half_angle`).
fn half_angle(g: &Basic, theta: &Basic, t: &Basic) -> OptR {
    let square: Basic = pow(t, &int(2))?;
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
    Ok((!quotient.has(theta)).then_some(quotient))
}

/// A rational function of `t` without real poles: its numerator and its
/// denominator, polynomials with rational coefficients, and its value at `t =
/// oo` (`theta = pi`).
struct Quotient {
    top: Basic,
    bottom: Basic,
    at_infinity: Basic,
}

/// The value, `None` for an error of the polynomials (Python's `except
/// (PolynomialError, CoercionFailed)`).
fn of_polynomials<T>(found: PolyResult<Option<T>>) -> PolyResult<Option<T>> {
    match found {
        Err(PolyError::Polys(..)) => Ok(None), // (coefficients atan(3))
        found => found,
    }
}

/// Whether the coefficients of `p` in `t` are rational numbers.
fn rational_coefficients(p: &crate::polys::polytools::Poly) -> PolyResult<bool> {
    Ok(p.all_coeffs()?.iter().all(|c| c.as_rational().is_some()))
}

/// The [`Quotient`] of a rational function of `t`; `None` for another
/// function, or with a real pole (`_rational_quotient`).
fn rational_quotient(quotient: &Basic, t: &Basic) -> PolyResult<Option<Quotient>> {
    of_polynomials(quotient_without_poles(quotient, t))
}

fn quotient_without_poles(quotient: &Basic, t: &Basic) -> PolyResult<Option<Quotient>> {
    use crate::polys::polytools::Poly;
    let (top, bottom) = as_numer_denom(&crate::polys::polytools::cancel(quotient, &[])?)?;
    let numerator: Poly = Poly::new(&top, std::slice::from_ref(t))?;
    let denominator: Poly = Poly::new(&bottom, std::slice::from_ref(t))?;
    if !rational_coefficients(&numerator)? || !rational_coefficients(&denominator)? {
        return Ok(None);
    }
    if denominator.degree(0)? > 0 && !crate::polys::complexrootof::real_roots(&bottom, Some(t), true)?.is_empty() {
        return Ok(None); // (a pole)
    }
    let difference: i64 = numerator.degree(0)? - denominator.degree(0)?;
    if difference > 0 {
        return Ok(None);
    }
    let at_infinity: Basic = if difference == 0 {
        div(&numerator.LC()?, &denominator.LC()?)?
    } else {
        Basic::zero()
    };
    Ok(Some(Quotient {
        top,
        bottom,
        at_infinity,
    }))
}

/// The numerator `top'*bottom - top*bottom'` of the derivative of
/// `top/bottom`.
fn slope_of(top: &Basic, bottom: &Basic, t: &Basic) -> R {
    expand_method(&sub(
        &mul(&[derivative(top, t)?, bottom.clone()])?,
        &mul(&[top.clone(), derivative(bottom, t)?])?,
    )?)
}

/// The range of a rational function of `sin(n*theta)` and `cos(n*theta)` by
/// its critical points in `t = tan(theta/2)`: their values in radicals, or,
/// where the critical points are not, the roots of the resultant `res_t(p -
/// v*q, f)` of the numerator `p`, the denominator `q` and the irreducible
/// factor `f` of the derivative which vanishes at the extreme
/// ([`algebraic_extremes`]) (`_rational_range`).
fn rational_range(g: &Basic, theta: &Basic) -> OptR {
    let t: Basic = real_dummy("t");
    let Some(quotient) = half_angle(g, theta, &t)? else {
        return Ok(None);
    };
    let Some(Quotient {
        top,
        bottom,
        at_infinity,
    }) = rational_quotient(&quotient, &t)?
    else {
        return Ok(None);
    };
    let slope: Basic = slope_of(&top, &bottom, &t)?;
    let whole: Basic = div(&top, &bottom)?;
    if slope == Basic::zero() {
        return Ok(Some(whole));
    }
    let points: Option<Vec<Basic>> = match critical_points(&slope, &t) {
        Err(PolyError::Polys(..)) => return Ok(None),
        points => points?,
    };
    let Some(points) = points else {
        return algebraic_extremes(&[(top, bottom)], &[slope], &at_infinity, &t, false);
    };
    let mut values: Vec<Basic> = Vec::new();
    for p in &points {
        values.push(subs(&whole, &t, p)?);
    }
    // the value at theta = pi, t = oo
    values.push(at_infinity);
    between(&values)
}

/// The bits of the numerical values by which the extreme values are told apart
/// (`_EXTREME_PREC`).
const EXTREME_PREC: usize = 320;

fn magnitude(x: &Real) -> Real {
    if *x < Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

/// Half of the bits of [`EXTREME_PREC`], relative to `x`.
fn tolerance(x: &Real) -> Real {
    let half: crate::numbers::Rat = crate::numbers::rat(1, 2).pow(EXTREME_PREC / 2);
    let one: Real = crate::core::evalf::real_rat(&crate::numbers::rat(1, 1), EXTREME_PREC);
    crate::core::evalf::real_rat(&half, EXTREME_PREC) * (one + magnitude(x))
}

/// The real number `e` at [`EXTREME_PREC`] bits, `None` when it is not
/// evaluated or not real (`_number`).
fn number_of(e: &Basic) -> Option<Real> {
    let (re, im) = crate::core::evalf::parts(&crate::core::evalf::numeric_value(e, EXTREME_PREC)?);
    let size: Real = magnitude(&re) + magnitude(&im);
    if magnitude(&im) > tolerance(&size) {
        return None;
    }
    Some(re)
}

/// The irreducible factors of a polynomial in `t`, the constants left out.
fn irreducible_factors(polynomial: &Basic, t: &Basic) -> PolyResult<Vec<Basic>> {
    let (_, factors) = crate::polys::polytools::Poly::new(polynomial, std::slice::from_ref(t))?.factor_list()?;
    let mut found: Vec<Basic> = Vec::new();
    for (factor, _) in factors {
        let factor: Basic = factor.as_expr()?;
        if factor.has(t) {
            found.push(factor);
        }
    }
    Ok(found)
}

/// A real root of an irreducible factor of a polynomial, with its value.
#[derive(Clone)]
struct RealPoint {
    root: Basic,
    factor: Basic,
    value: Real,
}

/// The real roots of the polynomials (rational coefficients), each with the
/// irreducible factor of which it is a root and its value; `None` when one is
/// not evaluated (`_real_points`).
fn real_points(polynomials: &[Basic], t: &Basic) -> PolyResult<Option<Vec<RealPoint>>> {
    let mut found: Vec<RealPoint> = Vec::new();
    let mut seen: Vec<Basic> = Vec::new();
    for polynomial in polynomials {
        for factor in irreducible_factors(polynomial, t)? {
            if seen.contains(&factor) {
                continue;
            }
            seen.push(factor.clone());
            for root in crate::polys::complexrootof::real_roots(&factor, Some(t), true)? {
                let Some(value) = number_of(&root) else {
                    return Ok(None);
                };
                found.push(RealPoint {
                    root,
                    factor: factor.clone(),
                    value,
                });
            }
        }
    }
    Ok(Some(found))
}

/// `top/bottom` at the number `point` (`_value_of`).
fn value_of(top: &Basic, bottom: &Basic, t: &Basic, point: &Real) -> PolyResult<Real> {
    let at = |e: &Basic| -> PolyResult<Real> {
        let mut total: Real = Real::ZERO;
        for c in crate::polys::polytools::Poly::new(e, std::slice::from_ref(t))?.all_coeffs()? {
            if let Some(c) = c.as_rational() {
                total = total * point + crate::core::evalf::real_rat(c, EXTREME_PREC);
            }
        }
        Ok(total)
    };
    Ok(at(top)? / at(bottom)?)
}

fn is_root_of(e: &Basic) -> bool {
    matches!(e.head(), Head::ComplexRootOf(_))
}

fn is_imaginary_unit(e: &Basic) -> bool {
    matches!(e.head(), Head::ImaginaryUnit)
}

/// The value of `top/bottom` at `root`, a root of the irreducible `factor`,
/// whose number is `near`: by substitution when the root is written in
/// radicals; else the root of the resultant `res_t(top - v*bottom, factor)` (a
/// polynomial in `v` whose roots are the values of the quotient at the roots
/// of `factor`) which is `near`, in radicals when its factor has them (degree
/// up to 4, real radicals), else as a `CRootOf` (`_exact_value`).
fn exact_value(top: &Basic, bottom: &Basic, factor: &Basic, root: &Basic, t: &Basic, near: &Real) -> OptR {
    if !has_any(root, &is_root_of) {
        let value: Basic = subs(&div(top, bottom)?, t, root)?;
        return Ok(Some(expand_method(&crate::simplify::radsimp::radsimp(
            &value, true, 4,
        )?)?));
    }
    let v: Basic = real_dummy("v");
    let moved: Basic = sub(top, &mul(&[v.clone(), bottom.clone()])?)?;
    let resolvent: Basic = crate::polys::polytools::resultant_expr(&moved, factor, std::slice::from_ref(t))?;
    if !resolvent.has(&v) {
        return Ok(None);
    }
    let allowed: Real = tolerance(near);
    let mut matches_near: Vec<Basic> = Vec::new();
    for f in irreducible_factors(&resolvent, &v)? {
        let mut candidates: Vec<Basic> = Vec::new();
        if crate::polys::polytools::degree(&f, &v)? <= 4 {
            let found = crate::polys::polyroots::roots(&f, std::slice::from_ref(&v), true, true, None)?;
            candidates = found
                .iter()
                .map(|(c, _)| c.clone())
                .filter(|c| !has_any(c, &is_imaginary_unit))
                .collect();
        }
        if candidates.is_empty() {
            candidates = crate::polys::complexrootof::real_roots(&f, Some(&v), true)?;
        }
        for c in candidates {
            if number_of(&c).is_some_and(|value| magnitude(&(value - near)) < allowed) {
                matches_near.push(c);
            }
        }
    }
    Ok(if matches_near.len() == 1 { matches_near.pop() } else { None })
}

/// A value of an envelope: the active piece and the point, `None` for `t =
/// oo`.
struct Candidate {
    value: Real,
    place: Option<(usize, RealPoint)>,
}

/// The position of the first least (`greatest` false) or greatest value.
fn extreme_position(values: &[&Real], greatest: bool) -> usize {
    let mut best: usize = 0;
    for (k, value) in values.iter().enumerate() {
        if (greatest && *value > values[best]) || (!greatest && *value < values[best]) {
            best = k;
        }
    }
    best
}

/// The bounds of the envelope of the rational functions `pieces` (`top/bottom`
/// in `t`, rational coefficients, no real poles; their greatest, or with
/// `envelope_of_least` their least, at each `t`), whose extremes are at the
/// real roots of `polynomials` (critical points and crossings) or at `t =
/// oo`, where its value is `at_infinity`. The candidates are compared by their
/// numbers, and the extremes written exactly by [`exact_value`]; `None` when
/// one is not found (`_algebraic_extremes`).
fn algebraic_extremes(
    pieces: &[(Basic, Basic)],
    polynomials: &[Basic],
    at_infinity: &Basic,
    t: &Basic,
    envelope_of_least: bool,
) -> OptR {
    let Some(points) = real_points(polynomials, t)? else {
        return Ok(None);
    };
    let Some(infinity) = number_of(at_infinity) else {
        return Ok(None);
    };
    let mut candidates: Vec<Candidate> = vec![Candidate {
        value: infinity,
        place: None,
    }];
    for point in points {
        let mut values: Vec<Real> = Vec::new();
        for (top, bottom) in pieces {
            values.push(value_of(top, bottom, t, &point.value)?);
        }
        let active: usize = extreme_position(&values.iter().collect::<Vec<&Real>>(), !envelope_of_least);
        candidates.push(Candidate {
            value: values.swap_remove(active),
            place: Some((active, point)),
        });
    }
    let mut bounds: Vec<Basic> = Vec::new();
    for greatest in [false, true] {
        let values: Vec<&Real> = candidates.iter().map(|c| &c.value).collect();
        let chosen: &Candidate = &candidates[extreme_position(&values, greatest)];
        // (the candidates of the same value: the exact value from the one whose root is in radicals)
        let allowed: Real = tolerance(&chosen.value);
        let same: Vec<&Candidate> = candidates
            .iter()
            .filter(|c| magnitude(&(c.value.clone() - &chosen.value)) < allowed)
            .collect();
        if chosen.place.is_none() || same.iter().any(|c| c.place.is_none()) {
            bounds.push(at_infinity.clone());
            continue;
        }
        let mut places: Vec<&(usize, RealPoint)> = same.iter().filter_map(|c| c.place.as_ref()).collect();
        places.sort_by_cached_key(|(_, point)| sort_key(&point.root));
        let mut exact: Option<Basic> = None;
        for (active, point) in places {
            let (top, bottom) = &pieces[*active];
            exact = exact_value(top, bottom, &point.factor, &point.root, t, &chosen.value)?;
            if exact.is_some() {
                break;
            }
        }
        let Some(exact) = exact else {
            return Ok(None);
        };
        bounds.push(exact);
    }
    Ok(Some(accum_bounds(&bounds[0], &bounds[1])?))
}

/// The range of `Max` or `Min` of rational functions of `sin(n*theta)` and
/// `cos(n*theta)`: its extremes are at the critical points of the functions,
/// at their crossings and at `theta = pi` (`Max(sin(theta), cos(theta))` has
/// the least value `-sqrt(2)/2` where they cross) (`_envelope_range`).
fn envelope_range(g: &Basic, theta: &Basic) -> OptR {
    let least: bool = match g.head() {
        Head::Function(Function::Max) => false,
        Head::Function(Function::Min) => true,
        _ => return Ok(None),
    };
    let t: Basic = real_dummy("t");
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    let mut ends_of: Vec<Basic> = Vec::new();
    for a in g.args() {
        let Some(quotient) = half_angle(a, theta, &t)? else {
            return Ok(None);
        };
        let Some(found) = rational_quotient(&quotient, &t)? else {
            return Ok(None);
        };
        pieces.push((found.top, found.bottom));
        ends_of.push(found.at_infinity);
    }
    let extremes = || -> OptR {
        let mut polynomials: Vec<Basic> = Vec::new();
        for (top, bottom) in &pieces {
            polynomials.push(slope_of(top, bottom, &t)?);
        }
        for (i, (p, q)) in pieces.iter().enumerate() {
            for (r, s) in &pieces[i + 1..] {
                polynomials.push(expand_method(&sub(
                    &mul(&[p.clone(), s.clone()])?,
                    &mul(&[r.clone(), q.clone()])?,
                )?)?);
            }
        }
        polynomials.retain(|p| p.has(&t));
        let at_infinity: Basic = if least {
            crate::functions::elementary::miscellaneous::min_(&ends_of)?
        } else {
            crate::functions::elementary::miscellaneous::max_(&ends_of)?
        };
        algebraic_extremes(&pieces, &polynomials, &at_infinity, &t, least)
    };
    of_polynomials(extremes())
}

/// `other*over` and `other + over` for bounds `over`, by the operators of the
/// bounds (which defer to them).
fn times(other: &Basic, over: &Basic) -> R {
    if is_bounds(over) {
        ab_mul(over, other)
    } else {
        mul(&[other.clone(), over.clone()])
    }
}

fn plus(other: &Basic, over: &Basic) -> R {
    if is_bounds(over) {
        ab_add(over, other)
    } else {
        add(&[other.clone(), over.clone()])
    }
}

/// `g` as `c + d*h` with `c` and `d` free of `theta` and `h` free of the
/// imaginary unit: `c` and `(d, h)`; `(c, None)` when `h` has the imaginary
/// unit or is `g` itself (`_apart_from_a_line`).
fn apart_from_a_line(g: &Basic, theta: &Basic) -> PolyResult<(Basic, Option<(Basic, Basic)>)> {
    let (shift, rest) = as_independent(g, theta, true)?;
    let (scale, h) = as_independent(&rest, theta, false)?;
    if has_any(&h, &is_imaginary_unit) || h == *g {
        return Ok((shift, None));
    }
    Ok((shift, Some((scale, h))))
}

/// The exact range of `g` over a period of `theta` (`_range`).
fn range_of(g: &Basic, theta: &Basic) -> OptR {
    if !g.has(theta) {
        return Ok(Some(g.clone()));
    }
    if has_any(g, &is_imaginary_unit) {
        // a complex function: the bounds of its values are those of a real function moved and turned in the plane,
        // c + d*h(theta); else there are none (cos(theta) + I*sin(theta) runs over the unit circle, whose range was
        // AccumBounds(-2, 2))
        let (shift, line) = apart_from_a_line(g, theta)?;
        let Some((scale, h)) = line else {
            return Ok(None);
        };
        let Some(over) = range_of(&h, theta)? else {
            return Ok(None);
        };
        return Ok(Some(plus(&shift, &times(&scale, &over)?)?));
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
            if let Some(rounded) = rounded_range(g, &over)? {
                return Ok(Some(rounded));
            }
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
    for method in [
        envelope_range,
        one_harmonic,
        polynomial_range,
        rational_range,
        range_through_one_wave,
    ] {
        if let Some(found) = method(g, theta)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// The range of `g = h(q)` when `theta` occurs only in one wave `q`,
/// `sin(k*theta)` or `cos(k*theta)` (in several places), and `h` is a rational
/// function of `q` and `Abs(q)` with rational coefficients: `q` runs over
/// `[-1, 1]`, and the extremes of `h` on `[-1, 0]` and `[0, 1]`, where `Abs(q)`
/// is `-q` and `q`, are at the ends and at the critical points
/// (`Abs(sin(theta))**3`, which the core writes `sin(theta)**2*Abs(sin(theta))`,
/// has the range `[0, 1]`). `None` when `h` has no `Abs` (the methods in the
/// phase cover it) or is not such a function, or has a pole in `[-1, 1]`
/// (`_range_through_one_wave`).
fn range_through_one_wave(g: &Basic, theta: &Basic) -> OptR {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let waves: Vec<Basic> = g.atoms(Some(&|n: &Basic| is_wave(n) && n.has(theta)));
    let [q] = waves.as_slice() else {
        return Ok(None);
    };
    let s: Basic = real_dummy("s");
    let h: Basic = g.xreplace(&HashMap::from([(q.clone(), s.clone())]));
    let modulus: Basic = crate::functions::elementary::complexes::abs_(&s)?;
    let moduli: Vec<Basic> = h.atoms(Some(&|n: &Basic| n.is_function(Function::Abs)));
    if h.has(theta) || moduli.is_empty() || moduli.iter().any(|node| *node != modulus) {
        return Ok(None);
    }
    let polynomial = |p: &Basic| -> PolyResult<bool> {
        if polynomial_like(p, std::slice::from_ref(&s), PolynomialKind::Polynomial) != Some(true) {
            return Ok(false);
        }
        rational_coefficients(&crate::polys::polytools::Poly::new(p, std::slice::from_ref(&s))?)
    };
    let mut candidates: Vec<(Real, Basic)> = Vec::new();
    for low in [-1i64, 0] {
        let high: i64 = low + 1;
        let (from, to): (Real, Real) = (Real::from(low), Real::from(high));
        let part: Basic = if low == 0 { s.clone() } else { neg(&s)? };
        let piece: Basic = crate::polys::rationaltools::together(
            &h.xreplace(&HashMap::from([(modulus.clone(), part)])),
            false,
            true,
        )?;
        let (top, bottom) = as_numer_denom(&piece)?;
        if !polynomial(&top)? || !polynomial(&bottom)? {
            return Ok(None);
        }
        let poles: Option<Vec<RealPoint>> = if bottom.has(&s) {
            real_points(std::slice::from_ref(&bottom), &s)?
        } else {
            Some(Vec::new())
        };
        if poles.map_or(true, |poles| poles.iter().any(|p| from <= p.value && p.value <= to)) {
            return Ok(None);
        }
        for end in [low, high] {
            let at_end: Basic = subs(&piece, &s, &int(end))?;
            let Some(value) = number_of(&at_end) else {
                return Ok(None);
            };
            candidates.push((value, at_end));
        }
        let slope: Basic = slope_of(&top, &bottom, &s)?;
        if slope == Basic::zero() {
            continue;
        }
        let Some(points) = real_points(&[slope], &s)? else {
            return Ok(None);
        };
        for point in points {
            if !(from < point.value && point.value < to) {
                continue;
            }
            let near: Real = value_of(&top, &bottom, &s, &point.value)?;
            let Some(exact) = exact_value(&top, &bottom, &point.factor, &point.root, &s, &near)? else {
                return Ok(None);
            };
            candidates.push((near, exact));
        }
    }
    let values: Vec<&Real> = candidates.iter().map(|(value, _)| value).collect();
    let least: &Basic = &candidates[extreme_position(&values, false)].1;
    let greatest: &Basic = &candidates[extreme_position(&values, true)].1;
    Ok(Some(bounds_node(least, greatest)))
}

/// Whether the arguments of the waves `nodes` are dense modulo the period at
/// the integers `z` ([`super::sequenceclasses::dense_oscillations`]: `a*z + b`
/// with `a/pi` irrational, Weyl's polynomials, slowly varying arguments); an
/// argument of a rational multiple of `pi` takes finitely many values, its
/// phase does not cover a period (`_dense_at_the_integers`).
fn dense_at_the_integers(nodes: &[Basic], z: &Basic) -> PolyResult<bool> {
    for node in nodes {
        if !super::sequenceclasses::dense_oscillations(node, z)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The values of `floor`, `ceiling` or `frac` of a continuous function of the
/// phase whose range is `over`, closed (it takes every value between its least
/// and its greatest one in each period): `floor` takes every integer from
/// `floor(m)` to `floor(M)`, `ceiling` from `ceiling(m)` to `ceiling(M)`, and
/// `frac` accumulates on `[0, 1]` when an integer lies in `(m, M]` (the values
/// just below it and at it), else on `[m - floor(m), M - floor(m)]`.
/// `floor(sin(x))` at `oo` takes the values -1, 0 and 1 (at `pi/2 + 2*pi*k`):
/// `AccumBounds(-1, 1)`; `None` for another function (`_rounded_range`).
fn rounded_range(g: &Basic, over: &Basic) -> OptR {
    use crate::functions::elementary::integers::{ceiling, floor};
    let Head::Function(f @ (Function::Floor | Function::Ceiling | Function::Frac)) = g.head() else {
        return Ok(None);
    };
    if !is_bounds(over) {
        return Ok(None);
    }
    let (low, high) = ends(over);
    if !yes(&low, Predicate::finite) || !yes(&high, Predicate::finite) {
        return Ok(None);
    }
    match f {
        Function::Floor => return Ok(Some(accum_bounds(&floor(&low)?, &floor(&high)?)?)),
        Function::Ceiling => return Ok(Some(accum_bounds(&ceiling(&low)?, &ceiling(&high)?)?)),
        _ => {}
    }
    let below: Basic = floor(&low)?;
    let (Some(p), Some(q)) = (as_int(&below), as_int(&floor(&high)?)) else {
        return Ok(None);
    };
    if q > p {
        return Ok(Some(bounds_node(&int(0), &int(1))));
    }
    Ok(Some(accum_bounds(&sub(&low, &below)?, &sub(&high, &below)?)?))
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

/// The limit of `c(z)*U` when `c` tends to an infinity and `U` oscillates in
/// one phase without `z` outside its waves, with the exact range `[m, M]`: for
/// each phase where `U` is not 0 the product goes to an infinity of the sign
/// of `U`, and next to a zero of `U` it takes every value between 0 and that
/// infinity, so it accumulates on the whole line when `m < 0 < M`, on `[0,
/// oo]` when `m = 0 < M` and tends to `oo` when `m > 0` (for `c -> +oo`; the
/// opposites for `c -> -oo`). `x*log(sin(x) + 1)` at `oo`: `AccumBounds(-oo,
/// oo)`; `x*(sin(x) + 1)`: `AccumBounds(0, oo)` (`_growing_factor`).
fn growing_factor(e: &Basic, nodes: &[Basic], z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let theta: Basic = real_dummy("theta");
    let (waves, rest): (Vec<Basic>, Vec<Basic>) = factors_of(e)
        .into_iter()
        .partition(|factor| nodes.iter().any(|node| factor.has(node)));
    if waves.is_empty() || !rest.iter().any(|factor| factor.has(z)) {
        return Ok(None);
    }
    let Some(written) = in_one_phase(&mul(&waves)?, nodes, z, z0, dir, &theta)?.filter(|w| !w.has(z)) else {
        return Ok(None);
    };
    let Some(at) = limit_of(&mul(&rest)?, z, z0, dir)?.filter(|at| is_oo(at) || is_moo(at)) else {
        return Ok(None);
    };
    let Some(over) = range_of(&written, &theta)? else {
        return Ok(None);
    };
    let (plus_infinity, minus_infinity): (Basic, Basic) = (Basic::oo(), Basic::negative_oo());
    let (ahead, behind): (&Basic, &Basic) = if is_moo(&at) {
        (&minus_infinity, &plus_infinity)
    } else {
        (&plus_infinity, &minus_infinity)
    };
    let (low, high) = ends(&over);
    if yes(&low, Predicate::extended_negative) && yes(&high, Predicate::extended_positive) {
        return Ok(Some(bounds_node(&minus_infinity, &plus_infinity)));
    }
    let half_line = |end: &Basic| -> Basic {
        if is_oo(end) {
            bounds_node(&int(0), end)
        } else {
            bounds_node(end, &int(0))
        }
    };
    Ok(
        if yes(&low, Predicate::zero) && yes(&high, Predicate::extended_positive) {
            Some(half_line(ahead))
        } else if yes(&high, Predicate::zero) && yes(&low, Predicate::extended_negative) {
            Some(half_line(behind))
        } else if yes(&low, Predicate::extended_positive) {
            Some(ahead.clone())
        } else if yes(&high, Predicate::extended_negative) {
            Some(behind.clone())
        } else {
            None
        },
    )
}

/// The limit of `e` as `z` tends to `z0` when trigonometric functions of
/// one phase oscillate in it: the exact bounds of its accumulation points,
/// or a number when they are one; `None` when they are not found. With
/// `exact` false the bounds of interval arithmetic, which contain the
/// accumulation points, when the exact ones are not found
/// (`oscillation_limit`).
pub fn oscillation_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str, exact: bool) -> OptR {
    let nodes: Vec<Basic> = oscillating(e, z, z0, dir)?.unwrap_or_default();
    if nodes.is_empty() || (yes(z, Predicate::integer) && !dense_at_the_integers(&nodes, z)?) {
        return Ok(None);
    }
    let theta: Basic = real_dummy("theta");
    if e.is_mul() {
        if let Some(vanishing) = vanishing_factor(e, &nodes, z, z0, dir)? {
            return Ok(Some(vanishing));
        }
        if let Some(growing) = growing_factor(e, &nodes, z, z0, dir)? {
            return Ok(Some(growing));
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
        // the bounds of interval arithmetic are an answer only where they are the values of g: a function of one wave
        // (exp(sin(theta))), or a term which does not move (they cover the values of sin(x) + sin(2*x), [-2, 2], and
        // are not its accumulation points, +-1.76)
        None if !exact => Ok(enclosure(&g, &theta)?.filter(|_| occurrences(&g, &theta) == 1)),
        found => Ok(found),
    }
}

/// How many nodes of `e` are `part` (`_one_wave` asks for one).
fn occurrences(e: &Basic, part: &Basic) -> usize {
    e.preorder().iter().filter(|node| *node == part).count()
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

/// The largest number of terms of the Hankel expansions of the Bessel
/// functions (`_HANKEL_TERMS`).
const HANKEL_TERMS: i64 = 8;

/// `a_k(nu) = (4*nu**2 - 1)*(4*nu**2 - 9)*...*(4*nu**2 - (2*k -
/// 1)**2)/(k!*8**k)` (DLMF 10.17.1), expanded (`_hankel_coefficient`).
fn hankel_coefficient(nu: &Basic, k: i64) -> R {
    let square: Basic = mul(&[int(4), pow(nu, &int(2))?])?;
    let mut product: Basic = int(1);
    for j in 1..=k {
        product = mul(&[product, sub(&square, &int((2 * j - 1) * (2 * j - 1)))?])?;
    }
    let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&int(k))?;
    expand_method(&div(&product, &mul(&[factorial, pow(&int(8), &int(k))?])?)?)
}

/// The coefficients of the powers of `s` in the expanded polynomial
/// `polynomial`; `None` when a term is not a coefficient times a power of `s`
/// (`_coefficients_in`).
fn coefficients_in(polynomial: &Basic, s: &Basic) -> PolyResult<Option<Harmonics>> {
    let mut found: Harmonics = BTreeMap::new();
    for term in terms_of(polynomial) {
        let (coefficient, power) = as_independent(&term, s, false)?;
        let k: i64 = if power == int(1) {
            0
        } else if power == *s {
            1
        } else if power.is_pow() && power.args()[0] == *s {
            match as_int(&power.args()[1]) {
                Some(k) if k > 1 => k,
                _ => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        accumulate(&mut found, k, coefficient)?;
    }
    Ok(Some(found))
}

/// `e` with the Bessel functions `J` and `Y` of a real order and of a real
/// argument `u` which tends to `oo` written in waves of the phase `w = u -
/// nu*pi/2 - pi/4` by Hankel's expansions (DLMF 10.17.3, 10.17.4),
///
/// `J(nu, u) = sqrt(2/(pi*u))*(P(u)*cos(w) - Q(u)*sin(w))`,
/// `Y(nu, u) = sqrt(2/(pi*u))*(P(u)*sin(w) + Q(u)*cos(w))`,
///
/// `P = Sum((-1)**k*a_2k(nu)/u**(2*k))`, `Q =
/// Sum((-1)**k*a_(2k+1)(nu)/u**(2*k + 1))` cut after `N` terms in all; `None`
/// when there is no such function, or when a remainder is not proved to vanish
/// in `e`. The remainders `R` are `O(u**(-N - 1/2))` as `u -> oo` (an
/// asymptotic expansion, for every fixed `nu`), and the function and its waves
/// `W` are `O(u**(-1/2))`; `e` is a polynomial in the node, `Sum(c_k*J(nu,
/// u)**k)`, and `|(W + R)**k - W**k| <= k*|R|*(|W| + |R|)**(k - 1)`, so that
/// the rewritten expression differs from `e` by a term which tends to 0 when
/// every `c_k*u**(-N - k/2)` does: both have the same limit or the same points
/// of accumulation. `sqrt(x)*besselj(0, x)` at `oo` accumulates on
/// `[-sqrt(2/pi), sqrt(2/pi)]` (`bessel_in_waves`).
pub fn bessel_in_waves(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    use crate::functions::elementary::trigonometric::{cos, sin};
    if !is_oo(z0) && !is_moo(z0) {
        return Ok(None);
    }
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(Function::BesselJ | Function::BesselY)) && n.has(z)
    }));
    if nodes.is_empty() {
        return Ok(None);
    }
    nodes.sort_by_cached_key(sort_key);
    let positive: Basic = crate::core::symbol::Dummy::new("p", &[(Predicate::positive, true)]).0;
    let along: Basic = if is_oo(z0) { positive } else { neg(&positive)? };
    let ahead: HashMap<Basic, Basic> = HashMap::from([(z.clone(), along)]);
    let mut e: Basic = e.clone();
    for node in nodes {
        let (nu, u) = (&node.args()[0], &node.args()[1]);
        if nu.has(z)
            || !yes(nu, Predicate::extended_real)
            || !yes(&xreplace_evaluated(u, &ahead)?, Predicate::extended_real)
        {
            return Ok(None);
        }
        if !limit_of(u, z, z0, dir)?.is_some_and(|at| is_oo(&at)) {
            return Ok(None);
        }
        let s: Basic = crate::core::symbol::Dummy::new("s", &[]).0;
        let polynomial: Basic = xreplace_evaluated(&e, &HashMap::from([(node.clone(), s.clone())]))?;
        if polynomial_like(&polynomial, std::slice::from_ref(&s), PolynomialKind::Polynomial) != Some(true) {
            return Ok(None);
        }
        let Some(coefficients) = coefficients_in(&expand_method(&polynomial)?, &s)? else {
            return Ok(None);
        };
        let mut enough: Option<i64> = None;
        for terms in 1..=HANKEL_TERMS {
            let mut vanish: bool = true;
            for (k, c) in coefficients.iter().filter(|(k, _)| **k > 0) {
                let power: Basic = Basic::from_rational(crate::numbers::rat(2 * terms + k, 2));
                let remainder: Basic = div(c, &pow(u, &power)?)?;
                if limit_of(&remainder, z, z0, dir)? != Some(Basic::zero()) {
                    vanish = false;
                    break;
                }
            }
            if vanish {
                enough = Some(terms);
                break;
            }
        }
        let Some(terms) = enough else {
            return Ok(None);
        };
        let (mut p, mut q): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
        for k in 0..terms {
            let sign: Basic = int(if (k / 2) % 2 == 0 { 1 } else { -1 });
            let term: Basic = div(&mul(&[sign, hankel_coefficient(nu, k)?])?, &pow(u, &int(k))?)?;
            if k % 2 == 0 { &mut p } else { &mut q }.push(term);
        }
        let (p, q): (Basic, Basic) = (add(&p)?, add(&q)?);
        let turn: Basic = div(&mul(&[nu.clone(), Basic::pi()])?, &int(2))?;
        let w: Basic = sub(&sub(u, &turn)?, &div(&Basic::pi(), &int(4))?)?;
        let amplitude: Basic = pow(
            &div(&int(2), &mul(&[Basic::pi(), u.clone()])?)?,
            &Basic::half(),
        )?;
        let (sine, cosine) = (sin(&w)?, cos(&w)?);
        let sum: Basic = if node.is_function(Function::BesselJ) {
            sub(&mul(&[p, cosine])?, &mul(&[q, sine])?)?
        } else {
            add(&[mul(&[p, sine])?, mul(&[q, cosine])?])?
        };
        let waves: Basic = mul(&[amplitude, sum])?;
        e = expand_method(&xreplace_evaluated(&polynomial, &HashMap::from([(s, waves)]))?)?;
    }
    Ok(Some(e))
}

/// Whether `e`, which oscillates in one phase next to `z0`, takes a positive
/// and a negative value in every period, with a limit uniform in the phase:
/// the values on which it accumulates contain an interval around 0, so that
/// its product with a factor which tends to an infinity accumulates on the
/// whole real line. Proved by the values of the limit at the points of a
/// period, whose signs are reliable.
///
/// With `within_bounds` false, `e` written exactly as a function of the phase
/// may have poles (`sin(pi*x)/cos(pi*x)`): its values at the points of a period
/// where it is finite take both signs, so that its product with a factor which
/// tends to an infinity accumulates at `oo` and `-oo` (the bounds of
/// `AccumBounds(-oo, oo)` are values), though not always on the whole line
/// (`x/sin(x)`) (`takes_both_signs`).
pub fn takes_both_signs(e: &Basic, z: &Basic, z0: &Basic, dir: &str, within_bounds: bool) -> PolyResult<bool> {
    use crate::core::evalf::parts;
    let nodes: Vec<Basic> = oscillating(e, z, z0, dir)?.unwrap_or_default();
    if nodes.is_empty() {
        return Ok(false);
    }
    let theta: Basic = real_dummy("theta");
    let Some(written) = in_one_phase(e, &nodes, z, z0, dir, &theta)? else {
        return Ok(false);
    };
    let moving: bool = written.has(z);
    let g: Option<Basic> = if moving {
        uniform(&written, z, z0, dir, &theta)?
    } else {
        Some(written)
    };
    let Some(g) = g.filter(|g| !g.has(z)) else {
        return Ok(false);
    };
    if (within_bounds || moving) && bounded(&g, &theta)?.is_none() {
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

/// The `floor`, `ceiling`, `frac` and `Mod` of `e` whose argument tends to an
/// infinity (`None` when the limit of one is not known) (`_rounding_nodes`).
fn rounding_nodes(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Vec<Basic> = Vec::new();
    let rounds = |n: &Basic| {
        matches!(
            n.head(),
            Head::Function(Function::Floor | Function::Ceiling | Function::Frac | Function::Mod)
        )
    };
    for node in e.atoms(Some(&rounds)) {
        let argument: &Basic = &node.args()[0];
        if !is_expr(argument) || !argument.has(z) {
            continue;
        }
        let Some(at) = limit_of(argument, z, z0, dir)? else {
            return Ok(None);
        };
        if !yes(&at, Predicate::finite) {
            found.push(node);
        }
    }
    Ok(Some(found))
}

/// The trigonometric functions in `e` whose argument tends to an infinity
/// (those of a bounded oscillation, `sin(sin(x))`, are functions of it, not
/// waves of their own); `None` when the limit of an argument is not known
/// (`_unbounded_waves`).
fn unbounded_waves(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Vec<Basic>>> {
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
            if !is_expr(&node.args()[0]) || !node.args()[0].has(z) {
                continue;
            }
            let Some(at) = limit_of(&node.args()[0], z, z0, dir)? else {
                return Ok(None);
            };
            if is_oo(&at) || is_moo(&at) {
                found.push(node);
            } else if !has_any(&at, &is_bounds) && !yes(&at, Predicate::finite) {
                return Ok(None);
            }
        }
    }
    Ok(Some(found))
}

/// Whether the bounds `found` for the limit of `e` by interval arithmetic are
/// the least and the greatest of its accumulation points, not only bounds of
/// them. So they are when the oscillating functions (trigonometric functions
/// whose argument tends to an infinity, and `floor`, `ceiling`, `frac` of such
/// an argument) occur once in `e`: the operations of the bounds are then those
/// on the values of one quantity, which covers its range; or twice, two waves
/// `sin(a*z + b)`, `sin(c*z + d)` with `a/c` irrational, each once, which move
/// independently (Kronecker's theorem: the pair of phases is dense on the
/// torus); and the whole line when a factor which tends to an infinity
/// multiplies an oscillation which takes both signs. With two occurrences of
/// one wave, the bounds of the sum or the product are not values (`sin(x) +
/// sin(2*x)` within `[-2, 2]` accumulates on `[-1.76, 1.76]`); in an integer
/// variable the phases are those of the integers, so only a wave of an
/// irrational multiple of `pi` (`sin(n)`) is dense (`bounds_are_values`).
pub fn bounds_are_values(e: &Basic, found: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    use crate::polys::polytools::Poly;
    let bounds: Basic = if is_bounds(found) {
        found.clone()
    } else {
        let inside: Vec<Basic> = found.atoms(Some(&is_bounds));
        let Some(first) = inside.first() else {
            return Ok(true);
        };
        // c + d*AccumBounds(m, M), a line in the plane (I*sin(x) at oo is I*AccumBounds(-1, 1)), is the set of the
        // values of c + d*h when those of h are the bounds
        let h: Basic = crate::core::symbol::Dummy::new("h", &[]).0;
        let (_, line) = apart_from_a_line(&found.xreplace(&HashMap::from([(first.clone(), h.clone())])), &h)?;
        if inside.len() != 1 || !line.is_some_and(|(_, moving)| moving == h) {
            return Ok(false);
        }
        first.clone()
    };
    let (Some(waves), Some(rounding)) = (unbounded_waves(e, z, z0, dir)?, rounding_nodes(e, z, z0, dir)?) else {
        return Ok(false);
    };
    let (min, max) = ends(&bounds);
    if is_moo(&min) && is_oo(&max) && e.is_mul() && rounding.is_empty() {
        let (moving, rest): (Vec<Basic>, Vec<Basic>) = e
            .args()
            .iter()
            .cloned()
            .partition(|f| waves.iter().any(|node| f.has(node)));
        // (only oo and -oo need be values: the oscillating factor may have poles, the reflection
        // -sin(pi*x)*gamma(x + 1)/(cos(pi*x)*gamma(x + 1/2)) of gamma(1/2 - x)/gamma(-x))
        if limit_of(&mul(&rest)?, z, z0, dir)?.is_some_and(|at| is_oo(&at) || is_moo(&at))
            && takes_both_signs(&mul(&moving)?, z, z0, dir, false)?
        {
            return Ok(true);
        }
    }
    let count: usize = waves.len() + rounding.len();
    if waves.iter().chain(&rounding).any(|node| occurrences(e, node) != 1) || !(1..=2).contains(&count) {
        return Ok(false);
    }
    if yes(z, Predicate::integer) {
        return Ok(rounding.is_empty() && waves.len() == 1 && dense_at_the_integers(&waves, z)?);
    }
    if count == 1 {
        return Ok(true);
    }
    if !rounding.is_empty() {
        return Ok(false);
    }
    let mut slopes: Vec<Basic> = Vec::new();
    for wave in &waves {
        let linear: Option<Basic> = of_polynomials(Poly::new(&wave.args()[0], std::slice::from_ref(z)).and_then(|p| {
            Ok(if p.degree(0)? == 1 { Some(p.LC()?) } else { None })
        }))?;
        match linear {
            Some(slope) => slopes.push(slope),
            None => return Ok(false),
        }
    }
    Ok(is(&div(&slopes[0], &slopes[1])?, Predicate::rational) == Some(false))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    /// Hankel's coefficients are polynomials in the order.
    #[test]
    fn hankel_coefficients() {
        assert_eq!(hankel_coefficient(&Basic::half(), 1).expect("a number"), Basic::zero());
        let first: Basic = hankel_coefficient(&Basic::zero(), 1).expect("a number");
        assert_eq!(first.to_string(), "-1/8");
    }

    /// The values of the roundings over a closed range.
    #[test]
    fn ranges_of_roundings() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let over: Basic = bounds_node(&parse("1/3", true).expect("1/3"), &parse("3/4", true).expect("3/4"));
        for (text, wanted) in [
            ("frac(x)", "AccumBounds(1/3, 3/4)"),
            ("ceiling(x)", "1"),
            ("floor(x)", "0"),
        ] {
            let g: Basic = parse(text, true).expect("a rounding");
            assert!(g.has(&x));
            let found: Basic = rounded_range(&g, &over).expect("no error").expect("a range");
            assert_eq!(found.to_string(), wanted, "{}", text);
        }
    }

    /// The greatest of two waves has its least value where they cross.
    #[test]
    fn the_range_of_an_envelope() {
        use crate::functions::elementary::trigonometric::{cos, sin};
        let theta: Basic = real_dummy("theta");
        let waves: [Basic; 2] = [sin(&theta).expect("sin"), cos(&theta).expect("cos")];
        let g: Basic = crate::functions::elementary::miscellaneous::max_(&waves).expect("Max");
        let found: Basic = range_of(&g, &theta).expect("no error").expect("a range");
        assert_eq!(found.to_string(), "AccumBounds(-sqrt(2)/2, 1)");
    }
}
