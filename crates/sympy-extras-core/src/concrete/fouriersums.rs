//! Port of `sympy_extras/concrete/fouriersums.py`: closed forms of the
//! trigonometric series `sum(sin(alpha*k + beta)/k**s, k >= 1)` and
//! `sum(cos(alpha*k + beta)/k**s, k >= 1)` for a real frequency `alpha` and
//! a positive integer `s`, the Fourier series of the Bernoulli polynomials
//! (DLMF 24.8.1, 24.8.2), with `t = alpha/(2*pi) - floor(alpha/(2*pi))`;
//! `sum(cos(alpha*k)/k) = -log(2*abs(sin(alpha/2)))` where `alpha` is no
//! multiple of `2*pi`. A factor `(-1)**k` adds `pi` to the frequency, and
//! products of sines and cosines are written as sums.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::PolyResult;
use crate::numbers::{denom, numer, Int};

type R = PolyResult<Basic>;

/// The largest lower limit whose first terms are subtracted (`_MAX_LOWER`).
const MAX_LOWER: i64 = 64;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn derivative(e: &Basic, k: &Basic) -> R {
    crate::core::function::diff(e, &[(k.clone(), 1)])
}
fn sin(x: &Basic) -> R {
    crate::functions::elementary::trigonometric::sin(x)
}
fn cos(x: &Basic) -> R {
    crate::functions::elementary::trigonometric::cos(x)
}

/// The value of an `Integer` node which fits an `i64`.
fn small_integer(e: &Basic) -> Option<i64> {
    if !e.is_number_node() {
        return None;
    }
    let value = e.as_rational()?;
    if denom(value) != Int::ONE {
        return None;
    }
    i64::try_from(&numer(value)).ok()
}

/// `sin(alpha*k + beta)` (`sine`) or `cos(alpha*k + beta)` (`Wave`).
#[derive(Clone, Debug)]
pub struct Wave {
    pub sine: bool,
    pub alpha: Basic,
    pub beta: Basic,
}

/// `(m, c)` when `node` is `(-1)**(m*k + c)` with integers `m` (a number,
/// not zero) and `c` (without `k`), `None` otherwise (`alternating_sign`).
pub fn alternating_sign(node: &Basic, k: &Basic) -> PolyResult<Option<(i64, Basic)>> {
    if !matches!(node.head(), Head::Pow) || node.args()[0] != Basic::negative_one() {
        return Ok(None);
    }
    let exponent: &Basic = &node.args()[1];
    if !exponent.free_symbols().contains(k) {
        return Ok(None);
    }
    let slope: Basic = derivative(exponent, k)?;
    let rest: Basic = subs(exponent, k, &int(0))?;
    let Some(m) = small_integer(&slope) else { return Ok(None) };
    if is(&rest, Predicate::integer) != Some(true) {
        return Ok(None);
    }
    let left: Basic = sub(&sub(exponent, &mul(&[slope, k.clone()])?)?, &rest)?;
    if expand(&left)? != int(0) {
        return Ok(None);
    }
    Ok(Some((m, rest)))
}

/// The wave of a sine or cosine of `alpha*k + beta` with real `alpha` and
/// `beta` without `k`, `None` for another node (`linear_wave`).
pub fn linear_wave(node: &Basic, k: &Basic) -> PolyResult<Option<Wave>> {
    let sine: bool = node.is_function(Function::Sin);
    if !sine && !node.is_function(Function::Cos) {
        return Ok(None);
    }
    let argument: &Basic = &node.args()[0];
    let alpha: Basic = derivative(argument, k)?;
    let beta: Basic = subs(argument, k, &int(0))?;
    if alpha.free_symbols().contains(k)
        || is(&alpha, Predicate::real) != Some(true)
        || is(&beta, Predicate::real) != Some(true)
    {
        return Ok(None);
    }
    let left: Basic = sub(&sub(argument, &mul(&[alpha.clone(), k.clone()])?)?, &beta)?;
    if expand(&left)? != int(0) {
        return Ok(None);
    }
    Ok(Some(Wave { sine, alpha, beta }))
}

/// The product of the factors, positive integer powers of sines and cosines
/// of `alpha*k + beta` and powers `(-1)**(m*k + c)`, as a sum of weights
/// times waves (no wave: a constant) at the integers `k` (`TR8`, and
/// `(-1)**k*cos(alpha*k + beta) = cos((alpha + pi)*k + beta)`); `None`
/// when a factor is of another kind (`waves_of_product`).
pub fn waves_of_product(factors: &[Basic], k: &Basic) -> PolyResult<Option<Vec<(Basic, Option<Wave>)>>> {
    let mut trigonometric: Vec<Basic> = Vec::new();
    let mut shift: i64 = 0;
    let mut sign: Basic = int(1);
    for factor in factors {
        if let Some((m, c)) = alternating_sign(factor, k)? {
            shift += m;
            sign = mul(&[sign, pow(&int(-1), &c)?])?;
            continue;
        }
        let (base, exponent) = crate::core::expr::as_base_exp(factor)?;
        let positive: bool = small_integer(&exponent).is_some_and(|e| e > 0);
        if linear_wave(&base, k)?.is_none() || !positive {
            return Ok(None);
        }
        trigonometric.push(factor.clone());
    }
    let odd: bool = shift.rem_euclid(2) == 1;
    let turn: Basic = if odd { Basic::pi() } else { int(0) };
    let product: Basic = expand(&crate::simplify::fu::tr8(&mul(&trigonometric)?, true)?)?;
    let parts: Vec<Basic> = if product.is_add() { product.args().to_vec() } else { vec![product] };
    let mut found: Vec<(Basic, Option<Wave>)> = Vec::new();
    for part in parts {
        let (weight, node) = crate::core::expr::as_independent(&part, k, false)?;
        let weight: Basic = mul(&[sign.clone(), weight])?;
        if node == int(1) {
            let wave: Option<Wave> =
                if odd { Some(Wave { sine: false, alpha: turn.clone(), beta: int(0) }) } else { None };
            found.push((weight, wave));
            continue;
        }
        let Some(wave) = linear_wave(&node, k)? else { return Ok(None) };
        let alpha: Basic = add(&[wave.alpha, turn.clone()])?;
        found.push((weight, Some(Wave { sine: wave.sine, alpha, beta: wave.beta })));
    }
    Ok(Some(found))
}

/// `(2*pi)**s*B_s(t)/(2*s!)` at `t = alpha/(2*pi) - floor(alpha/(2*pi))`.
fn bernoulli_value(s: i64, alpha: &Basic) -> R {
    let two_pi: Basic = mul(&[int(2), Basic::pi()])?;
    let turns: Basic = div(alpha, &two_pi)?;
    let t: Basic = sub(&turns, &crate::functions::elementary::integers::floor(&turns)?)?;
    let b: Basic = crate::functions::combinatorial::numbers::bernoulli(&int(s), Some(&t))?;
    let f: Basic = crate::functions::combinatorial::factorials::factorial(&int(s))?;
    expand(&div(&mul(&[pow(&two_pi, &int(s))?, b])?, &mul(&[int(2), f])?)?)
}

fn half_sine(alpha: &Basic) -> R {
    sin(&div(alpha, &int(2))?)
}

fn sine_series(alpha: &Basic, s: i64) -> PolyResult<Option<Basic>> {
    let half: Basic = half_sine(alpha)?;
    let multiple: Option<bool> = is(&half, Predicate::zero);
    if multiple == Some(true) {
        return Ok(Some(int(0)));
    }
    if s % 2 == 0 {
        return Ok(None);
    }
    let value: Basic = mul(&[pow(&int(-1), &int((s + 1) / 2))?, bernoulli_value(s, alpha)?])?;
    if s == 1 && multiple.is_none() {
        // B_1(0) = -1/2 is not the value at a multiple of 2*pi, where every term is 0
        let condition: Basic = crate::core::relational::eq(&half, &int(0))?;
        return Ok(Some(crate::functions::elementary::piecewise::piecewise(&[
            (int(0), condition),
            (value, crate::core::logic::true_()),
        ])?));
    }
    Ok(Some(value))
}

fn cosine_series(alpha: &Basic, s: i64, alone: bool) -> PolyResult<Option<Basic>> {
    let half: Basic = half_sine(alpha)?;
    let multiple: Option<bool> = is(&half, Predicate::zero);
    if s % 2 == 0 {
        return Ok(Some(mul(&[pow(&int(-1), &int(s / 2 + 1))?, bernoulli_value(s, alpha)?])?));
    }
    if s == 1 {
        if multiple == Some(true) {
            return Ok(None);
        }
        let absolute: Basic = crate::functions::elementary::complexes::abs_(&mul(&[int(2), half.clone()])?)?;
        let value: Basic = neg(&crate::functions::elementary::exponential::log(&absolute)?)?;
        if multiple == Some(false) {
            return Ok(Some(value));
        }
        if !alone {
            // the harmonic series at a multiple of 2*pi: with other terms beside it the sum is not written
            return Ok(None);
        }
        let condition: Basic = crate::core::relational::eq(&half, &int(0))?;
        return Ok(Some(crate::functions::elementary::piecewise::piecewise(&[
            (Basic::oo(), condition),
            (value, crate::core::logic::true_()),
        ])?));
    }
    if multiple == Some(true) {
        return Ok(Some(crate::functions::special::zeta_functions::zeta(&int(s), None)?));
    }
    Ok(None)
}

/// The sum of `f` over `k` from `lower` (a positive integer) to infinity
/// when `f` is a combination of `sin(alpha*k + beta)/k**s` and
/// `cos(alpha*k + beta)/k**s` (real `alpha`, positive integers `s`) with a
/// closed form; `None` otherwise (`fourier_series_sum`). With a real symbol
/// in `alpha` the value has `floor`, and the multiples of `2*pi` are cases
/// where the formula does not hold there.
pub fn fourier_series_sum(f: &Basic, k: &Basic, lower: &Basic) -> PolyResult<Option<Basic>> {
    let Some(lower) = small_integer(lower).filter(|l| (1..=MAX_LOWER).contains(l)) else {
        return Ok(None);
    };
    // the terms weight*wave/k**s
    let mut pieces: Vec<(Basic, Wave, i64)> = Vec::new();
    let expanded: Basic = expand(f)?;
    let terms: Vec<Basic> = if expanded.is_add() { expanded.args().to_vec() } else { vec![expanded] };
    for term in terms {
        let (coefficient, rest) = crate::core::expr::as_independent(&term, k, false)?;
        let factors: Vec<Basic> = if rest.is_mul() { rest.args().to_vec() } else { vec![rest] };
        let mut waves: Vec<Basic> = Vec::new();
        let mut s: i64 = 0;
        for factor in factors {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            match small_integer(&exponent) {
                Some(e) if base == *k && e < 0 => s -= e,
                _ => waves.push(factor),
            }
        }
        if waves.is_empty() || s == 0 {
            return Ok(None);
        }
        let Some(product) = waves_of_product(&waves, k)? else { return Ok(None) };
        for (weight, wave) in product {
            let Some(wave) = wave else { return Ok(None) };
            pieces.push((mul(&[coefficient.clone(), weight])?, wave, s));
        }
    }
    let mut total: Vec<Basic> = Vec::new();
    let count: usize = pieces.len();
    for (coefficient, wave, s) in pieces {
        // sin(alpha*k + beta) = sin(alpha*k)*cos(beta) + cos(alpha*k)*sin(beta), and the cosine likewise
        let parts: Vec<(Basic, bool)> = if wave.sine {
            vec![(cos(&wave.beta)?, true), (sin(&wave.beta)?, false)]
        } else {
            vec![(neg(&sin(&wave.beta)?)?, true), (cos(&wave.beta)?, false)]
        };
        let parts: Vec<(Basic, bool)> = parts.into_iter().filter(|(w, _)| *w != int(0)).collect();
        let alone: bool = count == 1 && parts.len() == 1;
        for (weight, sine) in parts {
            let value: Option<Basic> =
                if sine { sine_series(&wave.alpha, s)? } else { cosine_series(&wave.alpha, s, alone)? };
            let Some(value) = value else { return Ok(None) };
            total.push(mul(&[coefficient.clone(), weight, value])?);
        }
    }
    let mut first: Vec<Basic> = Vec::new();
    for j in 1..lower {
        first.push(subs(f, k, &int(j))?);
    }
    Ok(Some(sub(&add(&total)?, &add(&first)?)?))
}
