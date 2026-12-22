//! Port of `sympy_extras/series/reflection.py`: limits of gamma and
//! polygamma functions whose argument goes to `-oo`, across their poles: the
//! functions are written by the reflection formulas
//!
//! `gamma(u) = pi/(sin(pi*u)*gamma(1 - u))`,
//! `polygamma(m, u) = (-1)**m*polygamma(m, 1 - u) - pi*Derivative(cot(pi*u), (u, m))`
//!
//! with arguments going to `oo` and trigonometric functions
//! (<https://dlmf.nist.gov/5.5.E3>, <https://dlmf.nist.gov/5.15.E6>). The
//! expansions at infinity of `gamma` and `digamma` do not hold at `-oo`: the
//! limit of `gamma(1/2 - x)/gamma(-x)`, which is `-sin(pi*x)/cos(pi*x)`
//! times a positive function, was 1.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::add::sub;
use crate::core::basic::{Basic, Function, Head};
use crate::core::function::{derivative, expand_method, xreplace_evaluated};
use crate::core::limits::limit;
use crate::core::mul::{div, mul};
use crate::core::subs::subs;
use crate::error::PolyResult;

use super::branchcuts::soft;

/// The gamma, polygamma and harmonic functions in `e` whose argument goes
/// to `-oo` (`_crossing`).
fn crossing(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Vec<Basic>> {
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        matches!(
            n.head(),
            Head::Function(Function::Gamma | Function::LogGamma | Function::PolyGamma | Function::Harmonic)
        )
    }));
    nodes.sort_by_cached_key(|n| n.to_string());
    let mut found: Vec<Basic> = Vec::new();
    for node in nodes {
        let args: &[Basic] = node.args();
        let u: &Basic = if node.is_function(Function::Harmonic) {
            &args[0]
        } else {
            &args[args.len() - 1]
        };
        if !u.has(z) || (node.is_function(Function::PolyGamma) && args[0].has(z)) {
            continue;
        }
        if soft(limit(u, z, z0, dir))?.is_some_and(|end| matches!(end.head(), Head::NegativeInfinity)) {
            found.push(node);
        }
    }
    Ok(found)
}

/// `e` without gamma and polygamma functions whose argument goes to `-oo`
/// as `z` goes to `z0`; `e` itself when there is none; `None` when one
/// cannot be written otherwise (`loggamma`, whose branches change at every
/// pole, `harmonic`) (`reflected`).
pub fn reflected(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::trigonometric::{cot, sin};
    use crate::functions::special::gamma_functions::{gamma, polygamma};
    let mut with_gamma: Basic = e.clone();
    for kind in [
        Function::Factorial,
        Function::Binomial,
        Function::RisingFactorial,
        Function::FallingFactorial,
        Function::Beta,
    ] {
        let present: bool = with_gamma
            .atoms(Some(&|n: &Basic| n.is_function(kind)))
            .iter()
            .any(|node| node.has(z));
        if present {
            with_gamma = crate::core::rewriting::rewrite(
                &with_gamma,
                &[kind],
                "gamma",
                &crate::core::rewriting::RewriteHints::default(),
            )?;
        }
    }
    if crossing(&with_gamma, z, z0, dir)?.is_empty() {
        return Ok(Some(e.clone()));
    }
    let simpler: Basic = crate::simplify::gammasimp::gammasimp(&with_gamma)?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in crossing(&simpler, z, z0, dir)? {
        let args: &[Basic] = node.args();
        let u: &Basic = &args[args.len() - 1];
        let mirrored: Basic = expand_method(&sub(&Basic::one(), u)?)?;
        if node.is_function(Function::Gamma) {
            let sine: Basic = sin(&expand_method(&mul(&[Basic::pi(), u.clone()])?)?)?;
            let below: Basic = mul(&[sine, gamma(&mirrored)?])?;
            rules.insert(node.clone(), div(&Basic::pi(), &below)?);
            continue;
        }
        let order: Option<i64> = args[0]
            .as_rational()
            .filter(|_| node.is_function(Function::PolyGamma) && args[0].is_integer_value())
            .and_then(|q| i64::try_from(&crate::numbers::numer(q)).ok())
            .filter(|m| *m >= 0);
        let Some(m) = order else { return Ok(None) };
        let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
        let mut cotangent: Basic = cot(&mul(&[Basic::pi(), t.clone()])?)?;
        for _ in 0..m {
            cotangent = derivative(&cotangent, &t)?;
        }
        let sign: Basic = Basic::int(if m % 2 == 0 { 1 } else { -1 });
        let value: Basic = sub(
            &mul(&[sign, polygamma(&args[0], &mirrored)?])?,
            &mul(&[Basic::pi(), subs(&cotangent, &t, &expand_method(u)?)?])?,
        )?;
        rules.insert(node.clone(), value);
    }
    if rules.is_empty() {
        return Ok(Some(simpler));
    }
    Ok(Some(xreplace_evaluated(&simpler, &rules)?))
}
