//! The integrands which jump on the cut of the principal branch of a power
//! or a logarithm of an exponential (the part of
//! `sympy_extras/integrals/definite.py` after `_nested_complex_powers`:
//! `_wrapped_exponent`, `_unwrapped`, `_branchwise`, `_wrapping`).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use super::orders::numerical_range;
use super::{
    a2, c64, d2, exp, fresh, has_infinity, int, is_number, is_true_b, log, m2, mul_all, mul_args, ng, oo, s2, subs,
    true_b, verify_numerically, yes, Integrator, OptCV,
};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::parts;
use crate::core::expr::is;
use crate::core::relational as rl;
use crate::error::PolyResult;
use crate::integrals::conditions::ConditionalValue;

type R = PolyResult<Basic>;

/// The `w` of a wrapping base ([`wrapping`]) written as `exp(w)`: the
/// argument of an exponential, `c*log(z)` for `z**c` (`_wrapped_exponent`).
fn wrapped_exponent(base: &Basic) -> R {
    if base.is_function(Function::Exp) {
        return Ok(base.args()[0].clone());
    }
    m2(&base.args()[1], &log(&base.args()[0])?)
}

/// The wrapping base ([`wrapping`]) of a power whose exponent is not an
/// integer or of a logarithm.
fn wrapping_base(node: &Basic) -> Option<&Basic> {
    let jumps: bool =
        node.is_function(Function::Log) || (node.is_pow() && is(&node.args()[1], Predicate::integer) != Some(true));
    node.args().first().filter(|base| jumps && wrapping(base))
}

/// `f` with each logarithm `log(exp(w))` and each power `exp(w)**d` of a
/// wrapping base ([`wrapping`]) written as `w + 2*pi*I*k` and `exp(d*(w +
/// 2*pi*I*k))`, the integer `k` read numerically at `x = sample`: the form of
/// `f` on a piece of the real line between two crossings of the cut, where
/// `k` is constant (`None` when a `k` cannot be read) (`_unwrapped`).
fn unwrapped(f: &Basic, x: &Basic, sample: &Basic) -> PolyResult<Option<Basic>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.preorder() {
        let Some(base) = wrapping_base(&node) else {
            continue;
        };
        let w: Basic = wrapped_exponent(base)?;
        let jump: Basic = s2(&log(base)?, &w)?;
        let Some(number) = crate::numeric::reliable_value(&jump, 30, &[(x.clone(), sample.clone())]) else {
            return Ok(None);
        };
        let (real, imaginary) = c64(&parts(&number));
        let turns: f64 = imaginary / (2.0 * std::f64::consts::PI);
        let k: f64 = turns.round();
        if !((turns - k).abs() <= 1e-8 && real.abs() <= 1e-8) {
            return Ok(None);
        }
        let around: Basic = mul_all(&[int(2 * k as i64), Basic::pi(), Basic::atom(Head::ImaginaryUnit)])?;
        let branch: Basic = a2(&w, &around)?;
        let written: Basic = if node.is_pow() {
            exp(&m2(&node.args()[1], &branch)?)?
        } else {
            branch
        };
        rule.insert(node, written);
    }
    Ok(if rule.is_empty() { None } else { Some(f.xreplace(&rule)) })
}

/// Whether `f` has a power of a power with a non-real exponent,
/// `(x**(I/2))**I`: the exponents of a positive base combine (`x**(-1/2)`),
/// which the principal branches do not allow when the inner argument leaves
/// `(-pi, pi]`, so the methods which substitute a positive variable are not
/// used (the bug: the integral of `(z**(I/2))**I` over `(0, 1)` came out as
/// 2, the value of `z**(-1/2)`; Mathematica's NIntegrate disagrees); or a
/// power or a logarithm of a [`wrapping`] base (`_nested_complex_powers`).
pub(super) fn nested_complex_powers(f: &Basic) -> bool {
    f.preorder().iter().any(|node| {
        let non_real = |e: &Basic| is(e, Predicate::extended_real) == Some(false);
        let nested: bool = node.is_pow() && {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            non_real(exponent) && base.is_pow() && non_real(&base.args()[1])
        };
        nested || wrapping_base(node).is_some()
    })
}

/// Whether `base`, a base of a power or the argument of a logarithm, is an
/// exponential whose argument is not real for real variables, or a power with
/// a non-real exponent: its argument may leave `(-pi, pi]`, where the
/// principal branch of the outer function jumps (the symbols taken real), so
/// that `exp(I*x)**I` is not `exp(-x)` (the bug: the integral of
/// `exp(I*x)**I` over `(0, 4*pi)` was `1 - exp(-4*pi)`) (`_wrapping`).
fn wrapping(base: &Basic) -> bool {
    if base.is_function(Function::Exp) {
        let argument: &Basic = &base.args()[0];
        let real: HashMap<Basic, Basic> = argument
            .free_symbols()
            .into_iter()
            .map(|s| {
                let dummy: Basic = crate::core::symbol::Dummy::new(&s.to_string(), &[(Predicate::real, true)]).0;
                (s, dummy)
            })
            .collect();
        return !real.is_empty() && !yes(&argument.xreplace(&real), Predicate::extended_real);
    }
    base.is_pow()
        && is(&base.args()[1], Predicate::extended_real) == Some(false)
        && !base.args()[0].free_symbols().is_empty()
}

impl Integrator {
    /// The integral of an integrand with powers or logarithms of wrapping
    /// bases ([`wrapping`]), which jump where the base crosses the cut of the
    /// principal branch: over a finite range with numerical ends, piece by
    /// piece between the crossings, each piece in the form [`unwrapped`] gives
    /// it there (`log(exp(I*x))**2` over `(0, 4*pi)`); over `(0, 1)` and `(1,
    /// oo)`, where `x = exp(-t)` and `x = exp(t)` make the integrand a
    /// periodic function of `t` times an exponential `exp(c*t)`, by the sum of
    /// the geometric series of the periods, `Integral(h*exp(c*t), (t, 0,
    /// T))/(1 - exp(c*T))` (the integrals of `(z**(I/2))**I` and
    /// `log(z**I)**2` over `(0, 1)`, left unevaluated, whose integrands jump
    /// at every `exp(-2*pi*k)`) (`_branchwise`).
    pub(super) fn branchwise(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        if f.free_symbols().iter().any(|s| s != x) {
            return Ok(None);
        }
        let timeout: Option<f64> = crate::settings::settings().timeout;
        let checks: bool = crate::settings::settings().numerical_checks;
        if numerical_range(a, b) {
            let ascending: bool = self.ask(&rl::lt(a, b)?)? == Some(true);
            let (lower, upper) = if ascending { (a, b) } else { (b, a) };
            if !ascending && self.ask(&rl::lt(b, a)?)? != Some(true) {
                return Ok(None);
            }
            // (None for infinitely many crossings, those of (z**(I/2))**I at exp(-2*pi*k) in (0, 1))
            let jumps: Option<Vec<Basic>> = crate::timeout::attempt_within(timeout, || {
                crate::integrals::antiderivative::discontinuities(f, x, lower, upper, &self.assumptions)
            })?
            .flatten();
            if let Some(jumps) = jumps {
                let mut ends: Vec<Basic> = vec![lower.clone()];
                ends.extend(jumps.iter().cloned());
                ends.push(upper.clone());
                let mut total: Basic = Basic::zero();
                for w in ends.windows(2) {
                    let (p, q) = (&w[0], &w[1]);
                    let Some(piece) = unwrapped(f, x, &d2(&a2(p, q)?, &int(2))?)? else {
                        return Ok(None);
                    };
                    let Some(found) = self.integrate(&piece, x, p, q, 1, true, false)? else {
                        return Ok(None);
                    };
                    if !is_true_b(&found.condition) || has_infinity(&found.value) {
                        return Ok(None);
                    }
                    total = a2(&total, &found.value)?;
                }
                if lower != a {
                    total = ng(&total)?;
                }
                if checks && verify_numerically(&total, f, x, a, b, &self.assumptions, 2, &jumps)? == Some(false) {
                    return Ok(None);
                }
                return Ok(Some(ConditionalValue::new(total, true_b())));
            }
        }
        let t: Basic = fresh("t", &[(Predicate::positive, true)]);
        let u: Basic = if *a == Basic::zero() && *b == Basic::one() {
            exp(&ng(&t)?)?
        } else if *a == Basic::one() && *b == oo() {
            exp(&t)?
        } else {
            return Ok(None);
        };
        let g: Basic = m2(&subs(f, x, &u)?, &u)?;
        let mut c: Basic = Basic::zero();
        let mut periodic: Vec<Basic> = Vec::new();
        for part in mul_args(&g) {
            let linear: bool = part.is_function(Function::Exp)
                && !wrapping(&part)
                && super::integrands::is_polynomial(&part.args()[0], &t)
                && crate::polys::polytools::Poly::new(&part.args()[0], std::slice::from_ref(&t))?.degree(0)? <= 1;
            if linear {
                c = a2(&c, &crate::core::function::derivative(&part.args()[0], &t)?)?;
            } else {
                periodic.push(part);
            }
        }
        let zero: Basic = Basic::zero();
        if !yes(&c, Predicate::extended_real) || self.ask(&rl::lt(&c, &zero)?)? != Some(true) {
            return Ok(None);
        }
        let h: Basic = mul_all(&periodic)?;
        let period: Option<Basic> =
            crate::timeout::attempt_within(timeout, || crate::calculus::util::periodicity(&h, &t, false))?.flatten();
        let Some(period) = period.filter(|p| is_number(p) && yes(p, Predicate::positive)) else {
            return Ok(None);
        };
        let Some(one_period) = self.branchwise(&m2(&h, &exp(&m2(&c, &t)?)?)?, &t, &zero, &period)? else {
            return Ok(None);
        };
        let total: Basic = d2(&one_period.value, &s2(&Basic::one(), &exp(&m2(&c, &period)?)?)?)?;
        if checks && verify_numerically(&total, f, x, a, b, &self.assumptions, 2, &[])? == Some(false) {
            return Ok(None);
        }
        Ok(Some(ConditionalValue::new(total, true_b())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponentials_and_powers_which_wrap() {
        let x: Basic = crate::core::Symbol::new("x", &[]).0;
        let i: Basic = Basic::atom(Head::ImaginaryUnit);
        let turning: Basic = exp(&m2(&i, &x).unwrap()).unwrap();
        assert!(wrapping(&turning));
        assert!(!wrapping(&exp(&x).unwrap()));
        assert!(wrapping(&super::super::p2(&x, &i).unwrap()));
        assert!(!wrapping(&x));
        assert!(nested_complex_powers(&super::super::p2(&turning, &i).unwrap()));
        assert!(!nested_complex_powers(&super::super::p2(&turning, &int(2)).unwrap()));
    }
}
