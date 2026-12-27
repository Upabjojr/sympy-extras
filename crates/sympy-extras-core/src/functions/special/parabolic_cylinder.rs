//! Port of `sympy_extras/functions/special/parabolic_cylinder.py`: the
//! parabolic cylinder functions `pcfd(nu, z)`, `pcfu(a, z)` and `pcfv(a, z)`
//! (`pcfu(a, z)` is `pcfd(-a - 1/2, z)`, DLMF 12.2.5, so that one node stands
//! for both notations).
//!
//! Definitions (DLMF 12.4.1-12.4.4 with 12.2.6, 12.2.7, and 12.2.15):
//!
//! ```text
//! pcfd(nu, z) = 2**(nu/2)*exp(-z**2/4)*(sqrt(pi)/gamma((1 - nu)/2)*hyper([-nu/2], [1/2], z**2/2)
//!               - sqrt(2*pi)*z/gamma(-nu/2)*hyper([(1 - nu)/2], [3/2], z**2/2))
//! pcfv(a, z) = gamma(a + 1/2)/pi*(sin(pi*a)*pcfu(a, z) + pcfu(a, -z))
//! ```
//!
//! `pcfd` and `pcfv` are entire in both arguments (the second formula is taken
//! as a limit at the poles of `gamma(a + 1/2)`). The rules: the values at `z =
//! 0` (DLMF 12.2.6, 12.2.8) and `pcfd(n, z) = exp(-z**2/4)*hermite_prob(n, z)`
//! for an integer `n >= 0` (DLMF 12.7.2). The derivatives are DLMF 12.8.3 and
//! 12.8.6. The G-function form is in [`super::rewrites_mb`].

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{is_integer_class, is_true};
use crate::error::PolyResult;
use crate::integrals::expression::{ex, E};
use crate::numbers::Rat;

use super::mb_common::mb_function;
use super::struve::{gamma_of, hyper_of, pi, q, sin_of, sqrt_of};
use super::whittaker::exp_of;

type R = PolyResult<Basic>;

fn half() -> Basic {
    Basic::half()
}

/// The even and the odd part in `z` of `pcfd(nu, z)`, each a `1F1` times
/// `exp(-z**2/4)` (DLMF 12.4.1-12.4.4 with 12.2.6, 12.2.7)
/// (`pcfd_hyper_parts`).
pub fn pcfd_hyper_parts(nu: &Basic, z: &Basic) -> PolyResult<(Basic, Basic)> {
    let w: Basic = (ex(z).pow(2) / 2).get()?;
    let factor: Basic = (ex(2).pow(ex(nu) / 2) * exp_of(-ex(z).pow(2) / 4)).get()?;
    let even: E = ex(&factor) * sqrt_of(Basic::pi()) / gamma_of((ex(1) - nu) / 2)
        * hyper_of(vec![-ex(nu) / 2], vec![ex(half())], ex(&w));
    let odd: E = -ex(&factor) * sqrt_of(ex(2) * Basic::pi()) * z / gamma_of(-ex(nu) / 2)
        * hyper_of(vec![(ex(1) - nu) / 2], vec![ex(q(3, 2))], ex(&w));
    Ok((even.get()?, odd.get()?))
}

/// `pcfv(a, z)` by the even and odd parts of `pcfu(a, z)` (DLMF 12.2.15):
/// `gamma(a + 1/2)/pi*((1 + sin(pi*a))*even + (sin(pi*a) - 1)*odd)`; not
/// defined where `a + 1/2` is an integer `<= 0` (`pcfv_hyper_form`).
pub fn pcfv_hyper_form(a: &Basic, z: &Basic) -> R {
    let (even, odd) = pcfd_hyper_parts(&(-ex(a) - half()).get()?, z)?;
    let s: Basic = sin_of(pi() * a).get()?;
    (gamma_of(ex(a) + half()) / pi() * ((ex(1) + &s) * even + (ex(&s) - 1) * odd)).get()
}

/// `eval` of the parabolic cylinder functions, the polar numbers of the
/// arguments removed.
pub(crate) fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    let z: &Basic = &args[1];
    if f == Function::ParabolicCylinderV {
        if is_true(z, Predicate::zero) {
            let a: &Basic = &args[0];
            let angle: Basic = (ex(q(3, 4)) - ex(a) / 2).get()?;
            return (ex(2).pow(ex(a) / 2 + q(1, 4)) * sin_of(pi() * &angle) / gamma_of(ex(&angle)))
                .get()
                .map(Some);
        }
        return Ok(None);
    }
    let nu: &Basic = &args[0];
    if is_integer_class(nu) && nu.as_rational().is_some_and(|v| *v >= Rat::ZERO) {
        let polynomial: Basic = super::polynomials::orthogonal(Function::HermiteProb, args)?;
        return (exp_of(-ex(z).pow(2) / 4) * polynomial).get().map(Some);
    }
    if is_true(z, Predicate::zero) {
        return (ex(2).pow(ex(nu) / 2) * sqrt_of(Basic::pi()) / gamma_of((ex(1) - nu) / 2))
            .get()
            .map(Some);
    }
    Ok(None)
}

/// The derivative in the argument (`fdiff(2)`).
pub(crate) fn fdiff(f: Function, e: &Basic) -> R {
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    if f == Function::ParabolicCylinderV {
        return (ex(z) / 2 * e + (ex(nu) - half()) * pcfv(&(ex(nu) - 1).get()?, z)).get();
    }
    (ex(z) / 2 * e - pcfd(&(ex(nu) + 1).get()?, z)).get()
}

/// The form whose series is that of `pcfd` at a zero of the argument.
pub(crate) fn series_form(e: &Basic) -> PolyResult<Option<Basic>> {
    let (even, odd) = pcfd_hyper_parts(&e.args()[0], &e.args()[1])?;
    (ex(even) + odd).get().map(Some)
}

/// `pcfd(nu, z)`, Whittaker's parabolic cylinder function `D`, evaluated.
pub fn pcfd(nu: &Basic, z: &Basic) -> R {
    mb_function(Function::ParabolicCylinderD, &[nu.clone(), z.clone()])
}

/// `pcfu(a, z)` = `pcfd(-a - 1/2, z)`, the parabolic cylinder function `U` of
/// DLMF 12.2.
pub fn pcfu(a: &Basic, z: &Basic) -> R {
    pcfd(&(-ex(a) - half()).get()?, z)
}

/// `pcfv(a, z)`, the parabolic cylinder function `V`, evaluated.
pub fn pcfv(a: &Basic, z: &Basic) -> R {
    mb_function(Function::ParabolicCylinderV, &[a.clone(), z.clone()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rules_of_the_docstring() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        let nu: Basic = crate::core::symbol::Symbol::new("nu", &[]).0;
        assert_eq!(pcfd(&Basic::zero(), &z).unwrap().to_string(), "exp(-z**2/4)");
        assert_eq!(pcfu(&q(-5, 2), &z).unwrap().to_string(), "(z**2 - 1)*exp(-z**2/4)");
        assert_eq!(
            pcfd(&nu, &Basic::zero()).unwrap().to_string(),
            "2**(nu/2)*sqrt(pi)/gamma(1/2 - nu/2)"
        );
    }
}
