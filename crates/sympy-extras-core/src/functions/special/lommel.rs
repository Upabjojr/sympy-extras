//! Port of `sympy_extras/functions/special/lommel.py`: the Lommel functions
//! `lommels1(mu, nu, z)` and `lommels2(mu, nu, z)`.
//!
//! Definitions (DLMF 11.9.3, 11.9.5):
//!
//! ```text
//! lommels1(mu, nu, z) = z**(mu + 1)/((mu + 1)**2 - nu**2)*hyper([1], [(mu - nu + 3)/2, (mu + nu + 3)/2], -z**2/4)
//! lommels2(mu, nu, z) = lommels1(mu, nu, z) + 2**(mu - 1)*gamma((mu - nu + 1)/2)*gamma((mu + nu + 1)/2)
//!                       *(sin((mu - nu)*pi/2)*besselj(nu, z) - cos((mu - nu)*pi/2)*bessely(nu, z))
//! ```
//!
//! `lommels1` is not defined when `mu + nu` or `mu - nu` is an odd negative
//! integer (the problem is not defined there: no case is made); both are even
//! in `nu` (DLMF 11.9.6), which the evaluation makes nonnegative in form.
//! `lommels1(mu, nu, 0) = 0` for `re(mu) > -1`; a minus sign is taken out of
//! the argument of `lommels1`. The derivative is Watson, section 10.7 (`s' =
//! (mu + nu - 1)*s(mu - 1, nu - 1) - nu/z*s`, the other recurrence `s' = (mu -
//! nu - 1)*s(mu - 1, nu + 1) + nu/z*s` where the first coefficient vanishes).
//! The G-function forms are in [`super::rewrites_mb`].

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{is, is_true};
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::integrals::expression::{ex, E};

use super::mb_common::mb_function;
use super::struve::{bessel_of, call, cos_of, gamma_of, hyper_of, pi, sin_of};

type R = PolyResult<Basic>;

/// `lommels1(mu, nu, z)` as a `hyper` (DLMF 11.9.3) (`lommel_hyper_form`).
pub fn lommel_hyper_form(mu: &Basic, nu: &Basic, z: &Basic) -> R {
    (ex(z).pow(ex(mu) + 1) / ((ex(mu) + 1).pow(2) - ex(nu).pow(2))
        * hyper_of(
            vec![ex(1)],
            vec![(ex(mu) - nu + 3) / 2, (ex(mu) + nu + 3) / 2],
            -ex(z).pow(2) / 4,
        ))
    .get()
}

/// `2**(mu - 1)*gamma((mu - nu + 1)/2)*gamma((mu + nu + 1)/2)`.
fn bessel_factor(mu: &Basic, nu: &Basic) -> E {
    ex(2).pow(ex(mu) - 1) * gamma_of((ex(mu) - nu + 1) / 2) * gamma_of((ex(mu) + nu + 1) / 2)
}

/// `lommels2(mu, nu, z) - lommels1(mu, nu, z)` (DLMF 11.9.5)
/// (`lommel_bessel_part`).
pub fn lommel_bessel_part(mu: &Basic, nu: &Basic, z: &Basic) -> R {
    let angle: Basic = ((ex(mu) - nu) * Basic::pi() / 2).get()?;
    (bessel_factor(mu, nu)
        * (sin_of(ex(&angle)) * bessel_of(Function::BesselJ, ex(nu), z)
            - cos_of(ex(&angle)) * bessel_of(Function::BesselY, ex(nu), z)))
    .get()
}

/// `eval` of the Lommel functions, the polar numbers of the arguments removed.
pub(crate) fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::re;
    let (mu, nu, z) = (&args[0], &args[1], &args[2]);
    if could_extract_minus_sign(nu) {
        return mb_function(f, &[mu.clone(), (-ex(nu)).get()?, z.clone()]).map(Some);
    }
    if f == Function::LommelS2 {
        return Ok(None);
    }
    if is_true(z, Predicate::zero) && is_true(&(ex(re(mu)) + 1).get()?, Predicate::positive) {
        return Ok(Some(Basic::zero()));
    }
    if could_extract_minus_sign(z) {
        let minus_z: Basic = (-ex(z)).get()?;
        return (ex(z).pow(ex(mu) + 1) * ex(&minus_z).pow(-ex(mu) - 1) * lommels1(mu, nu, &minus_z))
            .get()
            .map(Some);
    }
    Ok(None)
}

/// The derivative in the argument (`fdiff(3)`).
pub(crate) fn fdiff(f: Function, e: &Basic) -> R {
    let (mu, nu, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    let first: Basic = (ex(mu) + nu - 1).get()?;
    if is_true(&first, Predicate::zero) {
        // (the coefficient of the first recurrence vanishes, its function is not defined)
        return ((ex(mu) - nu - 1) * call(f, vec![ex(mu) - 1, ex(nu) + 1, ex(z)]) + ex(nu) / z * e).get();
    }
    (ex(first) * call(f, vec![ex(mu) - 1, ex(nu) - 1, ex(z)]) - ex(nu) / z * e).get()
}

/// The form whose series is that of the function at a zero of the argument.
pub(crate) fn series_form(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    let (mu, nu, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    if f == Function::LommelS1 {
        return lommel_hyper_form(mu, nu, z).map(Some);
    }
    let j = || bessel_of(Function::BesselJ, ex(nu), z);
    let y: E = match is(nu, Predicate::integer) {
        // bessely by besselj, whose series are known for any order
        Some(false) => {
            (j() * cos_of(ex(nu) * Basic::pi()) - bessel_of(Function::BesselJ, -ex(nu), z)) / sin_of(ex(nu) * pi())
        }
        Some(true) => bessel_of(Function::BesselY, ex(nu), z),
        None => return Ok(None),
    };
    let angle: Basic = ((ex(mu) - nu) * Basic::pi() / 2).get()?;
    let factor: Basic = bessel_factor(mu, nu).get()?;
    if !is_true(&factor, Predicate::finite) {
        return Ok(None);
    }
    (ex(lommel_hyper_form(mu, nu, z)) + ex(factor) * (sin_of(ex(&angle)) * j() - cos_of(ex(&angle)) * y))
        .get()
        .map(Some)
}

/// `lommels1(mu, nu, z)`, the Lommel function `s`, evaluated.
pub fn lommels1(mu: &Basic, nu: &Basic, z: &Basic) -> R {
    mb_function(Function::LommelS1, &[mu.clone(), nu.clone(), z.clone()])
}

/// `lommels2(mu, nu, z)`, the Lommel function `S`, evaluated.
pub fn lommels2(mu: &Basic, nu: &Basic, z: &Basic) -> R {
    mb_function(Function::LommelS2, &[mu.clone(), nu.clone(), z.clone()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_order_is_made_nonnegative_in_form() {
        let s = |n: &str| crate::core::symbol::Symbol::new(n, &[]).0;
        let (mu, nu, z) = (s("mu"), s("nu"), s("z"));
        let e: Basic = lommels1(&mu, &(-ex(&nu)).get().unwrap(), &z).unwrap();
        assert_eq!(e.to_string(), "lommels1(mu, nu, z)");
        assert_eq!(
            crate::core::function::derivative(&e, &z).unwrap().to_string(),
            "-nu*lommels1(mu, nu, z)/z + (mu + nu - 1)*lommels1(mu - 1, nu - 1, z)"
        );
    }
}
