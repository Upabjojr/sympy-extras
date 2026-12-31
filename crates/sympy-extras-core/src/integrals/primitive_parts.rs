//! Port of `sympy_extras/integrals/primitive_parts.py`.
//!
//! Antiderivatives of logarithms and inverse trigonometric or hyperbolic functions times
//! algebraic functions whose nonelementary part is an algebraic function: the elementary
//! part of the Risch algorithm plus the remainder integrated in hypergeometric or elliptic
//! functions.
//!
//! The Risch algorithm on a curve ([`super::risch::algebraic_primitive`]) writes the
//! integral of `sqrt(x)*asin(x)` as `2*x**(3/2)*asin(x)/3 + 4*sqrt(x)*sqrt(1 - x**2)/9` plus
//! the integral of `-2/(9*sqrt(x)*sqrt(1 - x**2))`, which it proves nonelementary (an
//! elliptic integral of the first kind on `w**2 == 1 - u**4`, `x == u**2`; Trager's
//! criterion). The polynomial reduction in the functions (Bronstein, *Symbolic Integration
//! I*, section 5.8) is an integration by parts: the coefficients of the positive powers of
//! the functions are integrated in the field of the curve, and only the last coefficient, an
//! algebraic function, is left. That remainder is a binomial differential or an elliptic
//! integral the methods `binomial` (Gauss's hypergeometric function, Chebyshev's theorem) and
//! `elliptic` (Legendre's normal forms) of [`super::indefinite`] integrate; their sum with
//! the elementary part is the antiderivative, in the form of Mathematica's
//! (`2*sqrt(x)*(3*x*asin(x) + 2*sqrt(1 - x**2) - 2*hyper((1/4, 1/2), (5/4,), x**2))/9` where
//! the hypergeometric function is on its principal sheet, with a case for `x < -1`). The
//! elementary part is exact (the Risch algorithm), the antiderivative of the remainder that
//! of the method, unchecked here like the answers of the methods themselves: the caller,
//! `indefinite::verified_antiderivative`, checks the sum (the check of a `Piecewise` of
//! hypergeometric functions takes most of the time, and is done once).
//!
//! Not done: remainders with the functions in them (`log(x)/sqrt(x**3 + 1)`, whose integral
//! needs a generalized hypergeometric function of `-x**3` after a second integration by
//! parts: the Meijer G route answers it).

use crate::core::basic::{Basic, Head};
use crate::core::expr::{polynomial_like, PolynomialKind};
use crate::error::PolyResult;
use crate::integrals::risch::algebraic_primitive::PRIMITIVES;
use crate::integrals::risch::risch::{add, is_fn, risch_integrate_separate, unsupported_constant};

/// Whether `f` is an algebraic function of `x` (`is_algebraic_expr`).
fn is_algebraic(f: &Basic, x: &Basic) -> bool {
    polynomial_like(f, std::slice::from_ref(x), PolynomialKind::Algebraic) == Some(true)
}

/// An antiderivative of `f`, a function with logarithms or inverse trigonometric or
/// hyperbolic functions, as the elementary part of the Risch algorithm plus an
/// antiderivative of the remainder, proved nonelementary and algebraic, by
/// [`binomial_hypergeometric_antiderivative`](super::algebraic::binomial_hypergeometric_antiderivative)
/// or [`elliptic_antiderivative`](super::elliptic_indefinite::elliptic_antiderivative) (the
/// methods `binomial` and `elliptic`, whose answers `indefinite::verified_antiderivative`
/// checks); `None` when the Risch algorithm does not decide `f`, finds an elementary
/// integral, leaves a remainder with the functions in it, or the remainder is not
/// integrated. `asin(x**2)` gives `-2*x**3*hyper((1/2, 3/4), (7/4,), x**4)/3 + x*asin(x**2)`
/// (`primitive_by_parts`).
pub fn primitive_by_parts(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    if is_algebraic(f, x) || !f.preorder().iter().any(|a| is_fn(a, &PRIMITIVES) && a.has(x)) {
        return Ok(None);
    }
    let (ans, rest) = match risch_integrate_separate(f, x, None, "log", None, "piecewise") {
        Ok(found) => found,
        Err(e) if unsupported_constant(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !matches!(rest.head(), Head::NonElementaryIntegral) || ans == Basic::zero() {
        return Ok(None);
    }
    let h: Basic = rest.args()[0].clone();
    if !is_algebraic(&h, x) {
        return Ok(None);
    }
    let mut found: Option<Basic> = super::algebraic::binomial_hypergeometric_antiderivative(&h, x)?;
    if found.is_none() {
        found = super::elliptic_indefinite::elliptic_antiderivative(&h, x, assumptions)?;
    }
    match found {
        Some(remainder) => Ok(Some(add(&[ans, remainder])?)),
        None => Ok(None),
    }
}
