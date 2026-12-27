//! Port of `sympy_extras/functions/special/kelvin.py`: the Kelvin functions
//! `ber(nu, x)`, `bei(nu, x)`, `ker(nu, x)`, `kei(nu, x)`.
//!
//! Definitions (DLMF 10.61.1, 10.61.2), for `x > 0`:
//!
//! ```text
//! ber(nu, x) + I*bei(nu, x) = besselj(nu, x*exp(3*pi*I/4))
//! ker(nu, x) + I*kei(nu, x) = exp(-nu*pi*I/2)*besselk(nu, x*exp(pi*I/4))
//! ```
//!
//! continued analytically (as mpmath does): `ber` and `bei` are `(x/2)**nu`
//! times entire functions (DLMF 10.65.1, the principal branch of the power),
//! `ker` and `kei` have a cut on the negative real axis.
//!
//! The rules: the values at `x = 0` (`ber(0, 0) = 1`, `bei(0, 0) = 0`, `kei(0,
//! 0) = -pi/4`, `ker(0, 0) = oo`, `ber` and `bei` vanish there for `re(nu) >
//! 0`), an integer order made nonnegative (`f(-n, x) = (-1)**n*f(n, x)`, DLMF
//! 10.61.8), a minus sign taken out of the argument of `ber` and `bei`. The
//! derivatives are DLMF 10.63.2. The series at 0 are DLMF 10.65.1 (`ber`,
//! `bei`), 10.65.3, 10.65.4 (`ker`, `kei` of an integer order) and, derived
//! from DLMF 10.27.4, by `ber`, `bei` of the orders `nu` and `-nu`:
//!
//! ```text
//! ker(nu, x) = pi/(2*sin(nu*pi))*(ber(-nu, x) - cos(nu*pi)*ber(nu, x) - sin(nu*pi)*bei(nu, x))
//! kei(nu, x) = pi/(2*sin(nu*pi))*(bei(-nu, x) - cos(nu*pi)*bei(nu, x) + sin(nu*pi)*ber(nu, x))
//! ```
//!
//! for a noninteger order. The G-function forms are in [`super::rewrites_mb`].

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{is_false, is_integer_class, is_true};
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::functions::combinatorial::factorials::factorial;
use crate::integrals::expression::{ex, E};
use crate::numbers::{Int, Rat};

use super::mb_common::mb_function;
use super::struve::{call, cos_of, gamma_of, hyper_of, pi, q, sin_of, sqrt_of};

type R = PolyResult<Basic>;

/// The class attribute `imaginary`: the imaginary part of the pair (`bei`,
/// `kei`).
fn is_imaginary(f: Function) -> bool {
    matches!(f, Function::KelvinBei | Function::KelvinKei)
}

/// The other function of the pair (`bei` for `ber`, ...) (`_partner`).
fn partner(f: Function) -> Function {
    match f {
        Function::KelvinBer => Function::KelvinBei,
        Function::KelvinBei => Function::KelvinBer,
        Function::KelvinKer => Function::KelvinKei,
        _ => Function::KelvinKer,
    }
}

/// `ber(nu, x)` (`bei` when `imaginary`) by two `0F3` (DLMF 10.65.1, the terms
/// of even and odd index summed apart); not defined at the negative integers
/// `nu`:
///
/// ```text
/// ber(nu, x) = (x/2)**nu*(cos(3*nu*pi/4)/gamma(nu + 1)*F1 - sin(3*nu*pi/4)*x**2/(4*gamma(nu + 2))*F2)
/// bei(nu, x) = (x/2)**nu*(sin(3*nu*pi/4)/gamma(nu + 1)*F1 + cos(3*nu*pi/4)*x**2/(4*gamma(nu + 2))*F2)
/// ```
///
/// with `F1 = hyper([], [1/2, (nu + 1)/2, nu/2 + 1], -x**4/256)` and `F2 =
/// hyper([], [3/2, nu/2 + 1, (nu + 3)/2], -x**4/256)` (`kelvin_hyper_form`).
pub fn kelvin_hyper_form(nu: &Basic, x: &Basic, imaginary: bool) -> R {
    let w: Basic = (-ex(x).pow(4) / 256).get()?;
    let f1: E = hyper_of(
        vec![],
        vec![ex(Basic::half()), (ex(nu) + 1) / 2, ex(nu) / 2 + 1],
        ex(&w),
    ) / gamma_of(ex(nu) + 1);
    let f2: E = ex(x).pow(2) / 4 * hyper_of(vec![], vec![ex(q(3, 2)), ex(nu) / 2 + 1, (ex(nu) + 3) / 2], ex(&w))
        / gamma_of(ex(nu) + 2);
    let angle = || ex(3) * nu * Basic::pi() / 4;
    let (c, s): (E, E) = (cos_of(angle()), sin_of(angle()));
    if imaginary {
        return ((ex(x) / 2).pow(nu) * (s * f1 + c * f2)).get();
    }
    ((ex(x) / 2).pow(nu) * (c * f1 - s * f2)).get()
}

/// `ker(nu, x)` (`kei`) of a noninteger order by `ber`, `bei` of the orders
/// `nu`, `-nu`.
pub(crate) fn k_by_first(nu: &Basic, x: &Basic, imaginary: bool) -> R {
    let (b, i) = (kelvin_hyper_form(nu, x, false)?, kelvin_hyper_form(nu, x, true)?);
    let minus_nu: Basic = (-ex(nu)).get()?;
    let angle = || ex(nu) * Basic::pi();
    let other: E = ex(kelvin_hyper_form(&minus_nu, x, imaginary));
    let front: E = pi() / (ex(2) * sin_of(angle()));
    if imaginary {
        return (front * (other - cos_of(angle()) * i + sin_of(angle()) * b)).get();
    }
    (front * (other - cos_of(angle()) * b - sin_of(angle()) * i)).get()
}

/// `ker(nu, x)` (`kei`) near `x = 0`: for a noninteger order by `ber`, `bei`
/// of the orders `nu`, `-nu`; for an integer `n >= 0` DLMF 10.65.3, 10.65.4,
/// its sum of digamma functions to `terms` terms (the rest is `O(x**(n +
/// 2*terms))`); `None` for an order not known to be one or the other
/// (`kelvin_k_form`).
pub fn kelvin_k_form(nu: &Basic, x: &Basic, imaginary: bool, terms: i64) -> PolyResult<Option<Basic>> {
    if is_false(nu, Predicate::integer) {
        return k_by_first(nu, x, imaginary).map(Some);
    }
    let order: Option<i64> = nu
        .as_rational()
        .filter(|_| is_integer_class(nu))
        .and_then(|v| i64::try_from(&crate::numbers::numer(v)).ok())
        .filter(|n| *n >= 0);
    let Some(n) = order else {
        return Ok(None);
    };
    let trig = |k: i64| -> E {
        let angle: E = (ex(q(3 * n, 4)) + q(k, 2)) * Basic::pi();
        if imaginary {
            sin_of(angle)
        } else {
            cos_of(angle)
        }
    };
    let fact = |k: i64| -> E { ex(factorial(&Basic::int(k))) };
    let digamma = |k: i64| -> E {
        ex(super::gamma_functions::gamma_function(
            Function::DiGamma,
            &[Basic::int(k)],
        ))
    };
    let t: Basic = (ex(x).pow(2) / 4).get()?;
    let mut finite: E = ex(0);
    for k in 0..n {
        crate::timeout::check()?;
        finite = finite + fact(n - k - 1) / fact(k) * trig(k) * ex(&t).pow(k);
    }
    let mut tail: E = ex(0);
    for k in 0..terms {
        crate::timeout::check()?;
        tail = tail + (digamma(k + 1) + digamma(n + k + 1)) / (fact(k) * fact(n + k)) * trig(k) * ex(&t).pow(k);
    }
    let (b, i) = (kelvin_hyper_form(nu, x, false)?, kelvin_hyper_form(nu, x, true)?);
    let half = || ex(x) / 2;
    let log: E = ex(half()
        .get()
        .and_then(|h| crate::functions::elementary::exponential::log(&h)));
    if imaginary {
        return (-half().pow(-n) * finite / 2 - log * i - pi() / 4 * b + half().pow(n) * tail / 2)
            .get()
            .map(Some);
    }
    (half().pow(-n) * finite / 2 - log * b + pi() / 4 * i + half().pow(n) * tail / 2)
        .get()
        .map(Some)
}

/// `eval` of the Kelvin functions, the polar numbers of the arguments removed.
pub(crate) fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::re;
    let (nu, x) = (&args[0], &args[1]);
    // (_negative_integer_order)
    if is_true(nu, Predicate::integer) && could_extract_minus_sign(nu) {
        return (ex(-1).pow(nu) * call(f, vec![-ex(nu), ex(x)])).get().map(Some);
    }
    let zero = |e: &Basic| is_true(e, Predicate::zero);
    if matches!(f, Function::KelvinKer | Function::KelvinKei) {
        if zero(x) && zero(nu) {
            if is_imaginary(f) {
                return (-pi() / 4).get().map(Some);
            }
            return Ok(Some(Basic::oo()));
        }
        return Ok(None);
    }
    if zero(x) {
        if zero(nu) {
            return Ok(Some(if is_imaginary(f) { Basic::zero() } else { Basic::one() }));
        }
        if is_true(&re(nu)?, Predicate::positive) {
            return Ok(Some(Basic::zero()));
        }
        return Ok(None);
    }
    if could_extract_minus_sign(x) {
        let minus_x: Basic = (-ex(x)).get()?;
        return (ex(x).pow(nu) * ex(&minus_x).pow(-ex(nu)) * call(f, vec![ex(nu), ex(&minus_x)]))
            .get()
            .map(Some);
    }
    Ok(None)
}

/// The derivative in the argument (`fdiff(2)`).
pub(crate) fn fdiff(f: Function, e: &Basic) -> R {
    let (nu, x) = (&e.args()[0], &e.args()[1]);
    let own: E = call(f, vec![ex(nu) + 1, ex(x)]);
    let other: E = call(partner(f), vec![ex(nu) + 1, ex(x)]);
    if is_imaginary(f) {
        return (ex(nu) / x * e + (own - other) / sqrt_of(2)).get();
    }
    (ex(nu) / x * e + (own + other) / sqrt_of(2)).get()
}

/// The form whose series in `x` to `O(x**n)` is that of the function at a zero
/// of the argument.
pub(crate) fn series_form(f: Function, e: &Basic, x: &Basic, n: i64) -> PolyResult<Option<Basic>> {
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    if matches!(f, Function::KelvinBer | Function::KelvinBei) {
        return kelvin_hyper_form(nu, z, is_imaginary(f)).map(Some);
    }
    let lead: Basic = crate::core::series::as_leading_term(z, std::slice::from_ref(x), None, &Basic::zero())?;
    let exponent: Basic = crate::solvers::solvers::as_coeff_exponent(&lead, x)?.1;
    let Some(exponent) = exponent.as_rational().filter(|r| **r > Rat::ZERO) else {
        return Ok(None);
    };
    // int(n/exponent), towards zero
    let ratio: Rat = Rat::from(Int::from(n)) / exponent;
    let whole: Int = crate::numbers::div_rem_trunc(&crate::numbers::numer(&ratio), &crate::numbers::denom(&ratio)).0;
    let terms: i64 = i64::try_from(&crate::numbers::div_floor(&whole, &Int::from(2)))
        .map_err(|_| crate::error::overflow("the order of the series is too large".to_string()))?
        + 2;
    kelvin_k_form(nu, z, is_imaginary(f), terms)
}

/// `ber(nu, x)`, the Kelvin function, evaluated.
pub fn ber(nu: &Basic, x: &Basic) -> R {
    mb_function(Function::KelvinBer, &[nu.clone(), x.clone()])
}

/// `bei(nu, x)`, the Kelvin function, evaluated.
pub fn bei(nu: &Basic, x: &Basic) -> R {
    mb_function(Function::KelvinBei, &[nu.clone(), x.clone()])
}

/// `ker(nu, x)`, the Kelvin function, evaluated.
pub fn ker(nu: &Basic, x: &Basic) -> R {
    mb_function(Function::KelvinKer, &[nu.clone(), x.clone()])
}

/// `kei(nu, x)`, the Kelvin function, evaluated.
pub fn kei(nu: &Basic, x: &Basic) -> R {
    mb_function(Function::KelvinKei, &[nu.clone(), x.clone()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rules_of_the_docstring() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let nu: Basic = crate::core::symbol::Symbol::new("nu", &[]).0;
        let zero: Basic = Basic::zero();
        assert_eq!(ber(&zero, &zero).unwrap(), Basic::one());
        assert_eq!(kei(&zero, &zero).unwrap().to_string(), "-pi/4");
        assert_eq!(ber(&Basic::int(-2), &x).unwrap().to_string(), "ber(2, x)");
        assert_eq!(
            crate::core::function::derivative(&ber(&nu, &x).unwrap(), &x)
                .unwrap()
                .to_string(),
            "nu*ber(nu, x)/x + sqrt(2)*(bei(nu + 1, x) + ber(nu + 1, x))/2"
        );
    }
}
