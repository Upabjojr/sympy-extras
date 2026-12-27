//! Port of `sympy_extras/functions/special/struve.py`: the Struve functions
//! `struveh(nu, z)`, `struvel(nu, z)` and the Anger and Weber functions
//! `angerj(nu, z)`, `webere(nu, z)`.
//!
//! Definitions (DLMF 11.2.1, 11.2.2, 11.10.1, 11.10.2):
//!
//! ```text
//! struveh(nu, z) = (z/2)**(nu + 1)*Sum((-1)**k*(z/2)**(2*k)/(gamma(k + 3/2)*gamma(k + nu + 3/2)), (k, 0, oo))
//! struvel(nu, z) = (z/2)**(nu + 1)*Sum((z/2)**(2*k)/(gamma(k + 3/2)*gamma(k + nu + 3/2)), (k, 0, oo))
//! angerj(nu, z) = Integral(cos(nu*t - z*sin(t)), (t, 0, pi))/pi
//! webere(nu, z) = Integral(sin(nu*t - z*sin(t)), (t, 0, pi))/pi
//! ```
//!
//! with the principal branch of `(z/2)**(nu + 1)`; the Anger and Weber
//! functions are entire in `nu` and `z`. The rules: the values at `z = 0`, a
//! minus sign taken out of the argument (DLMF 11.4.16, 11.4.17, 11.10.12),
//! `struveh(-n - 1/2, z) = (-1)**n*besselj(n + 1/2, z)` and `struvel(-n -
//! 1/2, z) = besseli(n + 1/2, z)` (DLMF 11.4.3, 11.4.4), the positive
//! half-integer orders with elementary functions (DLMF 11.4.5, 11.4.7 and the
//! recurrences 11.4.23, 11.4.25), `struveh(n, I*z) = I**(n + 1)*struvel(n, z)`
//! and the other way round for an integer `n`, `angerj(n, z) = besselj(n, z)`
//! for an integer `n`, `webere(0, z) = -struveh(0, z)`, `webere(1, z) = 2/pi -
//! struveh(1, z)` (DLMF 11.10.29, 11.10.26). The derivatives are DLMF 11.4.27,
//! 11.10.34 and 11.10.35. The rewrites are in [`super::rewrites_mb`].

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{extract_multiplicatively, is_false, is_true};
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::functions::elementary::trigonometric::{cos, sin};
use crate::integrals::expression::{ex, E};
use crate::numbers::{rat, Int, Rat};

use super::bessel::bessel;
use super::gamma_functions::gamma;
use super::hyper::hyper;
use super::mb_common::mb_function;

type R = PolyResult<Basic>;

pub(crate) fn pi() -> E {
    ex(Basic::pi())
}

pub(crate) fn q(p: i64, d: i64) -> Basic {
    Basic::from_rational(rat(p, d))
}

/// `gamma` of a formula.
pub(crate) fn gamma_of(e: E) -> E {
    ex(e.get().and_then(|a| gamma(&a)))
}

pub(crate) fn sin_of(e: E) -> E {
    ex(e.get().and_then(|a| sin(&a)))
}

pub(crate) fn cos_of(e: E) -> E {
    ex(e.get().and_then(|a| cos(&a)))
}

pub(crate) fn sqrt_of(e: impl Into<E>) -> E {
    ex(e).pow(Basic::half())
}

/// `hyper` of formulas.
pub(crate) fn hyper_of(ap: Vec<E>, bq: Vec<E>, z: E) -> E {
    let given = || -> R {
        let ap: Vec<Basic> = ap.into_iter().map(E::get).collect::<PolyResult<_>>()?;
        let bq: Vec<Basic> = bq.into_iter().map(E::get).collect::<PolyResult<_>>()?;
        hyper(&ap, &bq, &z.get()?)
    };
    ex(given())
}

/// The function `f` of [`mb_function`] of formulas.
pub(crate) fn call(f: Function, args: Vec<E>) -> E {
    let given = || -> R {
        let args: Vec<Basic> = args.into_iter().map(E::get).collect::<PolyResult<_>>()?;
        mb_function(f, &args)
    };
    ex(given())
}

/// The Bessel function `f(nu, z)` of formulas.
pub(crate) fn bessel_of(f: Function, nu: E, z: &Basic) -> E {
    ex(nu.get().and_then(|nu| bessel(f, &[nu, z.clone()])))
}

/// `struveh(nu, 0)` = `struvel(nu, 0)`: 0 for `re(nu) > -1`, `2/pi` at `nu =
/// -1` (`_at_zero`).
fn at_zero(nu: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::re;
    if is_true(&(ex(re(nu)) + 1).get()?, Predicate::positive) {
        return Ok(Some(Basic::zero()));
    }
    if *nu == Basic::negative_one() {
        return (ex(2) / pi()).get().map(Some);
    }
    Ok(None)
}

/// `n` for `nu = -n - 1/2` with an integer `n >= 0`
/// (`_negative_half_integer`).
fn negative_half_integer(nu: &Basic) -> Option<Int> {
    let twice: Int = half_integer(nu)?;
    if twice < Int::ZERO {
        return Some((-twice - Int::ONE) / Int::from(2));
    }
    None
}

/// The numerator of a half-integer order.
fn half_integer(nu: &Basic) -> Option<Int> {
    let v: &Rat = nu.as_rational()?;
    (crate::numbers::denom(v) == Int::from(2)).then(|| crate::numbers::numer(v))
}

/// `(z/2)**(nu + 1)/(gamma(3/2)*gamma(nu + 3/2))*hyper([1], [3/2, nu + 3/2],
/// -z**2/4)` (`+z**2/4` for `struvel`), DLMF 11.2.1, 11.2.2; not defined when
/// `nu + 3/2` is an integer `<= 0` (`struve_hyper_form`).
pub fn struve_hyper_form(nu: &Basic, z: &Basic, modified: bool) -> R {
    let w: E = ex(z).pow(2) / 4;
    let upper = || ex(nu) + q(3, 2);
    ((ex(z) / 2).pow(ex(nu) + 1) / (gamma_of(ex(q(3, 2))) * gamma_of(upper()))
        * hyper_of(vec![ex(1)], vec![ex(q(3, 2)), upper()], if modified { w } else { -w }))
    .get()
}

/// The two parts `(c1*S1, c2*S2)` of DLMF 11.10.8-11.10.11, whose sum is
/// `angerj(nu, z)` (`webere(nu, z)`):
///
/// ```text
/// S1 = hyper([1], [1 + nu/2, 1 - nu/2], -z**2/4)/(gamma(1 + nu/2)*gamma(1 - nu/2))
/// S2 = z/2*hyper([1], [3/2 + nu/2, 3/2 - nu/2], -z**2/4)/(gamma(3/2 + nu/2)*gamma(3/2 - nu/2))
/// ```
///
/// with `c1, c2 = cos(nu*pi/2), sin(nu*pi/2)` (Anger) or `sin(nu*pi/2),
/// -cos(nu*pi/2)` (Weber); `S1` is not defined at the even integers `nu !=
/// 0`, `S2` at the odd integers `|nu| >= 3`, where their coefficients vanish
/// (`anger_weber_hyper_form`).
pub fn anger_weber_hyper_form(nu: &Basic, z: &Basic, weber: bool) -> PolyResult<(Basic, Basic)> {
    let w: Basic = (-ex(z).pow(2) / 4).get()?;
    let half: Basic = (ex(nu) / 2).get()?;
    let three_halves: Basic = q(3, 2);
    let s1: E = hyper_of(vec![ex(1)], vec![ex(1) + &half, ex(1) - &half], ex(&w))
        / (gamma_of(ex(1) + &half) * gamma_of(ex(1) - &half));
    let s2: E = ex(z) / 2
        * hyper_of(
            vec![ex(1)],
            vec![ex(&three_halves) + &half, ex(&three_halves) - &half],
            ex(&w),
        )
        / (gamma_of(ex(&three_halves) + &half) * gamma_of(ex(&three_halves) - &half));
    let (c, s): (E, E) = (cos_of(pi() * &half), sin_of(pi() * &half));
    if weber {
        return Ok(((s * s1).get()?, (-c * s2).get()?));
    }
    Ok(((c * s1).get()?, (s * s2).get()?))
}

/// `struveh(nu, z)` (`struvel`) of a half-integer order `nu = p/2 >= -1/2`
/// with elementary functions: DLMF 11.4.5-11.4.8 and the recurrences 11.4.23,
/// 11.4.25 (`struve_half_integer`).
pub fn struve_half_integer(p: &Int, z: &Basic, modified: bool) -> R {
    use crate::core::function::expand_default;
    use crate::functions::elementary::hyperbolic::{cosh, sinh};
    let factor: Basic = (sqrt_of(ex(2) / pi()) / sqrt_of(z)).get()?;
    let (mut low, mut high): (E, E) = if modified {
        (ex(&factor) * sinh(z), ex(&factor) * (ex(cosh(z)) - 1))
    } else {
        (ex(&factor) * sin(z), ex(&factor) * (ex(1) - cos(z)))
    };
    if *p < Int::ZERO {
        return expand_default(&low.get()?);
    }
    let steps: i64 = i64::try_from(&((p.clone() - Int::ONE) / Int::from(2)))
        .map_err(|_| crate::error::overflow("the order of a Struve function is too large".to_string()))?;
    for step in 0..steps {
        // (a large order: the time limit of the caller)
        crate::timeout::check()?;
        let order: Basic = q(2 * step + 1, 2); // the order of `high`
        let term: E = (ex(z) / 2).pow(&order) / (sqrt_of(Basic::pi()) * gamma_of(ex(&order) + q(3, 2)));
        let next: E = if modified {
            low - ex(2) * &order / z * high.clone() - term
        } else {
            ex(2) * &order / z * high.clone() - low + term
        };
        (low, high) = (high, next);
    }
    expand_default(&high.get()?)
}

/// `eval` of the Struve, Anger and Weber functions, the polar numbers of the
/// arguments removed.
pub(crate) fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    match f {
        Function::AngerJ => eval_anger(&args[0], &args[1]),
        Function::WeberE => eval_weber(&args[0], &args[1]),
        _ => eval_struve(f, &args[0], &args[1]),
    }
}

/// The common rules of `struveh` and `struvel` (`_StruveBase.eval`).
fn eval_struve(f: Function, nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    let modified: bool = f == Function::StruveL;
    if is_true(z, Predicate::zero) {
        return at_zero(nu);
    }
    if let Some(n) = negative_half_integer(nu) {
        if modified {
            return bessel_of(Function::BesselI, -ex(nu), z).get().map(Some);
        }
        return (ex(-1).pow(Basic::integer(n)) * bessel_of(Function::BesselJ, -ex(nu), z))
            .get()
            .map(Some);
    }
    if let Some(p) = half_integer(nu) {
        return struve_half_integer(&p, z, modified).map(Some);
    }
    if could_extract_minus_sign(z) {
        let minus_z: Basic = (-ex(z)).get()?;
        return (ex(z).pow(ex(nu) + 1) * ex(&minus_z).pow(-ex(nu) - 1) * call(f, vec![ex(nu), ex(&minus_z)]))
            .get()
            .map(Some);
    }
    if is_true(nu, Predicate::integer) {
        // struveh(n, I*z) = I**(n + 1)*struvel(n, z) and the other way round (DLMF 11.2.2)
        if let Some(rotated) = extract_multiplicatively(z, &Basic::imaginary_unit())? {
            if !is_true(&rotated, Predicate::zero) {
                let other: Function = if modified { Function::StruveH } else { Function::StruveL };
                return (ex(Basic::imaginary_unit()).pow(ex(nu) + 1) * call(other, vec![ex(nu), ex(rotated)]))
                    .get()
                    .map(Some);
            }
        }
    }
    Ok(None)
}

/// `AngerJ.eval`.
fn eval_anger(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(nu, Predicate::integer) {
        return bessel(Function::BesselJ, &[nu.clone(), z.clone()]).map(Some);
    }
    if is_true(z, Predicate::zero) && is_false(nu, Predicate::zero) {
        return (sin_of(pi() * nu) / (pi() * nu)).get().map(Some);
    }
    if could_extract_minus_sign(z) {
        return angerj(&(-ex(nu)).get()?, &(-ex(z)).get()?).map(Some);
    }
    Ok(None)
}

/// `WeberE.eval`.
fn eval_weber(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(nu, Predicate::zero) {
        return (-ex(struveh(nu, z))).get().map(Some);
    }
    if *nu == Basic::one() {
        return (ex(2) / pi() - struveh(nu, z)).get().map(Some);
    }
    if is_true(z, Predicate::zero) && is_false(nu, Predicate::zero) {
        return ((ex(1) - cos_of(pi() * nu)) / (pi() * nu)).get().map(Some);
    }
    if could_extract_minus_sign(z) {
        return (-call(Function::WeberE, vec![-ex(nu), -ex(z)])).get().map(Some);
    }
    Ok(None)
}

/// The derivative in the argument (`fdiff(2)`).
pub(crate) fn fdiff(f: Function, e: &Basic) -> R {
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    let lowered: E = call(f, vec![ex(nu) - 1, ex(z)]);
    if matches!(f, Function::AngerJ | Function::WeberE) {
        return ((lowered - call(f, vec![ex(nu) + 1, ex(z)])) / 2).get();
    }
    (lowered - ex(nu) / z * e).get()
}

/// The form whose series is that of the function at a zero of the argument.
pub(crate) fn series_form(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    if matches!(f, Function::AngerJ | Function::WeberE) {
        let (first, second) = anger_weber_hyper_form(nu, z, f == Function::WeberE)?;
        return (ex(first) + second).get().map(Some);
    }
    struve_hyper_form(nu, z, f == Function::StruveL).map(Some)
}

/// `struveh(nu, z)`, the Struve function, evaluated.
pub fn struveh(nu: &Basic, z: &Basic) -> R {
    mb_function(Function::StruveH, &[nu.clone(), z.clone()])
}

/// `struvel(nu, z)`, the modified Struve function, evaluated.
pub fn struvel(nu: &Basic, z: &Basic) -> R {
    mb_function(Function::StruveL, &[nu.clone(), z.clone()])
}

/// `angerj(nu, z)`, the Anger function, evaluated.
pub fn angerj(nu: &Basic, z: &Basic) -> R {
    mb_function(Function::AngerJ, &[nu.clone(), z.clone()])
}

/// `webere(nu, z)`, the Weber function, evaluated.
pub fn webere(nu: &Basic, z: &Basic) -> R {
    mb_function(Function::WeberE, &[nu.clone(), z.clone()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rules_of_the_docstring() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        let nu: Basic = crate::core::symbol::Symbol::new("nu", &[]).0;
        assert_eq!(struveh(&nu, &Basic::zero()).unwrap().to_string(), "struveh(nu, 0)");
        assert_eq!(angerj(&Basic::int(2), &z).unwrap().to_string(), "besselj(2, z)");
        assert_eq!(webere(&Basic::zero(), &z).unwrap().to_string(), "-struveh(0, z)");
        assert_eq!(struveh(&q(-1, 2), &z).unwrap().to_string(), "besselj(1/2, z)");
        assert_eq!(
            struvel(&q(1, 2), &z).unwrap().to_string(),
            "sqrt(2)*cosh(z)/(sqrt(pi)*sqrt(z)) - sqrt(2)/(sqrt(pi)*sqrt(z))"
        );
        assert_eq!(
            crate::core::function::derivative(&struveh(&nu, &z).unwrap(), &z)
                .unwrap()
                .to_string(),
            "-nu*struveh(nu, z)/z + struveh(nu - 1, z)"
        );
    }
}
