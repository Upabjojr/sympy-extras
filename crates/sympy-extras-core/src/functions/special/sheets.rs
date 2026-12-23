//! The numerical values of the functions with a branch point at 0 at a polar
//! argument (the `_numeric_node` and `_on_sheet` methods of
//! `sympy_extras/functions/elementary/exponential.py` and
//! `sympy_extras/functions/special/{bessel,error_functions,gamma_functions}.py`):
//! `log(-2*exp_polar(I*pi))` is `log(2) + 2*pi*I`, on the sheet 1 of the
//! logarithm, and not the value at 2.

use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, numeric_value, parts, real_int, Complex, Real};
use crate::functions::elementary::polar::polar_sheet;
use crate::numbers::Int;

use super::bessel::{bessel_value, sin_cos_pi};
use super::error_functions::integral_value;
use super::gamma_functions::incomplete_value;
use super::gamma_numeric::gamma;

fn number(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

/// The integer of a value, `None` for another number.
fn as_integer(z: &Complex) -> Option<i64> {
    let (re, im) = parts(z);
    if im != Real::ZERO || re.clone() != re.floor() {
        return None;
    }
    i64::try_from(&re.to_int().value()).ok()
}

/// `2*pi*I*n`.
fn turns(n: i64, wp: usize) -> Complex {
    complex(real_int(&Int::ZERO, wp), Real::pi(wp) * real_int(&Int::from(2 * n), wp))
}

/// `1/gamma(z)`, 0 at the poles.
fn reciprocal_gamma(z: &Complex, wp: usize) -> Option<Complex> {
    if as_integer(z).is_some_and(|k| k <= 0) {
        return Some(number(0, wp));
    }
    Some(&number(1, wp) / &gamma(z, wp)?)
}

fn sign_of_power(k: i64) -> i64 {
    if k % 2 == 0 {
        1
    } else {
        -1
    }
}

/// `z**k` for an integer `k`.
fn integer_power(z: &Complex, k: i64, wp: usize) -> Complex {
    if k == 0 {
        return number(1, wp);
    }
    let size: Complex = z.powi(Int::from(k.unsigned_abs()));
    if k < 0 {
        &number(1, wp) / &size
    } else {
        size
    }
}

/// `exp(2*pi*I*n*nu)`.
fn turned(nu: &Complex, n: i64, wp: usize) -> Complex {
    (&turns(n, wp) * nu).exp()
}

/// `sin(2*pi*n*nu)/sin(pi*nu)`, and its limit at an integer order.
fn sine_ratio(nu: &Complex, n: i64, wp: usize) -> Option<Complex> {
    if let Some(k) = as_integer(nu) {
        return Some(number(2 * n * sign_of_power(k), wp));
    }
    let (above, _) = sin_cos_pi(&(&number(2 * n, wp) * nu), wp)?;
    let (below, _) = sin_cos_pi(nu, wp)?;
    Some(&above / &below)
}

/// `bessely(nu, w*exp_polar(2*pi*I*n))` (DLMF 10.11.2).
fn bessel_y_on_sheet(nu: &Complex, w: &Complex, n: i64, wp: usize) -> Option<Complex> {
    let at = |f: Function| bessel_value(f, &[nu.clone(), w.clone()], wp);
    let (_, cosine) = sin_cos_pi(nu, wp)?;
    let two_i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::from(2), wp));
    let jump: Complex = &(&(&two_i * &cosine) * &sine_ratio(nu, n, wp)?) * &at(Function::BesselJ)?;
    Some(&(&at(Function::BesselY)? * &turned(nu, -n, wp)) + &jump)
}

/// `yn(nu, w*exp_polar(2*pi*I*n))`: `bessely` of the order `nu + 1/2` there
/// times `sqrt(pi/2)/sqrt(z)`, whose root changes its sign with every turn
/// (`_spherical_y_on_sheet`).
fn spherical_y_on_sheet(nu: &Complex, w: &Complex, n: i64, wp: usize) -> Option<Complex> {
    let order: Complex = nu + &(&number(1, wp) / &number(2, wp));
    let y: Complex = bessel_y_on_sheet(&order, w, n, wp)?;
    let half_pi: Real = Real::pi(wp) / real_int(&Int::from(2), wp);
    let root: Complex = (&(&complex_real(half_pi, wp).ln() - &w.ln()) / &number(2, wp)).exp();
    Some(&(&number(sign_of_power(n), wp) * &root) * &y)
}

/// The value of the node `e` whose last argument is written with polar
/// factors, on the sheet of the Riemann surface of the logarithm where it is;
/// `None` for another argument or a function without a rule.
pub fn sheet_value(e: &Basic, prec: usize) -> Option<Complex> {
    let Head::Function(f) = e.head() else { return None };
    let f: Function = *f;
    let known: bool = matches!(
        f,
        Function::Log
            | Function::BesselJ
            | Function::BesselY
            | Function::BesselI
            | Function::BesselK
            | Function::Hankel1
            | Function::Hankel2
            | Function::SphericalJ
            | Function::SphericalY
            | Function::SphericalHankel1
            | Function::SphericalHankel2
            | Function::Expint
            | Function::Ei
            | Function::Ci
            | Function::Chi
            | Function::LowerGamma
            | Function::UpperGamma
    );
    if !known {
        return None;
    }
    let args: &[Basic] = e.args();
    let wp: usize = prec + 40;
    let (w, n) = polar_sheet(args.last()?, wp)?;
    let order = || numeric_value(&args[0], wp);
    match f {
        Function::Log => Some(&w.ln() + &turns(n, wp)),
        Function::Ei => {
            let value: Complex = integral_value(f, std::slice::from_ref(&w), wp)?;
            let (re, im) = parts(&w);
            let on_cut: bool = im == Real::ZERO && re < Real::ZERO;
            let half_turns: Real = real_int(&Int::from(2 * n + i64::from(on_cut)), wp);
            Some(&value + &complex(real_int(&Int::ZERO, wp), Real::pi(wp) * half_turns))
        }
        Function::Ci | Function::Chi => Some(&integral_value(f, std::slice::from_ref(&w), wp)? + &turns(n, wp)),
        Function::Expint => {
            let nu: Complex = order()?;
            let value: Complex = integral_value(f, &[nu.clone(), w.clone()], wp)?;
            if n == 0 {
                return Some(value);
            }
            // DLMF 8.19.17, 8.19.18
            if let Some(k) = as_integer(&nu) {
                let jump: Complex = &(&turns(n, wp) * &integer_power(&-&w, k - 1, wp)) * &reciprocal_gamma(&nu, wp)?;
                return Some(&value - &jump);
            }
            let one: Complex = number(1, wp);
            let less: Complex = &nu - &one;
            let factor: Complex = &(&turns(n, wp) * &nu).exp() - &one;
            let power: Complex = (&less * &w.ln()).exp();
            Some(&value + &(&(&factor * &power) * &gamma(&-&less, wp)?))
        }
        Function::LowerGamma | Function::UpperGamma => {
            let a: Complex = order()?;
            let value: Complex = incomplete_value(f, &[a.clone(), w], wp)?;
            let integer: Option<i64> = as_integer(&a);
            if n == 0 || (f == Function::LowerGamma && integer.is_some()) {
                return Some(value);
            }
            let one: Complex = number(1, wp);
            let turn: Complex = (&turns(n, wp) * &a).exp();
            if f == Function::LowerGamma {
                return Some(&value * &turn);
            }
            if let Some(k) = integer {
                let jump: Complex =
                    &(&turns(n, wp) * &number(sign_of_power(k), wp)) * &reciprocal_gamma(&(&one - &a), wp)?;
                return Some(&value - &jump);
            }
            Some(&(&value * &turn) - &(&gamma(&a, wp)? * &(&turn - &one)))
        }
        _ => {
            let nu: Complex = order()?;
            let at = |f: Function| bessel_value(f, &[nu.clone(), w.clone()], wp);
            if n == 0 {
                return at(f);
            }
            // DLMF 10.11.1, 10.34.1, 10.11.2, 10.34.2
            match f {
                Function::BesselJ | Function::BesselI | Function::SphericalJ => Some(&at(f)? * &turned(&nu, n, wp)),
                Function::BesselY => bessel_y_on_sheet(&nu, &w, n, wp),
                Function::BesselK => {
                    let pi_i: Complex = complex(real_int(&Int::ZERO, wp), Real::pi(wp));
                    let jump: Complex = &(&pi_i * &sine_ratio(&nu, n, wp)?) * &at(Function::BesselI)?;
                    Some(&(&at(f)? * &turned(&nu, -n, wp)) - &jump)
                }
                Function::SphericalY => spherical_y_on_sheet(&nu, &w, n, wp),
                Function::SphericalHankel1 | Function::SphericalHankel2 => {
                    let j: Complex = &at(Function::SphericalJ)? * &turned(&nu, n, wp);
                    let sign: i64 = if f == Function::SphericalHankel1 { 1 } else { -1 };
                    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::from(sign), wp));
                    Some(&j + &(&i * &spherical_y_on_sheet(&nu, &w, n, wp)?))
                }
                _ => None,
            }
        }
    }
}
