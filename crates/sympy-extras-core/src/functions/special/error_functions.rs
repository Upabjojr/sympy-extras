//! Port of the error functions of
//! `sympy_extras/functions/special/error_functions.py`: `erf`, `erfc`,
//! `erfi`, `erfinv`, `erfcinv`, `erf2` and `erf2inv` as function heads:
//! evaluation, derivatives, conjugates, real and imaginary parts, facts and
//! values (the Taylor series of `erf` with the bits its cancellation takes,
//! Newton's method for `erfinv`). The exponential, trigonometric and
//! logarithmic integrals and the Fresnel integrals follow.

use crate::core::add::{add, sub};
use crate::core::assumptions::{facts_of, FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, parts, real_int, Complex, Real};
use crate::core::expr::{extract_multiplicatively, is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::logic::truth;
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::functions::elementary::exponential::exp;
use crate::numbers::Int;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}

fn minus(e: &Basic) -> PolyResult<Basic> {
    mul(&[Basic::negative_one(), e.clone()])
}

fn is_infinity(e: Option<&Basic>) -> bool {
    e.is_some_and(|e| matches!(e.head(), Head::Infinity | Head::NegativeInfinity))
}

fn is_f(e: &Basic, f: Function) -> bool {
    matches!(e.head(), Head::Function(g) if *g == f)
}

fn sqrt_pi() -> PolyResult<Basic> {
    pow(&Basic::pi(), &Basic::half())
}

fn erf_eval(a: &Basic) -> PolyResult<Basic> {
    match a.head() {
        Head::NaN => return Ok(Basic::nan()),
        Head::Infinity => return Ok(Basic::one()),
        Head::NegativeInfinity => return Ok(Basic::negative_one()),
        _ => {}
    }
    if is_true(a, Predicate::zero) {
        return Ok(Basic::zero());
    }
    if is_f(a, Function::Erfinv) {
        return Ok(a.args()[0].clone());
    }
    if is_f(a, Function::Erfcinv) {
        return sub(&Basic::one(), &a.args()[0]);
    }
    if is_infinity(extract_multiplicatively(a, &Basic::imaginary_unit())?.as_ref()) {
        return Ok(a.clone());
    }
    if could_extract_minus_sign(a) {
        return minus(&erf(&minus(a)?)?);
    }
    Ok(node(Function::Erf, vec![a.clone()]))
}

fn erfc_eval(a: &Basic) -> PolyResult<Basic> {
    match a.head() {
        Head::NaN => return Ok(Basic::nan()),
        Head::Infinity => return Ok(Basic::zero()),
        _ => {}
    }
    if is_true(a, Predicate::zero) {
        return Ok(Basic::one());
    }
    if is_f(a, Function::Erfinv) {
        return sub(&Basic::one(), &a.args()[0]);
    }
    if is_f(a, Function::Erfcinv) {
        return Ok(a.args()[0].clone());
    }
    if is_infinity(extract_multiplicatively(a, &Basic::imaginary_unit())?.as_ref()) {
        return minus(a);
    }
    if could_extract_minus_sign(a) {
        return sub(&int(2), &erfc(&minus(a)?)?);
    }
    Ok(node(Function::Erfc, vec![a.clone()]))
}

fn erfi_eval(z: &Basic) -> PolyResult<Basic> {
    if matches!(z.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if is_true(z, Predicate::zero) {
        return Ok(Basic::zero());
    }
    if matches!(z.head(), Head::Infinity) {
        return Ok(Basic::oo());
    }
    if could_extract_minus_sign(z) {
        return minus(&erfi(&minus(z)?)?);
    }
    let i: Basic = Basic::imaginary_unit();
    if let Some(rotated) = extract_multiplicatively(z, &i)? {
        if matches!(rotated.head(), Head::Infinity) {
            return Ok(i);
        }
        if is_f(&rotated, Function::Erfinv) {
            return mul(&[i, rotated.args()[0].clone()]);
        }
        if is_f(&rotated, Function::Erfcinv) {
            return mul(&[i, sub(&Basic::one(), &rotated.args()[0])?]);
        }
    }
    Ok(node(Function::Erfi, vec![z.clone()]))
}

fn erfinv_eval(z: &Basic) -> PolyResult<Basic> {
    if matches!(z.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if *z == Basic::negative_one() {
        return Ok(Basic::negative_oo());
    }
    if is_true(z, Predicate::zero) {
        return Ok(Basic::zero());
    }
    if *z == Basic::one() {
        return Ok(Basic::oo());
    }
    if is_f(z, Function::Erf) && is_true(&z.args()[0], Predicate::extended_real) {
        return Ok(z.args()[0].clone());
    }
    if let Some(negated) = extract_multiplicatively(z, &Basic::negative_one())? {
        if is_f(&negated, Function::Erf) && is_true(&negated.args()[0], Predicate::extended_real) {
            return minus(&negated.args()[0]);
        }
    }
    Ok(node(Function::Erfinv, vec![z.clone()]))
}

fn erfcinv_eval(z: &Basic) -> PolyResult<Basic> {
    if matches!(z.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if is_true(z, Predicate::zero) {
        return Ok(Basic::oo());
    }
    if *z == Basic::one() {
        return Ok(Basic::zero());
    }
    if *z == int(2) {
        return Ok(Basic::negative_oo());
    }
    Ok(node(Function::Erfcinv, vec![z.clone()]))
}

fn erf2_eval(x: &Basic, y: &Basic) -> PolyResult<Basic> {
    if matches!(x.head(), Head::NaN) || matches!(y.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if x == y {
        return Ok(Basic::zero());
    }
    let special = |e: &Basic| {
        matches!(e.head(), Head::Infinity | Head::NegativeInfinity) || (e.as_rational().is_some_and(|v| v.is_zero()))
    };
    let difference = || -> PolyResult<Basic> { sub(&erf(y)?, &erf(x)?) };
    if special(x) || special(y) {
        return difference();
    }
    if is_f(y, Function::Erf2inv) && y.args()[0] == *x {
        return Ok(y.args()[1].clone());
    }
    let real_infinite = |e: &Basic| is_true(e, Predicate::extended_real) && is_true(e, Predicate::infinite);
    if is_true(x, Predicate::zero) || is_true(y, Predicate::zero) || real_infinite(x) || real_infinite(y) {
        return difference();
    }
    let (sign_x, sign_y) = (could_extract_minus_sign(x), could_extract_minus_sign(y));
    if sign_x && sign_y {
        return minus(&erf2(&minus(x)?, &minus(y)?)?);
    }
    if sign_x || sign_y {
        return difference();
    }
    Ok(node(Function::Erf2, vec![x.clone(), y.clone()]))
}

fn erf2inv_eval(x: &Basic, y: &Basic) -> PolyResult<Basic> {
    if matches!(x.head(), Head::NaN) || matches!(y.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    let zero = |e: &Basic| is_true(e, Predicate::zero);
    if zero(x) && zero(y) {
        return Ok(Basic::zero());
    }
    if zero(x) && *y == Basic::one() {
        return Ok(Basic::oo());
    }
    if *x == Basic::one() && zero(y) {
        return Ok(Basic::one());
    }
    if zero(x) {
        return erfinv(y);
    }
    if matches!(x.head(), Head::Infinity) {
        return erfcinv(&minus(y)?);
    }
    if zero(y) {
        return Ok(x.clone());
    }
    // no value at y = oo: erf(w) - erf(x) is bounded (SymPy returns erfinv(x))
    Ok(node(Function::Erf2inv, vec![x.clone(), y.clone()]))
}

/// The heads of the module.
pub fn is_error_function(f: Function) -> bool {
    matches!(
        f,
        Function::Erf
            | Function::Erfc
            | Function::Erfi
            | Function::Erfinv
            | Function::Erfcinv
            | Function::Erf2
            | Function::Erf2inv
    )
}

/// The evaluating function of the heads of the module.
pub fn error_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(error_function_rules(f, args)?)
}

/// The rules of [`error_function`] (`eval`).
fn error_function_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if let Some(over) = crate::functions::elementary::bounds::over_bounds(f, args)? {
        return Ok(over);
    }
    match f {
        Function::Erf => erf_eval(&args[0]),
        Function::Erfc => erfc_eval(&args[0]),
        Function::Erfi => erfi_eval(&args[0]),
        Function::Erfinv => erfinv_eval(&args[0]),
        Function::Erfcinv => erfcinv_eval(&args[0]),
        Function::Erf2 => erf2_eval(&args[0], &args[1]),
        _ => erf2inv_eval(&args[0], &args[1]),
    }
}

pub fn erf(x: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erf, std::slice::from_ref(x))
}
pub fn erfc(x: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erfc, std::slice::from_ref(x))
}
pub fn erfi(x: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erfi, std::slice::from_ref(x))
}
pub fn erfinv(x: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erfinv, std::slice::from_ref(x))
}
pub fn erfcinv(x: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erfcinv, std::slice::from_ref(x))
}
pub fn erf2(x: &Basic, y: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erf2, &[x.clone(), y.clone()])
}
pub fn erf2inv(x: &Basic, y: &Basic) -> PolyResult<Basic> {
    error_function(Function::Erf2inv, &[x.clone(), y.clone()])
}

fn gaussian(x: &Basic, sign: i64) -> PolyResult<Basic> {
    // sign*2*exp(-x**2)/sqrt(pi) style factors
    let e: Basic = exp(&mul(&[int(if sign == 0 { 1 } else { -1 }), pow(x, &int(2))?])?)?;
    Ok(e)
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn error_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    let x: &Basic = &args[0];
    let half: Basic = Basic::half();
    match f {
        Function::Erf => div(&mul(&[int(2), gaussian(x, 1)?])?, &sqrt_pi()?),
        Function::Erfc => div(&mul(&[int(-2), gaussian(x, 1)?])?, &sqrt_pi()?),
        Function::Erfi => div(&mul(&[int(2), gaussian(x, 0)?])?, &sqrt_pi()?),
        Function::Erfinv => mul(&[sqrt_pi()?, exp(&pow(&erfinv(x)?, &int(2))?)?, half]),
        Function::Erfcinv => mul(&[
            Basic::negative_one(),
            sqrt_pi()?,
            exp(&pow(&erfcinv(x)?, &int(2))?)?,
            half,
        ]),
        Function::Erf2 => {
            if argindex == 1 {
                div(&mul(&[int(-2), gaussian(&args[0], 1)?])?, &sqrt_pi()?)
            } else {
                div(&mul(&[int(2), gaussian(&args[1], 1)?])?, &sqrt_pi()?)
            }
        }
        _ => {
            let (x, y) = (&args[0], &args[1]);
            let w: Basic = erf2inv(x, y)?;
            if argindex == 1 {
                exp(&sub(&pow(&w, &int(2))?, &pow(x, &int(2))?)?)
            } else {
                mul(&[sqrt_pi()?, half, exp(&pow(&w, &int(2))?)?])
            }
        }
    }
}

/// The conjugate (`_eval_conjugate`); `None` for the default rule.
pub fn error_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    match f {
        Function::Erf | Function::Erfc | Function::Erfi => Ok(Some(error_function(f, &[conjugate(&e.args()[0])?])?)),
        Function::Erf2 => Ok(Some(erf2(&conjugate(&e.args()[0])?, &conjugate(&e.args()[1])?)?)),
        _ => default_conjugate(e),
    }
}

/// The real and imaginary parts of `erf`, `erfc`, `erfi`
/// (`real_to_real_as_real_imag`); `None` for the other heads.
pub fn error_real_imag(f: Function, e: &Basic, deep: bool) -> PolyResult<Option<Option<(Basic, Basic)>>> {
    if !matches!(f, Function::Erf | Function::Erfc | Function::Erfi) {
        return Ok(None);
    }
    let a: &Basic = &e.args()[0];
    if is_true(a, Predicate::extended_real) {
        return Ok(Some(Some((e.clone(), Basic::zero()))));
    }
    let source: Basic = if deep {
        crate::core::function::expand_method(a)?
    } else {
        a.clone()
    };
    let Some((x, y)) = crate::functions::elementary::complexes::as_real_imag(&source, deep, None)? else {
        return Ok(Some(None));
    };
    let i: Basic = Basic::imaginary_unit();
    let plus: Basic = error_function(f, &[add(&[x.clone(), mul(&[i.clone(), y.clone()])?])?])?;
    let minus_: Basic = error_function(f, &[sub(&x, &mul(&[i.clone(), y])?)?])?;
    Ok(Some(Some((
        div(&add(&[plus.clone(), minus_.clone()])?, &int(2))?,
        div(&sub(&plus, &minus_)?, &mul(&[int(2), i])?)?,
    ))))
}

/// The facts (`_eval_facts`).
pub fn error_facts(f: Function, args: &[Basic]) -> FactList {
    use Predicate as P;
    let mut facts: FactList = FactList::new();
    facts.set(P::commutative, true);
    let a = facts_of(&args[0]);
    let get = |p: P| a.get(&p).copied();
    match f {
        Function::Erf => {
            if get(P::finite) == Some(true) || get(P::extended_real) == Some(true) {
                facts.set(P::finite, true);
            }
            if get(P::extended_real) == Some(true) {
                facts.set(P::real, true);
                for (name, source) in [
                    (P::zero, P::zero),
                    (P::positive, P::extended_positive),
                    (P::negative, P::extended_negative),
                ] {
                    if let Some(v) = get(source) {
                        facts.set(name, v);
                    }
                }
            }
        }
        Function::Erfc => {
            if get(P::extended_real) == Some(true) {
                facts.set(P::real, true);
            } else if get(P::imaginary) == Some(true) {
                facts.set(P::real, false);
            }
            if get(P::real) == Some(true) {
                // (not SymPy's: erfc is positive on the real line, between 0 and 2; erfc(10**400) > 0 needed its value,
                // sympy/sympy#32168 EC21)
                facts.set(P::positive, true);
            }
        }
        Function::Erfi => {
            if get(P::extended_real) == Some(true) {
                facts.set(P::extended_real, true);
            }
            // (no False for an argument which may not be real: 1.8809... - 1.4506...*I is a zero)
            if get(P::zero) == Some(true) {
                facts.set(P::zero, true);
            } else if get(P::zero) == Some(false) && get(P::extended_real) == Some(true) {
                facts.set(P::zero, false);
            }
        }
        Function::Erfinv => {
            if let Some(v) = get(P::zero) {
                facts.set(P::zero, v);
            }
        }
        Function::Erfcinv => {
            if let Some(v) = sub(&args[0], &Basic::one()).ok().and_then(|d| is(&d, P::zero)) {
                facts.set(P::zero, v);
            }
        }
        Function::Erf2 => {
            let (x, y) = (&args[0], &args[1]);
            if is_true(x, P::extended_real) && is_true(y, P::extended_real) {
                facts.set(P::extended_real, true);
            }
            if let Ok(equal) = crate::core::relational::eq(x, y) {
                match truth(&equal) {
                    Some(true) => facts.set(P::zero, true),
                    Some(false) => facts.set(P::zero, false),
                    None => {}
                }
            }
        }
        _ => {
            if is_true(&args[0], P::zero) && is_true(&args[1], P::zero) {
                facts.set(P::zero, true);
            }
        }
    }
    facts
}

fn modulus(z: &Complex) -> f64 {
    let (a, b) = parts(z);
    (a.to_f64().value().powi(2) + b.to_f64().value().powi(2)).sqrt()
}

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

fn finish(value: &Complex, prec: usize, real: bool) -> Complex {
    let (re, im) = parts(value);
    let im: Real = if real {
        real_int(&Int::ZERO, prec)
    } else {
        im.with_precision(prec).value()
    };
    complex(re.with_precision(prec).value(), im)
}

/// `erf(z)` by its Taylor series, at `wp` bits plus those the series
/// cancels (`|z|**2/log(2)`).
fn erf_series(z: &Complex, wp: usize) -> Option<Complex> {
    let size: f64 = modulus(z);
    if size > 60.0 {
        return None;
    }
    let wp: usize = wp + (size * size * 1.443) as usize + 20;
    let (re, im) = parts(z);
    let z: Complex = complex(re.with_precision(wp).value(), im.with_precision(wp).value());
    let z2: Complex = &z * &z;
    // sum (-1)**n z**(2n+1)/(n!(2n+1))
    let mut power: Complex = z.clone();
    let mut total: Complex = z.clone();
    let mut n: i64 = 1;
    loop {
        power = &(-&(&power * &z2)) / &c_int(n, wp);
        let term: Complex = &power / &c_int(2 * n + 1, wp);
        total = &total + &term;
        // (not as a float: the terms below 2**(-1074) were taken for zeros, and erf(11*sqrt(11)) at 4000 bits had
        // 163 digits)
        let size: f64 = crate::integrals::quadrature::log2_size(&parts(&term));
        if size == f64::NEG_INFINITY || (n > 2 && size < -((wp + 10) as f64)) || n > 200_000 {
            break;
        }
        n += 1;
    }
    let pi: Real = Real::pi(wp);
    let factor: Real = real_int(&Int::from(2u8), wp) / pi.sqrt();
    Some(&total * &complex_real(factor, wp))
}

/// The inverse of `erf` on `(-1, 1)` by Newton's method.
fn erfinv_real(x: &Real, prec: usize) -> Option<Real> {
    let xf: f64 = x.to_f64().value();
    if xf.abs() >= 1.0 {
        return None;
    }
    // Giles' approximation as the start
    let w: f64 = -((1.0 - xf) * (1.0 + xf)).ln();
    let mut y: f64 = if w < 5.0 {
        let w = w - 2.5;
        let mut p = 2.81022636e-08;
        for c in [
            3.43273939e-07,
            -3.5233877e-06,
            -4.39150654e-06,
            0.00021858087,
            -0.00125372503,
            -0.00417768164,
            0.246640727,
            1.50140941,
        ] {
            p = c + p * w;
        }
        p * xf
    } else {
        let w = w.sqrt() - 3.0;
        let mut p = -0.000200214257;
        for c in [
            0.000100950558,
            0.00134934322,
            -0.00367342844,
            0.00573950773,
            -0.0076224613,
            0.00943887047,
            1.00167406,
            2.83297682,
        ] {
            p = c + p * w;
        }
        p * xf
    };
    if !y.is_finite() {
        y = 0.0;
    }
    let wp: usize = prec + 40;
    let mut current: Real = Real::try_from(y).ok()?.with_precision(wp).value();
    let target: Complex = complex_real(x.clone().with_precision(wp).value(), wp);
    let pi_root: Real = Real::pi(wp).sqrt();
    for _ in 0..200 {
        let value: Complex = erf_series(&complex_real(current.clone(), wp), wp)?;
        let residual: Real = parts(&(&value - &target)).0;
        let slope: Real =
            (real_int(&Int::from(2u8), wp) / pi_root.clone()) * (-(current.clone() * current.clone())).exp();
        let step: Real = residual / slope;
        current -= step.clone();
        let s: f64 = step.to_f64().value().abs();
        if s == 0.0 || s.log2() < -((wp - 10) as f64) {
            break;
        }
    }
    Some(current.with_precision(prec).value())
}

/// `a/b` as a float.
fn ratio(a: u64, b: u64, wp: usize) -> Real {
    crate::core::evalf::real_rat(&crate::numbers::rat(a as i64, b as i64), wp)
}

/// The solution `w >= 0` of `erfc(w) = y` for `0 < y <= 1`: Newton's steps
/// from the asymptotic value, on the logarithms (`_erfc_inverse`).
fn erfc_inverse(y: &Real, prec: usize) -> Option<Real> {
    let wp: usize = prec + 40;
    let y: Real = y.clone().with_precision(wp).value();
    if y > ratio(1, 16, wp) {
        return erfinv_real(&(real_int(&Int::ONE, wp) - y), prec);
    }
    let target: Real = y.ln();
    let root_pi: Real = Real::pi(wp).sqrt();
    let two: Real = real_int(&Int::from(2), wp);
    let mut w: Real = (-target.clone()).sqrt();
    w = (-target.clone() - (w * root_pi.clone()).ln()).sqrt();
    for _ in 0..100 {
        let value: Real = parts(&erfc_number(&complex_real(w.clone(), wp), wp)?).0;
        let value: Real = value.with_precision(wp).value();
        if value <= Real::ZERO {
            return None;
        }
        let slope: Real = root_pi.clone() * (w.clone() * w.clone()).exp() / two.clone();
        let step: Real = value.clone() * (value.ln() - target.clone()) * slope;
        w += step.clone();
        let size: f64 = crate::integrals::quadrature::log2_size(&(step, Real::ZERO));
        let scale: f64 = crate::integrals::quadrature::log2_size(&(w.clone(), Real::ZERO));
        if size <= scale + 10.0 - wp as f64 {
            break;
        }
    }
    Some(w.with_precision(prec).value())
}

/// `erfinv(z)` for `-1 < z < 1` (`_erf_inverse`).
fn erf_inverse(z: &Real, prec: usize) -> Option<Real> {
    let wp: usize = prec + 40;
    let bound: Real = ratio(15, 16, wp);
    if *z < bound && *z > -bound {
        return erfinv_real(z, prec);
    }
    let one: Real = real_int(&Int::ONE, wp.max(z.precision()));
    if *z > Real::ZERO {
        erfc_inverse(&(one - z.clone()), prec)
    } else {
        Some(-erfc_inverse(&(one + z.clone()), prec)?)
    }
}

/// The value of `erfinv(z)` or `erfcinv(z)` from the distance of `z` to the
/// end of the interval next to it, taken before the rounding: `erfinv(1 -
/// 10**(-20))`; `None` where neither distance is small (the evaluation at the
/// rounded argument) (`_inverse_next_to_an_end`).
pub fn inverse_next_to_an_end(e: &Basic, prec: usize) -> Option<Complex> {
    let one: Basic = Basic::one();
    let ends: [(PolyResult<Basic>, bool); 2] = match (e.head(), e.args()) {
        (Head::Function(Function::Erfinv), [z]) => [(add(&[z.clone(), one.clone()]), true), (sub(&one, z), false)],
        (Head::Function(Function::Erfcinv), [z]) => [(Ok(z.clone()), false), (sub(&int(2), z), true)],
        _ => return None,
    };
    for (distance, negative) in ends {
        let (re, im) = parts(&crate::core::evalf::numeric_value(&distance.ok()?, prec)?);
        if im != Real::ZERO {
            return None;
        }
        if re > Real::ZERO && re < ratio(1, 16, prec) {
            let w: Real = erfc_inverse(&re, prec + 10)?;
            return Some(complex_real(if negative { -w } else { w }, prec + 10));
        }
    }
    None
}

/// The largest binary exponent of an argument of the Fresnel integrals and of
/// `erfc` which is evaluated (with twice as many bits more than the precision)
/// (`_FRESNEL_EXPONENT_BITS`).
const LARGEST_SIZE: f64 = 32768.0;

// WAVE29: owned by base (functions/confirmed.rs)
/// Record for the evaluation that the value being computed has lost `bits`
/// bits with respect to the precision of its arguments, as a sum of two terms
/// `2**bits` times larger than it would: the arguments are evaluated again at
/// a precision raised by as many bits (`record_lost_bits`).
fn record_lost_bits(bits: i64, prec: usize) {
    if bits <= 0 {
        return;
    }
    let wp: usize = prec.max(53);
    let big: Complex = complex_real(real_int(&(Int::ONE << bits as usize), wp), wp);
    crate::core::evalf::record_cancellation(&[big.clone(), -big], &c_int(1, wp), wp);
}

/// `erfc(z) = exp(-z**2)/(z*sqrt(pi))*(1 - 1/(2*z**2) + ...)` of a large `z`
/// with `re(z) >= 0`, `None` where the series does not reach `wp` bits (the
/// bug: the Taylor series alone gave no value beyond 60, and the quadrature
/// of `erfc(2*t)` over `(0, oo)` none after seconds).
///
/// `exp(-z**2)` of a `z**2` with a large real part (`erfc(10**155)`,
/// sympy/sympy#32168 EC21) is below the exponents of dashu's floats, and has
/// no value here.
fn erfc_large(z: &Complex, wp: usize) -> Option<Complex> {
    use super::gamma_numeric::{upper_tail, LARGEST_EXPONENT};
    let size: f64 = modulus(z);
    // (not the logarithm of the modulus, which overflows beyond 2**511)
    let bits: f64 = crate::functions::special::hyper::log2_size(z);
    if size * size * 1.443 < wp as f64 || bits > LARGEST_SIZE {
        return None;
    }
    // (the bits of the phase and of the exponent)
    let wp: usize = wp + 20 + (2.0 * bits).max(0.0) as usize + 1;
    let z: Complex = raise(z, wp);
    let square: Complex = &z * &z;
    if parts(&square).0.to_f64().value().abs() > LARGEST_EXPONENT {
        return None;
    }
    let tail: Complex = upper_tail(&(&c_int(1, wp) / &c_int(2, wp)), &square, wp)?;
    let scale: Complex = &z * &complex_real(Real::pi(wp).sqrt(), wp);
    Some(&(&(-&square).exp() * &tail) / &scale)
}

/// `erf(z)`: the Taylor series, or `1 - erfc(z)` of a large argument.
fn erf_number(z: &Complex, wp: usize) -> Option<Complex> {
    let (re, im) = parts(z);
    if re < Real::ZERO {
        return Some(-&erf_number(&-z, wp)?);
    }
    let (a, b) = (re.to_f64().value(), im.to_f64().value());
    if (a - b) * (a + b) > super::gamma_numeric::LARGEST_EXPONENT {
        // (exp(-z**2) is nothing beside 1)
        return Some(c_int(1, wp));
    }
    let Some(rest) = erfc_large(z, wp) else {
        return erf_series(z, wp);
    };
    let (x, y) = parts(&(&c_int(1, wp) - &rest));
    // (erf of an imaginary argument is imaginary)
    Some(complex(if re == Real::ZERO { real_int(&Int::ZERO, wp) } else { x }, y))
}

/// `erfc(z)`, `1 - erf(z)`: `erf(z)` is 1 but for `exp(-z**2)` on the right,
/// the bits which the difference cancels beside the others.
fn erfc_number(z: &Complex, wp: usize) -> Option<Complex> {
    let positive: bool = parts(z).0 > Real::ZERO;
    if positive {
        if let Some(value) = erfc_large(z, wp) {
            return Some(value);
        }
    }
    let re: f64 = parts(z).0.to_f64().value().clamp(0.0, 60.0);
    let wide: usize = wp + (re * re * 1.443) as usize + 20;
    let erf: Complex = if positive {
        // (as an f64 the difference is 0 beyond 2**(-wp): the series at the wide precision)
        erf_series(z, wide)?
    } else {
        erf_number(z, wide)?
    };
    Some(&c_int(1, wide) - &erf)
}

/// The value (`numeric`).
pub fn error_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let wp: usize = prec + 20;
    let z: &Complex = &values[0];
    let real: bool = parts(z).1 == Real::ZERO;
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let value: Complex = match f {
        Function::Erf => erf_number(z, wp)?,
        Function::Erfc => erfc_number(z, wp)?,
        Function::Erfi => &(-&i) * &erf_number(&(&i * z), wp)?,
        Function::Erfinv | Function::Erfcinv => {
            let (re, im) = parts(z);
            if im != Real::ZERO {
                return None;
            }
            let one = || real_int(&Int::ONE, wp);
            let y: Real = if f == Function::Erfinv {
                if !(re > -one() && re < one()) {
                    return None;
                }
                erf_inverse(&re, prec)?
            } else {
                let two: Real = real_int(&Int::from(2), wp);
                if !(re > Real::ZERO && re < two) {
                    return None;
                }
                if re < one() {
                    erfc_inverse(&re, prec)?
                } else {
                    -erfc_inverse(&(two - re), prec)?
                }
            };
            return Some(complex(y, real_int(&Int::ZERO, prec)));
        }
        Function::Erf2 => {
            // erf(y) - erf(x) as a difference of complementary error functions on the side where both are near 1 or
            // -1 (erf2(55/2, 12), -1.4e-64, was 0.0: erf(12) and erf(55/2) are 1 to 64 digits); the bits which the
            // difference loses are recorded as a sum's, for evalf to raise the working precision (of the arguments
            // too)
            let (x, y): (&Complex, &Complex) = (z, &values[1]);
            let real2: bool = real && parts(y).1 == Real::ZERO;
            let (a, b): (Real, Real) = (parts(x).0, parts(y).0);
            let (first, second): (Complex, Complex) = if a >= Real::ZERO && b >= Real::ZERO {
                (erfc_number(x, wp)?, erfc_number(y, wp)?)
            } else if a <= Real::ZERO && b <= Real::ZERO {
                (erfc_number(&-y.clone(), wp)?, erfc_number(&-x.clone(), wp)?)
            } else {
                (erf_number(y, wp)?, erf_number(x, wp)?)
            };
            let difference: Complex = &first - &second;
            crate::core::evalf::record_cancellation(&[first, -second], &difference, prec);
            return Some(finish(&difference, prec, real2));
        }
        _ => return None,
    };
    Some(finish(&value, prec, real))
}

// ---------------------------------------------------------------------
// part 2: the exponential, trigonometric and logarithmic integrals and the
// Fresnel integrals (Python's rules take out no polar factors)

/// The heads of part 2.
pub fn is_integral_function(f: Function) -> bool {
    matches!(
        f,
        Function::Expint
            | Function::Ei
            | Function::Si
            | Function::Ci
            | Function::Shi
            | Function::Chi
            | Function::LogIntegral
            | Function::OffsetLogIntegral
            | Function::FresnelS
            | Function::FresnelC
    )
}

fn odd_integral(f: Function) -> bool {
    matches!(f, Function::Si | Function::Shi)
}

/// `TrigonometricIntegral.eval` (Si, Ci, Shi, Chi).
fn trigonometric_integral_eval(f: Function, z: &Basic) -> PolyResult<Basic> {
    let i: Basic = Basic::imaginary_unit();
    let pi: Basic = Basic::pi();
    let half: Basic = Basic::half();
    if is_true(z, Predicate::zero) {
        return Ok(match f {
            Function::Si | Function::Shi => Basic::zero(),
            _ => Basic::zoo(),
        });
    }
    if matches!(z.head(), Head::Infinity) {
        return match f {
            Function::Si => mul(&[pi, half]),
            Function::Ci => Ok(Basic::zero()),
            _ => Ok(Basic::oo()),
        };
    }
    if matches!(z.head(), Head::NegativeInfinity) {
        return match f {
            Function::Si => mul(&[Basic::negative_one(), pi, half]),
            Function::Ci => mul(&[i, pi]),
            Function::Shi => Ok(Basic::negative_oo()),
            _ => Ok(Basic::oo()),
        };
    }
    use crate::functions::elementary::polar::{extract_branch_factor, polar_lift};
    let odd: bool = odd_integral(f);
    // i_factor(z, sign) and minus_factor(z) of the class
    let i_factor = |nz: &Basic, sign: i64| -> PolyResult<Basic> {
        match f {
            Function::Si => mul(&[i.clone(), integral(Function::Shi, nz)?, int(sign)]),
            Function::Shi => mul(&[i.clone(), integral(Function::Si, nz)?, int(sign)]),
            Function::Ci => add(&[
                integral(Function::Chi, nz)?,
                mul(&[i.clone(), pi.clone(), half.clone(), int(sign)])?,
            ]),
            _ => add(&[
                integral(Function::Ci, nz)?,
                mul(&[i.clone(), pi.clone(), half.clone(), int(sign)])?,
            ]),
        }
    };
    let minus_factor = |nz: &Basic| -> PolyResult<Basic> {
        match f {
            Function::Si | Function::Shi => mul(&[Basic::negative_one(), integral(f, nz)?]),
            _ => add(&[integral(f, nz)?, mul(&[i.clone(), pi.clone()])?]),
        }
    };
    let mut nz = extract_multiplicatively(z, &polar_lift(&i)?)?;
    if nz.is_none() && odd {
        nz = extract_multiplicatively(z, &i)?;
    }
    if let Some(nz) = nz {
        return i_factor(&nz, 1);
    }
    if let Some(nz) = extract_multiplicatively(z, &polar_lift(&mul(&[Basic::negative_one(), i.clone()])?)?)? {
        return i_factor(&nz, -1);
    }
    let mut nz = extract_multiplicatively(z, &polar_lift(&Basic::negative_one())?)?;
    if nz.is_none() && odd {
        nz = extract_multiplicatively(z, &Basic::negative_one())?;
    }
    if let Some(nz) = nz {
        return minus_factor(&nz);
    }
    // the branch factor: 2*pi*I*n*trigfunc(0) + f(z)
    let (bz, n) = extract_branch_factor(z, false)?;
    if n == Basic::zero() && bz == *z {
        return Ok(node(f, vec![z.clone()]));
    }
    let jump: Basic = if odd {
        Basic::zero()
    } else {
        mul(&[int(2), pi.clone(), i.clone(), n])?
    };
    add(&[jump, integral(f, &bz)?])
}

fn integral(f: Function, z: &Basic) -> PolyResult<Basic> {
    integral_function(f, std::slice::from_ref(z))
}

fn fresnel_eval(f: Function, z: &Basic) -> PolyResult<Basic> {
    if matches!(z.head(), Head::Infinity) {
        return Ok(Basic::half());
    }
    if is_true(z, Predicate::zero) {
        return Ok(Basic::zero());
    }
    let sign: i64 = if f == Function::FresnelS { -1 } else { 1 };
    let mut prefactor: Basic = Basic::one();
    let mut argument: Basic = z.clone();
    let mut changed: bool = false;
    if let Some(negated) = extract_multiplicatively(&argument, &Basic::negative_one())? {
        prefactor = minus(&prefactor)?;
        argument = negated;
        changed = true;
    }
    if let Some(rotated) = extract_multiplicatively(&argument, &Basic::imaginary_unit())? {
        prefactor = mul(&[int(sign), Basic::imaginary_unit(), prefactor])?;
        argument = rotated;
        changed = true;
    }
    if changed {
        return mul(&[prefactor, integral(f, &argument)?]);
    }
    Ok(node(f, vec![z.clone()]))
}

fn part2_eval(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::Expint => {
            let nu: &Basic = &args[0];
            // (the order exp_polar(0) of a polarified expint(1, z): the
            // branch factor of z gave 0*zoo)
            let plain: Basic = crate::core::function::unpolarify(nu)?;
            if plain != *nu {
                return integral_function(f, &[plain, args[1].clone()]);
            }
            let integer: bool = nu.as_rational().is_some_and(|v| crate::numbers::denom(v) == Int::ONE);
            let half_integer: bool = !integer
                && nu
                    .as_rational()
                    .is_some_and(|v| crate::numbers::denom(v) == Int::from(2));
            let less: Basic = sub(nu, &Basic::one())?;
            if is_true(&args[1], Predicate::zero) && is_true(&less, Predicate::positive) {
                // the integral of t**(-nu) over (1, oo) (SymPy's value is nan at nu = 3/2)
                return div(&Basic::one(), &less);
            }
            if (integer && is_true(nu, Predicate::nonpositive)) || half_integer {
                use crate::core::function::{expand_mul, unpolarify};
                use crate::functions::special::gamma_functions::uppergamma;
                let z: &Basic = &args[1];
                let one: Basic = Basic::one();
                let product: Basic = mul(&[pow(z, &sub(nu, &one)?)?, uppergamma(&sub(&one, nu)?, z)?])?;
                return unpolarify(&expand_mul(&product, true)?);
            }
            // the branch factor (C/f lowergamma)
            let (z, n) = crate::functions::elementary::polar::extract_branch_factor(&args[1], false)?;
            if n == Basic::zero() {
                return Ok(node(f, args.to_vec()));
            }
            let one: Basic = Basic::one();
            let expint = |a: &Basic, b: &Basic| integral_function(Function::Expint, &[a.clone(), b.clone()]);
            if is_true(nu, Predicate::integer) {
                if crate::core::relational::gt(nu, &Basic::zero())? != crate::core::logic::true_() {
                    return Ok(node(f, args.to_vec()));
                }
                let nu1: Basic = sub(nu, &one)?;
                let power: Basic = div(
                    &pow(&crate::core::function::unpolarify(&z)?, &nu1)?,
                    &crate::functions::combinatorial::factorials::factorial(&nu1)?,
                )?;
                let term: Basic = mul(&[
                    int(2),
                    Basic::pi(),
                    Basic::imaginary_unit(),
                    n,
                    pow(&Basic::negative_one(), &nu1)?,
                    power,
                ])?;
                return sub(&expint(nu, &z)?, &term);
            }
            let phase: Basic = sub(
                &crate::functions::elementary::exponential::exp(&mul(&[
                    int(2),
                    Basic::imaginary_unit(),
                    Basic::pi(),
                    nu.clone(),
                    n,
                ])?)?,
                &one,
            )?;
            let gamma_part: Basic = crate::functions::special::gamma_functions::gamma(&sub(&one, nu)?)?;
            add(&[mul(&[phase, pow(&z, &sub(nu, &one)?)?, gamma_part])?, expint(nu, &z)?])
        }
        Function::Ei => {
            let z: &Basic = &args[0];
            if is_true(z, Predicate::zero) {
                return Ok(Basic::negative_oo());
            }
            match z.head() {
                Head::Infinity => Ok(Basic::oo()),
                Head::NegativeInfinity => Ok(Basic::zero()),
                _ => {
                    let (nz, n) = crate::functions::elementary::polar::extract_branch_factor(z, false)?;
                    if n != Basic::zero() {
                        return add(&[
                            integral(Function::Ei, &nz)?,
                            mul(&[int(2), Basic::imaginary_unit(), Basic::pi(), n])?,
                        ]);
                    }
                    Ok(node(f, args.to_vec()))
                }
            }
        }
        Function::Si | Function::Ci | Function::Shi | Function::Chi => trigonometric_integral_eval(f, &args[0]),
        Function::LogIntegral => {
            let z: &Basic = &args[0];
            if is_true(z, Predicate::zero) {
                return Ok(Basic::zero());
            }
            if *z == Basic::one() {
                return Ok(Basic::negative_oo());
            }
            if matches!(z.head(), Head::Infinity) {
                return Ok(Basic::oo());
            }
            Ok(node(f, args.to_vec()))
        }
        Function::OffsetLogIntegral => {
            let z: &Basic = &args[0];
            if matches!(z.head(), Head::Infinity) {
                return Ok(Basic::oo());
            }
            if *z == int(2) {
                return Ok(Basic::zero());
            }
            if *z == Basic::one() {
                return Ok(Basic::negative_oo()); // (not SymPy's: no value)
            }
            Ok(node(f, args.to_vec()))
        }
        _ => fresnel_eval(f, &args[0]),
    }
}

/// `Li(z) = li(z) - li(2)` where `z` tends to 1 at `x = 0`; `None` elsewhere
/// and for the other functions (`_regular_form`).
pub fn integral_regular_form(f: Function, e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let z: &Basic = &e.args()[0];
    if f != Function::OffsetLogIntegral || !z.has(x) || crate::core::subs::subs(z, x, &Basic::zero())? != Basic::one() {
        return Ok(None);
    }
    let li = |z: &Basic| integral_function(Function::LogIntegral, std::slice::from_ref(z));
    Ok(Some(crate::core::add::sub(&li(z)?, &li(&int(2))?)?))
}

/// The evaluating function of part 2.
pub fn integral_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(integral_function_rules(f, args)?)
}

/// The rules of [`integral_function`] (`eval`).
fn integral_function_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    part2_eval(f, args)
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn integral_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::functions::elementary::exponential::log;
    use crate::functions::elementary::hyperbolic::{cosh, sinh};
    use crate::functions::elementary::trigonometric::{cos, sin};
    let args: &[Basic] = e.args();
    let z: &Basic = args.last().expect("an argument");
    match f {
        Function::Expint => {
            if argindex == 2 {
                return minus(&integral_function(
                    Function::Expint,
                    &[sub(&args[0], &Basic::one())?, z.clone()],
                )?);
            }
            let a: &Basic = &args[0];
            if a.is_symbol() && !z.free_symbols().contains(a) {
                return Ok(crate::core::function::derivative_node(e, &[(a.clone(), 1)]));
            }
            Ok(crate::core::function::subs_fdiff(e, argindex))
        }
        Function::Ei => div(&exp(z)?, z),
        Function::Si => div(&sin(z)?, z),
        Function::Ci => div(&cos(z)?, z),
        Function::Shi => div(&sinh(z)?, z),
        Function::Chi => div(&cosh(z)?, z),
        Function::LogIntegral | Function::OffsetLogIntegral => div(&Basic::one(), &log(z)?),
        _ => {
            let w: Basic = mul(&[Basic::half(), Basic::pi(), pow(z, &int(2))?])?;
            if f == Function::FresnelS {
                sin(&w)
            } else {
                cos(&w)
            }
        }
    }
}

/// The conjugate (`_eval_conjugate`); `None` for the default rule.
pub fn integral_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    let z: &Basic = &e.args()[0];
    match f {
        Function::LogIntegral => {
            if crate::core::expr::is(z, Predicate::extended_negative) != Some(false) {
                // the branch cut (-oo, 0), unless z is known to be off it
                return Ok(None);
            }
            Ok(Some(integral(f, &conjugate(z)?)?))
        }
        Function::FresnelS | Function::FresnelC => Ok(Some(integral(f, &conjugate(z)?)?)),
        _ => default_conjugate(e),
    }
}

/// The facts (`_eval_facts`).
pub fn integral_facts(f: Function, args: &[Basic]) -> FactList {
    use Predicate as P;
    let mut facts: FactList = FactList::new();
    facts.set(P::commutative, true);
    let z: &Basic = args.last().expect("an argument");
    match f {
        Function::Si | Function::Shi | Function::LogIntegral => {
            if is_true(z, P::zero) {
                facts.set(P::zero, true);
            }
        }
        Function::FresnelS | Function::FresnelC => {
            let a = facts_of(z);
            // (no False for an argument which may not be real: the functions have zeros there, fresnels at 0.28854...
            // + 2.00925...*I; SymPy has the facts of the argument)
            let real: bool = a.get(&P::extended_real) == Some(&true);
            if real {
                facts.set(P::extended_real, true);
            }
            match a.get(&P::zero) {
                Some(true) => facts.set(P::zero, true),
                Some(false) if real => facts.set(P::zero, false),
                _ => {}
            }
        }
        _ => {}
    }
    facts
}

fn ln(z: &Complex) -> Complex {
    z.ln()
}

fn euler(wp: usize) -> Complex {
    complex_real(crate::core::evalf::euler_gamma(wp), wp)
}

/// `sum_{k >= 1} sign**k z**(step*k + offset)/(k-scaled)` helpers: the
/// series of the exponential and trigonometric integrals.
fn ei_series(z: &Complex, wp: usize) -> Complex {
    // sum z**k/(k*k!)
    let mut term: Complex = c_int(1, wp);
    let mut total: Complex = c_int(0, wp);
    let mut k: i64 = 1;
    loop {
        term = &(&term * z) / &c_int(k, wp);
        let t: Complex = &term / &c_int(k, wp);
        total = &total + &t;
        let size: f64 = modulus(&t);
        if size == 0.0 || (k > 2 && size.log2() < -((wp + 10) as f64)) || k > 400_000 {
            break;
        }
        k += 1;
    }
    total
}

/// `sum_k (sign)**k z**(2k + offset)/((2k + offset)*(2k + offset)!)`
/// (offset 1: Si, Shi; offset 0 from k = 1: Ci, Chi).
fn trig_series(z: &Complex, wp: usize, alternating: bool, odd: bool) -> Complex {
    let z2: Complex = z * z;
    let mut power: Complex = if odd { z.clone() } else { c_int(1, wp) };
    let mut total: Complex = if odd { z.clone() } else { c_int(0, wp) };
    let mut n: i64 = if odd { 1 } else { 0 };
    loop {
        // power = z**n/n!, from n to n + 2
        power = &(&power * &z2) / &c_int((n + 1) * (n + 2), wp);
        if alternating {
            power = -&power;
        }
        n += 2;
        let t: Complex = &power / &c_int(n, wp);
        total = &total + &t;
        let size: f64 = modulus(&t);
        if size == 0.0 || (n > 4 && size.log2() < -((wp + 10) as f64)) || n > 400_000 {
            break;
        }
    }
    total
}

fn bits_for(z: &Complex, factor: f64) -> usize {
    (modulus(z) * factor * 1.443) as usize + 20
}

fn raise(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    complex(re.with_precision(wp).value(), im.with_precision(wp).value())
}

fn is_zero_value(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re == Real::ZERO && im == Real::ZERO
}

/// Whether the argument is large enough for the asymptotic series of `Ei`
/// to reach `wp` bits: its smallest term is about `exp(-|z|)`.
fn asymptotic_ei_applies(z: &Complex, wp: usize) -> bool {
    modulus(z) > 0.7 * wp as f64 + 40.0
}

/// The multiple of `I*pi` in `Ei(z) = -E1(-z) + I*pi*sign(im(z))`.
fn ei_jump(z: &Complex, wp: usize) -> Complex {
    let im: Real = parts(z).1;
    let pi: Real = Real::pi(wp);
    let zero: Real = real_int(&Int::ZERO, wp);
    if im > Real::ZERO {
        complex(zero, pi)
    } else if im < Real::ZERO {
        complex(zero, -pi)
    } else {
        c_int(0, wp)
    }
}

/// `Si(z)` or `Ci(z)` of a large `z` off the imaginary axis, by `E1(+-I*z)
/// = I*(+-Si(z) -+ pi/2) - Ci(z)` in the right half plane, `Si(-z) =
/// -Si(z)` and `Ci(z) = Ci(-z) +- I*pi` in the left one (the series needs
/// `|z|` bits: `Ci(I - 10**12)` ran out of memory).
fn trig_asymptotic(z: &Complex, wp: usize, sine: bool) -> Option<Complex> {
    let w: usize = wp + 20 + modulus(z).log2().max(0.0) as usize;
    let left: bool = parts(z).0 < Real::ZERO;
    let u: Complex = if left { raise(&(-z), w) } else { raise(z, w) };
    let i: Complex = complex(real_int(&Int::ZERO, w), real_int(&Int::ONE, w));
    // e1(v) = -(exp(-v)/(-v)*sum)
    let above: Complex = -&ei_asymptotic(&(-(&i * &u)), w)?;
    let below: Complex = -&ei_asymptotic(&(&i * &u), w)?;
    if sine {
        let half_pi: Complex = &complex_real(Real::pi(w), w) / &c_int(2, w);
        let value: Complex = &half_pi + &(&(&above - &below) / &(&i * &c_int(2, w)));
        return Some(if left { -&value } else { value });
    }
    let value: Complex = -&(&(&above + &below) / &c_int(2, w));
    if !left {
        return Some(value);
    }
    let pi: Real = if parts(z).1 < Real::ZERO {
        -Real::pi(w)
    } else {
        Real::pi(w)
    };
    Some(&value + &complex(real_int(&Int::ZERO, w), pi))
}

/// `Ei(x)` of a large `x`, but for its multiple of `I*pi` ([`ei_jump`]), by its asymptotic series
/// `exp(x)/x * sum(k!/x**k)`, summed to its smallest term (that of `E1(-x)` for a
/// negative `x`, `Ei(-y) = -E1(y)`), as mpmath does beyond the series: the
/// power series needs `e*|x|` terms at a precision growing with `|x|`
/// (`Shi(10**8)` never finished).
fn ei_asymptotic(z: &Complex, wp: usize) -> Option<Complex> {
    // mpmath's exponents are unbounded, dashu's are machine words: exp(x)
    // has no representation beyond them (no panic)
    let across: f64 = parts(z).0.to_f64().value();
    if across.abs() > 1e15 {
        // (exp(x) is nothing beside the multiple of I*pi)
        return (parts(z).1 != Real::ZERO && across < 0.0).then(|| c_int(0, wp));
    }
    let w: usize = wp + 20 + modulus(z).log2().max(0.0) as usize;
    let x: Complex = raise(z, w);
    let mut term: Complex = c_int(1, w);
    let mut total: Complex = c_int(1, w);
    let mut previous: f64 = 1.0;
    let mut k: i64 = 1;
    loop {
        term = &(&term * &c_int(k, w)) / &x;
        let size: f64 = modulus(&term);
        if size == 0.0 || size > previous || size.log2() < -((w + 10) as f64) || k > 1_000_000 {
            break;
        }
        total = &total + &term;
        previous = size;
        k += 1;
    }
    Some(&(&x.exp() / &x) * &total)
}

/// mpmath's `ei(z) = EulerGamma + (log(z) - log(1/z))/2 + sum z**k/(k*k!)`.
fn ei_value(z: &Complex, wp: usize) -> Option<Complex> {
    if !is_zero_value(z) && asymptotic_ei_applies(z, wp) {
        return Some(&ei_asymptotic(z, wp)? + &ei_jump(z, wp));
    }
    if is_zero_value(z) || modulus(z) > 2000.0 {
        return None;
    }
    let wp: usize = wp + bits_for(z, 1.0);
    let z: Complex = raise(z, wp);
    let half: Complex = &c_int(1, wp) / &c_int(2, wp);
    let logs: Complex = &(&ln(&z) - &ln(&(&c_int(1, wp) / &z))) * &half;
    Some(&(&euler(wp) + &logs) + &ei_series(&z, wp))
}

/// `E_n(z)` for an integer `n >= 0`: `E_1 = -EulerGamma - log(z) -
/// sum (-z)**k/(k*k!)`, `E_0 = exp(-z)/z`, `E_{n+1} = (exp(-z) - z*E_n)/n`.
fn expint_value(n: i64, z: &Complex, wp: usize) -> Option<Complex> {
    if is_zero_value(z) {
        // E_n(0) = 1/(n - 1) for n >= 2, a pole otherwise
        if n >= 2 {
            return Some(&c_int(1, wp) / &c_int(n - 1, wp));
        }
        return None;
    }
    // (every step of the recurrence loses log2|z| bits)
    let lost: usize = n as usize * (2 + modulus(z).log2().max(0.0) as usize);
    let large: bool = asymptotic_ei_applies(z, wp + lost);
    if modulus(z) > 2000.0 && !large {
        return None;
    }
    // (E1(z) is about exp(-z), the terms of its series are as large as exp(|z|))
    let wp: usize = if large { wp + lost } else { wp + lost + bits_for(z, 2.0) };
    let z: Complex = raise(z, wp);
    let minus_z: Complex = -&z;
    let e_minus: Complex = minus_z.exp();
    if n == 0 {
        return Some(&e_minus / &z);
    }
    let mut value: Complex = if large {
        // E1(z) = -Ei(-z), with -I*pi on the cut
        let value: Complex = -&ei_asymptotic(&minus_z, wp)?;
        if parts(&z).1 == Real::ZERO && parts(&z).0 < Real::ZERO {
            &value - &complex(real_int(&Int::ZERO, wp), Real::pi(wp))
        } else {
            value
        }
    } else {
        &(&(-&euler(wp)) - &ln(&z)) - &ei_series(&minus_z, wp)
    };
    for k in 1..n {
        value = &(&e_minus - &(&z * &value)) / &c_int(k, wp);
    }
    Some(value)
}

/// The Fresnel integrals of a large argument by the error function:
/// `C(z) + I*S(z) = (1 + I)/2*erf(sqrt(pi)/2*(1 - I)*z)` and `C(z) - I*S(z)
/// = (1 - I)/2*erf(sqrt(pi)/2*(1 + I)*z)`, with twice the bits of `z` more for
/// the reduction of `pi*z**2/2`.
fn fresnel_large(sine: bool, z: &Complex, wp: usize) -> Option<Complex> {
    let size: f64 = modulus(z);
    if size * size * std::f64::consts::FRAC_PI_2 * 1.443 < (wp + 30) as f64 {
        return None;
    }
    let bits: f64 = crate::functions::special::hyper::log2_size(z);
    if bits > LARGEST_SIZE {
        return None;
    }
    let w: usize = wp + 40 + (2.0 * bits).max(0.0) as usize + 1;
    let one: Real = real_int(&Int::ONE, w);
    let plus: Complex = complex(one.clone(), one.clone());
    let minus: Complex = complex(one.clone(), -one);
    let scaled: Complex = &raise(z, w) * &(&complex_real(Real::pi(w).sqrt(), w) / &c_int(2, w));
    let first: Complex = &plus * &erf_number(&(&scaled * &minus), wp + 10)?;
    let second: Complex = &minus * &erf_number(&(&scaled * &plus), wp + 10)?;
    let four: Complex = c_int(4, w);
    Some(if sine {
        &(&first - &second) / &(&four * &complex(real_int(&Int::ZERO, w), real_int(&Int::ONE, w)))
    } else {
        &(&first + &second) / &four
    })
}

/// The value (`numeric`) of part 2.
pub fn integral_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let wp: usize = prec + 20;
    let z: &Complex = values.last().expect("an argument");
    let real: bool = parts(z).1 == Real::ZERO;
    let positive: bool = real && parts(z).0 > Real::ZERO;
    let value: Complex = match f {
        Function::Expint => {
            let (nr, ni) = parts(&values[0]);
            if ni != Real::ZERO || nr.clone() != nr.floor() || nr < Real::ZERO {
                // E_s(z) = z**(s - 1)*uppergamma(1 - s, z)
                let less: Complex = &raise(&values[0], wp) - &c_int(1, wp);
                if is_zero_value(z) {
                    return (parts(&less).0 > Real::ZERO)
                        .then(|| finish(&(&c_int(1, wp) / &less), prec, ni == Real::ZERO));
                }
                let upper: Complex = super::gamma_numeric::upper_gamma(&(-&less), z, wp)?;
                let power: Complex = (&less * &ln(&raise(z, wp))).exp();
                return Some(finish(&(&power * &upper), prec, positive && ni == Real::ZERO));
            }
            let n: i64 = nr.to_int().value().try_into().ok()?;
            let v: Complex = expint_value(n.min(10_000), z, wp)?;
            return Some(finish(&v, prec, positive));
        }
        Function::Ei => {
            let v: Complex = ei_value(z, wp)?;
            return Some(finish(&v, prec, real));
        }
        Function::Shi if real && asymptotic_ei_applies(z, wp) => {
            // Shi(x) = (Ei(x) - Ei(-x))/2 for a real x
            let v: Complex = &(&ei_asymptotic(z, wp)? - &ei_asymptotic(&(-z), wp)?) / &c_int(2, wp);
            return Some(finish(&v, prec, true));
        }
        Function::Chi if real && asymptotic_ei_applies(z, wp) => {
            // Chi(x) = (Ei(x) + Ei(-x))/2 for x > 0, and Chi(-x) = Chi(x) + I*pi
            let size: Complex = if positive { z.clone() } else { -z };
            let mut v: Complex = &(&ei_asymptotic(&size, wp)? + &ei_asymptotic(&(-&size), wp)?) / &c_int(2, wp);
            if !positive {
                v = &v + &complex(real_int(&Int::ZERO, wp), Real::pi(wp));
            }
            return Some(finish(&v, prec, positive));
        }
        Function::Si | Function::Ci if parts(z).0 != Real::ZERO && asymptotic_ei_applies(z, wp) => {
            let v: Complex = trig_asymptotic(z, wp, f == Function::Si)?;
            return Some(finish(&v, prec, if f == Function::Si { real } else { positive }));
        }
        Function::Si | Function::Shi | Function::Ci | Function::Chi if modulus(z) > 2000.0 => return None,
        Function::Si | Function::Shi => {
            let w: usize = wp + bits_for(z, 1.0);
            trig_series(&raise(z, w), w, f == Function::Si, true)
        }
        Function::Ci | Function::Chi => {
            if is_zero_value(z) {
                return None;
            }
            let w: usize = wp + bits_for(z, 1.0);
            let zz: Complex = raise(z, w);
            let series: Complex = trig_series(&zz, w, f == Function::Ci, false);
            let v: Complex = &(&euler(w) + &ln(&zz)) + &series;
            return Some(finish(&v, prec, positive));
        }
        Function::LogIntegral | Function::OffsetLogIntegral => {
            let one: Complex = c_int(1, wp + 20);
            if is_zero_value(&(z - &one)) {
                return None;
            }
            let mut v: Complex = if is_zero_value(z) {
                c_int(0, wp)
            } else {
                ei_value(&raise(z, wp + 20).ln(), wp)?
            };
            if f == Function::OffsetLogIntegral {
                v = &v - &ei_value(&c_int(2, wp + 20).ln(), wp)?;
            }
            return Some(finish(&v, prec, positive));
        }
        _ => {
            // fresnels: sum (-1)**n (pi/2)**(2n+1) z**(4n+3)/((2n+1)!(4n+3))
            // fresnelc: sum (-1)**n (pi/2)**(2n) z**(4n+1)/((2n)!(4n+1))
            let size: f64 = modulus(z);
            // (the function has lost 2*k bits with respect to an argument near 2**k, its derivative being sin(pi*z**2/2):
            // recorded for the precision of the argument to be raised, fresnels(10**20 + 1/3); sympy/sympy#32168
            // EC8)
            let bits: f64 = crate::functions::special::hyper::log2_size(z);
            if bits > 2.0 && bits <= LARGEST_SIZE {
                record_lost_bits(2 * (bits.floor() as i64 + 1) + 2, prec);
            }
            if let Some(v) = fresnel_large(f == Function::FresnelS, z, wp) {
                return Some(finish(&v, prec, real));
            }
            if size > 60.0 {
                return None;
            }
            let w: usize = wp + (size * size * std::f64::consts::FRAC_PI_2 * 1.443) as usize + 20;
            let zz: Complex = raise(z, w);
            let a: Complex = &(&complex_real(Real::pi(w), w) / &c_int(2, w)) * &(&zz * &zz);
            // t_m = a**m/m!, the terms use the odd m (S) or the even m (C)
            let s: bool = f == Function::FresnelS;
            let mut m: i64 = if s { 1 } else { 0 };
            let mut power: Complex = if s { a.clone() } else { c_int(1, w) };
            let mut total: Complex = c_int(0, w);
            let mut sign: bool = true;
            loop {
                let t: Complex = &power / &c_int(2 * m + 1, w);
                total = if sign { &total + &t } else { &total - &t };
                let ts: f64 = modulus(&t);
                if ts == 0.0 || (m > 4 && ts.log2() < -((w + 10) as f64)) || m > 400_000 {
                    break;
                }
                power = &(&(&power * &a) * &a) / &c_int((m + 1) * (m + 2), w);
                m += 2;
                sign = !sign;
            }
            &total * &zz
        }
    };
    Some(finish(&value, prec, real))
}

/// `DefinedFunction._eval_conjugate`: the node for a real value, its
/// negative for an imaginary one.
fn default_conjugate(e: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(e, Predicate::extended_real) {
        return Ok(Some(e.clone()));
    }
    if is_true(e, Predicate::imaginary) {
        return Ok(Some(minus(e)?));
    }
    Ok(None)
}

// ---------------------------------------------------------------------
// the helpers which make erf, Ei and li tractable for the Gruntz algorithm

/// `_erfs(z) = (1 - erf(z))*exp(z**2)`, evaluated: `1` at zero (`erfs`).
pub fn erfs(z: &Basic) -> PolyResult<Basic> {
    if is(z, Predicate::zero) == Some(true) {
        return Ok(Basic::one());
    }
    Ok(node(Function::Erfs, vec![z.clone()]))
}

/// `_eis(z) = exp(-z)*Ei(z)`: the node (`eis`).
pub fn eis(z: &Basic) -> PolyResult<Basic> {
    Ok(node(Function::Eis, vec![z.clone()]))
}

/// The class methods `_eval_as_leading_term` of the helpers, `None` for the
/// rule of the functions. `_erfs`: `1/(sqrt(pi)*z)` where the argument goes
/// to infinity along a ray of the asymptotic series (not SymPy's, for which
/// the helper is its own leading term: a power of it had no series, and
/// `Abs(erf((1 + I)*x) - 1)` no limit). `_eis`: on the scale of `logx`
/// (`_eis(log(1/x))` is `_eis(-logx)`, of the order of `1/logx`: the limit of
/// `li(x)*log(x)/x - 1` at `oo`, whose tractable form is
/// `log(x)*_eis(log(x)) - 1`, was -1; sympy/sympy#32055 LG1).
pub(crate) fn helper_leading_term(
    e: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    let z: &Basic = &e.args()[0];
    if e.is_function(Function::Eis) {
        return match logx {
            Some(logx) => crate::core::series::on_the_log_scale(e, x, logx, cdir),
            None => Ok(None),
        };
    }
    if !z.has(x) {
        return Ok(None);
    }
    let point: Basic = crate::core::limits::limit(z, x, &Basic::zero(), "+")?;
    if !matches!(point.head(), Head::Infinity) && !super::gamma_functions::within_sector(&point, (3, 4), false)? {
        return Ok(None);
    }
    let sqrt_pi: Basic = pow(&Basic::pi(), &Basic::half())?;
    let leading: Basic = div(&Basic::one(), &mul(&[sqrt_pi, z.clone()])?)?;
    crate::core::series::as_leading_term(&leading, std::slice::from_ref(x), logx, cdir).map(Some)
}

/// The derivatives of the helpers: `-2/sqrt(pi) + 2*z*_erfs(z)` and
/// `1/z - _eis(z)` (`fdiff`).
pub fn helper_fdiff(f: Function, e: &Basic) -> PolyResult<Basic> {
    let z: &Basic = &e.args()[0];
    match f {
        Function::Erfs => add(&[
            div(&int(-2), &pow(&Basic::pi(), &Basic::half())?)?,
            mul(&[mul(&[int(2), z.clone()])?, erfs(z)?])?,
        ]),
        _ => sub(&div(&Basic::one(), z)?, &eis(z)?),
    }
}

/// SymPy's `_eval_rewrite_as_intractable` of the helpers:
/// `(1 - erf(z))*exp(z**2)` and `exp(-z)*Ei(z)`.
pub fn helper_intractable(f: Function, z: &Basic) -> PolyResult<Basic> {
    match f {
        Function::Erfs => {
            let erf: Basic = crate::functions::apply_function(Function::Erf, std::slice::from_ref(z))?;
            mul(&[sub(&Basic::one(), &erf)?, exp(&pow(z, &int(2))?)?])
        }
        _ => {
            let ei: Basic = crate::functions::apply_function(Function::Ei, std::slice::from_ref(z))?;
            mul(&[exp(&minus(z)?)?, ei])
        }
    }
}
