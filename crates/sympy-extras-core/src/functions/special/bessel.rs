//! The Bessel functions, part 1, ported from
//! `sympy_extras.functions.special.bessel`: `besselj`, `bessely`,
//! `besseli`, `besselk`, the Hankel functions `hankel1`, `hankel2` (the
//! value `zoo` at 0 for a real order) and the helpers `_besseli`,
//! `_besselk` of the Gruntz algorithm (nodes without values). The values
//! at `z = 0` (by the order), at the infinities (and the imaginary ones
//! for `bessely`, `besseli`, `besselk`), a minus sign taken out of the
//! argument or of an integer order, `I` taken out of the argument for an
//! integer order; the derivative in the argument by the recurrence, the
//! conjugate off the negative axis, the extended-real facts.
//!
//! Values: `besselj`, `besseli` by `(z/2)**nu/gamma(nu + 1)*0F1(; nu + 1;
//! -+z**2/4)` (the series of `hyper`, so for a moderate argument);
//! `bessely`, `besselk`, `hankel1`, `hankel2` by the reflection formulas,
//! with the limit in the order at an integer. The branch factor `exp_polar(2*pi*I*n)` of the argument
//! is taken out as `exp(2*n*pi*nu*I)` for a non-integer order.
//!
//! Part 2: the spherical Bessel functions `jn`, `yn`, `hn1`, `hn2` (values
//! at `0` and the infinities for `jn`, the derivative `f(n - 1, z) - f(n,
//! z)*(n + 1)/z`, values from `besselj`, `bessely` of order `n + 1/2`), the
//! Airy functions `airyai`, `airybi`, `airyaiprime`, `airybiprime`
//! (values at `0` and the infinities, derivatives, conjugates, SymPy's
//! complex parts, values by `0F1` for a moderate argument) and `marcumq`
//! (SymPy's closed forms, derivatives, no values); [`jn_zeros`] (mpmath's `besseljzero`).

// PORTED FROM SYMPY: sympy/functions/special/bessel.py (BesselBase, besselj, bessely,
// besseli, besselk, hankel1, hankel2, _besseli, _besselk, jn, yn, hn1, hn2, airyai,
// airybi, airyaiprime, airybiprime, marcumq) (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use crate::core::add::{add, sub};
use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, numeric_value, parts, real_int, Complex, Real};
use crate::core::expr::{is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::mul::mul;
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::numbers::{Int, Rat};

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn neg(e: &Basic) -> PolyResult<Basic> {
    mul(&[Basic::negative_one(), e.clone()])
}

/// The Bessel heads of part 1.
pub fn is_bessel(f: Function) -> bool {
    matches!(
        f,
        Function::BesselJ
            | Function::BesselY
            | Function::BesselI
            | Function::BesselK
            | Function::Hankel1
            | Function::Hankel2
            | Function::BesselIs
            | Function::BesselKs
            | Function::SphericalJ
            | Function::SphericalY
            | Function::SphericalHankel1
            | Function::SphericalHankel2
    )
}

/// The Airy heads.
pub fn is_airy(f: Function) -> bool {
    matches!(
        f,
        Function::AiryAi | Function::AiryBi | Function::AiryAiPrime | Function::AiryBiPrime
    )
}

fn is_spherical(f: Function) -> bool {
    matches!(
        f,
        Function::SphericalJ | Function::SphericalY | Function::SphericalHankel1 | Function::SphericalHankel2
    )
}

pub fn besselj(nu: &Basic, z: &Basic) -> PolyResult<Basic> {
    bessel(Function::BesselJ, &[nu.clone(), z.clone()])
}

pub fn bessely(nu: &Basic, z: &Basic) -> PolyResult<Basic> {
    bessel(Function::BesselY, &[nu.clone(), z.clone()])
}

pub fn besseli(nu: &Basic, z: &Basic) -> PolyResult<Basic> {
    bessel(Function::BesselI, &[nu.clone(), z.clone()])
}

pub fn besselk(nu: &Basic, z: &Basic) -> PolyResult<Basic> {
    bessel(Function::BesselK, &[nu.clone(), z.clone()])
}

/// The evaluating function of the Bessel heads.
pub fn bessel(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(bessel_rules(f, args)?)
}

/// The rules of [`bessel`] (`eval`).
fn bessel_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    let value: Option<Basic> = match f {
        Function::BesselJ => besselj_eval(&args[0], &args[1])?,
        Function::BesselY => bessely_eval(&args[0], &args[1])?,
        Function::BesselI => besseli_eval(&args[0], &args[1])?,
        Function::BesselK => besselk_eval(&args[0], &args[1])?,
        Function::SphericalJ => jn_eval(&args[0], &args[1])?,
        Function::SphericalY => yn_eval(&args[0], &args[1])?,
        Function::Hankel1 | Function::Hankel2 | Function::SphericalHankel1 | Function::SphericalHankel2
            if is_true(&args[1], Predicate::zero) && is_true(&args[0], Predicate::real) =>
        {
            Some(Basic::zoo()) // (not SymPy's: no value)
        }
        _ => None, // _besseli, _besselk: no evaluation
    };
    Ok(value.unwrap_or_else(|| node(f, args.to_vec())))
}

/// SymPy's values of `besselj` and `besseli` at `z = 0`.
fn at_zero_regular(nu: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::re;
    if is_true(nu, Predicate::zero) {
        return Ok(Some(Basic::one()));
    }
    let re_nu: Basic = re(nu)?;
    if (is_true(nu, Predicate::integer) && is(nu, Predicate::zero) == Some(false))
        || is_true(&re_nu, Predicate::positive)
    {
        return Ok(Some(Basic::zero()));
    }
    if is_true(&re_nu, Predicate::negative) && !is_true(nu, Predicate::integer) {
        return Ok(Some(Basic::zoo()));
    }
    if is_true(nu, Predicate::imaginary) {
        return Ok(Some(Basic::nan()));
    }
    Ok(None)
}

/// SymPy's values of `bessely` and `besselk` at `z = 0`.
fn at_zero_singular(nu: &Basic, at_zero_order: Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::re;
    if is_true(nu, Predicate::zero) {
        return Ok(Some(at_zero_order));
    }
    let re_nu: Basic = re(nu)?;
    match is(&re_nu, Predicate::zero) {
        Some(false) => Ok(Some(Basic::zoo())),
        Some(true) => Ok(Some(Basic::nan())),
        None => Ok(None),
    }
}

/// `z/I` when `I` can be taken out of `z` and the rest is not zero.
fn rotated(z: &Basic) -> PolyResult<Option<Basic>> {
    let r: Option<Basic> = crate::core::expr::extract_multiplicatively(z, &Basic::imaginary_unit())?;
    Ok(r.filter(|r| !is_true(r, Predicate::zero)))
}

/// The branch handling of `besselj` and `besseli`: an integer order loses
/// the polar factors of the argument, another one takes out
/// `exp(2*n*pi*nu*I)` for the branch factor `exp_polar(2*pi*I*n)`; the
/// order is unpolarified.
fn branch(f: Function, nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::function::unpolarify;
    if is_true(nu, Predicate::integer) {
        let newz: Basic = unpolarify(z)?;
        if newz != *z {
            return Ok(Some(bessel(f, &[nu.clone(), newz])?));
        }
    } else {
        let (newz, n) = crate::functions::elementary::polar::extract_branch_factor(z, false)?;
        if n != Basic::zero() {
            let phase: Basic = crate::functions::elementary::exponential::exp(&crate::core::mul::mul(&[
                Basic::int(2),
                n,
                Basic::pi(),
                nu.clone(),
                Basic::imaginary_unit(),
            ])?)?;
            return Ok(Some(crate::core::mul::mul(&[phase, bessel(f, &[nu.clone(), newz])?])?));
        }
    }
    let nnu: Basic = unpolarify(nu)?;
    if *nu != nnu {
        return Ok(Some(bessel(f, &[nnu, z.clone()])?));
    }
    Ok(None)
}

fn is_infinity(z: &Basic) -> bool {
    matches!(z.head(), Head::Infinity | Head::NegativeInfinity)
}

/// `f(nu, z)` (`besselj` or `besseli`) with the minus sign taken out of `z`:
/// `(-1)**nu*f(nu, -z)` for an integer order, SymPy's `z**nu*(-z)**(-nu)*f(nu,
/// -z)` for another order only where `z` is not zero; `None` where no sign is
/// taken out.
///
/// SymPy writes the branch factor for every order, which is `0/0` where the
/// argument vanishes: `besselj(1, 1 - x)` became `(1 - x)*besselj(1, x - 1)/(x
/// - 1)`, `nan` at `x = 1` where the value is 0 (found while fixing
/// sympy/sympy#32168, group A side finding) (`_negated`).
fn negated(f: Function, nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    if !could_extract_minus_sign(z) {
        return Ok(None);
    }
    if matches!(nu.head(), Head::NaN) {
        return Ok(Some(Basic::nan()));
    }
    let minus_z: Basic = neg(z)?;
    if is_true(nu, Predicate::integer) {
        return mul(&[pow(&Basic::negative_one(), nu)?, bessel(f, &[nu.clone(), minus_z])?]).map(Some);
    }
    if is(z, Predicate::zero) == Some(false) {
        return mul(&[
            pow(z, nu)?,
            pow(&minus_z, &neg(nu)?)?,
            bessel(f, &[nu.clone(), minus_z])?,
        ])
        .map(Some);
    }
    Ok(None)
}

fn besselj_eval(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(z, Predicate::zero) {
        if let Some(v) = at_zero_regular(nu)? {
            return Ok(Some(v));
        }
    }
    if is_infinity(z) {
        return Ok(Some(Basic::zero()));
    }
    if let Some(v) = negated(Function::BesselJ, nu, z)? {
        return Ok(Some(v));
    }
    if is_true(nu, Predicate::integer) {
        if could_extract_minus_sign(nu) {
            let minus_nu: Basic = neg(nu)?;
            return Ok(Some(mul(&[
                pow(&Basic::negative_one(), &minus_nu)?,
                besselj(&minus_nu, z)?,
            ])?));
        }
        if let Some(r) = rotated(z)? {
            return Ok(Some(mul(&[pow(&Basic::imaginary_unit(), nu)?, besseli(nu, &r)?])?));
        }
    }
    branch(Function::BesselJ, nu, z)
}

fn bessely_eval(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::exponential::exp;
    let i: Basic = Basic::imaginary_unit();
    if is_true(z, Predicate::zero) {
        if is_true(nu, Predicate::negative)
            && is(nu, Predicate::integer) == Some(false)
            && is_true(&mul(&[Basic::int(2), nu.clone()])?, Predicate::integer)
        {
            return Ok(Some(Basic::zero())); // (it is besselj(-nu, z) up to the sign; SymPy: zoo)
        }
        if let Some(v) = at_zero_singular(nu, Basic::negative_oo())? {
            return Ok(Some(v));
        }
    }
    if is_infinity(z) {
        return Ok(Some(Basic::zero()));
    }
    let shifted: Basic = add(&[nu.clone(), Basic::one()])?;
    if *z == mul(&[i.clone(), Basic::oo()])? {
        let phase: Basic = exp(&mul(&[i, Basic::pi(), shifted, Basic::half()])?)?;
        return Ok(Some(mul(&[phase, Basic::oo()])?));
    }
    if *z == mul(&[i.clone(), Basic::negative_oo()])? {
        let phase: Basic = exp(&mul(&[Basic::negative_one(), i, Basic::pi(), shifted, Basic::half()])?)?;
        return Ok(Some(mul(&[phase, Basic::oo()])?));
    }
    if is_true(nu, Predicate::integer) && could_extract_minus_sign(nu) {
        let minus_nu: Basic = neg(nu)?;
        return Ok(Some(mul(&[
            pow(&Basic::negative_one(), &minus_nu)?,
            bessely(&minus_nu, z)?,
        ])?));
    }
    Ok(None)
}

fn besseli_eval(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::{im, re};
    if is_true(z, Predicate::zero) {
        if let Some(v) = at_zero_regular(nu)? {
            return Ok(Some(v));
        }
    }
    if is_infinity(&im(z)?) && is_true(&re(z)?, Predicate::finite) {
        // (next to the imaginary axis only: SymPy has 0 for besseli(0, oo + oo*I) too, unbounded)
        return Ok(Some(Basic::zero()));
    }
    if matches!(z.head(), Head::Infinity) {
        return Ok(Some(Basic::oo()));
    }
    if matches!(z.head(), Head::NegativeInfinity) {
        return Ok(Some(mul(&[pow(&Basic::negative_one(), nu)?, Basic::oo()])?));
    }
    if let Some(v) = negated(Function::BesselI, nu, z)? {
        return Ok(Some(v));
    }
    if is_true(nu, Predicate::integer) {
        if could_extract_minus_sign(nu) {
            return Ok(Some(besseli(&neg(nu)?, z)?));
        }
        if let Some(r) = rotated(z)? {
            return Ok(Some(mul(&[
                pow(&Basic::imaginary_unit(), &neg(nu)?)?,
                besselj(nu, &neg(&r)?)?,
            ])?));
        }
    }
    branch(Function::BesselI, nu, z)
}

fn besselk_eval(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    let i: Basic = Basic::imaginary_unit();
    if is_true(z, Predicate::zero) {
        if let Some(v) = at_zero_singular(nu, Basic::oo())? {
            return Ok(Some(v));
        }
    }
    if matches!(z.head(), Head::Infinity)
        || *z == mul(&[i.clone(), Basic::oo()])?
        || *z == mul(&[i, Basic::negative_oo()])?
    {
        return Ok(Some(Basic::zero()));
    }
    if is_true(nu, Predicate::integer) && could_extract_minus_sign(nu) {
        return Ok(Some(besselk(&neg(nu)?, z)?));
    }
    Ok(None)
}

/// The derivative in the argument `argindex` (from 1): in `z`, `b/2*f(nu
/// - 1, z) - a/2*f(nu + 1, z)`; in the order, `DefinedFunction.fdiff`
/// (the helpers `_besseli`, `_besselk` have only that).
pub fn bessel_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    if argindex != 2 || matches!(f, Function::BesselIs | Function::BesselKs) {
        return crate::functions::special::hyper::default_fdiff(e, argindex);
    }
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    if is_spherical(f) {
        let lower: Basic = bessel(f, &[sub(nu, &Basic::one())?, z.clone()])?;
        let scaled: Basic = crate::core::mul::div(&mul(&[e.clone(), add(&[nu.clone(), Basic::one()])?])?, z)?;
        return sub(&lower, &scaled);
    }
    let (a, b): (i64, i64) = match f {
        Function::BesselI => (-1, 1),
        Function::BesselK => (1, -1),
        _ => (1, 1),
    };
    let lower: Basic = bessel(f, &[sub(nu, &Basic::one())?, z.clone()])?;
    let upper: Basic = bessel(f, &[add(&[nu.clone(), Basic::one()])?, z.clone()])?;
    sub(
        &mul(&[Basic::rational(Int::from(b), Int::from(2))?, lower])?,
        &mul(&[Basic::rational(Int::from(a), Int::from(2))?, upper])?,
    )
}

/// The conjugate (`_eval_conjugate`): `f(conjugate(nu), conjugate(z))` off
/// the negative axis (the Hankel functions exchanged); the helpers have
/// the default rule (real: itself, imaginary: minus itself).
pub fn bessel_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    if matches!(f, Function::BesselIs | Function::BesselKs) {
        if is_true(e, Predicate::extended_real) {
            return Ok(Some(e.clone()));
        }
        if is_true(e, Predicate::imaginary) {
            return Ok(Some(neg(e)?));
        }
        return Ok(None);
    }
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    if is(z, Predicate::extended_negative) != Some(false) {
        return Ok(None);
    }
    let target: Function = match f {
        Function::Hankel1 => Function::Hankel2,
        Function::Hankel2 => Function::Hankel1,
        // (not SymPy's, which conjugates to the function itself: jn and yn are real on the positive axis)
        Function::SphericalHankel1 => Function::SphericalHankel2,
        Function::SphericalHankel2 => Function::SphericalHankel1,
        g => g,
    };
    Ok(Some(bessel(target, &[conjugate(nu)?, conjugate(z)?])?))
}

/// The facts (`_eval_facts`): extended real for an integer order and a
/// real argument (`besselj`, `besseli`) or a positive one (`bessely`,
/// `besselk`).
pub fn bessel_facts(f: Function, args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    let on_real_axis: Option<Predicate> = match f {
        Function::BesselJ | Function::BesselI => Some(Predicate::extended_real),
        Function::BesselY | Function::BesselK => Some(Predicate::positive),
        _ => None, // the Hankel and spherical functions, the helpers
    };
    if let Some(p) = on_real_axis {
        let nu_facts = crate::core::assumptions::facts_of(&args[0]);
        let z_facts = crate::core::assumptions::facts_of(&args[1]);
        if nu_facts.get(&Predicate::integer) == Some(&true) && z_facts.get(&p) == Some(&true) {
            facts.set(Predicate::extended_real, true);
        }
    }
    facts
}

// ---------------------------------------------------------------------
// values
// ---------------------------------------------------------------------

fn c_int(n: i64, wp: usize) -> Complex {
    crate::core::evalf::complex_real(real_int(&Int::from(n), wp), wp)
}

fn is_zero_value(v: &Complex) -> bool {
    let (re, im) = parts(v);
    re == Real::ZERO && im == Real::ZERO
}

fn is_real(v: &Complex) -> bool {
    parts(v).1 == Real::ZERO
}

fn is_integer_value(v: &Complex) -> bool {
    let (re, im) = parts(v);
    im == Real::ZERO && re.clone() == re.floor()
}

fn finish(v: &Complex, prec: usize, real: bool) -> Complex {
    let (re, im) = parts(v);
    let im: Real = if real {
        real_int(&Int::ZERO, prec)
    } else {
        im.with_precision(prec).value()
    };
    complex(re.with_precision(prec).value(), im)
}

/// `(z/2)**nu/gamma(nu + 1)*0F1(; nu + 1; sign*z**2/4)` (`sign = -1`:
/// `besselj`, `+1`: `besseli`) at the working precision.
fn regular(nu: &Complex, z: &Complex, sign: i64, wp: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::gamma;
    use crate::functions::special::hyper::hyper_value;
    let shifted: Complex = nu + &c_int(1, wp);
    if is_integer_value(&shifted) && parts(&shifted).0 <= Real::ZERO {
        // J(-n, z) = (-1)**n*J(n, z), I(-n, z) = I(n, z)
        let value: Complex = regular(&-nu, z, sign, wp)?;
        let odd: bool = crate::functions::special::hyper::integer_value(nu)? % 2 != 0;
        return Some(if odd && sign < 0 { -&value } else { value });
    }
    let half: Complex = z / &c_int(2, wp);
    let argument: Complex = &(&half * &half) * &c_int(sign, wp);
    let series: Complex = hyper_value(&[], std::slice::from_ref(&shifted), &argument, wp)?;
    let power: Complex = if is_zero_value(&half) {
        return None;
    } else {
        (nu * &half.ln()).exp()
    };
    Some(&(&power * &series) / &gamma(&shifted, wp)?)
}

/// `sin(pi*nu)` and `cos(pi*nu)`.
pub(super) fn sin_cos_pi(nu: &Complex, wp: usize) -> Option<(Complex, Complex)> {
    let pi: Complex = numeric_value(&Basic::pi(), wp)?;
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let w: Complex = &(&pi * nu) * &i;
    let (a, b) = (w.exp(), (-&w).exp());
    let two: Complex = c_int(2, wp);
    Some((&(&a - &b) / &(&two * &i), &(&a + &b) / &two))
}

fn complex_real_of(r: Real, wp: usize) -> Complex {
    crate::core::evalf::complex_real(r, wp)
}

fn modulus_f64(z: &Complex) -> f64 {
    let (re, im) = parts(z);
    re.to_f64().value().hypot(im.to_f64().value())
}

fn raise_to(v: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(v);
    complex(re.with_precision(wp).value(), im.with_precision(wp).value())
}

/// The square of the modulus, beyond the range of the `f64`.
fn modulus_squared(z: &Complex) -> Real {
    let (re, im) = parts(z);
    &re * &re + &im * &im
}

/// `2**(-2*wp)`: the square of the relative size at which an asymptotic
/// series stops (as an `f64` it stopped every sum at `2**(-1000)`, and the
/// values at 4000 bits had 1000 right ones).
fn squared_tolerance(wp: usize) -> Real {
    real_int(&Int::ONE, wp) >> (2 * wp as isize)
}

/// The modulus beyond which the asymptotic series of `besselk` reaches
/// `prec` bits: its smallest term is about `exp(-2|z|)`.
fn asymptotic_threshold(prec: usize) -> f64 {
    (prec as f64 + 20.0) * std::f64::consts::LN_2 / 2.0 + 2.0
}

/// `sqrt(pi/(2z))*exp(-z)*2F0(nu + 1/2, 1/2 - nu; ; -1/(2z))`, the
/// asymptotic series summed to its smallest term; `None` when this is not
/// below `prec` bits (an order which is large next to the argument).
fn besselk_asymptotic(nu: &Complex, z: &Complex, prec: usize, wp: usize) -> Option<Complex> {
    use crate::functions::special::hyper::log2_size;
    let pi: Complex = numeric_value(&Basic::pi(), wp)?;
    let one: Complex = c_int(1, wp);
    let half: Complex = &one / &c_int(2, wp);
    let (a, b) = (nu + &half, &half - nu);
    let w: Complex = &(-&one) / &(&c_int(2, wp) * z);
    let mut term: Complex = one.clone();
    let mut total: Complex = one.clone();
    let mut previous: Option<Real> = None;
    let tolerance: Real = squared_tolerance(wp);
    let turning: f64 = modulus_f64(nu) + 1.0;
    let mut largest: f64 = 0.0;
    for k in 0..(4 * wp) {
        let kk: Complex = c_int(k as i64, wp);
        term = &(&(&(&term * &(&a + &kk)) * &(&b + &kk)) * &w) / &(&kk + &one);
        let size: Real = modulus_squared(&term);
        if k as f64 > turning && previous.as_ref().is_some_and(|p| size > *p) {
            // the series diverges from here: the sum to the smallest term
            break;
        }
        total = &total + &term;
        largest = largest.max(log2_size(&term));
        previous = Some(size.clone());
        if size <= &tolerance * modulus_squared(&total) {
            break;
        }
    }
    if !settled(&previous, largest, log2_size(&total), prec, wp) {
        return None;
    }
    // (the root of z itself: on the negative axis that of 1/z is on the other side of the cut)
    let root: Complex =
        &crate::core::evalf::complex_sqrt(&(&pi / &c_int(2, wp)), wp) / &crate::core::evalf::complex_sqrt(z, wp);
    Some(&(&root * &(-z).exp()) * &total)
}

/// Whether the last term of an asymptotic series (its squared size) is
/// below `prec` bits of the sum, and the sum did not lose the bits of `wp`
/// above them to its largest term.
fn settled(last: &Option<Real>, largest: f64, total: f64, prec: usize, wp: usize) -> bool {
    let last: f64 = match last {
        Some(size) if !size.repr().significand().is_zero() => crate::core::evalf::exponent_of(size) as f64 / 2.0,
        _ => f64::NEG_INFINITY,
    };
    last < total - (prec + 10) as f64 && largest - total < (wp - prec) as f64 - 10.0
}

/// The terms `a_k(nu)/w**k`, `a_k = prod((4nu**2 - (2j - 1)**2), j <= k)/(k!*8**k)`,
/// up to the smallest (the asymptotic series of the Bessel functions);
/// `alternating` changes the signs of the odd ones. `None` when the series does
/// not reach `prec` bits.
fn hankel_terms(nu: &Complex, w: &Complex, alternating: bool, prec: usize, wp: usize) -> Option<Vec<Complex>> {
    use crate::functions::special::hyper::log2_size;
    let one: Complex = c_int(1, wp);
    let mu: Complex = &c_int(4, wp) * &(nu * nu);
    let mut terms: Vec<Complex> = vec![one.clone()];
    let mut term: Complex = one.clone();
    let mut previous: Option<Real> = None;
    let tolerance: Real = squared_tolerance(wp);
    let turning: f64 = modulus_f64(nu) + 1.0;
    let mut largest: f64 = 0.0;
    let inverse: Complex = &one / w;
    for k in 1..(4 * wp as i64) {
        let odd: Complex = c_int((2 * k - 1) * (2 * k - 1), wp);
        let scale: Real = real_int(&Int::ONE, wp) / real_int(&Int::from(8 * k), wp);
        term = &(&(&term * &(&mu - &odd)) * &inverse) * &complex_real_of(scale, wp);
        if alternating {
            term = -&term;
        }
        let size: Real = modulus_squared(&term);
        if k as f64 > turning && previous.as_ref().is_some_and(|p| size > *p) {
            break;
        }
        terms.push(term.clone());
        largest = largest.max(log2_size(&term));
        previous = Some(size.clone());
        if size <= tolerance {
            break;
        }
    }
    settled(&previous, largest, 0.0, prec, wp).then_some(terms)
}

/// `besselj`, `bessely` and `besseli` of a large argument (`Re(z) > 0`)
/// by their asymptotic expansions.
fn bessel_asymptotic(f: Function, nu: &Complex, z: &Complex, prec: usize, wp: usize) -> Option<Complex> {
    let pi: Complex = numeric_value(&Basic::pi(), wp)?;
    let two: Complex = c_int(2, wp);
    if f == Function::BesselI {
        let terms: Vec<Complex> = hankel_terms(nu, z, true, prec, wp)?;
        let mut total: Complex = c_int(0, wp);
        for t in &terms {
            total = &total + t;
        }
        let root: Complex = crate::core::evalf::complex_sqrt(&(&(&two * &pi) * z), wp);
        return Some(&(&z.exp() / &root) * &total);
    }
    // P = sum((-1)**k a_{2k}/z**{2k}), Q = sum((-1)**k a_{2k+1}/z**{2k+1})
    let terms: Vec<Complex> = hankel_terms(nu, z, false, prec, wp)?;
    let (mut p, mut q) = (c_int(0, wp), c_int(0, wp));
    for (k, t) in terms.iter().enumerate() {
        let sign: bool = (k / 2) % 2 == 1;
        let signed: Complex = if sign { -t } else { t.clone() };
        if k % 2 == 0 {
            p = &p + &signed;
        } else {
            q = &q + &signed;
        }
    }
    let omega: Complex = &(z - &(&(nu * &pi) / &two)) - &(&pi / &c_int(4, wp));
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let (e1, e2) = ((&omega * &i).exp(), (-&(&omega * &i)).exp());
    let cos: Complex = &(&e1 + &e2) / &two;
    let sin: Complex = &(&e1 - &e2) / &(&two * &i);
    let root: Complex = crate::core::evalf::complex_sqrt(&(&two / &(&pi * z)), wp);
    Some(match f {
        Function::BesselJ => &root * &(&(&p * &cos) - &(&q * &sin)),
        _ => &root * &(&(&p * &sin) + &(&q * &cos)),
    })
}

/// The value of a Bessel head at the values of its order and argument;
/// `None` where it is undefined.
pub fn bessel_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let wp: usize = prec + 60;
    let raise = |v: &Complex| {
        let (re, im) = parts(v);
        complex(re.with_precision(wp).value(), im.with_precision(wp).value())
    };
    let (nu, z) = (raise(&values[0]), raise(&values[1]));
    if is_zero_value(&z) {
        // J(0, 0) = 1, 0 for Re(nu) > 0 and at the integers, no value otherwise
        let whole: bool = is_integer_value(&nu);
        return match f {
            Function::BesselJ | Function::BesselI if is_zero_value(&nu) => Some(c_int(1, prec)),
            Function::BesselJ | Function::BesselI if whole || parts(&nu).0 > Real::ZERO => Some(c_int(0, prec)),
            _ => None,
        };
    }
    let positive_real: bool = is_real(&z) && parts(&z).0 > Real::ZERO;
    let real_regular: bool = is_real(&nu) && is_real(&z) && (positive_real || is_integer_value(&nu));
    let far: bool = modulus_f64(&z) > asymptotic_threshold(prec);
    if far && matches!(f, Function::BesselJ | Function::BesselY | Function::BesselI) && parts(&z).0 > Real::ZERO {
        // the Hankel expansions for a large argument (mpmath's
        // hypercomb of 2F0 forms): the series of the regular functions
        // cancels or grows exponentially there
        if let Some(value) = bessel_asymptotic(f, &nu, &z, prec, wp) {
            return Some(finish(&value, prec, real_regular && positive_real));
        }
    }
    if far && f == Function::BesselK {
        // mpmath's 2F0 form for a large argument: the difference of the
        // regular functions cancels exponentially large terms
        if let Some(value) = besselk_asymptotic(&nu, &z, prec, wp) {
            return Some(finish(&value, prec, real_regular && positive_real));
        }
    }
    match f {
        Function::BesselJ => Some(finish(&regular(&nu, &z, -1, wp)?, prec, real_regular)),
        Function::BesselI => Some(finish(&regular(&nu, &z, 1, wp)?, prec, real_regular)),
        Function::BesselY | Function::BesselK | Function::Hankel1 | Function::Hankel2 => {
            if is_integer_value(&nu) {
                // the limit in the order at an integer, as mpmath's
                // hypercomb takes it: the order perturbed by 2**-(prec + 20)
                // at more than twice the precision, which the cancellation
                // of the difference of order 1/h leaves exact to about
                // 2**-(prec + 20) (the functions are analytic in the order)
                let limit = |reached: usize| -> Option<Complex> {
                    let wide: usize = 2 * reached + 120;
                    let h: Real = real_int(&Int::ONE, wide) / real_int(&(Int::ONE << (reached + 20)), wide);
                    let (re, im) = parts(&nu);
                    let shifted: Complex =
                        complex(re.with_precision(wide).value() + h, im.with_precision(wide).value());
                    bessel_value(f, &[shifted, raise_to(&z, wide)], wide)
                };
                let mut found: Complex = limit(prec)?;
                if f == Function::BesselY {
                    // (the error of the limit is absolute: next to a zero, as bessely(0, 0.893576966279167), it takes
                    // the digits of the value; found while fixing sympy/sympy#32168)
                    let small: f64 = -crate::functions::special::hyper::log2_size(&found);
                    if small.is_finite() && small > 8.0 {
                        found = limit(prec + small as usize + 8)?;
                    }
                }
                let wide: usize = 2 * prec + 120;
                let real: bool =
                    is_real(&z) && parts(&z).0 > Real::ZERO && matches!(f, Function::BesselK | Function::BesselY);
                let (fr, fi) = parts(&found);
                let value: Complex = if real {
                    complex(fr, real_int(&Int::ZERO, wide))
                } else {
                    complex(fr, fi)
                };
                return Some(finish(&value, prec, real));
            }
            let real: bool = is_real(&nu) && positive_real;
            if f == Function::BesselK {
                // the cancellation of I_{-nu} - I_nu loses about 3|z| bits
                let wk: usize = wp + (3.0 * modulus_f64(&z)).ceil() as usize;
                let (nu_k, z_k) = (raise_to(&nu, wk), raise_to(&z, wk));
                let (s, _) = sin_cos_pi(&nu_k, wk)?;
                let pi: Complex = numeric_value(&Basic::pi(), wk)?;
                let difference: Complex = &regular(&-&nu_k, &z_k, 1, wk)? - &regular(&nu_k, &z_k, 1, wk)?;
                let value: Complex = &(&(&pi / &c_int(2, wk)) * &difference) / &s;
                return Some(finish(&value, prec, real));
            }
            // Y = (J_nu*cos - J_{-nu})/sin, H = J +- I*Y: the bits which the two differences lose are
            // measured, and the precision raised by them
            use crate::functions::special::hyper::log2_size;
            let mut wk: usize = wp;
            for _ in 0..6 {
                let (nu_k, z_k) = (raise_to(&nu, wk), raise_to(&z, wk));
                let (s, c) = sin_cos_pi(&nu_k, wk)?;
                let j: Complex = regular(&nu_k, &z_k, -1, wk)?;
                let first: Complex = &j * &c;
                let second: Complex = regular(&-&nu_k, &z_k, -1, wk)?;
                let y: Complex = &(&first - &second) / &s;
                let i: Complex = complex(real_int(&Int::ZERO, wk), real_int(&Int::ONE, wk));
                let value: Complex = match f {
                    Function::BesselY => y,
                    Function::Hankel1 => &j + &(&i * &y),
                    _ => &j - &(&i * &y),
                };
                let largest: f64 = (log2_size(&first).max(log2_size(&second)) - log2_size(&s)).max(log2_size(&j));
                let lost: f64 = largest - log2_size(&value);
                if is_zero_value(&value) {
                    wk *= 2;
                    continue;
                }
                if lost + (prec + 20) as f64 <= wk as f64 {
                    return Some(finish(&value, prec, real && f == Function::BesselY));
                }
                wk = prec + 60 + lost as usize;
            }
            None
        }
        Function::SphericalJ | Function::SphericalY | Function::SphericalHankel1 | Function::SphericalHankel2 => {
            // sqrt(pi/2)/sqrt(z)*besselj(n + 1/2, z) (bessely for yn); not sqrt(pi/(2*z)), as in SymPy: on the
            // negative axis that has the other sign, and jn and yn of an integer order are single-valued
            let pi: Complex = numeric_value(&Basic::pi(), wp)?;
            let root: Complex = &crate::core::evalf::complex_sqrt(&(&pi / &c_int(2, wp)), wp)
                / &crate::core::evalf::complex_sqrt(&z, wp);
            let order: Complex = &nu + &half_value(wp);
            let j = || bessel_value(Function::BesselJ, &[order.clone(), z.clone()], wp);
            let y = || bessel_value(Function::BesselY, &[order.clone(), z.clone()], wp);
            let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
            let real: bool = is_real(&nu) && positive_real;
            Some(match f {
                Function::SphericalJ => finish(&(&root * &j()?), prec, real),
                Function::SphericalY => finish(&(&root * &y()?), prec, real),
                _ => {
                    // (off the real axis the two terms grow like exp(|im(z)|) and the sum, hn1(0, 20*I) =
                    // -exp(-20)/20, cancels: it was 0.0 at 1 + 30*I, wrong from the 6th digit at 20*I. The bits lost
                    // are recorded for evalf to raise the working precision: sympy/sympy#32168 EC4)
                    let second: Complex = &i * &y()?;
                    let pair: [Complex; 2] = [
                        j()?,
                        if f == Function::SphericalHankel1 {
                            second
                        } else {
                            -second
                        },
                    ];
                    let total: Complex = &pair[0] + &pair[1];
                    crate::core::evalf::record_cancellation(&pair, &total, prec);
                    finish(&(&root * &total), prec, false)
                }
            })
        }
        _ => None, // _besseli, _besselk: no value, as in SymPy
    }
}

fn half_value(wp: usize) -> Complex {
    &c_int(1, wp) / &c_int(2, wp)
}

fn jn_eval(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(z, Predicate::zero) {
        if is_true(nu, Predicate::zero) {
            return Ok(Some(Basic::one()));
        }
        if is_true(nu, Predicate::integer) {
            return Ok(Some(if is_true(nu, Predicate::positive) {
                Basic::zero()
            } else {
                Basic::zoo()
            }));
        }
        if let Some(r) = nu.as_rational() {
            // not SymPy's (no value): z**nu, but for an integer nu + 1/2 < 0
            let regular: bool = is_true(nu, Predicate::positive)
                || (crate::numbers::denom(r) == Int::from(2) && crate::numbers::numer(r) < Int::from(-1));
            return Ok(Some(if regular { Basic::zero() } else { Basic::zoo() }));
        }
    }
    if is_infinity(z) {
        return Ok(Some(Basic::zero()));
    }
    Ok(None)
}

/// `yn.eval` (not SymPy's: the node `yn(1, 0)` counted as a finite number,
/// and `x*yn(1, sqrt(x))` tended to 0 at 0, not to -1).
fn yn_eval(nu: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    if !is_true(z, Predicate::zero) {
        return Ok(None);
    }
    if is_true(nu, Predicate::integer) && is_true(nu, Predicate::negative) {
        if *nu == Basic::negative_one() {
            return Ok(Some(Basic::one()));
        }
        let above: Basic = add(&[nu.clone(), Basic::one()])?;
        return Ok(is_true(&above, Predicate::negative).then(Basic::zero));
    }
    let singular: bool = is_true(nu, Predicate::nonnegative)
        || (is_true(nu, Predicate::real) && is(nu, Predicate::integer) == Some(false));
    Ok(singular.then(Basic::zoo))
}

// ---------------------------------------------------------------------
// the zeros of jn

// PORTED FROM MPMATH: mpmath/functions/bessel.py:mcmahon, generalized_bisection, bessel_zero (kind 1, no derivative)
// Copyright (c) 2005-2021 Fredrik Johansson and mpmath contributors. BSD 3-clause license.
// Changes: strict typing, the root refined by bisection and by the secants of Illinois at the precision asked.

/// McMahon's estimate of the zero `j(v, m)` and of its error (DLMF 10.21(vi)).
fn mcmahon(v: f64, m: f64) -> (f64, f64) {
    let u: f64 = 4.0 * v * v;
    let b: f64 = (4.0 * m + 2.0 * v - 1.0) * std::f64::consts::PI / 4.0;
    let w: f64 = 8.0 * b;
    let terms: [f64; 5] = [
        b,
        -(u - 1.0) / w,
        -4.0 * (u - 1.0) * (7.0 * u - 31.0) / (3.0 * w.powi(3)),
        -32.0 * (u - 1.0) * (83.0 * u * u - 982.0 * u + 3779.0) / (15.0 * w.powi(5)),
        -64.0 * (u - 1.0) * (6949.0 * u.powi(3) - 153855.0 * u * u + 1585743.0 * u - 6277237.0) / (105.0 * w.powi(7)),
    ];
    let mut total: f64 = b;
    for i in 1..terms.len() {
        if terms[i].abs() < terms[i - 1].abs() {
            total += terms[i];
        }
    }
    (total, terms[4].abs())
}

/// The `m`-th positive zero of `besselj(v, x)`, `v >= 0` (`besseljzero`).
fn besselj_zero(v: &Rat, m: i64, prec: usize) -> PolyResult<Real> {
    const TOLERANCE: f64 = 0.01;
    let wp: usize = prec + 20;
    let failed = || crate::error::PolyError::NotImplemented(format!("the zero {} of besselj({}, x)", m, v));
    let order = |bits: usize| crate::core::evalf::complex_real(crate::core::evalf::real_rat(v, bits), bits);
    let f = |x: &Real, bits: usize| -> PolyResult<Real> {
        crate::timeout::check()?;
        let point: Complex = crate::core::evalf::complex_real(x.clone().with_precision(bits).value(), bits);
        let value: Complex = bessel_value(Function::BesselJ, &[order(bits), point], bits).ok_or_else(failed)?;
        Ok(parts(&value).0)
    };
    let at = |x: f64| -> PolyResult<Real> { Ok(Real::try_from(x).map_err(|_| failed())?.with_precision(wp).value()) };
    let vf: f64 = v.to_f64().value();
    let (r, error) = mcmahon(vf, m as f64);
    let (mut a, mut b): (Real, Real) = if error < TOLERANCE {
        (at(r - TOLERANCE)?, at(r + TOLERANCE)?)
    } else {
        // 2.4 lies below the first zero of every order; the zeros below the middle of two which the
        // estimate has, all of them isolated
        let mut n: i64 = m + 1;
        let (low, high): (f64, f64) = loop {
            let (r1, error) = mcmahon(vf, n as f64);
            if error < TOLERANCE {
                break (2.4, 0.5 * (r1 + mcmahon(vf, (n + 1) as f64).0));
            }
            n *= 2;
        };
        let mut count: i64 = n + 1;
        loop {
            let points: Vec<f64> = (0..count)
                .map(|i| low + (high - low) * i as f64 / (count - 1) as f64)
                .collect();
            let signs: Vec<bool> = points
                .iter()
                .map(|x| Ok(f(&at(*x)?, 64)? < Real::ZERO))
                .collect::<PolyResult<_>>()?;
            let found: Vec<(f64, f64)> = (1..points.len())
                .filter(|i| signs[*i] != signs[*i - 1])
                .map(|i| (points[i - 1], points[i]))
                .collect();
            if found.len() as i64 == n {
                let (a, b) = found[(m - 1) as usize];
                break (at(a)?, at(b)?);
            }
            count *= 2;
        }
    };
    let (mut fa, mut fb): (Real, Real) = (f(&a, wp)?, f(&b, wp)?);
    if (fa < Real::ZERO) == (fb < Real::ZERO) {
        return Err(failed());
    }
    // Illinois: the secant, the value of the end which stays halved
    let two: Real = real_int(&Int::from(2), wp);
    let width: Real = &b * (real_int(&Int::ONE, wp) >> (prec + 8) as isize);
    for _ in 0..(20 * wp) {
        if fa == Real::ZERO {
            return Ok(a);
        }
        if fb == Real::ZERO {
            return Ok(b);
        }
        let c: Real = &b - &fb * (&b - &a) / (&fb - &fa);
        let step: Real = &c - &b;
        let fc: Real = f(&c, wp)?;
        if (fc < Real::ZERO) == (fb < Real::ZERO) {
            fa /= &two;
        } else {
            a = b;
            fa = fb;
        }
        b = c;
        fb = fc;
        if step < width && -step < width {
            return Ok(b);
        }
    }
    Err(failed())
}

/// The first `k` zeros of the spherical Bessel function `jn(n, x)`, floats
/// at `dps` digits (`jn_zeros`).
pub fn jn_zeros(n: i64, k: i64, dps: i64) -> PolyResult<Vec<Basic>> {
    let prec: u32 = crate::core::float::dps_to_prec(dps);
    let mut zeros: Vec<Basic> = Vec::new();
    for index in 1..=k {
        if n < 0 {
            return Err(crate::error::value_error("v cannot be negative".to_string()));
        }
        let order: Rat = crate::numbers::rat_from_parts(Int::from(2 * n + 1), Int::from(2));
        let zero: Real = besselj_zero(&order, index, prec as usize)?;
        zeros.push(crate::integrals::recognize::decimal_float(
            &crate::core::evalf::real_to_fraction(&zero)?,
            dps.max(1) as usize,
            dps.max(1) as usize,
        ));
    }
    Ok(zeros)
}

// ---------------------------------------------------------------------
// the forms where the argument vanishes

/// `p*jn(n, z) + q*yn(n, z)` by sines and cosines (DLMF 10.49, the
/// recurrence 10.51.1) (`_spherical_by_waves`).
pub(crate) fn spherical_by_waves(n: i64, z: &Basic, p: &Basic, q: &Basic) -> PolyResult<Basic> {
    use crate::core::mul::div;
    use crate::functions::elementary::trigonometric::{cos, sin};
    let combined = |j: Basic, y: Basic| add(&[mul(&[p.clone(), j])?, mul(&[q.clone(), y])?]);
    let (c, s) = (div(&cos(z)?, z)?, div(&sin(z)?, z)?);
    let mut low: Basic = combined(c.clone(), s.clone())?; // (of the order -1)
    let mut high: Basic = combined(s, neg(&c)?)?;
    for k in 0..n {
        let next: Basic = sub(&div(&mul(&[Basic::int(2 * k + 1), high.clone()])?, z)?, &low)?;
        (low, high) = (high, next);
    }
    let mut k: i64 = -1;
    while k > n {
        let next: Basic = sub(&div(&mul(&[Basic::int(2 * k + 1), low.clone()])?, z)?, &high)?;
        (low, high) = (next, low);
        k -= 1;
    }
    crate::core::function::expand_method(if n >= 0 { &high } else { &low })
}

/// `jn(n, z)/besselj(n + 1/2, z)` (`_spherical_factor`). Not SymPy's
/// `sqrt(pi/(2*z))`, which has the other sign on the negative axis.
fn spherical_factor(z: &Basic) -> PolyResult<Basic> {
    use crate::core::mul::div;
    div(
        &pow(&div(&Basic::pi(), &Basic::int(2))?, &Basic::half())?,
        &pow(z, &Basic::half())?,
    )
}

/// The Hankel functions by `besselj` and `bessely`, the spherical functions
/// by sines and cosines (an integer order) or by them, where the argument
/// vanishes at `x = 0`; `None` elsewhere and for the other functions
/// (`_regular_form`).
pub fn bessel_regular_form(f: Function, e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    // the coefficients of the functions of the first and of the second kind
    let i: Basic = Basic::imaginary_unit();
    let (p, q): (Basic, Basic) = match f {
        Function::SphericalJ => (Basic::one(), Basic::zero()),
        Function::SphericalY => (Basic::zero(), Basic::one()),
        Function::Hankel1 | Function::SphericalHankel1 => (Basic::one(), i),
        Function::Hankel2 | Function::SphericalHankel2 => (Basic::one(), neg(&i)?),
        _ => return Ok(None),
    };
    let (nu, z) = (&e.args()[0], &e.args()[1]);
    if !z.has(x) || !is_true(&crate::core::subs::subs(z, x, &Basic::zero())?, Predicate::zero) {
        return Ok(None);
    }
    let both = |order: &Basic| -> PolyResult<Basic> {
        let mut terms: Vec<Basic> = Vec::new();
        if p != Basic::zero() {
            terms.push(besselj(order, z)?);
        }
        if q != Basic::zero() {
            terms.push(mul(&[q.clone(), bessely(order, z)?])?);
        }
        add(&terms)
    };
    if !is_spherical(f) {
        return Ok(Some(both(nu)?));
    }
    let small: Option<i64> = nu
        .as_rational()
        .filter(|r| r.is_int())
        .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
        .filter(|n| n.abs() <= 64);
    if let Some(n) = small {
        return Ok(Some(spherical_by_waves(n, z, &p, &q)?));
    }
    let order: Basic = add(&[nu.clone(), Basic::half()])?;
    Ok(Some(mul(&[spherical_factor(z)?, both(&order)?])?))
}

// ---------------------------------------------------------------------
// Airy functions
// ---------------------------------------------------------------------

pub fn airy(f: Function, z: &Basic) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, vec![z.clone()]));
    }
    evaluated_floats(airy_eval(f, z)?.unwrap_or_else(|| node(f, vec![z.clone()])))
}

/// `numerator/(3**power*gamma(gamma_argument))` (SymPy's values at 0).
fn airy_at_zero(power: (i64, i64), gamma_argument: (i64, i64), numerator: Basic) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::gamma;
    let p: Basic = Basic::rational(Int::from(power.0), Int::from(power.1))?;
    let g: Basic = gamma(&Basic::rational(
        Int::from(gamma_argument.0),
        Int::from(gamma_argument.1),
    )?)?;
    crate::core::mul::div(&numerator, &mul(&[pow(&Basic::integer(Int::from(3)), &p)?, g])?)
}

fn airy_eval(f: Function, z: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma;
    if matches!(z.head(), Head::NaN) {
        return Ok(Some(Basic::nan()));
    }
    let (at_oo, at_minus_oo): (Option<Basic>, Option<Basic>) = match f {
        Function::AiryAi => (Some(Basic::zero()), Some(Basic::zero())),
        Function::AiryBi => (Some(Basic::oo()), Some(Basic::zero())),
        // no value at -oo: Bi'(-x) oscillates with a growing amplitude
        Function::AiryBiPrime => (Some(Basic::oo()), None),
        _ => (Some(Basic::zero()), None),
    };
    if matches!(z.head(), Head::Infinity) {
        if let Some(v) = at_oo {
            return Ok(Some(v));
        }
    }
    if matches!(z.head(), Head::NegativeInfinity) {
        if let Some(v) = at_minus_oo {
            return Ok(Some(v));
        }
    }
    if is_true(z, Predicate::zero) {
        return Ok(Some(match f {
            Function::AiryAi => airy_at_zero((2, 3), (2, 3), Basic::one())?,
            Function::AiryBi => airy_at_zero((1, 6), (2, 3), Basic::one())?,
            Function::AiryAiPrime => airy_at_zero((1, 3), (1, 3), Basic::negative_one())?,
            _ => crate::core::mul::div(
                &pow(&Basic::integer(Int::from(3)), &Basic::rational(Int::ONE, Int::from(6))?)?,
                &gamma(&Basic::rational(Int::ONE, Int::from(3))?)?,
            )?,
        }));
    }
    Ok(None)
}

/// The helper `_airyais(z)`, `airyai(z)*exp(2/3*z**(3/2))`, or `_airybis(z)`,
/// `airybi(z)*exp(-2/3*z**(3/2))` (the head `f`), which makes the Airy
/// function tractable for the Gruntz algorithm at an argument going to `oo`
/// (as `_erfs` does `erf`): it varies as a power of `z` there (DLMF 9.7.5,
/// 9.7.7). Unevaluated, not SymPy's (sympy/sympy#10804) (`airyais`,
/// `airybis`).
pub fn airy_scaled(f: Function, z: &Basic) -> Basic {
    node(f, vec![z.clone()])
}

/// `exp(zeta)` for `_airyais(z)`, `exp(-zeta)` for `_airybis(z)`, `zeta =
/// 2/3*z**(3/2)`: the helper over its Airy function.
fn airy_weight(f: Function, z: &Basic) -> PolyResult<Basic> {
    let sign: i64 = if f == Function::AiryAis { 2 } else { -2 };
    let zeta: Basic = mul(&[
        Basic::rational(Int::from(sign), Int::from(3))?,
        pow(z, &Basic::rational(Int::from(3), Int::from(2))?)?,
    ])?;
    crate::functions::elementary::exponential::exp(&zeta)
}

/// The helper written with the Airy function
/// (`_AiryScaled.rewrite_intractable`).
pub fn airy_scaled_intractable(f: Function, z: &Basic) -> PolyResult<Basic> {
    let plain: Function = if f == Function::AiryAis {
        Function::AiryAi
    } else {
        Function::AiryBi
    };
    mul(&[airy(plain, z)?, airy_weight(f, z)?])
}

/// The derivative of a helper (`_AiryScaled.fdiff`).
pub fn airy_scaled_fdiff(f: Function, e: &Basic) -> PolyResult<Basic> {
    let z: &Basic = &e.args()[0];
    let slope: Basic = mul(&[pow(z, &Basic::half())?, e.clone()])?;
    if f == Function::AiryAis {
        let first: Basic = mul(&[airy(Function::AiryAiPrime, z)?, airy_weight(f, z)?])?;
        return add(&[first, slope]);
    }
    sub(&mul(&[airy(Function::AiryBiPrime, z)?, airy_weight(f, z)?])?, &slope)
}

/// The derivative of an Airy function.
pub fn airy_fdiff(f: Function, e: &Basic) -> PolyResult<Basic> {
    let z: &Basic = &e.args()[0];
    match f {
        Function::AiryAi => airy(Function::AiryAiPrime, z),
        Function::AiryBi => airy(Function::AiryBiPrime, z),
        Function::AiryAiPrime => mul(&[z.clone(), airy(Function::AiryAi, z)?]),
        _ => mul(&[z.clone(), airy(Function::AiryBi, z)?]),
    }
}

/// `f(conjugate(z))`.
pub fn airy_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    Ok(Some(airy(
        f,
        &crate::functions::elementary::complexes::conjugate(&e.args()[0])?,
    )?))
}

/// SymPy's complex parts `((f(z) + f(conj(z)))/2, I*(f(conj(z)) - f(z))/2)`.
pub fn airy_real_imag(f: Function, e: &Basic) -> PolyResult<(Basic, Basic)> {
    let z: &Basic = &e.args()[0];
    let f_z: Basic = airy(f, z)?;
    let f_conjugate: Basic = airy(f, &crate::functions::elementary::complexes::conjugate(z)?)?;
    let two: Basic = Basic::integer(Int::from(2));
    Ok((
        crate::core::mul::div(&add(&[f_z.clone(), f_conjugate.clone()])?, &two)?,
        crate::core::mul::div(&mul(&[Basic::imaginary_unit(), sub(&f_conjugate, &f_z)?])?, &two)?,
    ))
}

/// The facts: extended real for an extended real argument. (SymPy also has
/// `False` for an argument which is not real: `airyai(3.2515...*I)` is
/// `-3.3722...`.)
pub fn airy_facts(args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    if crate::core::assumptions::facts_of(&args[0]).get(&Predicate::extended_real) == Some(&true) {
        facts.set(Predicate::extended_real, true);
    }
    facts
}

/// The value of an Airy function by `0F1` (`Ai = c1*f - c2*g`, `Bi =
/// sqrt(3)*(c1*f + c2*g)` with `f = 0F1(; 2/3; z**3/9)`, `g = z*0F1(;
/// 4/3; z**3/9)`, and their derivatives), the precision raised for the
/// cancellation of the two terms.
pub fn airy_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::gamma;
    use crate::functions::special::hyper::hyper_value;
    let real: bool = is_real(&values[0]);
    if let Some(found) = airy_large(f, &values[0], prec) {
        return Some(finish(&found, prec, real));
    }
    let mut wp: usize = prec + 60;
    for _ in 0..4 {
        let raise = |v: &Complex| {
            let (re, im) = parts(v);
            complex(re.with_precision(wp).value(), im.with_precision(wp).value())
        };
        let z: Complex = raise(&values[0]);
        let third = |p: i64| &c_int(p, wp) / &c_int(3, wp);
        let w: Complex = &(&(&z * &z) * &z) / &c_int(9, wp);
        let f0f1 = |b: Complex| hyper_value(&[], std::slice::from_ref(&b), &w, wp);
        let c1: Complex = &c_int(1, wp) / &(&cube_root_power(2, wp) * &gamma(&third(2), wp)?);
        let c2: Complex = &c_int(1, wp) / &(&cube_root_power(1, wp) * &gamma(&third(1), wp)?);
        let (first, second): (Complex, Complex) = match f {
            Function::AiryAi | Function::AiryBi => (&c1 * &f0f1(third(2))?, &(&c2 * &z) * &f0f1(third(4))?),
            _ => (
                &(&c1 * &(&(&z * &z) / &c_int(2, wp))) * &f0f1(third(5))?,
                &c2 * &f0f1(third(1))?,
            ),
        };
        let value: Complex = match f {
            Function::AiryAi | Function::AiryAiPrime => &first - &second,
            _ => &crate::core::evalf::complex_sqrt(&c_int(3, wp), wp) * &(&first + &second),
        };
        let size = |v: &Complex| {
            let (a, b) = parts(v);
            // (hypot: the squares overflow beyond 2**512)
            a.to_f64().value().hypot(b.to_f64().value())
        };
        let largest: f64 = size(&first).max(size(&second));
        let lost: f64 = if largest == 0.0 {
            0.0
        } else if size(&value) == 0.0 {
            f64::INFINITY
        } else {
            (largest / size(&value)).log2().max(0.0)
        };
        if lost.is_finite() && lost + ((prec + 20) as f64) < wp as f64 {
            return Some(finish(&value, prec, real));
        }
        wp = if lost.is_finite() {
            prec + 60 + lost.ceil() as usize
        } else {
            wp * 2
        };
    }
    None
}

/// `Ai(z)` (or `Ai'(z)` with `derivative`) for `|arg(z)| <= 2*pi/3` by the
/// asymptotic series in `zeta = 2/3*z**(3/2)`: `exp(-zeta)/(2*sqrt(pi)*z**(1/4))
/// *sum((-1)**k*u_k/zeta**k)` and `-z**(1/4)*exp(-zeta)/(2*sqrt(pi))
/// *sum((-1)**k*v_k/zeta**k)`, `u_k = (6k - 5)(6k - 3)(6k - 1)/(216k(2k - 1))
/// *u_{k-1}`, `v_k = -(6k + 1)/(6k - 1)*u_k` (DLMF 9.7).
fn airy_series_at_infinity(derivative: bool, z: &Complex, wp: usize) -> Option<Complex> {
    use crate::core::evalf::complex_sqrt;
    let root: Complex = complex_sqrt(z, wp);
    let zeta: Complex = &(&(&c_int(2, wp) * z) * &root) / &c_int(3, wp);
    if parts(&zeta).0.to_f64().value().abs() > LARGEST_EXPONENT {
        return None;
    }
    let inverse: Complex = &c_int(-1, wp) / &zeta;
    let tolerance: Real = squared_tolerance(wp);
    let mut u: Complex = c_int(1, wp);
    let mut total: Complex = c_int(1, wp);
    let mut previous: Option<Real> = None;
    for k in 1..(4 * wp as i64) {
        let scale: Real = real_int(&Int::from((6 * k - 5) * (6 * k - 3) * (6 * k - 1)), wp)
            / real_int(&Int::from(216 * k * (2 * k - 1)), wp);
        u = &(&u * &inverse) * &complex_real_of(scale, wp);
        let term: Complex = if derivative {
            let ratio: Real = real_int(&Int::from(-(6 * k + 1)), wp) / real_int(&Int::from(6 * k - 1), wp);
            &u * &complex_real_of(ratio, wp)
        } else {
            u.clone()
        };
        let size: Real = modulus_squared(&term);
        if previous.as_ref().is_some_and(|p| size > *p) {
            break;
        }
        total = &total + &term;
        previous = Some(size.clone());
        if size <= tolerance {
            break;
        }
    }
    let quarter: Complex = complex_sqrt(&root, wp);
    let pi: Complex = numeric_value(&Basic::pi(), wp)?;
    let scale: Complex = &c_int(2, wp) * &complex_sqrt(&pi, wp);
    let decay: Complex = (-&zeta).exp();
    Some(if derivative {
        &(&(-&(&quarter * &decay)) / &scale) * &total
    } else {
        &(&decay / &(&scale * &quarter)) * &total
    })
}

/// The largest exponent of `e` in an Airy value: beyond it the binary
/// exponents of dashu's floats overflow (mpmath's are unbounded).
const LARGEST_EXPONENT: f64 = 1e18;

/// `exp(i*pi*k/6)`.
fn twelfth_root(k: i64, wp: usize) -> Option<Complex> {
    let pi: Complex = numeric_value(&Basic::pi(), wp)?;
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    Some((&(&(&pi * &c_int(k, wp)) / &c_int(6, wp)) * &i).exp())
}

/// The value of an Airy function of a large argument, `None` where the
/// asymptotic series does not reach the precision (its smallest term is
/// about `exp(-2|zeta|)`). Beyond `|arg(z)| = 2*pi/3` the functions are
/// combinations of `Ai` in the other sectors (DLMF 9.2.10-9.2.14; the
/// lower half-plane by conjugation): `Ai(z) = -w*Ai(z*w) - conj(w)*Ai(z*
/// conj(w))` and `Bi(z) = exp(-I*pi/6)*Ai(z*w) + exp(I*pi/6)*Ai(z*conj(w))`
/// with `w = exp(-2*I*pi/3)`, `Bi(z) = 2*exp(-I*pi/6)*Ai(z*w) + I*Ai(z)`
/// for `0 <= arg(z) <= 2*pi/3`. (The `0F1` series lose `2|zeta|` bits:
/// `airyai(30)` took 0.3 s, `airyai(101)` had no value, and the quadrature
/// of `airyai(x)**2` over `(0, oo)` a minute.)
fn airy_large(f: Function, z: &Complex, prec: usize) -> Option<Complex> {
    let size: f64 = modulus_f64(z);
    let zeta: f64 = 2.0 / 3.0 * size * size.sqrt();
    let reached: f64 = 2.0 * zeta / std::f64::consts::LN_2 - 10.0;
    if !zeta.is_finite() || reached < (prec + 20) as f64 {
        return None;
    }
    let (re, im) = parts(z);
    let lower: bool = im < Real::ZERO;
    let derivative: bool = matches!(f, Function::AiryAiPrime | Function::AiryBiPrime);
    let first_kind: bool = matches!(f, Function::AiryAi | Function::AiryAiPrime);
    // the bits of the phase and of the exponent, and those lost near a zero
    let mut wp: usize = prec + 40 + zeta.log2().max(0.0).ceil() as usize;
    for _ in 0..4 {
        let point: Complex = raise_to(
            &if lower {
                complex(re.clone(), -im.clone())
            } else {
                z.clone()
            },
            wp,
        );
        let (x, y) = parts(&point);
        let inner: bool = y.to_f64().value().atan2(x.to_f64().value()) <= 2.0 * std::f64::consts::FRAC_PI_3;
        let ai = |k: i64| airy_series_at_infinity(derivative, &(&point * &twelfth_root(k, wp)?), wp);
        // the derivative of Ai(z*exp(I*pi*k/6)) has the factor exp(I*pi*k/6)
        let factor = |own: i64, k: i64| twelfth_root(own + if derivative { k } else { 0 }, wp);
        let terms: Vec<Complex> = if first_kind && inner {
            vec![airy_series_at_infinity(derivative, &point, wp)?]
        } else if first_kind {
            vec![-&(&factor(-4, -4)? * &ai(-4)?), -&(&factor(4, 4)? * &ai(4)?)]
        } else if inner {
            let i: Complex = twelfth_root(3, wp)?;
            vec![
                &(&c_int(2, wp) * &factor(-1, -4)?) * &ai(-4)?,
                &i * &airy_series_at_infinity(derivative, &point, wp)?,
            ]
        } else {
            vec![&factor(-1, -4)? * &ai(-4)?, &factor(1, 4)? * &ai(4)?]
        };
        let mut value: Complex = c_int(0, wp);
        for t in &terms {
            value = &value + t;
        }
        // (of a real argument the imaginary parts cancel: the real part is the value)
        let kept: Real = if is_real(z) {
            let a: Real = parts(&value).0;
            &a * &a
        } else {
            modulus_squared(&value)
        };
        let mut largest: Real = modulus_squared(&terms[0]);
        for t in &terms[1..] {
            let s: Real = modulus_squared(t);
            if s > largest {
                largest = s;
            }
        }
        let share: f64 = if largest == Real::ZERO {
            1.0
        } else {
            (kept / largest).to_f64().value()
        };
        let lost: f64 = if share > 0.0 {
            (-share.log2() / 2.0).max(0.0)
        } else {
            600.0
        };
        if lost + (prec + 20) as f64 > reached {
            return None;
        }
        if lost + ((prec + 20) as f64) + zeta.log2().max(0.0) < wp as f64 {
            let (a, b) = parts(&value);
            return Some(if lower { complex(a, -b) } else { value });
        }
        wp += lost.ceil() as usize + 20;
    }
    None
}

/// `3**(k/3)`.
fn cube_root_power(k: i64, wp: usize) -> Complex {
    let three: Complex = c_int(3, wp);
    (&(&c_int(k, wp) / &three) * &three.ln()).exp()
}

// ---------------------------------------------------------------------
// marcumq
// ---------------------------------------------------------------------

pub fn marcumq(args: &[Basic]) -> PolyResult<Basic> {
    let n = || node(Function::MarcumQ, args.to_vec());
    if !evaluate() {
        return Ok(n());
    }
    evaluated_floats(marcumq_eval(&args[0], &args[1], &args[2])?.unwrap_or_else(n))
}

fn marcumq_eval(m: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::mul::div;
    use crate::functions::elementary::exponential::exp;
    use crate::functions::special::gamma_functions::{gamma, uppergamma};
    let two: Basic = Basic::integer(Int::from(2));
    let half: Basic = Basic::half();
    let zero = |e: &Basic| is_true(e, Predicate::zero);
    if zero(a) {
        if zero(m) && zero(b) {
            return Ok(Some(Basic::zero()));
        }
        let upper: Basic = uppergamma(m, &mul(&[pow(b, &two)?, half])?)?;
        return Ok(Some(div(&upper, &gamma(m)?)?));
    }
    if zero(m) && zero(b) {
        let decay: Basic = exp(&mul(&[pow(a, &two)?, half])?)?;
        return Ok(Some(sub(&Basic::one(), &div(&Basic::one(), &decay)?)?));
    }
    if a == b {
        let decay: Basic = exp(&mul(&[Basic::negative_one(), pow(a, &two)?])?)?;
        let a2: Basic = pow(a, &two)?;
        if *m == Basic::one() {
            let inner: Basic = add(&[Basic::one(), mul(&[decay, besseli(&Basic::zero(), &a2)?])?])?;
            return Ok(Some(mul(&[inner, half])?));
        }
        if *m == two {
            return Ok(Some(add(&[
                half.clone(),
                mul(&[half, decay.clone(), besseli(&Basic::zero(), &a2)?])?,
                mul(&[decay, besseli(&Basic::one(), &a2)?])?,
            ])?));
        }
    }
    Ok(None)
}

pub fn marcumq_fdiff(e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::core::mul::div;
    use crate::functions::elementary::exponential::exp;
    let (m, a, b) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    let two: Basic = Basic::integer(Int::from(2));
    if argindex == 2 {
        let next: Basic = marcumq(&[add(&[Basic::one(), m.clone()])?, a.clone(), b.clone()])?;
        return mul(&[
            a.clone(),
            add(&[neg(&marcumq(&[m.clone(), a.clone(), b.clone()])?)?, next])?,
        ]);
    }
    if argindex == 3 {
        let ratio: Basic = div(&neg(&pow(b, m)?)?, &pow(a, &sub(m, &Basic::one())?)?)?;
        let decay: Basic = exp(&div(&neg(&add(&[pow(a, &two)?, pow(b, &two)?])?)?, &two)?)?;
        return mul(&[
            ratio,
            decay,
            besseli(&sub(m, &Basic::one())?, &mul(&[a.clone(), b.clone()])?)?,
        ]);
    }
    crate::functions::special::hyper::default_fdiff(e, argindex)
}

pub fn marcumq_facts(args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    if args.iter().all(|a| is_true(a, Predicate::zero)) {
        facts.set(Predicate::zero, true);
    }
    facts
}
