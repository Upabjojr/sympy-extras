//! Port of `sympy_extras/functions/elementary/trigonometric.py`, the direct
//! functions: `sin`, `cos`, `tan`, `cot`, `sec`, `csc` (nodes of
//! [`Head::Function`]; the lower case functions evaluate), with SymPy's
//! exact values at rational multiples of `pi`, the peeling of multiples of
//! `pi/2` off sums, the compositions with the inverse functions and `atan2`
//! (`sin(asin(x)) = x`, `cos(atan(x)) = 1/sqrt(x**2 + 1)`: SymPy's forms,
//! true on the principal branches), the facts, values, conjugates and real
//! and imaginary parts.
//!
//! The arguments `oo`, `-oo` (accumulation bounds) are the error
//! `NotImplemented` until those are ported, as are the inverse functions,
//! `atan2` and `sinc`.

// PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py (SymPy 1.14),
// through sympy_extras; BSD 3-clause license, see sympy_extras/LICENSE-SymPy.

use crate::core::accumbounds::{ab_add, accum_bounds, bounds_node, everything, is_bounds, meets_points};
use crate::core::add::add;
use crate::core::assumptions::{facts_of, FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_coeff_mul, as_coefficient, is, is_rational_value, is_true};
use crate::core::float::evaluated_floats;
use crate::core::function::expand;
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::printing::could_extract_minus_sign;
use crate::error::{not_ported, PolyResult};
use crate::numbers::*;

use super::complexes::{as_real_imag, conjugate, RealImag};

use Predicate::*;

fn node(f: Function, x: Basic) -> Basic {
    Basic::new(Head::Function(f), vec![x])
}

fn pi() -> Basic {
    Basic::pi()
}

fn times_pi(c: &Rat) -> PolyResult<Basic> {
    mul(&[Basic::from_rational(c.clone()), pi()])
}

/// `a % b` of fractions (Python's, the sign of `b`).
fn fmod(a: &Rat, b: &Rat) -> Rat {
    a - b * rat_from_int(&div_floor(&numer(&(a / b)), &denom(&(a / b))))
}

fn apply(f: Function, x: &Basic) -> PolyResult<Basic> {
    if evaluate() {
        if let Some(value) = eval(f, x)? {
            return Ok(value);
        }
    }
    evaluated_floats(node(f, x.clone()))
}

pub fn sin(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Sin, x)
}

pub fn cos(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Cos, x)
}

pub fn tan(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Tan, x)
}

pub fn cot(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Cot, x)
}

pub fn sec(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Sec, x)
}

pub fn csc(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Csc, x)
}

/// `sinc(x) = sin(x)/x` (`1` at `0`), evaluated (`sinc`).
pub fn sinc(x: &Basic) -> PolyResult<Basic> {
    apply(Function::Sinc, x)
}

// PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sinc.eval
// (through sympy_extras/functions/elementary/trigonometric.py:Sinc)
fn sinc_eval(arg: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::assumptions::Predicate;
    use crate::core::expr::is;
    if is(arg, Predicate::zero) == Some(true) {
        return Ok(Some(Basic::one()));
    }
    if matches!(arg.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(Basic::zero()));
    }
    if matches!(arg.head(), Head::NaN | Head::ComplexInfinity) {
        return Ok(Some(Basic::nan()));
    }
    if could_extract_minus_sign(arg) {
        return Ok(Some(sinc(&mul(&[Basic::negative_one(), arg.clone()])?)?));
    }
    if let Some(coefficient) = pi_coeff(arg)? {
        if is(&coefficient, Predicate::integer) == Some(true) {
            if is(arg, Predicate::zero) == Some(false) {
                return Ok(Some(Basic::zero()));
            }
        } else if is(&coefficient, Predicate::integer) == Some(false)
            && is(&mul(&[Basic::int(2), coefficient.clone()])?, Predicate::integer) == Some(true)
        {
            // (SymPy does not check the first: sinc(n*pi/2), n an integer, was I/pi for n = 2)
            let exponent: Basic = crate::core::add::sub(&coefficient, &Basic::half())?;
            return Ok(Some(mul(&[
                crate::core::power::pow(&Basic::negative_one(), &exponent)?,
                crate::core::power::pow(arg, &Basic::negative_one())?,
            ])?));
        }
    }
    Ok(None)
}

/// `.eval` of one of the functions of this module.
pub fn eval(f: Function, x: &Basic) -> PolyResult<Option<Basic>> {
    match f {
        Function::Sin => sin_eval(x),
        Function::Cos => cos_eval(x),
        Function::Tan => tan_eval(x),
        Function::Cot => cot_eval(x),
        Function::Sec => reciprocal_eval(Function::Sec, Function::Cos, true, x),
        Function::Csc => reciprocal_eval(Function::Csc, Function::Sin, false, x),
        Function::Sinc => sinc_eval(x),
        _ => unreachable!("not a trigonometric function"),
    }
}

/// `c` with `arg = c*I` (`imaginary_coefficient`).
fn imaginary_coefficient(arg: &Basic) -> PolyResult<Option<Basic>> {
    as_coefficient(arg, &Basic::imaginary_unit())
}

/// The denominators whose cosines come from a product formula (`_table2`).
fn table2(q: &Int) -> Option<(i64, i64)> {
    let q: i64 = i64::try_from(q).ok()?;
    match q {
        12 => Some((3, 4)),
        20 => Some((4, 5)),
        30 => Some((5, 6)),
        15 => Some((6, 10)),
        24 => Some((6, 8)),
        40 => Some((8, 10)),
        60 => Some((20, 30)),
        120 => Some((40, 60)),
        _ => None,
    }
}

/// The coefficient of `pi` in a term (`_pi_part`).
fn pi_part(term: &Basic) -> PolyResult<Option<Basic>> {
    if *term == pi() {
        return Ok(Some(Basic::one()));
    }
    if term.is_mul() {
        if let Some(k) = term.args().iter().position(|a| *a == pi()) {
            let mut others: Vec<Basic> = term.args().to_vec();
            others.remove(k);
            return Ok(Some(mul(&others)?));
        }
    }
    Ok(None)
}

/// `(rest, m)` with `arg = rest + m*pi`, `m` a multiple of `1/2`
/// (`peeloff_pi`).
pub fn peeloff_pi(arg: &Basic) -> PolyResult<(Basic, Rat)> {
    let mut coefficient: Rat = Rat::ZERO;
    let mut rest: Vec<Basic> = Vec::new();
    let terms: Vec<Basic> = if arg.is_add() {
        arg.args().to_vec()
    } else {
        vec![arg.clone()]
    };
    for term in terms {
        match pi_part(&term)? {
            Some(k) if k.as_rational().is_some() => coefficient += k.as_rational().expect("a rational").clone(),
            _ => rest.push(term),
        }
    }
    if coefficient.is_zero() {
        return Ok((arg.clone(), Rat::ZERO));
    }
    let m1: Rat = fmod(&coefficient, &rat(1, 2));
    let m2: Rat = &coefficient - &m1;
    rest.push(times_pi(&m1)?);
    Ok((add(&rest)?, m2))
}

/// The number `c` with `arg = c*pi`, normalised into `[0, 2]`
/// (`pi_coeff`).
pub fn pi_coeff(arg: &Basic) -> PolyResult<Option<Basic>> {
    if *arg == pi() {
        return Ok(Some(Basic::one()));
    }
    if arg.as_rational().is_some_and(|v| v.is_zero()) {
        return Ok(Some(Basic::zero()));
    }
    if arg.is_mul() {
        if let Some(cx) = as_coefficient(arg, &pi())? {
            let (c, x) = as_coeff_mul(&cx);
            let Some(cv) = c.as_rational() else {
                return Ok(Some(cx));
            };
            if is_true(&x, integer) {
                let c2: Rat = fmod(cv, &rat(2, 1));
                if c2 == Rat::ONE {
                    return Ok(Some(x));
                }
                if c2.is_zero() {
                    return Ok(Some(if is(&x, even).is_some() {
                        Basic::zero()
                    } else {
                        Basic::int(2)
                    }));
                }
                return Ok(Some(mul(&[Basic::from_rational(c2), x])?));
            }
            return Ok(Some(cx));
        }
    }
    if is_true(arg, zero) {
        return Ok(Some(Basic::zero()));
    }
    Ok(None)
}

/// The Chebyshev polynomial `T_n` at `x`, expanded.
fn chebyshev_t(n: &Int, x: &Basic) -> PolyResult<Basic> {
    let mut previous: Basic = Basic::one();
    let mut current: Basic = x.clone();
    if n.is_zero() {
        return Ok(previous);
    }
    let steps: usize = usize::try_from(n).map_err(|_| not_ported("a huge Chebyshev polynomial"))? - 1;
    for _ in 0..steps {
        crate::timeout::check()?;
        let next: Basic = add(&[
            mul(&[Basic::int(2), x.clone(), current.clone()])?,
            mul(&[Basic::negative_one(), previous])?,
        ])?;
        previous = current;
        current = next;
    }
    expand(&current, true, true, true)
}

fn half_pi() -> PolyResult<Basic> {
    mul(&[Basic::pi(), Basic::half()])
}

fn pi_times(p: i64, q: i64) -> PolyResult<Basic> {
    mul(&[
        Basic::pi(),
        Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(q))?,
    ])
}

/// `sin` of accumulation bounds: the bounds reduced into a period, the
/// extrema included (`_sin_of_bounds`).
fn sin_of_bounds(arg: &Basic) -> PolyResult<Basic> {
    use crate::functions::elementary::integers::floor;
    use crate::functions::elementary::miscellaneous::{max_, min_};
    let (mut lo, mut hi) = (arg.args()[0].clone(), arg.args()[1].clone());
    let two_pi: Basic = mul(&[Basic::int(2), Basic::pi()])?;
    let d: Basic = floor(&crate::core::mul::div(&lo, &two_pi)?)?;
    let shift: Basic = mul(&[mul(&[d, Basic::int(2)])?, Basic::pi()])?;
    if !matches!(lo.head(), Head::NegativeInfinity) {
        lo = crate::core::add::sub(&lo, &shift)?;
    }
    if !matches!(hi.head(), Head::Infinity) {
        hi = crate::core::add::sub(&hi, &shift)?;
    }
    let reduced: Basic = accum_bounds(&lo, &hi)?;
    if !is_bounds(&reduced) {
        return sin(&reduced);
    }
    let maxima: bool = meets_points(&reduced, &[half_pi()?, pi_times(5, 2)?])?;
    if maxima && meets_points(&reduced, &[pi_times(3, 2)?, pi_times(7, 2)?])? {
        return Ok(bounds_node(&Basic::negative_one(), &Basic::one()));
    }
    let (a, b) = (sin(&lo)?, sin(&hi)?);
    if maxima {
        return accum_bounds(&min_(&[a, b])?, &Basic::one());
    }
    if meets_points(&reduced, &[pi_times(3, 2)?, pi_times(8, 2)?])? {
        return accum_bounds(&Basic::negative_one(), &max_(&[a, b])?);
    }
    accum_bounds(&min_(&[a.clone(), b.clone()])?, &max_(&[a, b])?)
}

/// `tan` of accumulation bounds (`_tan_of_bounds`).
fn tan_of_bounds(arg: &Basic) -> PolyResult<Basic> {
    use crate::functions::elementary::integers::floor;
    let (mut lo, mut hi) = (arg.args()[0].clone(), arg.args()[1].clone());
    let d: Basic = floor(&crate::core::mul::div(&lo, &Basic::pi())?)?;
    let shift: Basic = mul(&[d, Basic::pi()])?;
    if !matches!(lo.head(), Head::NegativeInfinity) {
        lo = crate::core::add::sub(&lo, &shift)?;
    }
    if !matches!(hi.head(), Head::Infinity) {
        hi = crate::core::add::sub(&hi, &shift)?;
    }
    let reduced: Basic = accum_bounds(&lo, &hi)?;
    if is_bounds(&reduced) && meets_points(&reduced, &[half_pi()?, pi_times(3, 2)?])? {
        return Ok(everything());
    }
    accum_bounds(&tan(&lo)?, &tan(&hi)?)
}

fn is_zero_value(e: &Basic) -> bool {
    e.as_rational().is_some_and(|v| v.is_zero())
}

fn sin_eval(arg: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(arg.head(), Head::NaN | Head::ComplexInfinity) {
        return Ok(Some(Basic::nan()));
    }
    if is_zero_value(arg) {
        return Ok(Some(Basic::zero()));
    }
    if matches!(arg.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(bounds_node(&Basic::negative_one(), &Basic::one())));
    }
    if is_bounds(arg) {
        return Ok(Some(sin_of_bounds(arg)?));
    }
    if could_extract_minus_sign(arg) {
        return Ok(Some(mul(&[
            Basic::negative_one(),
            sin(&mul(&[Basic::negative_one(), arg.clone()])?)?,
        ])?));
    }
    if let Some(c) = imaginary_coefficient(arg)? {
        return Ok(Some(mul(&[Basic::imaginary_unit(), super::hyperbolic::sinh(&c)?])?));
    }
    if let Some(coefficient) = pi_coeff(arg)? {
        if is_true(&coefficient, integer) {
            return Ok(Some(Basic::zero()));
        }
        if is_true(&mul(&[Basic::int(2), coefficient.clone()])?, integer)
            && crate::core::expr::is_false(&coefficient, even)
        {
            return Ok(Some(pow(
                &Basic::negative_one(),
                &add(&[coefficient, Basic::from_rational(rat(-1, 2))])?,
            )?));
        }
        let Some(c) = coefficient.as_rational() else {
            let narg: Basic = mul(&[coefficient, pi()])?;
            return if narg != *arg { Ok(Some(sin(&narg)?)) } else { Ok(None) };
        };
        let x: Rat = fmod(c, &rat(2, 1));
        if x > Rat::ONE {
            return Ok(Some(mul(&[
                Basic::negative_one(),
                sin(&times_pi(&fmod(&x, &Rat::ONE))?)?,
            ])?));
        }
        if &x * rat(2, 1) > Rat::ONE {
            return Ok(Some(sin(&times_pi(&(Rat::ONE - &x))?)?));
        }
        let narg: Basic = times_pi(&fmod(&(c + rat(3, 2)), &rat(2, 1)))?;
        let result: Basic = cos(&narg)?;
        if !result.is_function(Function::Cos) {
            return Ok(Some(result));
        }
        let angle: Basic = mul(&[coefficient, pi()])?;
        if angle != *arg {
            return Ok(Some(sin(&angle)?));
        }
        return Ok(None);
    }
    if arg.is_add() {
        let (rest, m) = peeloff_pi(arg)?;
        if !m.is_zero() {
            let multiple: Basic = times_pi(&m)?;
            return Ok(Some(add(&[
                mul(&[sin(&multiple)?, cos(&rest)?])?,
                mul(&[cos(&multiple)?, sin(&rest)?])?,
            ])?));
        }
    }
    if is_true(arg, zero) {
        return Ok(Some(Basic::zero()));
    }
    of_inverse(Function::Sin, arg)
}

fn cos_eval(arg: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(arg.head(), Head::NaN | Head::ComplexInfinity) {
        return Ok(Some(Basic::nan()));
    }
    if is_zero_value(arg) {
        return Ok(Some(Basic::one()));
    }
    if matches!(arg.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(bounds_node(&Basic::negative_one(), &Basic::one())));
    }
    if is_bounds(arg) {
        return Ok(Some(sin(&ab_add(arg, &half_pi()?)?)?));
    }
    if is_true(arg, extended_real) && crate::core::expr::is_false(arg, finite) {
        return Ok(Some(bounds_node(&Basic::negative_one(), &Basic::one())));
    }
    if could_extract_minus_sign(arg) {
        return Ok(Some(cos(&mul(&[Basic::negative_one(), arg.clone()])?)?));
    }
    if let Some(c) = imaginary_coefficient(arg)? {
        return Ok(Some(super::hyperbolic::cosh(&c)?));
    }
    if let Some(coefficient) = pi_coeff(arg)? {
        if is_true(&coefficient, integer) {
            return Ok(Some(pow(&Basic::negative_one(), &coefficient)?));
        }
        if is_true(&mul(&[Basic::int(2), coefficient.clone()])?, integer)
            && crate::core::expr::is_false(&coefficient, even)
        {
            return Ok(Some(Basic::zero()));
        }
        let Some(c) = coefficient.as_rational().cloned() else {
            let narg: Basic = mul(&[coefficient, pi()])?;
            return if narg != *arg { Ok(Some(cos(&narg)?)) } else { Ok(None) };
        };
        let q: Int = denom(&c);
        let p: Int = mod_floor(&numer(&c), &(&q * int(2)));
        if p > q {
            return Ok(Some(mul(&[Basic::negative_one(), cos(&times_pi(&(&c - Rat::ONE))?)?])?));
        }
        if &p * int(2) > q {
            return Ok(Some(mul(&[Basic::negative_one(), cos(&times_pi(&(Rat::ONE - &c))?)?])?));
        }
        if let Some((a, b)) = table2(&q) {
            let angle_a: Basic = times_pi(&rat_from_parts(p.clone(), int(a)))?;
            let angle_b: Basic = times_pi(&rat_from_parts(p.clone(), int(b)))?;
            let half_pi: Basic = mul(&[Basic::half(), pi()])?;
            let value_a: Basic = cos(&angle_a)?;
            let value_b: Basic = cos(&angle_b)?;
            let complement_a: Basic = cos(&add(&[half_pi.clone(), mul(&[Basic::negative_one(), angle_a])?])?)?;
            let complement_b: Basic = cos(&add(&[half_pi, mul(&[Basic::negative_one(), angle_b])?])?)?;
            if [&value_a, &value_b, &complement_a, &complement_b]
                .iter()
                .any(|v| v.is_function(Function::Cos))
            {
                return Ok(None);
            }
            return Ok(Some(add(&[
                mul(&[value_a, value_b])?,
                mul(&[complement_a, complement_b])?,
            ])?));
        }
        if q > int(12) {
            return Ok(None);
        }
        if q == int(3) {
            return Ok(Some(chebyshev_t(&numer(&c), &Basic::half())?));
        }
        if q == int(5) {
            let x: Basic = mul(&[
                add(&[pow(&Basic::int(5), &Basic::half())?, Basic::one()])?,
                Basic::from_rational(rat(1, 4)),
            ])?;
            return Ok(Some(chebyshev_t(&numer(&c), &x)?));
        }
        if mod_floor(&q, &int(2)).is_zero() {
            let doubled: Basic = cos(&times_pi(&(&c * rat(2, 1)))?)?;
            if doubled.is_function(Function::Cos) {
                return Ok(None);
            }
            let x: Rat = (&c * rat(2, 1) + Rat::ONE) / rat(2, 1);
            let magnitude: Rat = if rat_is_negative(&x) { -x.clone() } else { x.clone() };
            let truncated: Int = div_floor(&numer(&magnitude), &denom(&magnitude));
            let sign: i64 = if mod_floor(&truncated, &int(2)).is_zero() {
                1
            } else {
                -1
            };
            let root: Basic = pow(&mul(&[add(&[Basic::one(), doubled])?, Basic::half()])?, &Basic::half())?;
            return Ok(Some(mul(&[Basic::int(sign), root])?));
        }
        return Ok(None);
    }
    if arg.is_add() {
        let (rest, m) = peeloff_pi(arg)?;
        if !m.is_zero() {
            let multiple: Basic = times_pi(&m)?;
            return Ok(Some(add(&[
                mul(&[cos(&multiple)?, cos(&rest)?])?,
                mul(&[Basic::negative_one(), sin(&multiple)?, sin(&rest)?])?,
            ])?));
        }
    }
    if is_true(arg, zero) {
        return Ok(Some(Basic::one()));
    }
    of_inverse(Function::Cos, arg)
}

/// `tan(n*pi/10)` for `n = 1, ..., 4` (`_tan_table10`).
fn tan_table10(n: i64) -> PolyResult<Basic> {
    let five: Basic = pow(&Basic::int(5), &Basic::half())?;
    let (a, b): (i64, Rat) = match n {
        1 => (1, rat(-2, 5)),
        2 => (5, rat(-2, 1)),
        3 => (1, rat(2, 5)),
        _ => (5, rat(2, 1)),
    };
    pow(
        &add(&[Basic::int(a), mul(&[Basic::from_rational(b), five])?])?,
        &Basic::half(),
    )
}

/// `cos(narg)` and `cos(narg - pi/2)` when neither stays a node.
fn cos_and_shifted(narg: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let c_value: Basic = cos(narg)?;
    let shifted: Basic = add(&[narg.clone(), mul(&[Basic::from_rational(rat(-1, 2)), pi()])?])?;
    let s_value: Basic = cos(&shifted)?;
    if c_value.is_function(Function::Cos) || s_value.is_function(Function::Cos) {
        return Ok(None);
    }
    Ok(Some((c_value, s_value)))
}

fn tan_eval(arg: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(arg.head(), Head::NaN | Head::ComplexInfinity) {
        return Ok(Some(Basic::nan()));
    }
    if is_zero_value(arg) {
        return Ok(Some(Basic::zero()));
    }
    if matches!(arg.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(everything()));
    }
    if is_bounds(arg) {
        return Ok(Some(tan_of_bounds(arg)?));
    }
    if could_extract_minus_sign(arg) {
        return Ok(Some(mul(&[
            Basic::negative_one(),
            tan(&mul(&[Basic::negative_one(), arg.clone()])?)?,
        ])?));
    }
    if let Some(c) = imaginary_coefficient(arg)? {
        return Ok(Some(mul(&[Basic::imaginary_unit(), super::hyperbolic::tanh(&c)?])?));
    }
    if let Some(coefficient) = pi_coeff(arg)? {
        if is_true(&coefficient, integer) {
            return Ok(Some(Basic::zero()));
        }
        let Some(c) = coefficient.as_rational().cloned() else {
            let narg: Basic = mul(&[coefficient, pi()])?;
            return if narg != *arg { Ok(Some(tan(&narg)?)) } else { Ok(None) };
        };
        let q: Int = denom(&c);
        let p: Int = mod_floor(&numer(&c), &q);
        if q == int(5) || q == int(10) {
            let n: i64 = i64::try_from(&div_floor(&(&p * int(10)), &q)).expect("a small index");
            if n > 5 {
                return Ok(Some(mul(&[Basic::negative_one(), tan_table10(10 - n)?])?));
            }
            return Ok(Some(tan_table10(n)?));
        }
        if mod_floor(&q, &int(2)).is_zero() {
            if let Some((c_value, s_value)) = cos_and_shifted(&times_pi(&(&c * rat(2, 1)))?)? {
                if is_zero_value(&s_value) {
                    return Ok(Some(Basic::zoo()));
                }
                let inverse: Basic = pow(&s_value, &Basic::negative_one())?;
                return Ok(Some(add(&[
                    inverse.clone(),
                    mul(&[Basic::negative_one(), c_value, inverse])?,
                ])?));
            }
        }
        if let Some((a, b)) = table2(&q) {
            let value_a: Basic = tan(&times_pi(&rat_from_parts(p.clone(), int(a)))?)?;
            let value_b: Basic = tan(&times_pi(&rat_from_parts(p.clone(), int(b)))?)?;
            if value_a.is_function(Function::Tan) || value_b.is_function(Function::Tan) {
                return Ok(None);
            }
            let numerator: Basic = add(&[value_a.clone(), mul(&[Basic::negative_one(), value_b.clone()])?])?;
            let denominator: Basic = add(&[Basic::one(), mul(&[value_a, value_b])?])?;
            return Ok(Some(mul(&[numerator, pow(&denominator, &Basic::negative_one())?])?));
        }
        let reduced: Rat = fmod(&(&c + rat(1, 2)), &Rat::ONE) - rat(1, 2);
        let narg: Basic = times_pi(&reduced)?;
        if let Some((c_value, s_value)) = cos_and_shifted(&narg)? {
            if is_zero_value(&c_value) {
                return Ok(Some(Basic::zoo()));
            }
            return Ok(Some(mul(&[s_value, pow(&c_value, &Basic::negative_one())?])?));
        }
        if narg != *arg {
            return Ok(Some(tan(&narg)?));
        }
        return Ok(None);
    }
    if arg.is_add() {
        let (rest, m) = peeloff_pi(arg)?;
        if !m.is_zero() {
            return Ok(Some(if m.is_int() {
                tan(&rest)?
            } else {
                mul(&[Basic::negative_one(), cot(&rest)?])?
            }));
        }
    }
    if is_true(arg, zero) {
        return Ok(Some(Basic::zero()));
    }
    of_inverse(Function::Tan, arg)
}

fn cot_eval(arg: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(arg.head(), Head::NaN | Head::ComplexInfinity) {
        return Ok(Some(Basic::nan()));
    }
    if is_zero_value(arg) {
        return Ok(Some(Basic::zoo()));
    }
    if matches!(arg.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(everything()));
    }
    if is_bounds(arg) {
        return Ok(Some(mul(&[Basic::negative_one(), tan(&ab_add(arg, &half_pi()?)?)?])?));
    }
    if could_extract_minus_sign(arg) {
        return Ok(Some(mul(&[
            Basic::negative_one(),
            cot(&mul(&[Basic::negative_one(), arg.clone()])?)?,
        ])?));
    }
    if let Some(c) = imaginary_coefficient(arg)? {
        return Ok(Some(mul(&[
            Basic::negative_one(),
            Basic::imaginary_unit(),
            super::hyperbolic::coth(&c)?,
        ])?));
    }
    if let Some(coefficient) = pi_coeff(arg)? {
        if is_true(&coefficient, integer) {
            return Ok(Some(Basic::zoo()));
        }
        let Some(c) = coefficient.as_rational().cloned() else {
            let narg: Basic = mul(&[coefficient, pi()])?;
            return if narg != *arg { Ok(Some(cot(&narg)?)) } else { Ok(None) };
        };
        let q: Int = denom(&c);
        if q == int(5) || q == int(10) {
            let half_pi: Basic = mul(&[Basic::half(), pi()])?;
            return Ok(Some(tan(&add(&[
                half_pi,
                mul(&[Basic::negative_one(), arg.clone()])?,
            ])?)?));
        }
        if q > int(2) && mod_floor(&q, &int(2)).is_zero() {
            if let Some((c_value, s_value)) = cos_and_shifted(&times_pi(&(&c * rat(2, 1)))?)? {
                let inverse: Basic = pow(&s_value, &Basic::negative_one())?;
                return Ok(Some(add(&[inverse.clone(), mul(&[c_value, inverse])?])?));
            }
        }
        let p: Int = mod_floor(&numer(&c), &q);
        if let Some((a, b)) = table2(&q) {
            let value_a: Basic = cot(&times_pi(&rat_from_parts(p.clone(), int(a)))?)?;
            let value_b: Basic = cot(&times_pi(&rat_from_parts(p.clone(), int(b)))?)?;
            if value_a.is_function(Function::Cot) || value_b.is_function(Function::Cot) {
                return Ok(None);
            }
            let numerator: Basic = add(&[Basic::one(), mul(&[value_a.clone(), value_b.clone()])?])?;
            let denominator: Basic = add(&[value_b, mul(&[Basic::negative_one(), value_a])?])?;
            return Ok(Some(mul(&[numerator, pow(&denominator, &Basic::negative_one())?])?));
        }
        let reduced: Rat = fmod(&(&c + rat(1, 2)), &Rat::ONE) - rat(1, 2);
        let narg: Basic = times_pi(&reduced)?;
        if let Some((c_value, s_value)) = cos_and_shifted(&narg)? {
            if is_zero_value(&s_value) {
                return Ok(Some(Basic::zoo()));
            }
            return Ok(Some(mul(&[c_value, pow(&s_value, &Basic::negative_one())?])?));
        }
        if narg != *arg {
            return Ok(Some(cot(&narg)?));
        }
        return Ok(None);
    }
    if arg.is_add() {
        let (rest, m) = peeloff_pi(arg)?;
        if !m.is_zero() {
            return Ok(Some(if m.is_int() {
                cot(&rest)?
            } else {
                mul(&[Basic::negative_one(), tan(&rest)?])?
            }));
        }
    }
    if is_true(arg, zero) {
        return Ok(Some(Basic::zoo()));
    }
    of_inverse(Function::Cot, arg)
}

/// `1 + x**2` (`sign` 1) or `1 - x**2` (`sign` -1), its square root.
pub(super) fn root_of_square(x: &Basic, sign: i64) -> PolyResult<Basic> {
    let square: Basic = pow(x, &Basic::int(2))?;
    let term: Basic = if sign < 0 {
        mul(&[Basic::negative_one(), square])?
    } else {
        square
    };
    pow(&add(&[Basic::one(), term])?, &Basic::half())
}

/// `sqrt(1 + 1/x**2)` (`sign` 1) or `sqrt(1 - 1/x**2)` (`sign` -1).
pub(super) fn root_of_inverse_square(x: &Basic, sign: i64) -> PolyResult<Basic> {
    let square: Basic = div(&Basic::int(sign), &pow(x, &Basic::int(2))?)?;
    pow(&add(&[Basic::one(), square])?, &Basic::half())
}

/// `sin`, `cos`, `tan` or `cot` (`f`) of an inverse trigonometric function or
/// of `atan2`: SymPy's algebraic forms, which hold on the principal branches
/// of the inverse functions (`cos(atan(x)) = 1/sqrt(x**2 + 1)`, `tan(acos(x))
/// = sqrt(1 - x**2)/x`; `sin(acot(x)) = 1/(x*sqrt(1 + 1/x**2))`, not
/// `1/sqrt(x**2 + 1)`, which is wrong for `re(x) < 0`); `None` for another
/// argument (`_of_inverse`).
// PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sin.eval, cos.eval, tan.eval, cot.eval (the inverse functions)
fn of_inverse(f: Function, arg: &Basic) -> PolyResult<Option<Basic>> {
    let Head::Function(inner) = arg.head() else {
        return Ok(None);
    };
    let one: Basic = Basic::one();
    if *inner == Function::Atan2 {
        let (y, x) = (&arg.args()[0], &arg.args()[1]);
        let r = || -> PolyResult<Basic> {
            pow(
                &add(&[pow(x, &Basic::int(2))?, pow(y, &Basic::int(2))?])?,
                &Basic::half(),
            )
        };
        return Ok(Some(match f {
            Function::Sin => div(y, &r()?)?,
            Function::Cos => div(x, &r()?)?,
            Function::Tan => div(y, x)?,
            _ => div(x, y)?,
        }));
    }
    if !matches!(
        inner,
        Function::Asin | Function::Acos | Function::Atan | Function::Acot | Function::Asec | Function::Acsc
    ) {
        return Ok(None);
    }
    let x: &Basic = &arg.args()[0];
    let over = |e: &Basic| div(&one, e);
    let value: Basic = match inner {
        Function::Asin => {
            let root: Basic = root_of_square(x, -1)?;
            match f {
                Function::Sin => x.clone(),
                Function::Cos => root,
                Function::Tan => div(x, &root)?,
                _ => div(&root, x)?,
            }
        }
        Function::Acos => {
            let root: Basic = root_of_square(x, -1)?;
            match f {
                Function::Sin => root,
                Function::Cos => x.clone(),
                Function::Tan => div(&root, x)?,
                _ => div(x, &root)?,
            }
        }
        Function::Atan => {
            let root: Basic = root_of_square(x, 1)?;
            match f {
                Function::Sin => div(x, &root)?,
                Function::Cos => over(&root)?,
                Function::Tan => x.clone(),
                _ => over(x)?,
            }
        }
        Function::Acot => {
            let root: Basic = root_of_inverse_square(x, 1)?;
            match f {
                Function::Sin => over(&mul(&[root, x.clone()])?)?,
                Function::Cos => over(&root)?,
                Function::Tan => over(x)?,
                _ => x.clone(),
            }
        }
        Function::Asec => {
            let root: Basic = root_of_inverse_square(x, -1)?;
            match f {
                Function::Sin => root,
                Function::Cos => over(x)?,
                Function::Tan => mul(&[root, x.clone()])?,
                _ => over(&mul(&[root, x.clone()])?)?,
            }
        }
        _ => {
            let root: Basic = root_of_inverse_square(x, -1)?;
            match f {
                Function::Sin => over(x)?,
                Function::Cos => root,
                Function::Tan => over(&mul(&[root, x.clone()])?)?,
                _ => mul(&[root, x.clone()])?,
            }
        }
    };
    Ok(Some(value))
}

/// `1/t` with `sec` for a cosine and `csc` for a sine (`_reciprocal_value`).
fn reciprocal_value(t: &Basic) -> PolyResult<Basic> {
    let negated: Basic = mul(&[Basic::negative_one(), t.clone()])?;
    for (partner, reciprocal) in [(Function::Cos, Function::Sec), (Function::Sin, Function::Csc)] {
        if t.is_function(partner) {
            return Ok(node(reciprocal, t.args()[0].clone()));
        }
        if negated.is_function(partner) {
            return mul(&[Basic::negative_one(), node(reciprocal, negated.args()[0].clone())]);
        }
    }
    pow(t, &Basic::negative_one())
}

/// The evaluation of `sec` and `csc` through that of the partner
/// (`ReciprocalTrigonometricFunction.eval`).
fn reciprocal_eval(f: Function, partner: Function, even_function: bool, arg: &Basic) -> PolyResult<Option<Basic>> {
    if could_extract_minus_sign(arg) {
        let flipped: Basic = apply(f, &mul(&[Basic::negative_one(), arg.clone()])?)?;
        return Ok(Some(if even_function {
            flipped
        } else {
            mul(&[Basic::negative_one(), flipped])?
        }));
    }
    if let Some(coefficient) = pi_coeff(arg)? {
        if let Some(c) = coefficient.as_rational().cloned() {
            if !is_true(&mul(&[Basic::int(2), coefficient])?, integer) {
                let q: Int = denom(&c);
                let p: Int = mod_floor(&numer(&c), &(&q * int(2)));
                if p > q {
                    return Ok(Some(mul(&[
                        Basic::negative_one(),
                        apply(f, &times_pi(&(&c - Rat::ONE))?)?,
                    ])?));
                }
                if &p * int(2) > q {
                    let narg: Basic = times_pi(&(Rat::ONE - &c))?;
                    let value: Basic = apply(f, &narg)?;
                    return Ok(Some(if even_function {
                        mul(&[Basic::negative_one(), value])?
                    } else {
                        value
                    }));
                }
            }
        }
    }
    // sec(asec(x)) = x, csc(acsc(x)) = x (SymPy's arg.inverse() == cls)
    if (f == Function::Sec && arg.is_function(Function::Asec))
        || (f == Function::Csc && arg.is_function(Function::Acsc))
    {
        return Ok(Some(arg.args()[0].clone()));
    }
    match eval(partner, arg)? {
        Some(t) => Ok(Some(reciprocal_value(&t)?)),
        None => Ok(None),
    }
}

// ---------------------------------------------------------------------
// facts, conjugates, parts

/// The facts shared by the trigonometric functions (`_trig_facts`): a
/// nonzero rational (algebraic) argument gives an irrational
/// (transcendental) value, a rational multiple of `pi` an algebraic one,
/// unless it may be a pole: `pole` is the multiple of `pi` (modulo `pi`)
/// where the function is infinite, `1/2` for `tan` and `sec`, `0` for `cot`
/// and `csc` (SymPy says `tan(pi*a)` is algebraic and finite for a rational
/// `a`, which is `zoo` at `a = 1/2`).
fn trig_facts(arg: &Basic, pole: Option<Rat>) -> FactList {
    let a = facts_of(arg);
    let mut facts: FactList = FactList::new();
    facts.set(commutative, true);
    if a.get(&zero) == Some(&false) {
        if a.get(&rational) == Some(&true) {
            facts.set(rational, false);
        }
        if a.get(&algebraic) == Some(&true) {
            facts.set(algebraic, false);
        }
    }
    if let Ok(Some(c)) = pi_coeff(arg) {
        let off_pole: bool = match pole {
            None => true,
            Some(p) => add(&[c.clone(), Basic::from_rational(-p)])
                .is_ok_and(|shifted| facts_of(&shifted).get(&integer) == Some(&false)),
        };
        if is_true(&c, rational) && off_pole {
            facts.set(algebraic, true);
        }
    }
    facts
}

/// The facts of a node of this module (`_eval_facts`).
/// The facts of `sinc(a)` (`Sinc._eval_facts`): real and finite for a real
/// or an imaginary argument, zero at the nonzero multiples of `pi`, at
/// infinity, and not zero at a number plus a multiple of `pi`.
pub fn sinc_facts(a: &Basic) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(commutative, true);
    let af = facts_of(a);
    let yes = |p: Predicate| af.get(&p) == Some(&true);
    if yes(extended_real) || yes(imaginary) {
        facts.update(&[(real, true), (finite, true)]);
    }
    if yes(infinite) {
        facts.set(zero, true);
    } else if let Ok((rest, multiple)) = peeloff_pi(a) {
        let rest_zero: bool = facts_of(&rest).get(&zero) == Some(&true);
        let integral: bool = multiple.is_int();
        if rest_zero {
            if integral {
                facts.set(zero, multiple != Rat::from(0));
            }
        } else if rest.is_number_class() && integral {
            facts.set(zero, false);
        }
    }
    facts
}

pub fn trigonometric_facts(f: Function, arg: &Basic) -> FactList {
    let pole: Option<Rat> = match f {
        Function::Tan | Function::Sec => Some(rat(1, 2)),
        Function::Cot | Function::Csc => Some(Rat::from(0)),
        _ => None,
    };
    let mut facts: FactList = trig_facts(arg, pole);
    let a = facts_of(arg);
    let yes = |p: Predicate| a.get(&p) == Some(&true);
    match f {
        Function::Sin | Function::Cos => {
            if yes(extended_real) {
                facts.update(&[(extended_real, true), (finite, true)]);
            }
            if yes(real) {
                facts.set(real, true);
            }
            if yes(extended_real) || yes(complex) {
                facts.set(complex, true);
            }
        }
        Function::Tan => {
            if let Some(v) = a.get(&extended_real) {
                facts.set(extended_real, *v);
            }
            let off_pole: bool = mul(&[arg.clone(), pow(&pi(), &Basic::negative_one()).expect("1/pi")])
                .and_then(|q| add(&[q, Basic::from_rational(rat(-1, 2))]))
                .map(|shifted| crate::core::expr::is_false(&shifted, integer))
                .unwrap_or(false);
            if yes(real) && off_pole {
                facts.update(&[(real, true), (finite, true), (complex, true)]);
            }
            if yes(imaginary) {
                facts.set(finite, true);
            }
        }
        _ => {}
    }
    facts
}

/// The conjugate of a node of this module: the function of the conjugate.
pub fn trigonometric_conjugate(f: Function, arg: &Basic) -> PolyResult<Basic> {
    apply(f, &conjugate(arg)?)
}

/// The parts of the argument (`_argument_parts`), expanded when `deep`.
fn argument_parts(
    arg: &Basic,
    deep: bool,
    hints: Option<&crate::core::function::Hints>,
) -> PolyResult<Option<RealImag>> {
    use crate::core::function::expand_with_hints;
    if is_true(arg, extended_real) {
        return Ok(Some((
            if deep {
                expand_with_hints(arg, hints, Some(false))?
            } else {
                arg.clone()
            },
            Basic::zero(),
        )));
    }
    let expanded: Basic = if deep {
        expand_with_hints(arg, hints, None)?
    } else {
        arg.clone()
    };
    as_real_imag(&expanded, true, None)
}

/// The real and imaginary parts of a node of this module
/// (`_eval_as_real_imag`).
pub fn trigonometric_real_imag(
    f: Function,
    arg: &Basic,
    deep: bool,
    hints: Option<&crate::core::function::Hints>,
) -> PolyResult<Option<RealImag>> {
    match f {
        Function::Sec => return as_real_imag(&pow(&cos(arg)?, &Basic::negative_one())?, deep, None),
        Function::Csc => return as_real_imag(&pow(&sin(arg)?, &Basic::negative_one())?, deep, None),
        _ => {}
    }
    let Some((r, i)) = argument_parts(arg, deep, hints)? else {
        return Ok(None);
    };
    use super::hyperbolic::{cosh, sinh};
    let two = |e: &Basic| mul(&[Basic::int(2), e.clone()]);
    Ok(Some(match f {
        Function::Sin => (mul(&[sin(&r)?, cosh(&i)?])?, mul(&[cos(&r)?, sinh(&i)?])?),
        Function::Cos => (
            mul(&[cos(&r)?, cosh(&i)?])?,
            mul(&[Basic::negative_one(), sin(&r)?, sinh(&i)?])?,
        ),
        Function::Tan => {
            if is_rational_value(&i, 0) {
                (tan(&r)?, Basic::zero())
            } else {
                let denominator: Basic = pow(&add(&[cos(&two(&r)?)?, cosh(&two(&i)?)?])?, &Basic::negative_one())?;
                (
                    mul(&[sin(&two(&r)?)?, denominator.clone()])?,
                    mul(&[sinh(&two(&i)?)?, denominator])?,
                )
            }
        }
        Function::Cot => {
            if is_rational_value(&i, 0) {
                (cot(&r)?, Basic::zero())
            } else {
                let difference: Basic = add(&[cos(&two(&r)?)?, mul(&[Basic::negative_one(), cosh(&two(&i)?)?])?])?;
                let denominator: Basic = pow(&difference, &Basic::negative_one())?;
                (
                    mul(&[Basic::negative_one(), sin(&two(&r)?)?, denominator.clone()])?,
                    mul(&[sinh(&two(&i)?)?, denominator])?,
                )
            }
        }
        _ => unreachable!("not a trigonometric function"),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;
    use crate::core::Symbol;

    #[test]
    fn module_examples() {
        let x: Basic = Symbol::new("x", &[]).0;
        let at = |c: Rat| times_pi(&c).unwrap();
        let show = |e: PolyResult<Basic>| sstr(&e.unwrap());
        assert_eq!(show(sin(&at(rat(1, 6)))), "1/2");
        assert_eq!(show(cos(&at(rat(1, 4)))), "sqrt(2)/2");
        assert_eq!(show(tan(&at(rat(1, 3)))), "sqrt(3)");
        assert_eq!(show(cos(&at(rat(1, 5)))), "1/4 + sqrt(5)/4");
        assert_eq!(show(sin(&mul(&[Basic::negative_one(), x.clone()]).unwrap())), "-sin(x)");
        assert_eq!(show(cos(&add(&[x.clone(), pi()]).unwrap())), "-cos(x)");
        assert_eq!(show(cot(&at(rat(1, 6)))), "sqrt(3)");
        assert_eq!(show(csc(&at(rat(1, 6)))), "2");
    }
}
