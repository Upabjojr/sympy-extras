//! Port of `sympy_extras/integrals/meijer_sheets.py`: the sheets of the
//! values given by the theorems on Meijer G-functions when the integrand has
//! parameters which are not positive.
//!
//! The theorems of [`crate::integrals::meijerint`] give the integral of a
//! product of G-functions as a G-function `C*G(eta)` of a *polar* argument:
//! the parameters which are not known to be positive enter it through
//! `polar_lift(p)`, and `eta` carries the sheet of the Riemann surface of the
//! logarithm on which the G-function is to be read
//! (`exp_polar(2*I*pi)*polar_lift(b)**2/4` for the integral of `exp(b*x**2 -
//! x**4)` over `(0, oo)`). That G-function is right on every sheet (our
//! numerical evaluation of a G-function of a polar argument follows the
//! sheet). Its expansion by `hyperexpand` and `unpolarify`, however, is a
//! formula of principal branches (`sqrt(b)`, `besseli(1/4, b**2/8)`): it is
//! the integral near the positive values of the parameters, and its analytic
//! continuation, but only as far as the principal branches of its functions do
//! not jump (sympy/sympy#32178 MD1, MD2: the formula of `b > 0` for every `b`,
//! `expint(1, a*c)` on the principal sheet where `arg(a) + arg(c)` is beyond
//! `pi`).
//!
//! [`sheet_condition`] decides whether a value needs a restriction:
//!
//! 1. the *sector* of the value: each function with a branch point in the
//!    value has a *cut argument* `u` (the argument of `log`, `Ei`, `expint`,
//!    `besselk`, ..., the base of a fractional power, `1 - z` for `polylog`
//!    and the Gauss function); when every `u` which contains parameters is a
//!    monomial `c*prod(p_j**k_j)` (`c` a number, possibly polar, or positive),
//!    the value is analytic where every angle `arg(c) + sum(k_j*arg(p_j))` lies
//!    in `(-pi, pi)`, a region which is connected and contains the positive
//!    values of the parameters: there it is the integral, by the identity
//!    theorem;
//! 2. the value is compared with the G-function at sample values of the
//!    parameters (several signs and complex values of each, on both sides of
//!    the cuts) where the condition of the theorem holds and which are outside
//!    the sector (all of them when there is no sector); when they agree, the
//!    value stands as it is;
//! 3. when they differ, the condition gets the sector, or, when there is no
//!    sector or the value differs inside it too, the principal sheets of the
//!    G-functions whose series have logarithms (parameters which differ by
//!    integers), or else the condition that the parameters are positive, each
//!    checked at the samples inside; failing all, the value is refused. The
//!    numerical value of such a G-function off its principal sheet is not
//!    trusted (the continuation of the logarithms of its series is not
//!    followed: the transform of `bessely(0, (1/2 + I)*t)`, LT3 of
//!    sympy/sympy#32173): a sample there decides nothing.
//!
//! A real parameter has only the signs: the condition is then that it is
//! positive, and the cases of
//! [`crate::integrals::meijer_substitutions::sign_cases`] give the value for
//! the other sign. The comparisons are numerical checks (the settings): they
//! only restrict a value, and nothing changes when they are off.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use super::expression::ex;
use super::meijerint::*;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_expr};
use crate::core::symbol::{name_key, Dummy};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{numer, rat_is_negative, Int, Rat};

type R = PolyResult<Basic>;

/// The functions which are entire or meromorphic in their arguments: no cut
/// (`_NO_CUT`).
const NO_CUT: [Function; 25] = [
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
    Function::Erf,
    Function::Erfc,
    Function::Erfi,
    Function::Si,
    Function::Shi,
    Function::FresnelS,
    Function::FresnelC,
    Function::AiryAi,
    Function::AiryBi,
    Function::AiryAiPrime,
    Function::AiryBiPrime,
    Function::Gamma,
];

/// The functions which are not analytic in their arguments (`_NOT_ANALYTIC`).
const NOT_ANALYTIC: [Function; 7] = [
    Function::Abs,
    Function::Arg,
    Function::Re,
    Function::Im,
    Function::Conjugate,
    Function::Sign,
    Function::Heaviside,
];

/// The most points at which the value is compared with the G-function,
/// outside the sector and inside a restriction.
const OUTSIDE_POINTS: usize = 4;
const INSIDE_POINTS: usize = 3;

/// The most sample points tried for the condition.
const MAX_SAMPLES: usize = 128;

/// The sample values of a positive parameter (`_POSITIVE`).
fn positive_samples() -> Vec<Basic> {
    vec![rational(3, 5), rational(5, 2), rational(7, 3)]
}

/// The sample values of a real parameter (`_REAL`).
fn real_samples() -> Vec<Basic> {
    vec![rational(3, 5), rational(-7, 4), rational(5, 2), rational(-2, 3)]
}

/// The sample values of a complex parameter: positive, real, complex (both
/// sides of the negative axis, the imaginary axis, moduli below and above 1)
/// (`_COMPLEX`).
fn complex_samples() -> PolyResult<Vec<Basic>> {
    let i: Basic = imag();
    let times_i = |n: i64| ex(&i) * n;
    Ok(vec![
        rational(3, 5),
        rational(-7, 4),
        rational(5, 2),
        (times_i(2) / 3).get()?,
        (times_i(-5) / 4).get()?,
        ((times_i(2) + 1) / 2).get()?,
        ((ex(&i) - 3) / 2).get()?,
        ((times_i(-2) - 1) / 3).get()?,
        (times_i(-3) + rational(5, 2)).get()?,
        (times_i(2) + 3).get()?,
        (times_i(-3) / 2 - 4).get()?,
    ])
}

type Names = BTreeSet<Basic>;

fn depends(e: &Basic, names: &Names) -> bool {
    e.free_symbols().iter().any(|s| names.contains(s))
}

/// The cut argument of an inverse function of `v` (`_INVERSE_CUTS`).
fn inverse_cut(f: Function, v: &Basic) -> PolyResult<Option<Basic>> {
    let one_ = || ex(1);
    let square = || ex(v).pow(2);
    let inverse = || one_() / square();
    match f {
        Function::Asin | Function::Acos | Function::Atanh => one_() - square(),
        Function::Atan | Function::Asinh => one_() + square(),
        Function::Acosh => ex(v) - 1,
        Function::Acoth | Function::Asec | Function::Acsc => one_() - inverse(),
        Function::Acot | Function::Acsch => one_() + inverse(),
        Function::Asech => one_() / v - 1,
        _ => return Ok(None),
    }
    .get()
    .map(Some)
}

/// The cut arguments of the node `e` itself (not of its arguments): empty for
/// a function without branch point, `None` for a function which is not covered
/// or not analytic in the parameters `names` (`_branch_argument`).
fn branch_argument(e: &Basic, names: &Names) -> PolyResult<Option<Vec<Basic>>> {
    let args: &[Basic] = e.args();
    let one_minus = |z: &Basic| -> PolyResult<Option<Vec<Basic>>> { Ok(Some(vec![s2(&one(), z)?])) };
    match e.head() {
        Head::Pow => {
            let (base, exponent) = (&args[0], &args[1]);
            if !depends(base, names) {
                // c**g = exp(g*log(c)): entire in g
                return Ok(Some(Vec::new()));
            }
            if depends(exponent, names) {
                return Ok(None);
            }
            Ok(Some(if is_integer_node(exponent) {
                Vec::new()
            } else {
                vec![base.clone()]
            }))
        }
        Head::Hyper => {
            let (p, q) = (args[0].args().len(), args[1].args().len());
            if p <= q {
                return Ok(Some(Vec::new()));
            }
            if p == q + 1 {
                one_minus(&args[2])
            } else {
                Ok(None)
            }
        }
        Head::MeijerG => Ok(Some(vec![g_argument(e)])),
        Head::Function(f) => {
            if NO_CUT.contains(f) {
                return Ok(Some(Vec::new()));
            }
            if NOT_ANALYTIC.contains(f) {
                return Ok(None);
            }
            // the functions of one argument v with a branch point at v = 0 (_CUT_AT_ZERO)
            let at_zero: bool = matches!(
                f,
                Function::Log | Function::Ei | Function::Ci | Function::Chi | Function::LogIntegral
            );
            if at_zero && args.len() == 1 {
                return Ok(Some(vec![args[0].clone()]));
            }
            if args.len() == 1 {
                if let Some(cut) = inverse_cut(*f, &args[0])? {
                    return Ok(Some(vec![cut]));
                }
            }
            let integer: bool = args.first().is_some_and(|a| yes(a, Predicate::integer));
            match f {
                Function::BesselJ | Function::BesselI => {
                    Ok(Some(if integer { Vec::new() } else { vec![args[1].clone()] }))
                }
                Function::BesselY | Function::BesselK | Function::Hankel1 | Function::Hankel2 | Function::Expint => {
                    Ok(Some(vec![args[1].clone()]))
                }
                Function::LowerGamma | Function::UpperGamma => Ok(Some(
                    if integer && yes(&args[0], Predicate::positive) {
                        Vec::new()
                    } else {
                        vec![args[1].clone()]
                    },
                )),
                Function::PolyLog => one_minus(&args[1]),
                Function::EllipticK | Function::EllipticE if args.len() == 1 => one_minus(&args[0]),
                Function::PolarLift => Ok(Some(vec![args[0].clone()])),
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// The cut arguments of the functions of `value` which have `parameters` in
/// their arguments: each function is analytic where its argument is finite and
/// the cut argument is off the closed negative real axis; `None` when `value`
/// has a function of the parameters which is not covered, is not analytic
/// (`Abs`, `arg`, `re`) or is a `Piecewise`: `[b, b**2/8]` for
/// `sqrt(b)*exp(b**2/8)*besseli(1/4, b**2/8)` (`cut_arguments`).
pub fn cut_arguments(value: &Basic, parameters: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    fn walk(e: &Basic, names: &Names, found: &mut Vec<Basic>) -> PolyResult<bool> {
        if !depends(e, names) || e.is_symbol() {
            return Ok(true);
        }
        let inside: bool = e.is_add() || e.is_mul();
        let cuts: Vec<Basic> = if inside {
            Vec::new()
        } else {
            if matches!(e.head(), Head::Piecewise) || e.is_function(Function::ExpPolar) {
                return Ok(false);
            }
            match branch_argument(e, names)? {
                Some(cuts) => cuts,
                None => return Ok(false),
            }
        };
        for a in e.args() {
            if (inside || is_expr(a)) && !walk(a, names, found)? {
                return Ok(false);
            }
        }
        for u in cuts {
            if depends(&u, names) && !found.contains(&u) {
                found.push(u);
            }
        }
        Ok(true)
    }
    let names: Names = parameters.iter().cloned().collect();
    let mut found: Vec<Basic> = Vec::new();
    Ok(walk(value, &names, &mut found)?.then_some(found))
}

/// The argument of a monomial along the continuation from the positive values
/// of the parameters: a constant and the coefficients of their `arg`
/// (`Angle`).
type Angle = (Basic, Vec<(Basic, Rat)>);

/// The argument of the monomial `u` in the parameters along the continuation
/// from their positive values, `arg(c) + sum(k_j*arg(p_j))` (the polar factors
/// with their angles), as `arg(c)` and the pairs `(p_j, k_j)`; `None` when `u`
/// is not such a monomial (`_angle`).
fn angle_of(u: &Basic, parameters: &[Basic]) -> PolyResult<Option<Angle>> {
    let names: Names = parameters.iter().cloned().collect();
    let mut constant: Basic = zero();
    let mut coefficients: Vec<(Basic, Rat)> = Vec::new();
    for factor in mul_args(u) {
        let (mut base, mut exponent): (Basic, Rat) = (factor.clone(), Rat::ONE);
        if factor.is_pow() {
            match factor.args()[1].as_rational() {
                Some(r) => (base, exponent) = (factor.args()[0].clone(), r.clone()),
                None if depends(&factor, &names) => return Ok(None),
                None => {}
            }
        }
        if base.is_function(Function::PolarLift) {
            base = base.args()[0].clone();
        }
        let weight: Basic = Basic::from_rational(exponent.clone());
        if base.is_symbol() && names.contains(&base) {
            match coefficients.iter_mut().find(|(p, _)| *p == base) {
                Some((_, k)) => *k = k.clone() + exponent,
                None => coefficients.push((base, exponent)),
            }
        } else if base.is_function(Function::ExpPolar) {
            let theta: Basic = d2(&base.args()[0], &imag())?;
            if !theta.free_symbols().is_empty() || !yes(&theta, Predicate::extended_real) {
                return Ok(None);
            }
            constant = a2(&constant, &m2(&weight, &theta)?)?;
        } else if depends(&base, &names) {
            return Ok(None);
        } else if yes(&base, Predicate::extended_positive) {
            continue;
        } else if is_number(&base) {
            constant = a2(&constant, &m2(&weight, &arg_(&base)?)?)?;
        } else {
            return Ok(None);
        }
    }
    coefficients.retain(|(_, k)| !k.is_zero());
    Ok(Some((constant, coefficients)))
}

/// The region of the parameters, connected and containing their positive
/// values, where `value` is analytic: every cut argument ([`cut_arguments`])
/// is a monomial whose angle ([`angle_of`]) lies in `(-pi, pi)`; `None` when a
/// cut argument is not a monomial in the parameters: `Abs(arg(b)) < pi/2` for
/// `sqrt(b)*besseli(1/4, b**2/8)` (`sector`).
pub fn sector(value: &Basic, parameters: &[Basic]) -> PolyResult<Option<Basic>> {
    let Some(cuts) = cut_arguments(value, parameters)? else {
        return Ok(None);
    };
    let mut angles: Vec<Angle> = Vec::new();
    for u in &cuts {
        match angle_of(u, parameters)? {
            Some(found) => angles.push(found),
            None => return Ok(None),
        }
    }
    sector_of(&angles, parameters)
}

/// `phi + sum(k*value(p))` for an angle.
fn angle_sum(angle: &Angle, value: &dyn Fn(&Basic) -> R) -> R {
    let mut terms: Vec<Basic> = vec![angle.0.clone()];
    for (p, k) in &angle.1 {
        terms.push(m2(&Basic::from_rational(k.clone()), &value(p)?)?);
    }
    add_n(&terms)
}

/// The region of the parameters where every angle lies in `(-pi, pi)`, `None`
/// when the positive parameters are not inside (`_sector_of`).
fn sector_of(angles: &[Angle], parameters: &[Basic]) -> PolyResult<Option<Basic>> {
    // the interval of arg(p) for the angles of one parameter, the
    // inequalities of the others
    let mut intervals: Vec<(Basic, Basic, Basic)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    let positive_ = |e: &Basic| yes(e, Predicate::positive);
    for angle in angles {
        let (phi, coefficients) = angle;
        if !is_true(&lt(&abs_(phi)?, &pi())?) {
            // the positive parameters on a cut, or not known off it
            return Ok(None);
        }
        if let [(p, k)] = coefficients.as_slice() {
            let weight: Basic = Basic::from_rational(k.clone());
            let mut lo: Basic = d2(&s2(&ng(&pi())?, phi)?, &weight)?;
            let mut hi: Basic = d2(&s2(&pi(), phi)?, &weight)?;
            if rat_is_negative(k) {
                std::mem::swap(&mut lo, &mut hi);
            }
            match intervals.iter_mut().find(|(q, _, _)| q == p) {
                None => intervals.push((p.clone(), lo, hi)),
                Some((_, low, high)) => {
                    if positive_(&s2(&lo, low)?) {
                        *low = lo;
                    }
                    if positive_(&s2(high, &hi)?) {
                        *high = hi;
                    }
                }
            }
        } else if !coefficients.is_empty() {
            others.push(lt(&abs_(&angle_sum(angle, &arg_)?)?, &pi())?);
        }
    }
    let mut conditions: Vec<Basic> = Vec::new();
    for p in parameters {
        let Some((_, lo, hi)) = intervals.iter().find(|(q, _, _)| q == p) else {
            continue;
        };
        if yes(&a2(lo, hi)?, Predicate::zero) {
            conditions.push(lt(&abs_(&arg_(p)?)?, hi)?);
            continue;
        }
        if positive_(&a2(lo, &pi())?) {
            conditions.push(gt(&arg_(p)?, lo)?);
        }
        if yes(&s2(&pi(), hi)?, Predicate::nonnegative) {
            conditions.push(lt(&arg_(p)?, hi)?);
        }
    }
    conditions.extend(others);
    Ok(Some(and_(&conditions)))
}

/// Whether two of the parameters of `g` which give the series at `0` (the
/// `b_1, ..., b_m`) or at infinity (the `a_1, ..., a_n`) differ by an integer:
/// its series have logarithms, whose continuation to another sheet than the
/// principal one our numerical evaluation does not follow (the integral of
/// `bessely(0, (1/2 + I)*t)*exp(-s*t)`, a G-function of
/// `polar_lift(s)**2/polar_lift(1/2 + I)**2`, was the opposite of the principal
/// value at `s = 2 - 3*I`, beyond `-pi`) (`_slater_logarithms`).
fn slater_logarithms(g: &Basic) -> PolyResult<bool> {
    for group in [g_bm(g), g_an(g)] {
        for (i, first) in group.iter().enumerate() {
            for second in &group[..i] {
                if is(&s2(first, second)?, Predicate::integer) != Some(false) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// The angles of the arguments of the G-functions of `exact` whose series have
/// logarithms ([`slater_logarithms`]); `None` when one is not a monomial in
/// the parameters (`_g_angles`).
fn g_angles(exact: &Basic, parameters: &[Basic]) -> PolyResult<Option<Vec<Angle>>> {
    let mut angles: Vec<Angle> = Vec::new();
    for g in atoms_where(exact, &is_meijerg) {
        if !slater_logarithms(&g)? {
            continue;
        }
        let Some(found) = angle_of(&g_argument(&g), parameters)? else {
            return Ok(None);
        };
        if !found.1.is_empty() {
            angles.push(found);
        }
    }
    Ok(Some(angles))
}

/// The values of the symbols at a sample.
type Sample = Vec<(Basic, Basic)>;

/// Whether every angle is in `(-pi, pi]` at `point` (`_principal`).
fn principal(angles: &[Angle], point: &Sample) -> PolyResult<bool> {
    use std::f64::consts::PI;
    let argument = |p: &Basic| -> R {
        let value: Option<&Basic> = point.iter().find(|(s, _)| s == p).map(|(_, v)| v);
        arg_(value.unwrap_or(p))
    };
    for angle in angles {
        let total = crate::numeric::reliable_complex(&angle_sum(angle, &argument)?, 15, &[]);
        let inside: bool = total.is_some_and(|(x, _)| -PI + 1e-9 < x && x <= PI + 1e-9);
        if !inside {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Sample values of the parameters (all combinations for one or two, a part of
/// them for more) and of the positive symbols `others` (`_samples`).
fn samples(parameters: &[Basic], others: &[Basic]) -> PolyResult<Vec<Sample>> {
    let mut lists: Vec<Vec<Basic>> = Vec::new();
    for p in parameters {
        let mut values: Vec<Basic> = if yes(p, Predicate::integer) {
            vec![int(1), int(-2), int(3)]
        } else if yes(p, Predicate::extended_real) {
            real_samples()
        } else {
            let mut all: Vec<Basic> = complex_samples()?;
            all.truncate(match parameters.len() {
                1 => all.len(),
                2 => 7,
                _ => 4,
            });
            all
        };
        if yes(p, Predicate::extended_nonnegative) {
            values.retain(|v| yes(v, Predicate::extended_nonnegative));
            if values.is_empty() {
                values = positive_samples();
            }
        } else if yes(p, Predicate::extended_nonpositive) {
            values = positive_samples().iter().map(ng).collect::<PolyResult<_>>()?;
        }
        lists.push(values);
    }
    let mut fixed: Sample = Vec::new();
    for (k, s) in others.iter().enumerate() {
        let k: i64 = k as i64;
        let value: Basic = if yes(s, Predicate::integer) {
            int(k + 2)
        } else {
            rational(2 * k + 9, 7)
        };
        fixed.push((s.clone(), value));
    }
    // itertools.product: the last list varies first
    let mut points: Vec<Sample> = Vec::new();
    let mut places: Vec<usize> = vec![0; lists.len()];
    'points: while points.len() < MAX_SAMPLES {
        let mut point: Sample = fixed.clone();
        for (i, p) in parameters.iter().enumerate() {
            point.push((p.clone(), lists[i][places[i]].clone()));
        }
        points.push(point);
        for i in (0..lists.len()).rev() {
            places[i] += 1;
            if places[i] < lists[i].len() {
                continue 'points;
            }
            places[i] = 0;
        }
        break;
    }
    Ok(points)
}

/// Whether `condition` holds at `point`, `None` when it is not decided there
/// (`_holds`).
fn holds(condition: &Basic, point: &Sample) -> PolyResult<Option<bool>> {
    if is_true(condition) {
        return Ok(Some(true));
    }
    match subs_map(condition, point) {
        Ok(decided) if is_true(&decided) => Ok(Some(true)),
        Ok(decided) if is_false(&decided) => Ok(Some(false)),
        Ok(_) => Ok(None),
        Err(
            PolyError::Type(_)
            | PolyError::Value(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_)
            | PolyError::Recursion(_),
        ) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The outcomes of a comparison of the value with the G-functions at a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Agree,
    Differ,
    Unknown,
    Untrusted,
}

/// Whether `value` and `exact` agree at `point`: `Untrusted` when a G-function
/// of `exact` whose series have logarithms is off its principal sheet there
/// (`angles`, see [`g_angles`]), `Unknown` when `exact` has no reliable value.
/// A value which has none where `exact` has one differs
/// (`principal_branch(a**2*exp_polar(-I*pi)/4, 4*pi)` in the value of
/// `exp(I*a*x)*Si(x)` over `(0, oo)` has no number off the sheet of `a**2`)
/// (`_compare`).
fn compare(value: &Basic, exact: &Basic, point: &Sample, angles: &[Angle]) -> PolyResult<Outcome> {
    if !angles.is_empty() && !principal(angles, point)? {
        return Ok(Outcome::Untrusted);
    }
    let Some((x, y)) = crate::numeric::reliable_complex(exact, 15, point) else {
        crate::timeout::check()?;
        return Ok(Outcome::Unknown);
    };
    let agree: bool = crate::numeric::reliable_complex(value, 15, point)
        .is_some_and(|(u, v)| (u - x).hypot(v - y) <= 1e-8 * x.hypot(y).max(1.0));
    crate::timeout::check()?;
    Ok(if agree { Outcome::Agree } else { Outcome::Differ })
}

/// `Some(true)` when `value` and `exact` agree at the first `most` of the
/// `points` where both are evaluated (one at least, among the first `2*most +
/// 2` tried), `Some(false)` when they differ at one, `None` when none was
/// evaluated or a point could not be trusted (`_verdict`).
fn verdict(
    value: &Basic,
    exact: &Basic,
    points: &[&Sample],
    most: usize,
    angles: &[Angle],
) -> PolyResult<Option<bool>> {
    let (mut agreed, mut tried): (usize, usize) = (0, 0);
    let mut untrusted: bool = false;
    for point in points {
        let outcome: Outcome = compare(value, exact, point, angles)?;
        if outcome == Outcome::Untrusted {
            untrusted = true;
            continue;
        }
        tried += 1;
        if outcome == Outcome::Differ {
            return Ok(Some(false));
        }
        if outcome == Outcome::Agree {
            agreed += 1;
        }
        if agreed >= most || tried >= 2 * most + 2 {
            break;
        }
    }
    Ok((agreed > 0 && !untrusted).then_some(true))
}

/// The parameters positive (`_positive`).
fn all_positive(parameters: &[Basic]) -> R {
    let conditions: Vec<Basic> = parameters
        .iter()
        .map(|p| gt(p, &zero()))
        .collect::<PolyResult<_>>()?;
    Ok(and_(&conditions))
}

/// `region` with its real parameters positive: a real parameter has no
/// continuation through the complex plane (`_for_real`).
fn for_real(region: Option<Basic>, real: &[Basic]) -> PolyResult<Option<Basic>> {
    let Some(region) = region.filter(|_| !real.is_empty()) else {
        return Ok(None);
    };
    let (mut forward, mut back): (Sample, Sample) = (Vec::new(), Vec::new());
    for p in real {
        let t: Basic = Dummy::new(&name_key(p), &[(Predicate::positive, true)]).0;
        forward.push((p.clone(), t.clone()));
        back.push((t, p.clone()));
    }
    let moved: Basic = xreplace(&subs_map(&region, &forward)?, &back)?;
    Ok(Some(and_(&[moved, all_positive(real)?])))
}

/// [`sheet_condition`] without its time limit (`_restriction`).
fn restriction(
    value: &Basic,
    exact: &Basic,
    condition: &Basic,
    parameters: &[Basic],
    others: &[Basic],
) -> PolyResult<Option<Basic>> {
    let real: Vec<Basic> = parameters
        .iter()
        .filter(|p| yes(p, Predicate::extended_real))
        .cloned()
        .collect();
    let positive_reals = |region: Option<Basic>| -> PolyResult<Option<Basic>> {
        if real.is_empty() {
            Ok(region)
        } else {
            for_real(region, &real)
        }
    };
    let region: Option<Basic> = positive_reals(sector(value, parameters)?)?;
    let angles: Vec<Angle> = g_angles(exact, parameters)?.unwrap_or_default();
    let principal_sheets: Option<Basic> = if angles.is_empty() {
        None
    } else {
        positive_reals(sector_of(&angles, parameters)?)?
    };
    let all: Vec<Sample> = samples(parameters, others)?;
    let held: Vec<Option<bool>> = all
        .iter()
        .map(|point| holds(condition, point))
        .collect::<PolyResult<_>>()?;
    let points: Vec<&Sample> = all
        .iter()
        .zip(&held)
        .filter(|(_, h)| **h == Some(true))
        .map(|(point, _)| point)
        .collect();
    if points.is_empty() {
        if held.iter().all(|h| *h == Some(false)) {
            return Ok(Some(true_()));
        }
        // a condition which the samples do not decide: the value is known
        // right in its region only
        return Ok(region);
    }
    let mut outside: Vec<&Sample> = Vec::new();
    for point in &points {
        let inside: bool = match &region {
            Some(region) => holds(region, point)? == Some(true),
            None => false,
        };
        if !inside {
            outside.push(*point);
        }
    }
    if outside.is_empty() {
        return Ok(Some(true_()));
    }
    let found_outside: Option<bool> = verdict(value, exact, &outside, OUTSIDE_POINTS, &angles)?;
    if found_outside == Some(true) {
        return Ok(Some(true_()));
    }
    // the value differs from the G-functions outside the region where it is
    // known to be right, or could not be compared there: the region (the
    // continuation from the positive parameters), the principal sheets of
    // the G-functions, or the positive parameters themselves, when the
    // value is right there
    let candidates: [(Option<Basic>, bool); 3] = [
        (region, false),
        (principal_sheets, true),
        (Some(all_positive(parameters)?), false),
    ];
    for (candidate, of_the_sheets) in candidates {
        let Some(candidate) = candidate else {
            continue;
        };
        let mut inside: Vec<&Sample> = Vec::new();
        for point in &points {
            if holds(&candidate, point)? == Some(true) {
                inside.push(*point);
            }
        }
        if inside.is_empty() {
            continue;
        }
        let found: Option<bool> = verdict(value, exact, &inside, INSIDE_POINTS, &angles)?;
        if found == Some(true) || (found.is_none() && found_outside.is_none() && !of_the_sheets) {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

/// The condition to add to `condition` for `value`, the expansion of the
/// G-functions `exact` (with polar arguments), to be their value: true when
/// none is needed (`value` agrees with `exact` at the samples outside its
/// sector, or the numerical checks are off, or the comparison did not finish
/// within a tenth of the time limit), the sector of `value` or the positivity
/// of the parameters, whichever `value` agrees with `exact` on, or `None` when
/// it agrees on neither (see the module documentation) (`sheet_condition`).
pub fn sheet_condition(value: &Basic, exact: &Basic, condition: &Basic) -> PolyResult<Option<Basic>> {
    let settings = crate::settings::settings();
    if !settings.numerical_checks {
        return Ok(Some(true_()));
    }
    let mut free: Names = value.free_symbols();
    free.extend(exact.free_symbols());
    let mut symbols: Vec<Basic> = free.into_iter().filter(|s| s.is_symbol()).collect();
    symbols.sort_by_key(name_key);
    let (others, parameters): (Vec<Basic>, Vec<Basic>) =
        symbols.into_iter().partition(|s| yes(s, Predicate::extended_positive));
    if parameters.is_empty() {
        return Ok(Some(true_()));
    }
    let budget: Option<f64> = settings.timeout.map(|t| t / 10.0);
    let found =
        crate::timeout::attempt_within(budget, || restriction(value, exact, condition, &parameters, &others))?;
    Ok(found.unwrap_or_else(|| Some(true_())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn the_sector_of_a_monomial() {
        let b: Basic = Symbol::new("b", &[]).0;
        let argument: Basic = d2(&p2(&b, &int(2)).unwrap(), &int(8)).unwrap();
        let bessel: Basic = apply(Function::BesselI, &[rational(1, 4), argument]).unwrap();
        let value: Basic = m2(&sqrt(&b).unwrap(), &bessel).unwrap();
        let found: Basic = sector(&value, &[b]).unwrap().unwrap();
        assert_eq!(found.to_string(), "Abs(arg(b)) < pi/2");
    }

    #[test]
    fn a_parameter_in_an_exponent_has_no_sector() {
        let b: Basic = Symbol::new("b", &[]).0;
        let value: Basic = p2(&b, &b).unwrap();
        assert!(sector(&value, &[b]).unwrap().is_none());
    }
}
