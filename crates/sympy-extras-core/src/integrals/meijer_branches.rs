//! Port of `sympy_extras/integrals/meijer_branches.py`: the antiderivatives
//! of the G-function method off the positive axis.
//!
//! [`crate::integrals::meijerint::meijerint_indefinite`] computes an
//! antiderivative `F` of `f` for a positive `x`: the G-function of `t =
//! a*x**b` is expanded on the Riemann surface of the logarithm, and the
//! functions of `F` come at arguments `u = c*x**k` (`c` possibly a polar
//! number, `x*exp_polar(I*pi)/2`) with the values of the positive axis. Off
//! that axis the same formula, read with the principal branches, may be
//! another function: after the term `x*erf(x**3)`, the antiderivative of
//! `erf(x**3)` has `-lowergamma(2/3, x**6)/sqrt(pi)`, right for `|arg(x)| <
//! pi/6` only, where the principal argument of `x**6` is `6*arg(x)`.
//!
//! A function of `F` with a branch point at `u = 0` is a branched factor, a
//! power `u**s` or a logarithm `log(u)`, times or plus a function of `u` which
//! is single valued (DLMF chapters 6, 8, 10 and 16):
//!
//! * `lowergamma(s, u) = u**s*Gamma(s)*gamma*(s, u)`, `gamma*` entire (8.2.6,
//!   8.2.7), `uppergamma(s, u) = Gamma(s) - lowergamma(s, u)` (8.2.3),
//!   `uppergamma(-n, u)` with the logarithm of `E_1(u)` (8.4.15);
//! * `expint(nu, u) = Gamma(1 - nu)*u**(nu - 1) - u**(nu - 1)*lowergamma(1 -
//!   nu, u)` (8.19.1, 8.2.3), and `-(-u)**(n - 1)*log(u)/(n - 1)!` plus a
//!   single valued function for a positive integer `n` (8.19.8);
//! * `Ei(u)`, `Ci(u)`, `Chi(u)`: `log(u)` plus an entire function (6.6.1,
//!   6.6.6, 6.6.8; the principal `Ei` takes the mean of the two sides on its
//!   cut, `(log(u) - log(1/u))/2`);
//! * `besselj(nu, u)`, `besseli(nu, u)`: `u**nu` times an entire function
//!   (10.2.2, 10.25.2); `bessely` and `besselk` the combinations 10.2.3,
//!   10.27.4 of those, or `(2/pi)*besselj(n, u)*log(u)`, `(-1)**(n +
//!   1)*besseli(n, u)*log(u)` plus a single valued function for an integer
//!   order (10.8.1, 10.31.1);
//! * a G-function, by Slater's theorem (16.17.2, 16.19.1), a sum of powers
//!   `u**b_h` times entire hypergeometric series when no two of its `b_1, ...,
//!   b_m` differ by an integer and `p != q`.
//!
//! Two rewritings keep the values on the positive axis and change the others:
//!
//! * [`continued`]: the branched factor of the positive axis, `c**s*x**(k*s)`
//!   or `log(c) + k*log(x)` with the principal power and logarithm of `x`,
//!   replaces the principal one: the formula is then the analytic continuation
//!   of its values on the positive axis to the plane cut along the negative
//!   axis, the antiderivative there when the integrand is that continuation of
//!   itself (`erf(x**3)`, `x**(1/4)*log(x)`);
//! * [`constants`]: the ratio or the difference between the branched factor of
//!   the positive axis and the principal one, which is constant on the positive
//!   axis, is kept as that constant: the functions are then the principal ones,
//!   those of an integrand such as `Ei(-x)`, whose antiderivative
//!   `x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x)` becomes `x*Ei(-x) + exp(-x)`.
//!   `E_1` and `Ei` are exchanged first when the integrand has the other one
//!   ([`exponential_integrals_as`]): `expint(1, u) = I*pi -
//!   Ei(u*exp_polar(I*pi))` on the Riemann surface (6.2.2, 6.2.5).
//!
//! Which one gives the antiderivative depends on the integrand, and the caller
//! checks the candidates ([`candidates`]) at points off the positive axis; a
//! formula which is a `Piecewise` adds its pieces alone, with `acosh(u)`
//! written `log(u + sqrt(u**2 - 1))`, whose derivative is `1/sqrt(u**2 - 1)`
//! wherever the radical is analytic.

#![allow(clippy::mutable_key_type)]

use super::expression::{ex, E};
use super::meijerint::*;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, is};
use crate::error::PolyResult;
use crate::numbers::Rat;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// An argument `exp_polar(I*theta)*c*x**k` as `(theta, c, k)`: `theta` real,
/// `c` free of `x` and of polar numbers, `k` real and not zero (`Monomial`).
pub type Monomial = (Basic, Basic, Basic);

/// The functions which are entire in their last argument (and single valued
/// in the others) (`_ENTIRE`).
const ENTIRE: [Function; 12] = [
    Function::Erf,
    Function::Erfc,
    Function::Erfi,
    Function::FresnelS,
    Function::FresnelC,
    Function::Si,
    Function::Shi,
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Sinh,
    Function::Cosh,
];

const POLAR: [Function; 2] = [Function::ExpPolar, Function::PolarLift];

fn i() -> E {
    ex(imag())
}

/// A factor free of `x` as `(theta, c)`, `exp_polar(I*theta)*c` with `c` free
/// of polar numbers; `None` when it has them deeper (`_polar_angle`).
fn polar_angle(factor: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if is_fn(factor, &[Function::ExpPolar]) {
        let theta: Basic = m2(&factor.args()[0], &ng(&imag())?)?;
        return Ok(yes(&theta, Predicate::extended_real).then(|| (theta, one())));
    }
    if is_fn(factor, &[Function::PolarLift]) {
        let inner: &Basic = &factor.args()[0];
        return Ok((!has_heads(inner, &POLAR)).then(|| (zero(), inner.clone())));
    }
    Ok((!has_heads(factor, &POLAR)).then(|| (zero(), factor.clone())))
}

/// `u` as `exp_polar(I*theta)*c*x**k` ([`Monomial`]), or `None`
/// (`monomial`).
pub fn monomial(u: &Basic, x: &Basic) -> PolyResult<Option<Monomial>> {
    let (mut theta, mut c, mut k) = (zero(), one(), zero());
    for factor in mul_args(u) {
        if !factor.has(x) {
            let Some((angle, modulus)) = polar_angle(&factor)? else {
                return Ok(None);
            };
            theta = a2(&theta, &angle)?;
            c = m2(&c, &modulus)?;
        } else if factor == *x || (is_fn(&factor, &[Function::PolarLift]) && factor.args()[0] == *x) {
            k = a2(&k, &one())?;
        } else if factor.is_pow() && factor.args()[0] == *x && !factor.args()[1].has(x) {
            k = a2(&k, &factor.args()[1])?;
        } else {
            return Ok(None);
        }
    }
    if is(&k, Predicate::zero) != Some(false) || !yes(&k, Predicate::extended_real) {
        return Ok(None);
    }
    Ok(Some((theta, c, k)))
}

/// The principal argument of `c` when it is a number times `pi`
/// (`_known_angle`).
fn known_angle(c: &Basic) -> OptR {
    if yes(c, Predicate::positive) {
        return Ok(Some(zero()));
    }
    if yes(c, Predicate::negative) {
        return Ok(Some(pi()));
    }
    let angle: Basic = arg_(c)?;
    if !angle.free_symbols().is_empty() || !yes(&d2(&angle, &pi())?, Predicate::rational) {
        return Ok(None);
    }
    Ok(Some(angle))
}

/// `angle` (a rational multiple of `pi`) reduced to `(-pi, pi]`
/// (`_principal_angle`).
fn principal_angle(angle: &Basic) -> OptR {
    let t: Basic = d2(angle, &pi())?;
    let Some(q) = rat_of(&t) else { return Ok(None) };
    // the k with -1 < t - 2*k <= 1
    let k: Basic = Basic::integer(((q - Rat::ONE) / crate::numbers::rat(2, 1)).ceil());
    ((ex(t) - ex(2) * k) * pi()).get().map(Some)
}

/// Whether the principal values of the functions at `u` are those of the
/// Riemann surface for every `x` off the negative axis: `u = c*x` with a
/// positive `c` (`_trivial`).
fn trivial(m: &Monomial) -> bool {
    let (theta, c, k) = m;
    yes(theta, Predicate::zero) && *k == one() && yes(c, Predicate::positive)
}

/// `exp(I*theta)`.
fn turn(theta: &Basic) -> R {
    exp(&m2(&imag(), theta)?)
}

/// The principal argument `u0`: the polar number unpolarified (`_value`).
fn value_of(m: &Monomial, x: &Basic) -> R {
    let (theta, c, k) = m;
    (ex(turn(theta)) * c * p2(x, k)).get()
}

/// `u**s` on the Riemann surface, continued from the positive axis:
/// `exp(I*theta*s)*c**s*x**(k*s)` (`_power_on_axis`).
fn power_on_axis(m: &Monomial, s: &Basic, x: &Basic) -> R {
    let (theta, c, k) = m;
    let phase: Basic = exp(&(i() * theta * s).get()?)?;
    (ex(phase) * p2(c, s) * p2(x, &m2(k, s)?)).get()
}

/// `u**s` on the Riemann surface over the principal `u0**s`, a constant on the
/// positive axis: `exp(I*theta*s)*c**s/(exp(I*theta)*c)**s`, `exp(I*s*(theta +
/// arg(c) - phi))` when the arguments are known, `phi` the principal argument
/// of `exp(I*theta)*c` (`_power_ratio`).
fn power_ratio(m: &Monomial, s: &Basic) -> R {
    let (theta, c, _) = m;
    if let Some(alpha) = known_angle(c)? {
        let total: Basic = a2(theta, &alpha)?;
        if let Some(phi) = principal_angle(&total)? {
            return exp(&(i() * s * (ex(total) - phi)).get()?);
        }
    }
    let phase: Basic = exp(&(i() * theta * s).get()?)?;
    (ex(phase) * p2(c, s) / (ex(turn(theta)) * c).pow(s)).get()
}

/// `(log(c) - log(1/c))/2` with `mean`, else `log(c)`: the logarithm of the
/// constant `c` (not polar) as the principal function reads it: `Ei` (`mean`)
/// takes the mean of the two sides on the negative axis (`_log_of`).
fn log_of(c: &Basic, mean: bool) -> R {
    if mean {
        return ((ex(log(c)) - log(&d2(&one(), c)?)) / 2).get();
    }
    log(c)
}

/// `log(u)` on the Riemann surface minus the principal logarithm of `u0`
/// (`mean`: the one of `Ei`, the mean of the two sides on the negative axis),
/// a constant on the positive axis (`_log_difference`).
fn log_difference(m: &Monomial, mean: bool) -> R {
    let (theta, c, _) = m;
    if let Some(mut alpha) = known_angle(c)? {
        if mean && alpha == pi() {
            // (a negative c, not polar, is read as Ei reads it: Ei(-x) is
            // the mean of the two sides for x > 0)
            alpha = zero();
        }
        let total: Basic = a2(theta, &alpha)?;
        if let Some(mut phi) = principal_angle(&total)? {
            if mean && phi == pi() {
                phi = zero();
            }
            return (i() * (ex(total) - phi)).get();
        }
    }
    let c0: Basic = (ex(turn(theta)) * c).get()?;
    (i() * theta + log_of(c, mean) - log_of(&c0, mean)).get()
}

/// `log(u)` on the Riemann surface minus the principal logarithm of `u0`, as a
/// function of `x` continued from the positive axis (`_log_on_axis`).
fn log_on_axis(m: &Monomial, x: &Basic, mean: bool) -> R {
    let (theta, c, k) = m;
    let u0: Basic = value_of(m, x)?;
    (i() * theta + log_of(c, mean) + ex(k) * log(x) - log_of(&u0, mean)).get()
}

/// The factor which makes the principal `u0**s` the value of the branch of the
/// positive axis (`_power_node`).
fn power_node(m: &Monomial, s: &Basic, x: &Basic, is_continued: bool) -> R {
    if is_continued {
        return m2(&power_on_axis(m, s, x)?, &p2(&value_of(m, x)?, &ng(s)?)?);
    }
    power_ratio(m, s)
}

/// What makes the principal `log(u0)` the value of the branch of the positive
/// axis, added (`_log_node`).
fn log_node(m: &Monomial, x: &Basic, is_continued: bool, mean: bool) -> R {
    if is_continued {
        log_on_axis(m, x, mean)
    } else {
        log_difference(m, mean)
    }
}

/// The node `e` of a function with a branch point at 0 of its argument,
/// rewritten; `None` when it is not one or its argument is not a monomial
/// (`_branched`).
fn branched(e: &Basic, x: &Basic, is_continued: bool) -> OptR {
    use Function as F;
    if e.is_pow() {
        let s: &Basic = &e.args()[1];
        if s.has(x) {
            return Ok(None);
        }
        let Some(m) = monomial(&e.args()[0], x)? else {
            return Ok(None);
        };
        if is_integer_node(s) || trivial(&m) {
            return p2(&value_of(&m, x)?, s).map(Some);
        }
        if is_continued {
            return power_on_axis(&m, s, x).map(Some);
        }
        return m2(&power_ratio(&m, s)?, &p2(&value_of(&m, x)?, s)?).map(Some);
    }
    let Some(f) = func(e) else { return Ok(None) };
    if f == F::Log {
        let Some(m) = monomial(&e.args()[0], x)? else {
            return Ok(None);
        };
        let principal: Basic = log(&value_of(&m, x)?)?;
        if trivial(&m) {
            return Ok(Some(principal));
        }
        if is_continued {
            let (theta, c, k) = &m;
            return (i() * theta + log(c) + ex(k) * log(x)).get().map(Some);
        }
        return a2(&principal, &log_difference(&m, false)?).map(Some);
    }
    if !matches!(
        f,
        F::LowerGamma
            | F::UpperGamma
            | F::Expint
            | F::Ei
            | F::Ci
            | F::Chi
            | F::BesselJ
            | F::BesselI
            | F::BesselY
            | F::BesselK
    ) {
        return Ok(None);
    }
    let Some((u, parameters)) = e.args().split_last() else {
        return Ok(None);
    };
    if parameters.iter().any(|p| p.has(x)) {
        return Ok(None);
    }
    let Some(m) = monomial(u, x)? else { return Ok(None) };
    let u0: Basic = value_of(&m, x)?;
    if matches!(f, F::Ei | F::Ci | F::Chi) {
        let rebuilt: Basic = f1(f, &u0)?;
        if trivial(&m) {
            return Ok(Some(rebuilt));
        }
        return a2(&rebuilt, &log_node(&m, x, is_continued, f == F::Ei)?).map(Some);
    }
    let s: &Basic = &parameters[0];
    let n: Option<i64> = int_value(s);
    if n.is_none() && is_integer_node(s) {
        // (an integer beyond 64 bits)
        return Ok(None);
    }
    let at = |s: &Basic| apply(f, &[s.clone(), u0.clone()]);
    let call = |g: Function, s: &Basic| apply(g, &[s.clone(), u0.clone()]);
    let same: Basic = at(s)?;
    match f {
        F::LowerGamma => {
            if let Some(n) = n {
                // entire for a positive integer, infinite for the others
                return Ok((n > 0).then_some(same));
            }
            if trivial(&m) {
                return Ok(Some(same));
            }
            m2(&power_node(&m, s, x, is_continued)?, &same).map(Some)
        }
        F::UpperGamma => {
            if n.is_some_and(|n| n > 0) || trivial(&m) {
                return Ok(Some(same));
            }
            if let Some(n) = n {
                // uppergamma(-n, u) = (-1)**n/n!*(E_1(u) - ...), E_1(u) = -log(u) + ...
                let sign_: Basic = int(if n % 2 == 0 { 1 } else { -1 });
                let factor: E = ex(sign_) / f1(F::Factorial, &int(-n));
                return (ex(same) - factor * log_node(&m, x, is_continued, false))
                    .get()
                    .map(Some);
            }
            let g: Basic = gamma(s)?;
            (ex(&g) - ex(power_node(&m, s, x, is_continued)) * (ex(&g) - same))
                .get()
                .map(Some)
        }
        F::Expint => {
            if n.is_some_and(|n| n <= 0) || trivial(&m) {
                return Ok(Some(same));
            }
            if let Some(n) = n {
                let factor: E = (-ex(&u0)).pow(n - 1) / f1(F::Factorial, &int(n - 1));
                return (ex(same) - factor * log_node(&m, x, is_continued, false))
                    .get()
                    .map(Some);
            }
            let order: Basic = s2(s, &one())?;
            let ratio: E = ex(power_node(&m, &order, x, is_continued)) - 1;
            (ex(same) + ex(gamma(&s2(&one(), s)?)) * p2(&u0, &order) * ratio)
                .get()
                .map(Some)
        }
        F::BesselJ | F::BesselI => {
            if n.is_some() || trivial(&m) {
                return Ok(Some(same));
            }
            let mhalf: Basic = ng(&half())?;
            if *s == half() || *s == mhalf {
                // J(1/2, u) = sqrt(2/pi)*u**(-1/2)*sin(u), I(1/2, u) with sinh, the
                // order -1/2 with cos and cosh (DLMF 10.16.1, 10.39.1)
                let elementary: Basic = match (f == F::BesselJ, *s == half()) {
                    (true, true) => sin(&u0)?,
                    (true, false) => cos(&u0)?,
                    (false, true) => f1(F::Sinh, &u0)?,
                    (false, false) => f1(F::Cosh, &u0)?,
                };
                let root: E = ex(sqrt(&d2(&int(2), &pi())?));
                if is_continued {
                    return (root * power_on_axis(&m, &mhalf, x) * elementary).get().map(Some);
                }
                return (root * power_ratio(&m, &mhalf) * p2(&u0, &mhalf) * elementary)
                    .get()
                    .map(Some);
            }
            m2(&power_node(&m, s, x, is_continued)?, &same).map(Some)
        }
        _ => {
            // bessely, besselk
            if trivial(&m) {
                return Ok(Some(same));
            }
            if let Some(n) = n {
                let node: Basic = log_node(&m, x, is_continued, false)?;
                if f == F::BesselY {
                    return (ex(same) + ex(2) / pi() * call(F::BesselJ, s) * node).get().map(Some);
                }
                let sign_: i64 = if n % 2 == 0 { -1 } else { 1 };
                return (ex(same) + ex(sign_) * call(F::BesselI, s) * node).get().map(Some);
            }
            if is(s, Predicate::integer) != Some(false) {
                return Ok(None);
            }
            let ms: Basic = ng(s)?;
            let plus: Basic = power_node(&m, s, x, is_continued)?;
            let minus_: Basic = power_node(&m, &ms, x, is_continued)?;
            let angle: Basic = m2(&pi(), s)?;
            if f == F::BesselY {
                let first: E = ex(cos(&angle)) * plus * call(F::BesselJ, s);
                return ((first - ex(minus_) * call(F::BesselJ, &ms)) / sin(&angle))
                    .get()
                    .map(Some);
            }
            let difference: E = ex(minus_) * call(F::BesselI, &ms) - ex(plus) * call(F::BesselI, s);
            (ex(pi()) / 2 * difference / sin(&angle)).get().map(Some)
        }
    }
}

/// The parameters `an, aother, bm, bother` of a G-function (`Parameters`).
type Parameters = [Vec<Basic>; 4];

/// The parameters of the same G-function without the pairs which cancel (an
/// `a` of `an` equal to a `b` of `bother`, a `b` of `bm` equal to an `a` of
/// `aother`: their gamma functions cancel in the integrand of DLMF 16.17.1) and
/// with `b_h` of `bm` exchanged with `b_k` of `bother` when `b_k - b_h` is a
/// positive integer, a factor `(-1)**(b_k - b_h)` (the integrand of the
/// Mellin-Barnes integral is the same: `Gamma(b_h - s)/Gamma(1 - b_k + s) =
/// (-1)**(b_k - b_h)*Gamma(b_k - s)/Gamma(1 - b_h + s)` by the reflection
/// formula): the factor, which is returned (`_normalized`).
fn normalized(parameters: Parameters) -> PolyResult<(Parameters, Basic)> {
    fn cancelled(first: &mut Vec<Basic>, second: &mut Vec<Basic>) {
        for a in first.clone() {
            if let Some(place) = second.iter().position(|b| *b == a) {
                second.remove(place);
                if let Some(own) = first.iter().position(|b| *b == a) {
                    first.remove(own);
                }
            }
        }
    }
    let [mut an, mut aother, mut bm, mut bother] = parameters;
    cancelled(&mut an, &mut bother);
    cancelled(&mut bm, &mut aother);
    let mut factor: Basic = one();
    for _ in 0..bm.len() * bother.len() + 1 {
        let mut exchange: Option<(usize, usize, Basic)> = None;
        'search: for (i, bh) in bm.iter().enumerate() {
            for (j, bk) in bother.iter().enumerate() {
                let difference: Basic = s2(bk, bh)?;
                if is_integer_node(&difference) && yes(&difference, Predicate::positive) {
                    exchange = Some((i, j, difference));
                    break 'search;
                }
            }
        }
        let Some((i, j, difference)) = exchange else { break };
        std::mem::swap(&mut bm[i], &mut bother[j]);
        factor = m2(&factor, &p2(&int(-1), &difference)?)?;
    }
    Ok(([an, aother, bm, bother], factor))
}

/// The G-function continued from the positive axis by Slater's theorem (DLMF
/// 16.17.2, after 16.19.1 for `p > q`), the parameters first [`normalized`]:
/// `None` for `p = q`, an argument which is not a monomial, or two of `b_1,
/// ..., b_m` differing by an integer (a logarithmic case) (`_slater`).
fn slater(g: &Basic, x: &Basic) -> OptR {
    let Some((mut theta, mut c, mut k)) = monomial(&g_argument(g), x)? else {
        return Ok(None);
    };
    let mut given: Parameters = lists(g);
    let (p, q) = (given[0].len() + given[1].len(), given[2].len() + given[3].len());
    if p == q {
        return Ok(None);
    }
    if p > q {
        let flipped = |v: &[Basic]| -> PolyResult<Vec<Basic>> { v.iter().map(|b| s2(&one(), b)).collect() };
        given = [
            flipped(&given[2])?,
            flipped(&given[3])?,
            flipped(&given[0])?,
            flipped(&given[1])?,
        ];
        theta = ng(&theta)?;
        c = d2(&one(), &c)?;
        k = ng(&k)?;
    }
    let ([an, aother, bm, bother], factor) = normalized(given)?;
    for (n, first) in bm.iter().enumerate() {
        for second in &bm[n + 1..] {
            if is(&s2(first, second)?, Predicate::integer) != Some(false) {
                return Ok(None);
            }
        }
    }
    let p: i64 = (an.len() + aother.len()) as i64;
    let sign_: i64 = if (p - bm.len() as i64 - an.len() as i64) % 2 == 0 {
        1
    } else {
        -1
    };
    let m: Monomial = (theta, c, k);
    let argument: Basic = (ex(sign_) * turn(&m.0) * &m.1 * p2(x, &m.2)).get()?;
    let mut total: Basic = zero();
    for (h, bh) in bm.iter().enumerate() {
        let shifted_ = |a: &Basic| -> R { (ex(1) + bh - a).get() };
        let mut coefficient: Basic = factor.clone();
        for (j, b) in bm.iter().enumerate() {
            if j != h {
                coefficient = m2(&coefficient, &gamma(&s2(b, bh)?)?)?;
            }
        }
        for a in &an {
            coefficient = m2(&coefficient, &gamma(&shifted_(a)?)?)?;
        }
        for b in &bother {
            coefficient = d2(&coefficient, &gamma(&shifted_(b)?)?)?;
        }
        for a in &aother {
            coefficient = d2(&coefficient, &gamma(&s2(a, bh)?)?)?;
        }
        if has_infinity(&coefficient) || has_nan_zoo(&coefficient) {
            return Ok(None);
        }
        let upper: Vec<Basic> = an.iter().chain(&aother).map(shifted_).collect::<PolyResult<_>>()?;
        let lower: Vec<Basic> = bm
            .iter()
            .chain(&bother)
            .enumerate()
            .filter(|(j, _)| *j != h)
            .map(|(_, b)| shifted_(b))
            .collect::<PolyResult<_>>()?;
        if lower
            .iter()
            .any(|b| is_integer_node(b) && !yes(b, Predicate::positive))
        {
            return Ok(None);
        }
        let series: Basic = crate::functions::special::hyper::hyper(&upper, &lower, &argument)?;
        total = (ex(total) + ex(coefficient) * power_on_axis(&m, bh, x) * series).get()?;
    }
    Ok(Some(total))
}

/// The hypergeometric series of [`slater`] expanded by `hyperexpand` (whose
/// formulas hold for a positive `x`) and continued again; the series themselves
/// when a G-function is left (`_expanded_series`).
fn expanded_series(series: &Basic, x: &Basic) -> R {
    let expanded: Basic = hyperexpand(series)?;
    if has_any(&expanded, &is_meijerg) || has_nan_zoo(&expanded) {
        return Ok(series.clone());
    }
    rewritten(&expanded, x, true)
}

/// `e` with its branched functions of monomial arguments rewritten
/// ([`continued`] or [`constants`]) (`_rewritten`).
fn rewritten(e: &Basic, x: &Basic, is_continued: bool) -> R {
    if !e.has(x) {
        return unpolarify(e, false);
    }
    let again = |a: &Basic| rewritten(a, x, is_continued);
    let all = |v: &[Basic]| -> PolyResult<Vec<Basic>> { v.iter().map(again).collect() };
    if matches!(e.head(), Head::Piecewise) {
        return piecewise_of(e, &again);
    }
    if e.is_add() {
        return add_n(&all(e.args())?);
    }
    if e.is_mul() {
        return mul_n(&all(e.args())?);
    }
    if let Some(node) = branched(e, x, is_continued)? {
        return Ok(node);
    }
    if e.is_pow() {
        return p2(&again(&e.args()[0])?, &again(&e.args()[1])?);
    }
    if matches!(e.head(), Head::Hyper) {
        use crate::functions::special::hyper::{hyper, hyper_ap, hyper_bq};
        let (ap, bq) = (hyper_ap(e), hyper_bq(e));
        if ap.len() <= bq.len() {
            return hyper(ap, bq, &again(&e.args()[2])?);
        }
        return Ok(e.clone());
    }
    if is_meijerg(e) {
        if is_continued {
            if let Some(series) = slater(e, x)? {
                return expanded_series(&series, x);
            }
        }
        return Ok(e.clone());
    }
    // (Python's class attribute `unbranched` is that of functions among these)
    if is_fn(e, &ENTIRE) || crate::functions::elementary::polar::is_unbranched(e) {
        let args: Vec<Basic> = e
            .args()
            .iter()
            .map(|a| {
                if crate::core::expr::is_expr(a) {
                    again(a)
                } else {
                    Ok(a.clone())
                }
            })
            .collect::<PolyResult<_>>()?;
        return crate::core::function::rebuild_evaluated(e, args);
    }
    Ok(e.clone())
}

/// A `Piecewise` with `f` of its expressions.
fn piecewise_of(e: &Basic, f: &dyn Fn(&Basic) -> R) -> R {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for pair in e.args() {
        pairs.push((f(&pair.args()[0])?, pair.args()[1].clone()));
    }
    piecewise(&pairs)
}

/// `F`, a formula right for a positive `x`, as the analytic continuation of
/// its values there to the plane cut along the negative axis, with the
/// principal powers and logarithm of `x` (see the module documentation)
/// (`continued`).
pub fn continued(big_f: &Basic, x: &Basic) -> R {
    rewritten(big_f, x, true)
}

/// `F`, a formula right for a positive `x`, with the principal branches of its
/// functions and, as constants, what makes them the values of the positive
/// axis (see the module documentation) (`constants`).
pub fn constants(big_f: &Basic, x: &Basic) -> R {
    rewritten(big_f, x, false)
}

/// `F` with `E_1` written by `Ei` (`cls` `Ei`): `expint(1, u) = I*pi -
/// Ei(u*exp_polar(I*pi))` (DLMF 6.2.2, 6.2.5 on the Riemann surface),
/// `uppergamma(0, u) = expint(1, u)`; or `Ei` by `E_1` (`cls` `Expint`), `Ei(u)
/// = I*pi - expint(1, u*exp_polar(-I*pi))` (`expint(1, x*exp_polar(-I*pi))` is
/// `expint(1, x*exp_polar(I*pi)) + 2*I*pi`, DLMF 6.11.1)
/// (`exponential_integrals_as`).
pub fn exponential_integrals_as(big_f: &Basic, cls: Function) -> R {
    let half_turn: Basic = m2(&imag(), &pi())?;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    if cls == Function::Ei {
        for node in atoms_where(big_f, &|n| is_fn(n, &[Function::Expint, Function::UpperGamma])) {
            let (order, u) = (&node.args()[0], &node.args()[1]);
            let first: bool = is_fn(&node, &[Function::Expint]);
            if (first && *order == one()) || (!first && *order == zero()) {
                let at: Basic = m2(u, &exp_polar(&half_turn)?)?;
                rule.push((node.clone(), s2(&half_turn, &f1(Function::Ei, &at)?)?));
            }
        }
    } else if cls == Function::Expint {
        for node in atoms_where(big_f, &|n| is_fn(n, &[Function::Ei])) {
            let at: Basic = m2(&node.args()[0], &exp_polar(&ng(&half_turn)?)?)?;
            rule.push((
                node.clone(),
                s2(&half_turn, &apply(Function::Expint, &[one(), at])?)?,
            ));
        }
    }
    xreplace(big_f, &rule)
}

/// `acosh(u)` written `log(u + sqrt(u**2 - 1))`: the same for `u >= 1`, and its
/// derivative `1/sqrt(u**2 - 1)` wherever the radical is analytic
/// (`_logarithmic_forms`).
fn logarithmic_forms(big_f: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(big_f, &|n| is_fn(n, &[Function::Acosh])) {
        let u: &Basic = &node.args()[0];
        let root: Basic = sqrt(&(ex(u).pow(2) - 1).get()?)?;
        rule.push((node.clone(), log(&a2(u, &root)?)?));
    }
    xreplace(big_f, &rule)
}

/// Whether [`continued`] leaves the integrand `f` as it is: `f` is then the
/// continuation of its values on the positive axis, and so is its
/// antiderivative (`unchanged_by_continuation`).
pub fn unchanged_by_continuation(f: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(continued(f, x)? == unpolarify(f, false)?)
}

/// The exponents `K` of the monomial arguments `c*x**K` of the branched
/// functions and of the powers with an exponent which is not an integer in `f`,
/// and the pairs `(K, s)` of the branched factors `(x**K)**s` among them
/// (`_branch_bases`).
fn branch_bases(f: &Basic, x: &Basic) -> PolyResult<(Vec<Basic>, Vec<(Basic, Basic)>)> {
    use Function as F;
    let mut exponents_: Vec<Basic> = Vec::new();
    let mut powers: Vec<(Basic, Basic)> = Vec::new();
    let branched_functions: [Function; 9] = [
        F::Log,
        F::Ei,
        F::Ci,
        F::Chi,
        F::Expint,
        F::LowerGamma,
        F::UpperGamma,
        F::BesselJ,
        F::BesselI,
    ];
    let mut push = |k: &Basic| {
        if !exponents_.contains(k) {
            exponents_.push(k.clone());
        }
    };
    for node in atoms_where(f, &|n| n.is_pow() || is_fn(n, &branched_functions)) {
        if node.is_pow() {
            let exponent: &Basic = &node.args()[1];
            if exponent.has(x) || is_integer_node(exponent) {
                continue;
            }
            if let Some(m) = monomial(&node.args()[0], x)? {
                push(&m.2);
                powers.push((m.2, exponent.clone()));
            }
            continue;
        }
        let Some((u, parameters)) = node.args().split_last() else {
            continue;
        };
        let Some(m) = monomial(u, x)? else { continue };
        if parameters.iter().any(|a| a.has(x)) {
            continue;
        }
        push(&m.2);
        let powered: bool = is_fn(&node, &[F::LowerGamma, F::UpperGamma, F::BesselJ, F::BesselI]);
        if powered && !is_integer_node(&parameters[0]) {
            powers.push((m.2, parameters[0].clone()));
        } else if is_fn(&node, &[F::Expint]) && !is_integer_node(&parameters[0]) {
            powers.push((m.2, s2(&parameters[0], &one())?));
        }
    }
    Ok((exponents_, powers))
}

/// `F` with its logarithms and powers of `x` written by the monomial `x**K` of
/// the branched functions of the integrand, when it has one other than `x`:
/// `log(c*x**k)` as `log(c) + k*log(x**K)/K` and `x**e` as `x**(e -
/// K*s)*(x**K)**s` for a factor `(x**K)**s` of the integrand with `e - K*s` an
/// integer, the same on the positive axis (`x*log(x**4)/2` in the
/// antiderivative of `Ci(x**2)` becomes `x*log(x**2)`, the logarithm of the
/// integrand, `x**(8/3)` in that of `x*besselj(1/3, x**2)` becomes
/// `x**2*(x**2)**(1/3)`) (`in_integrand_terms`).
pub fn in_integrand_terms(big_f: &Basic, f: &Basic, x: &Basic) -> R {
    let (exponents_, powers) = branch_bases(f, x)?;
    let others: Vec<&Basic> = exponents_.iter().filter(|k| **k != one()).collect();
    let [big_k] = others.as_slice() else {
        return Ok(big_f.clone());
    };
    let base: Basic = p2(x, big_k)?;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(big_f, &|n| n.is_pow() || is_fn(n, &[Function::Log])) {
        if !node.is_pow() {
            let Some((theta, c, k)) = monomial(&node.args()[0], x)?.filter(|m| m.2 != **big_k) else {
                continue;
            };
            let constant: Basic = log(&m2(&turn(&theta)?, &c)?)?;
            rule.push((node.clone(), (ex(constant) + ex(k) / *big_k * log(&base)).get()?));
        } else if node.args()[0] == *x && !is_integer_node(&node.args()[1]) && !node.args()[1].has(x) {
            for (k, s) in &powers {
                let shift: Basic = s2(&node.args()[1], &m2(big_k, s)?)?;
                if k == *big_k && is_integer_node(&shift) {
                    rule.push((node.clone(), m2(&p2(x, &shift)?, &p2(&base, s)?)?));
                    break;
                }
            }
        }
    }
    if rule.is_empty() {
        return Ok(big_f.clone());
    }
    crate::core::subs::subs_pairs(big_f, &rule)
}

/// `e` with the terms of the same function of `x` collected, and their factors
/// free of `x` simplified by `gammasimp` and `cancel` when that makes them
/// smaller (`a*gamma(a + 1)/gamma(a + 2) + gamma(a + 1)/gamma(a + 2)` is 1)
/// (`_gamma_constants`).
fn gamma_constants(e: &Basic, x: &Basic) -> R {
    let mut groups: Vec<(Basic, Basic)> = Vec::new();
    for term in add_args(e) {
        let (constant, rest) = as_independent(&term, x, false)?;
        match groups.iter_mut().find(|(r, _)| *r == rest) {
            Some(entry) => entry.1 = a2(&entry.1, &constant)?,
            None => groups.push((rest, constant)),
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (rest, mut constant) in groups {
        let gammas: bool = has_heads(&constant, &[Function::Gamma]);
        if gammas || constant.is_add() {
            let reduced: Basic = if gammas { gammasimp(&constant)? } else { constant.clone() };
            let simpler: Basic = factor_terms(&cancel(&reduced)?)?;
            if node_count(&simpler) < node_count(&constant) {
                constant = simpler;
            }
        }
        // (a sum of constants stays a sum of terms: EulerGamma*x - 2*x)
        for c in add_args(&constant) {
            terms.push(m2(&c, &rest)?);
        }
    }
    add_n(&terms)
}

/// `e` with its products multiplied out and its powers collected when that
/// makes it smaller (`x*(Ei(-x) + I*pi) - I*pi*x`), and the constant factors of
/// its terms collected and simplified (`tidy`).
pub fn tidy(e: &Basic, x: &Basic) -> R {
    if matches!(e.head(), Head::Piecewise) {
        return piecewise_of(e, &|a| tidy(a, x));
    }
    let mut best: Basic = e.clone();
    let expanded: Basic = expand_mul(e)?;
    // (the terms over a common denominator with x, as the expansions give
    // them, reduced each: x**(a + 2)*erf(x)/(2*a*x + 2*x))
    let reduced: Vec<Basic> = add_args(&expanded)
        .iter()
        .map(|t| powsimp(&factor_terms(t)?))
        .collect::<PolyResult<_>>()?;
    for form in [expanded.clone(), powsimp(&expanded)?, add_n(&reduced)?] {
        if node_count(&form) < node_count(&best) {
            best = form;
        }
    }
    let collected_: Basic = gamma_constants(&best, x)?;
    Ok(if node_count(&collected_) <= node_count(&best) {
        collected_
    } else {
        best
    })
}

/// The rewritings of the antiderivative `F` of `f`, right for a positive `x`,
/// to be checked off the positive axis, without repetitions: for a `Piecewise`,
/// its pieces without G-functions alone (and with `acosh` written by its
/// logarithm), the smallest first; `F` itself (after [`continued`] when the
/// integrand is unchanged by [`continued`] and `x` is not known real);
/// [`constants`] (also after [`exponential_integrals_as`] when the integrand has
/// `Ei` or `E_1` and `F` not); [`in_integrand_terms`]; [`continued`]; the other
/// pieces of a `Piecewise` (`candidates`).
pub fn candidates(big_f: &Basic, f: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    fn push(found: &mut Vec<Basic>, e: &Basic, x: &Basic) -> PolyResult<()> {
        let tidied: Basic = tidy(e, x)?;
        let text: String = tidied.to_string();
        if found.iter().all(|other| tidied != *other && text != other.to_string()) {
            found.push(tidied);
        }
        Ok(())
    }
    let mut found: Vec<Basic> = Vec::new();
    let mut pieces: Vec<Basic> = Vec::new();
    if matches!(big_f.head(), Head::Piecewise) {
        pieces = big_f.args().iter().map(|pair| pair.args()[0].clone()).collect();
        pieces.sort_by_cached_key(|e| (node_count(e), sort_key(e)));
    }
    // (a piece without G-functions first: x*Ei(x) - exp(x) is right
    // everywhere, the Piecewise of Ei(x) costs minutes of numerical checks)
    for piece in &pieces {
        if !has_any(piece, &is_meijerg) {
            push(&mut found, &logarithmic_forms(piece)?, x)?;
            push(&mut found, piece, x)?;
        }
    }
    let prefer_continued: bool = !yes(x, Predicate::extended_real) && unchanged_by_continuation(f, x)?;
    if prefer_continued {
        push(&mut found, &continued(big_f, x)?, x)?;
    }
    push(&mut found, big_f, x)?;
    let fixed: Basic = constants(big_f, x)?;
    push(&mut found, &fixed, x)?;
    for cls in [Function::Ei, Function::Expint] {
        if has_heads(f, &[cls]) && !has_heads(big_f, &[cls]) {
            push(&mut found, &constants(&exponential_integrals_as(big_f, cls)?, x)?, x)?;
        }
    }
    push(&mut found, &in_integrand_terms(&fixed, f, x)?, x)?;
    if !prefer_continued {
        push(&mut found, &continued(big_f, x)?, x)?;
    }
    for piece in &pieces {
        push(&mut found, &logarithmic_forms(piece)?, x)?;
        push(&mut found, piece, x)?;
    }
    Ok(found)
}
