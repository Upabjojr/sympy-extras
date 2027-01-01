//! Port of `sympy_extras/functions/special/_bessel_asymptotics.py`.
//!
//! Asymptotic expansions at infinity of the Bessel family: the series of
//! `besselj`, `bessely`, `hankel1`, `hankel2`, `besseli`,
//! `besselk`, the spherical Bessel functions, the Kelvin functions, the
//! Struve, Anger–Weber and Lommel functions and the derivatives of the Airy
//! functions where their argument `z` goes to infinity along a ray `z ~
//! c*x**(-rho)` (`x -> 0+`, `rho > 0`), with the argument `theta` of
//! `c` deciding the formula (the Stokes phenomenon).
//!
//! With `omega = z - nu*pi/2 - pi/4` and Hankel's coefficients `a_k(nu) =
//! (4*nu**2 - 1)*(4*nu**2 - 9)*...*(4*nu**2 - (2*k - 1)**2)/(k!*8**k)`
//! ([DLMF] 10.17.1):
//!
//! * `hankel1(nu, z) ~ sqrt(2/pi)*z**(-1/2)*exp(I*omega)*sum(I**k*a_k/z**k)`
//!   for `-pi < theta < 2*pi`, `hankel2` with `-I` for `-2*pi < theta <
//!   pi` ([DLMF] 10.17.5, 10.17.6);
//! * `besselj`, `bessely` their half sum and difference: on the positive
//!   axis the waves `cos(omega)*P - sin(omega)*Q` and `sin(omega)*P +
//!   cos(omega)*Q` ([DLMF] 10.17.3, 10.17.4), off the real axis (`0 <
//!   |theta| < pi`) the growing wave alone, `hankel2/2` above the axis and
//!   `hankel1/2` below it for `besselj` (the other is smaller than every
//!   power of `z` there); on the negative axis, the cut of the functions of
//!   a noninteger order, the principal values `besselj(nu, -w) =
//!   exp(I*pi*nu)*besselj(nu, w)`, `bessely(nu, -w) =
//!   exp(-I*pi*nu)*bessely(nu, w) + 2*I*cos(pi*nu)*besselj(nu, w)`,
//!   `hankel2(nu, -w) = 2*cos(pi*nu)*hankel2(nu, w) +
//!   exp(I*pi*nu)*hankel1(nu, w)` ([DLMF] 10.11.2, 10.11.5), only where the
//!   argument is real (the side of the cut is otherwise not known);
//! * `besselk(nu, z) ~ sqrt(pi/2)*z**(-1/2)*exp(-z)*sum(a_k/z**k)` for
//!   `|theta| < 3*pi/2` ([DLMF] 10.40.2), `besseli(nu, z) ~
//!   exp(z)/sqrt(2*pi)*z**(-1/2)*sum((-1)**k*a_k/z**k) + s*I*exp(s*I*pi*nu)*
//!   exp(-z)/sqrt(2*pi)*z**(-1/2)*sum(a_k/z**k)` with `s = sign(theta)`
//!   ([DLMF] 10.40.5), the first part alone for `|theta| < pi/2`, the
//!   second for `|theta| > pi/2`, both on the imaginary axis;
//! * the spherical functions of an integer order are their closed forms in
//!   sines and cosines (the series terminate), the others
//!   `sqrt(pi/2)*z**(-1/2)` times the function of the order `nu + 1/2`;
//! * the Kelvin functions of a real argument going to `+oo` ([DLMF] 10.61.1,
//!   10.61.2, by the expansions above at `z*exp(+-3*pi*I/4)` and
//!   `z*exp(+-pi*I/4)`): `ber + I*bei ~ exp(z/sqrt(2))/sqrt(2*pi*z)*
//!   sum(a_k/z**k*exp(I*psi_k))`, `psi_k = z/sqrt(2) + nu*pi/2 - pi/8 +
//!   3*k*pi/4`, and `ker - I*kei ~ sqrt(pi/(2*z))*exp(-z/sqrt(2))*
//!   sum(a_k/z**k*exp(I*chi_k))`, `chi_k = z/sqrt(2) + nu*pi/2 + pi/8 +
//!   k*pi/4` (the exponentially smaller parts of `ber` and `bei` left);
//! * `struveh = bessely + (1/pi)*sum(gamma(k + 1/2)*(z/2)**(nu - 2*k -
//!   1)/gamma(nu + 1/2 - k))` for `|theta| < pi` and `struvel = besseli -
//!   (1/pi)*sum((-1)**k*...)` for `|theta| < pi/2` ([DLMF] 11.2.5, 11.2.6,
//!   11.6.1, 11.6.2);
//! * `angerj = besselj + sin(pi*nu)*A_nu`, `webere = -bessely -
//!   cos(pi*nu)*A_nu - A_(-nu)` ([DLMF] 11.10.15, 11.10.16) with `A_nu(z) =
//!   1/pi*int_0^oo exp(-nu*t - z*sinh(t)) dt ~ 1/pi*sum(c_k*k!/z**(k + 1))`
//!   by Watson's lemma, `c_k` the Taylor coefficients of
//!   `exp(-nu*asinh(u))/sqrt(1 + u**2)`: `c_(2j) = prod((nu**2 - (2i -
//!   1)**2), i <= j)/(2j)!`, `c_(2j+1) = -nu*prod((nu**2 - 4i**2), i <=
//!   j)/(2j + 1)!` (from the equation `(1 + u**2)*f'' + u*f' = nu**2*f` of
//!   `f = exp(-nu*asinh(u))`), on rays with `|theta| < pi/2`;
//! * `lommels2(mu, nu, z) ~ z**(mu - 1)*sum((-1)**k*prod((mu - 2*j + 1)**2 -
//!   nu**2, j <= k)*z**(-2*k))` for `|theta| < pi` ([DLMF] 11.9.9) and
//!   `lommels1 = lommels2 - 2**(mu - 1)*gamma((mu - nu + 1)/2)*gamma((mu + nu +
//!   1)/2)*(sin((mu - nu)*pi/2)*besselj(nu, z) - cos((mu - nu)*pi/2)*
//!   bessely(nu, z))` ([DLMF] 11.9.5);
//! * `airyai`, `airyaiprime` for `|theta| < pi`, `airybi`,
//!   `airybiprime` with their two parts (`airybi = +-I*airyai +
//!   2*exp(-+pi*I/6)*airyai(z*exp(-+2*pi*I/3))`, [DLMF] 9.2.11): the growing
//!   `exp(zeta)` for `|theta| < pi/3`, `+-I` times the `airyai` form
//!   for `pi/3 < |theta| < pi`, both on `|theta| = pi/3` ([DLMF] 9.7.5 -
//!   9.7.8, `zeta = 2/3*z**(3/2)`, `u_k`, `v_k` of 9.7.2); the
//!   derivatives on the negative axis ([DLMF] 9.7.10, 9.7.12).
//!
//! The expansions are made to the relative order `x**n`: the number of
//! terms in `1/z` is `ceil(n/rho)`. A ray within `1e-9` of a line
//! where the formula changes, but not on it, gives no expansion, nor does a
//! ray whose direction is not a number. Every formula was checked against
//! mpmath at large arguments in several directions, the two sides of each
//! line included.
//!
//! References
//! ==========
//!
//! .. [DLMF] NIST Digital Library of Mathematical Functions, 9.2, 9.7, 10.11,
//!    10.17, 10.40, 10.61, 11.2, 11.6, 11.9, 11.10.
//! .. [Olver] F. W. J. Olver, *Asymptotics and Special Functions*, Academic
//!    Press, 1974, chapter 7 (Hankel's expansions and their regions).

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::evalf::{numeric_value, parts, real_rat, Real};
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::core::series::{caught, leadterm};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::asymptotic_rules::{
    alternating, depends, i, int, integer_of, m2, minus, number, order_in, pi, pwi, rational, refuted, sqrt, yes,
};
use crate::functions::elementary::exponential::exp;
use crate::functions::elementary::trigonometric::{cos, sin};
use crate::functions::special::gamma_functions::gamma;
use crate::numbers::{rat, rat_ceil, rat_from_parts, Int, Rat};

type R = PolyResult<Basic>;
type O = PolyResult<Option<Basic>>;

/// The most terms of an expansion.
const MOST_TERMS: i64 = 40;
/// The precision of the direction of a ray.
const PREC: usize = 200;

/// A direction this close to a line (in radians) is on it (`_ON_LINE`).
fn on_line() -> Real {
    real_rat(&rat_from_parts(Int::ONE, Int::from(10).pow(40)), PREC)
}

/// A direction this close to a line but not on it gives no expansion
/// (`_NEAR_LINE`).
fn near_line() -> Real {
    real_rat(&rat(1, 1_000_000_000), PREC)
}

fn size(x: Real) -> Real {
    if x < Real::ZERO {
        -x
    } else {
        x
    }
}

/// The line of the argument `p/q*pi` (the Python takes the nearest one to a
/// float angle).
type Line = (i64, i64);

/// The ray along which the argument `z` goes to infinity as `x -> 0+`: `z ~
/// c*x**(-rho)`, `theta = arg(c)` in `(-pi, pi]` (`turn = theta/pi` at 200
/// bits), and on the negative axis the side of the cut `z` is on for small
/// positive `x`: `1` above it or on it (where the principal value is the limit
/// from above), `-1` below it, `None` when not known.
#[derive(Debug, Clone)]
pub struct Ray {
    pub rho: Rat,
    turn: Real,
    theta: Real,
    pi: Real,
    pub side: Option<i64>,
}

impl Ray {
    /// `theta - angle` at 200 bits (`_offset`).
    fn offset(&self, line: Line) -> Real {
        (&self.turn - real_rat(&rat(line.0, line.1), PREC)) * &self.pi
    }

    /// `theta`.
    pub fn theta(&self) -> f64 {
        self.theta.to_f64().value()
    }

    /// Whether the argument is above the real axis, `theta > 0`.
    pub fn above(&self) -> bool {
        self.theta > Real::ZERO
    }

    /// Whether the ray is the line of the argument `angle`.
    pub fn on(&self, line: Line) -> bool {
        size(self.offset(line)) < on_line()
    }

    /// Whether the ray is near one of the lines but not on it (its formula is
    /// then not decided).
    pub fn doubtful(&self, lines: &[Line]) -> bool {
        lines.iter().any(|line| {
            let distance: Real = size(self.offset(*line));
            distance >= on_line() && distance < near_line()
        })
    }

    /// Whether `low < theta < high` (off both ends).
    pub fn inside(&self, low: Line, high: Line) -> bool {
        self.offset(low) >= on_line() && self.offset(high) <= -on_line()
    }

    /// The number of terms in `1/w` for a relative order `x**n`, `w =
    /// z**scale`.
    pub fn terms(&self, n: i64, scale: (i64, i64)) -> i64 {
        let step: Rat = self.rho.clone() * rat(scale.0, scale.1);
        let count: i64 = i64::try_from(&rat_ceil(&(rat(n, 1) / step))).unwrap_or(MOST_TERMS);
        count.clamp(1, MOST_TERMS)
    }
}

/// The side of the negative axis `z` is on for small positive `x` (see
/// [`Ray`]) (`_side`).
fn side(z: &Basic, x: &Basic) -> PolyResult<Option<i64>> {
    let positive: Basic = Dummy::new("x", &[(Predicate::positive, true)]).0;
    let at: Basic = crate::core::subs::subs(z, x, &positive)?;
    if yes(&at, Predicate::extended_real) {
        // (negative for small x: its leading term is)
        return Ok(Some(1));
    }
    let part: Basic = crate::functions::elementary::complexes::im(&at)?;
    Ok(if yes(&part, Predicate::extended_positive) {
        Some(1)
    } else if yes(&part, Predicate::extended_negative) {
        Some(-1)
    } else {
        None
    })
}

/// The [`Ray`] of `z` as `x -> 0+`; `None` when `z` does not go to infinity as
/// a power of `x` along a ray of known direction.
pub fn ray(z: &Basic, x: &Basic, logx: Option<&Basic>) -> PolyResult<Option<Ray>> {
    let (c, e): (Basic, Basic) = match leadterm(z, x, logx, &Basic::one()) {
        Ok(found) => found,
        Err(PolyError::ZeroDivision(_)) => return Ok(None),
        Err(error) if caught(&error, true, true, true, false) => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(exponent) = e.as_rational().filter(|r| **r < Rat::ZERO) else {
        return Ok(None);
    };
    if depends(&c, x) || c.preorder().iter().any(|n| n.is_function(Function::ExpPolar)) {
        return Ok(None);
    }
    let Some(pi) = numeric_value(&Basic::pi(), PREC).map(|v| parts(&v).0) else {
        return Ok(None);
    };
    let turn: Option<Real> = if c.free_symbols().is_empty() {
        // (no argument at zero)
        numeric_value(&c, PREC)
            .and_then(|value| {
                crate::functions::elementary::argument::argument_value(Function::Arg, std::slice::from_ref(&value), PREC)
            })
            .map(|angle| parts(&angle).0 / &pi)
    } else if yes(&c, Predicate::extended_positive) {
        Some(Real::ZERO)
    } else if yes(&c, Predicate::extended_negative) {
        Some(Real::ONE)
    } else {
        None
    };
    let Some(turn) = turn else { return Ok(None) };
    let turn: Real = turn.with_precision(PREC).value();
    let side: Option<i64> = if size(real_rat(&Rat::ONE, PREC) - &turn) < near_line() {
        side(z, x)?
    } else {
        None
    };
    let theta: Real = &turn * &pi;
    Ok(Some(Ray {
        rho: -exponent.clone(),
        turn,
        theta,
        pi,
        side,
    }))
}

/// Hankel's `a_k(nu) = prod(4*nu**2 - (2*j - 1)**2, j <= k)/(k!*8**k)` ([DLMF]
/// 10.17.1).
pub fn hankel_coefficient(nu: &Basic, k: i64) -> R {
    let four_nu2: Basic = m2(&int(4), &pwi(nu, 2)?)?;
    let mut factors: Vec<Basic> = Vec::new();
    let mut divisor: Int = Int::ONE;
    for j in 1..=k {
        factors.push(sub(&four_nu2, &int((2 * j - 1) * (2 * j - 1)))?);
        divisor *= Int::from(8 * j);
    }
    div(&mul(&factors)?, &Basic::integer(divisor))
}

/// `N` when `a_k(nu) = 0` for every `k > N` (`nu` a half integer, `N = |nu| -
/// 1/2`); `None` otherwise (`_terminates`).
fn terminates(nu: &Basic) -> PolyResult<Option<i64>> {
    let twice: Basic = m2(&int(2), nu)?;
    Ok(integer_of(&twice).filter(|t| t % 2 != 0).map(|t| (t.abs() - 1) / 2))
}

/// The number of the terms of Hankel's series which are not 0 among the first
/// `count`, and whether an order term follows them.
fn reached(nu: &Basic, count: i64) -> PolyResult<(i64, bool)> {
    Ok(match terminates(nu)? {
        Some(end) => (count.min(end + 1), end >= count),
        None => (count, true),
    })
}

/// `sum(unit**k*a_k(nu)/z**k, k < count) + O(z**(-count))`, without the order
/// term when the series terminates before `count` (`_hankel_sum`).
fn hankel_sum(nu: &Basic, z: &Basic, count: i64, x: &Basic, unit: &Basic) -> R {
    let (last, rest) = reached(nu, count)?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..last {
        terms.push(mul(&[pwi(unit, k)?, hankel_coefficient(nu, k)?, pwi(z, -k)?])?);
    }
    if rest {
        terms.push(order_in(&pwi(z, -count)?, x)?);
    }
    add(&terms)
}

/// `nu*pi/2`.
fn quarter_turns(nu: &Basic) -> R {
    mul(&[nu.clone(), pi(), Basic::half()])
}

fn omega(nu: &Basic, z: &Basic) -> R {
    sub(z, &add(&[quarter_turns(nu)?, div(&pi(), &int(4))?])?)
}

/// `1/sqrt(z)`, the principal power.
fn root_of_inverse(z: &Basic) -> R {
    pow(z, &rational(-1, 2))
}

/// `sqrt(2/pi)`.
fn two_over_pi() -> R {
    sqrt(&div(&int(2), &pi())?)
}

/// `sqrt(pi/2)`.
fn half_pi_root() -> R {
    sqrt(&div(&pi(), &int(2))?)
}

/// The expansion of `hankel1` (`kind = 1`) or `hankel2` (`kind = 2`) with the
/// principal powers of `z` ([DLMF] 10.17.5, 10.17.6) (`_hankel`).
fn hankel(kind: i64, nu: &Basic, z: &Basic, count: i64, x: &Basic) -> R {
    let unit: Basic = if kind == 1 { i() } else { minus(&i())? };
    let wave: Basic = exp(&m2(&unit, &omega(nu, z)?)?)?;
    mul(&[
        two_over_pi()?,
        root_of_inverse(z)?,
        wave,
        hankel_sum(nu, z, count, x, &unit)?,
    ])
}

/// The expansions of `besselj` (`first`) and `bessely` on the positive real
/// axis ([DLMF] 10.17.3, 10.17.4) (`_waves`).
fn waves(first: bool, nu: &Basic, z: &Basic, count: i64, x: &Basic) -> R {
    let (last, rest) = reached(nu, count)?;
    let part = |start: i64| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for k in (start..last).step_by(2) {
            terms.push(mul(&[int(alternating(k / 2)), hankel_coefficient(nu, k)?, pwi(z, -k)?])?);
        }
        add(&terms)
    };
    let (even, odd) = (part(0)?, part(1)?);
    let omega: Basic = omega(nu, z)?;
    let (c, s) = (cos(&omega)?, sin(&omega)?);
    let mut body: Basic = if first {
        sub(&m2(&c, &even)?, &m2(&s, &odd)?)?
    } else {
        add(&[m2(&s, &even)?, m2(&c, &odd)?])?
    };
    if rest {
        body = add(&[body, order_in(&pwi(z, -count)?, x)?])?;
    }
    mul(&[two_over_pi()?, root_of_inverse(z)?, body])
}

fn cos_pi(nu: &Basic) -> R {
    cos(&m2(&pi(), nu)?)
}

/// `exp(sign*I*pi*nu)`.
fn exp_i_pi(nu: &Basic, sign: i64) -> R {
    exp(&mul(&[int(sign), i(), pi(), nu.clone()])?)
}

/// The parts of the modified functions (`_modified`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Modified {
    /// the `exp(z)`-part of `besseli`
    Growing,
    /// the `exp(-z)`-part of `besseli`
    Decaying,
    /// `besselk`
    K,
}

/// `exp(z)`-part, the `exp(-z)`-part of `besseli` with `s = sign` or `besselk`
/// ([DLMF] 10.40.2, 10.40.5) (`_modified`).
fn modified(kind: Modified, nu: &Basic, z: &Basic, count: i64, x: &Basic, sign: i64) -> R {
    let inverse_root: Basic = root_of_inverse(z)?;
    let root = || div(&Basic::one(), &sqrt(&m2(&int(2), &pi())?)?);
    match kind {
        Modified::K => mul(&[
            half_pi_root()?,
            inverse_root,
            exp(&minus(z)?)?,
            hankel_sum(nu, z, count, x, &Basic::one())?,
        ]),
        Modified::Growing => mul(&[
            root()?,
            inverse_root,
            exp(z)?,
            hankel_sum(nu, z, count, x, &Basic::negative_one())?,
        ]),
        Modified::Decaying => mul(&[
            int(sign),
            i(),
            exp_i_pi(nu, sign)?,
            root()?,
            inverse_root,
            exp(&minus(z)?)?,
            hankel_sum(nu, z, count, x, &Basic::one())?,
        ]),
    }
}

/// The cylinder functions: `besselj`, `bessely`, `hankel1`, `hankel2`,
/// `besseli`, `besselk` (the `kind` of `bessel_at_infinity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cylinder {
    J,
    Y,
    H1,
    H2,
    I,
    K,
}

/// The expansion of the function `kind` of the order `nu` (free of `x`) at an
/// argument `z` going to infinity as `x -> 0+`, to the relative order `x**n`;
/// `None` where it is not known (see the module).
pub fn bessel_at_infinity(kind: Cylinder, nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    if nu.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)? else { return Ok(None) };
    let count: i64 = way.terms(n, (1, 1));
    if way.doubtful(&[(0, 1), (1, 2), (-1, 2), (1, 1)]) {
        return Ok(None);
    }
    if way.on((1, 1)) {
        // on the cut: by the functions of -z (DLMF 10.11.2, 10.11.5), on the side of the cut z is on
        let minus_z: Basic = minus(z)?;
        if kind == Cylinder::J && yes(nu, Predicate::integer) {
            return m2(&pow(&Basic::negative_one(), nu)?, &waves(true, nu, &minus_z, count, x)?).map(Some);
        }
        if kind == Cylinder::K {
            // (DLMF 10.40.2 holds for |theta| < 3*pi/2: the principal powers on either side)
            return modified(Modified::K, nu, z, count, x, 1).map(Some);
        }
        let Some(side) = way.side else { return Ok(None) };
        return match kind {
            Cylinder::J => m2(&exp_i_pi(nu, side)?, &waves(true, nu, &minus_z, count, x)?),
            Cylinder::Y => add(&[
                m2(&exp_i_pi(nu, -side)?, &waves(false, nu, &minus_z, count, x)?)?,
                mul(&[
                    int(2 * side),
                    i(),
                    cos_pi(nu)?,
                    waves(true, nu, &minus_z, count, x)?,
                ])?,
            ]),
            Cylinder::H1 | Cylinder::H2 => {
                let own: i64 = if kind == Cylinder::H1 { 1 } else { 2 };
                if (own == 1) == (side == 1) {
                    hankel(own, nu, z, count, x)
                } else {
                    add(&[
                        mul(&[int(2), cos_pi(nu)?, hankel(own, nu, &minus_z, count, x)?])?,
                        m2(&exp_i_pi(nu, side)?, &hankel(3 - own, nu, &minus_z, count, x)?)?,
                    ])
                }
            }
            // (K returned above)
            Cylinder::I | Cylinder::K => modified(Modified::Decaying, nu, z, count, x, side),
        }
        .map(Some);
    }
    match kind {
        Cylinder::J | Cylinder::Y => {
            let first: bool = kind == Cylinder::J;
            if way.on((0, 1)) {
                return waves(first, nu, z, count, x).map(Some);
            }
            if way.above() {
                // above the axis hankel2 grows: besselj ~ hankel2/2, bessely ~ I*hankel2/2
                let factor: Basic = if first {
                    Basic::half()
                } else {
                    m2(&Basic::half(), &i())?
                };
                return m2(&factor, &hankel(2, nu, z, count, x)?).map(Some);
            }
            let factor: Basic = if first {
                Basic::half()
            } else {
                m2(&rational(-1, 2), &i())?
            };
            m2(&factor, &hankel(1, nu, z, count, x)?)
        }
        Cylinder::H1 => hankel(1, nu, z, count, x),
        Cylinder::H2 => hankel(2, nu, z, count, x),
        Cylinder::K => modified(Modified::K, nu, z, count, x, 1),
        Cylinder::I => {
            let sign: i64 = if way.above() { 1 } else { -1 };
            if way.inside((-1, 2), (1, 2)) {
                modified(Modified::Growing, nu, z, count, x, sign)
            } else if way.on((1, 2)) || way.on((-1, 2)) {
                add(&[
                    modified(Modified::Growing, nu, z, count, x, sign)?,
                    modified(Modified::Decaying, nu, z, count, x, sign)?,
                ])
            } else {
                modified(Modified::Decaying, nu, z, count, x, sign)
            }
        }
    }
    .map(Some)
}

/// The expansion of `jn` (`kind` the `J` of its cylinder function), `yn`
/// (`Y`), `hn1` (`H1`) or `hn2` (`H2`) at an argument going to infinity: the
/// closed form for an integer order, else `sqrt(pi/2)*z**(-1/2)` times the
/// expansion of the order `nu + 1/2`.
pub fn spherical_at_infinity(kind: Cylinder, nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    if nu.has(x) {
        return Ok(None);
    }
    if let Some(order) = integer_of(nu).filter(|order| order.abs() <= 64) {
        if ray(z, x, logx)?.is_none() {
            return Ok(None);
        }
        let (p, q): (Basic, Basic) = match kind {
            Cylinder::J => (Basic::one(), Basic::zero()),
            Cylinder::Y => (Basic::zero(), Basic::one()),
            Cylinder::H1 => (Basic::one(), i()),
            _ => (Basic::one(), minus(&i())?),
        };
        return super::bessel::spherical_by_waves(order, z, &p, &q).map(Some);
    }
    let order: Basic = add(&[nu.clone(), Basic::half()])?;
    match bessel_at_infinity(kind, &order, z, x, n, logx)? {
        Some(found) => mul(&[half_pi_root()?, root_of_inverse(z)?, found]).map(Some),
        None => Ok(None),
    }
}

/// The expansion of `ber`, `bei`, `ker` or `kei` (the head `f`) at a real
/// argument going to `+oo` (see the module); `None` elsewhere.
pub fn kelvin_at_infinity(f: Function, nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    if nu.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)?.filter(|way| way.on((0, 1))) else {
        return Ok(None);
    };
    let count: i64 = way.terms(n, (1, 1));
    let s2: Basic = sqrt(&int(2))?;
    let first: bool = matches!(f, Function::KelvinBer | Function::KelvinBei);
    let shift: Basic = div(&pi(), &int(8))?;
    let phase0: Basic = add(&[
        div(z, &s2)?,
        quarter_turns(nu)?,
        if first { minus(&shift)? } else { shift },
    ])?;
    let step: Basic = div(&m2(&int(if first { 3 } else { 1 }), &pi())?, &int(4))?;
    let trig: fn(&Basic) -> R = if matches!(f, Function::KelvinBer | Function::KelvinKer) {
        cos
    } else {
        sin
    };
    let (last, rest) = reached(nu, count)?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..last {
        let phase: Basic = add(&[phase0.clone(), m2(&int(k), &step)?])?;
        terms.push(mul(&[hankel_coefficient(nu, k)?, pwi(z, -k)?, trig(&phase)?])?);
    }
    let mut body: Basic = add(&terms)?;
    if rest {
        body = add(&[body, order_in(&pwi(z, -count)?, x)?])?;
    }
    if first {
        let root: Basic = div(&Basic::one(), &sqrt(&m2(&int(2), &pi())?)?)?;
        return mul(&[exp(&div(z, &s2)?)?, root, root_of_inverse(z)?, body]).map(Some);
    }
    let sign: i64 = if f == Function::KelvinKer { 1 } else { -1 };
    mul(&[
        int(sign),
        half_pi_root()?,
        root_of_inverse(z)?,
        exp(&minus(&div(z, &s2)?)?)?,
        body,
    ])
    .map(Some)
}

/// `struveh - bessely` (or `struvel - besseli`) to `count` terms ([DLMF]
/// 11.6.1, 11.6.2) (`_struve_tail`).
fn struve_tail(nu: &Basic, z: &Basic, count: i64, x: &Basic, modified: bool) -> R {
    // (a symbolic order: the power (z/2)**(nu - 1) a factor, the order term relative to it)
    let symbolic: bool = !nu.free_symbols().is_empty();
    let half_z: Basic = m2(z, &Basic::half())?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        let upper: Basic = add(&[nu.clone(), Basic::half(), int(-k)])?;
        if yes(&upper, Predicate::integer) && yes(&upper, Predicate::nonpositive) {
            continue; // 1/gamma at a pole
        }
        let sign: i64 = if modified { alternating(k + 1) } else { 1 };
        let power: Basic = if symbolic {
            pwi(&half_z, -2 * k)?
        } else {
            pow(&half_z, &add(&[nu.clone(), int(-2 * k - 1)])?)?
        };
        terms.push(mul(&[
            int(sign),
            gamma(&add(&[int(k), Basic::half()])?)?,
            power,
            div(&Basic::one(), &m2(&pi(), &gamma(&upper)?)?)?,
        ])?);
    }
    if symbolic {
        terms.push(order_in(&pwi(z, -2 * count)?, x)?);
        return m2(&pow(&half_z, &sub(nu, &Basic::one())?)?, &add(&terms)?);
    }
    terms.push(order_in(&pow(z, &add(&[nu.clone(), int(-2 * count - 1)])?)?, x)?);
    add(&terms)
}

/// The expansion of `struveh` (`struvel` when `modified`) at an argument going
/// to infinity: `bessely` and its tail for `|theta| < pi`, `besseli` and its
/// tail for `|theta| < pi/2`.
pub fn struve_at_infinity(modified: bool, nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    if nu.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)? else { return Ok(None) };
    let inside: bool = if modified {
        way.inside((-1, 2), (1, 2))
    } else {
        way.inside((-1, 1), (1, 1))
    };
    if !inside {
        return Ok(None);
    }
    let kind: Cylinder = if modified { Cylinder::I } else { Cylinder::Y };
    match bessel_at_infinity(kind, nu, z, x, n, logx)? {
        Some(bessel) => add(&[bessel, struve_tail(nu, z, way.terms(n, (2, 1)), x, modified)?]).map(Some),
        None => Ok(None),
    }
}

/// `A_nu(z) ~ 1/pi*sum(c_k*k!/z**(k + 1))` (see the module) (`_anger_a`).
fn anger_a(nu: &Basic, z: &Basic, count: i64, x: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    let nu2: Basic = pwi(nu, 2)?;
    let mut even: Basic = Basic::one();
    let mut odd: Basic = minus(nu)?;
    for k in 0..count {
        let j: i64 = k / 2;
        let coefficient: &Basic = if k % 2 == 0 {
            if j > 0 {
                even = m2(&even, &sub(&nu2, &int((2 * j - 1) * (2 * j - 1)))?)?;
            }
            &even
        } else {
            if j > 0 {
                odd = m2(&odd, &sub(&nu2, &int(4 * j * j))?)?;
            }
            &odd
        };
        terms.push(m2(coefficient, &pwi(z, -k - 1)?)?);
    }
    terms.push(order_in(&pwi(z, -count - 1)?, x)?);
    m2(&div(&Basic::one(), &pi())?, &add(&terms)?)
}

/// The expansion of `angerj` (`anger`) or `webere` at an argument going to
/// infinity with `|theta| < pi/2`.
pub fn anger_weber_at_infinity(anger: bool, nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    if nu.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)?.filter(|way| way.inside((-1, 2), (1, 2))) else {
        return Ok(None);
    };
    let count: i64 = way.terms(n, (1, 1));
    let kind: Cylinder = if anger { Cylinder::J } else { Cylinder::Y };
    let Some(bessel) = bessel_at_infinity(kind, nu, z, x, n, logx)? else {
        return Ok(None);
    };
    let angle: Basic = m2(&pi(), nu)?;
    if anger {
        return add(&[bessel, m2(&sin(&angle)?, &anger_a(nu, z, count, x)?)?]).map(Some);
    }
    add(&[
        minus(&bessel)?,
        mul(&[Basic::negative_one(), cos(&angle)?, anger_a(nu, z, count, x)?])?,
        minus(&anger_a(&minus(nu)?, z, count, x)?)?,
    ])
    .map(Some)
}

/// The expansion of `lommels1` (`first`) or `lommels2` at an argument going to
/// infinity with `|theta| < pi`.
pub fn lommel_at_infinity(
    first: bool,
    mu: &Basic,
    nu: &Basic,
    z: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
) -> O {
    if mu.has(x) || nu.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)?.filter(|way| way.inside((-1, 1), (1, 1))) else {
        return Ok(None);
    };
    let count: i64 = way.terms(n, (2, 1));
    let mut terms: Vec<Basic> = Vec::new();
    let mut coefficient: Basic = Basic::one();
    let nu2: Basic = pwi(nu, 2)?;
    let mut ended: bool = false;
    for k in 0..count {
        if k > 0 {
            coefficient = m2(&coefficient, &sub(&pwi(&sub(mu, &int(2 * k - 1))?, 2)?, &nu2)?)?;
        }
        if yes(&coefficient, Predicate::zero) {
            ended = true;
            break;
        }
        terms.push(mul(&[
            int(alternating(k)),
            coefficient.clone(),
            pow(z, &sub(mu, &int(2 * k + 1))?)?,
        ])?);
    }
    if !ended {
        terms.push(order_in(&pow(z, &sub(mu, &int(2 * count + 1))?)?, x)?);
    }
    let algebraic: Basic = add(&terms)?;
    if !first {
        return Ok(Some(algebraic));
    }
    let low: Basic = div(&add(&[sub(mu, nu)?, Basic::one()])?, &int(2))?;
    let high: Basic = div(&add(&[mu.clone(), nu.clone(), Basic::one()])?, &int(2))?;
    for g in [&low, &high] {
        if !refuted(g, Predicate::integer) && !yes(g, Predicate::positive) {
            return Ok(None); // (a pole of the factor, or perhaps one)
        }
    }
    let j: Option<Basic> = bessel_at_infinity(Cylinder::J, nu, z, x, n, logx)?;
    let y: Option<Basic> = bessel_at_infinity(Cylinder::Y, nu, z, x, n, logx)?;
    let (Some(j), Some(y)) = (j, y) else { return Ok(None) };
    let angle: Basic = quarter_turns(&sub(mu, nu)?)?;
    let factor: Basic = mul(&[
        pow(&int(2), &sub(mu, &Basic::one())?)?,
        gamma(&low)?,
        gamma(&high)?,
    ])?;
    let both: Basic = sub(&m2(&sin(&angle)?, &j)?, &m2(&cos(&angle)?, &y)?)?;
    sub(&algebraic, &m2(&factor, &both)?).map(Some)
}

/// `u_k = gamma(3k + 1/2)/(54**k*k!*gamma(k + 1/2))` ([DLMF] 9.7.2)
/// (`_airy_u`).
fn airy_u(k: i64) -> R {
    let divisor: Basic = mul(&[
        pwi(&int(54), k)?,
        crate::functions::combinatorial::factorials::factorial(&int(k))?,
        gamma(&rational(2 * k + 1, 2))?,
    ])?;
    div(&gamma(&rational(6 * k + 1, 2))?, &divisor)
}

/// `v_k = -(6k + 1)/(6k - 1)*u_k` ([DLMF] 9.7.2) (`_airy_v`).
fn airy_v(k: i64) -> R {
    m2(&number(&(rat(-(6 * k + 1), 1) / rat(6 * k - 1, 1))), &airy_u(k)?)
}

/// `zeta = 2/3*z**(3/2)`.
fn airy_zeta(z: &Basic) -> R {
    m2(&rational(2, 3), &pow(z, &rational(3, 2))?)
}

/// `sum(sign**k*c_k/zeta**k) + O(zeta**(-count))`, `c = v` for the derivatives,
/// `u` otherwise (`_airy_sum`).
fn airy_sum(z: &Basic, count: i64, x: &Basic, derivative: bool, sign: i64) -> R {
    let zeta: Basic = airy_zeta(z)?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        let own: i64 = if sign < 0 { alternating(k) } else { 1 };
        let c: Basic = if derivative { airy_v(k)? } else { airy_u(k)? };
        terms.push(mul(&[int(own), c, pwi(&zeta, -k)?])?);
    }
    terms.push(order_in(&pwi(&zeta, -count)?, x)?);
    add(&terms)
}

/// `(decaying, growing)`: the `exp(-zeta)` form of `airyai` (`airyaiprime`) and
/// the `exp(zeta)` form of `airybi` (`airybiprime`) ([DLMF] 9.7.5 - 9.7.8)
/// (`_airy_parts`).
fn airy_parts(derivative: bool, z: &Basic, count: i64, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let zeta: Basic = airy_zeta(z)?;
    let power: Basic = pow(z, &rational(if derivative { 1 } else { -1 }, 4))?;
    let root: Basic = sqrt(&pi())?;
    let decaying: Basic = mul(&[
        int(if derivative { -1 } else { 1 }),
        div(&power, &m2(&int(2), &root)?)?,
        exp(&minus(&zeta)?)?,
        airy_sum(z, count, x, derivative, -1)?,
    ])?;
    let growing: Basic = mul(&[
        div(&power, &root)?,
        exp(&zeta)?,
        airy_sum(z, count, x, derivative, 1)?,
    ])?;
    Ok((decaying, growing))
}

/// `airyaiprime` (`first`) and `airybiprime` at `z = -w`, `w -> +oo` ([DLMF]
/// 9.7.10, 9.7.12) (`_airy_negative_axis`).
fn airy_negative_axis(first: bool, z: &Basic, count: i64, x: &Basic) -> R {
    let w: Basic = minus(z)?;
    let zeta: Basic = airy_zeta(&w)?;
    let part = |start: i64| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for k in (start..count).step_by(2) {
            terms.push(mul(&[int(alternating(k / 2)), airy_v(k)?, pwi(&zeta, -k)?])?);
        }
        add(&terms)
    };
    let (even, odd) = (part(0)?, part(1)?);
    let phase: Basic = sub(&zeta, &div(&pi(), &int(4))?)?;
    let (c, s) = (cos(&phase)?, sin(&phase)?);
    let body: Basic = if first {
        sub(&m2(&s, &even)?, &m2(&c, &odd)?)?
    } else {
        add(&[m2(&c, &even)?, m2(&s, &odd)?])?
    };
    m2(
        &div(&pow(&w, &rational(1, 4))?, &sqrt(&pi())?)?,
        &add(&[body, order_in(&pwi(&zeta, -count)?, x)?])?,
    )
}

/// The expansion of `airyai`, `airybi`, `airyaiprime` or `airybiprime` (the
/// head `f`) at an argument going to infinity off the negative axis (the
/// derivatives on it too); `None` elsewhere.
pub fn airy_at_infinity(f: Function, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    let Some(way) = ray(z, x, logx)? else { return Ok(None) };
    if way.doubtful(&[(1, 1), (1, 3), (-1, 3), (0, 1)]) {
        return Ok(None);
    }
    let derivative: bool = matches!(f, Function::AiryAiPrime | Function::AiryBiPrime);
    let first: bool = matches!(f, Function::AiryAi | Function::AiryAiPrime);
    let count: i64 = way.terms(n, (3, 2));
    if way.on((1, 1)) {
        if derivative {
            return airy_negative_axis(first, z, count, x).map(Some);
        }
        return Ok(None);
    }
    let (decaying, growing) = airy_parts(derivative, z, count, x)?;
    if first {
        return Ok(Some(decaying));
    }
    if way.inside((-1, 3), (1, 3)) {
        return Ok(Some(growing));
    }
    let sign: i64 = if way.above() { 1 } else { -1 };
    let turned: Basic = mul(&[int(sign), i(), decaying])?;
    if way.on((1, 3)) || way.on((-1, 3)) {
        return add(&[growing, turned]).map(Some);
    }
    Ok(Some(turned))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol() -> Basic {
        crate::core::symbol::Symbol::new("x", &[(Predicate::positive, true)]).0
    }

    #[test]
    fn the_lines_of_a_ray() {
        let x: Basic = symbol();
        let way: Ray = ray(&div(&i(), &x).unwrap(), &x, None).unwrap().unwrap();
        assert!(way.on((1, 2)) && way.above() && !way.doubtful(&[(1, 2), (0, 1)]));
        assert!(way.inside((-1, 1), (1, 1)) && !way.inside((-1, 2), (1, 2)));
        assert_eq!(way.terms(3, (3, 2)), 2);
    }

    #[test]
    fn hankels_coefficients_end_at_a_half_integer() {
        assert_eq!(hankel_coefficient(&rational(1, 2), 1).unwrap(), Basic::zero());
        assert_eq!(terminates(&rational(-5, 2)).unwrap(), Some(2));
        assert_eq!(terminates(&int(2)).unwrap(), None);
    }
}
