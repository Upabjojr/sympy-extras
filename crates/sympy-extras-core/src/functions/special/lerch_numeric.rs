//! The numerical values of the polylogarithm and of the Lerch transcendent
//! (what mpmath's `polylog` and `lerchphi` give the `numeric` methods of
//! `sympy_extras/functions/special/zeta_functions.py`), on the whole plane
//! with the branches of mpmath: the cut is `(1, oo)`, on which the value is
//! the one from below (`im(polylog(2, x)) = -pi*log(x)`).
//!
//! With `L = log(z)` the formulas are
//!
//! - the defining series for `|z| < 3/4`;
//! - for `|L| < 2*pi` the expansion at `z = 1` (Erdélyi, *Higher
//!   Transcendental Functions* I, 1.11 (8), (9)): `z**a*Phi(z, s, a)` is
//!   `gamma(1 - s)*(-L)**(s - 1) + sum_r zeta(s - r, a)*L**r/r!`, and for a
//!   positive integer `s` the term `r = s - 1` and the first one are
//!   `L**(s - 1)/(s - 1)!*(psi(s) - psi(a) - log(-L))`;
//! - for an integer order and `|z| >= 1.4` the inversion: the residues of
//!   `pi/sin(pi*t)*(-z)**t/(a + t)**s`, for `a = 1` Jonquière's formula
//!   with a Bernoulli polynomial;
//! - for another order Hurwitz's formula for `polylog`, but next to `z = 1`.
//!
//! The error is controlled: each sum gives the size of its largest term,
//! and is computed again with more bits when the terms cancel
//! ([`settled`]).
//!
//! `lerchphi` of an order which is not an integer is computed by the first
//! terms and an asymptotic series ([`far_terms`]) or the expansion at 1
//! ([`shifted_expansion`]), next to the cut far from 1 (`|log(z)| >= 5` with
//! `4*|arg(z)| < log(|z|)`) by the integral of Abel and Plana, which is what
//! mpmath computes everywhere ([`integrated_lerch`]).
//!
//! The values of mpmath 1.3.0 are wrong for a complex shift `a` where
//! `arg(a) + arg(-log(z))` leaves `(-pi, pi]` (`lerchphi(-3, -41/4, -4*I)`
//! is `489824.11 + 599987.82*I`, mpmath has `1938261.04 + 683399.42*I`): its
//! incomplete gamma function is on the wrong sheet.

use super::gamma_numeric::{bernoulli, gamma, hurwitz_zeta, polygamma, polylog_series};
use crate::core::evalf::{complex, complex_real, parts, real_int, real_rat, Complex, Real};
use crate::numbers::{Int, Rat};

/// A sum with the binary logarithm of the size of its largest term.
type Sized = (Complex, f64);

/// The orders and shifts beyond which no value is computed.
const LARGEST_INTEGER: f64 = 10_000.0;

/// The size of `log(z)` up to which the expansion at 1 is used (its terms
/// decrease like `(|L|/(2*pi))**r`).
const EXPANSION_RADIUS: f64 = 5.0;

/// The size of `log(z)` from which `polylog` of an order which is not an
/// integer is computed by Hurwitz's formula: two values of the zeta function
/// (a second for the hundred values of the expansion at 1), which lose
/// `log2(1/|log(z)|)` bits.
const HURWITZ_FROM: f64 = 1e-6;

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

fn c_rat(q: &Rat, wp: usize) -> Complex {
    complex_real(real_rat(q, wp), wp)
}

fn raise_to(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    complex(re.with_precision(wp).value(), im.with_precision(wp).value())
}

fn to_f64(x: &Real) -> f64 {
    x.to_f64().value()
}

fn modulus(z: &Complex) -> f64 {
    let (re, im) = parts(z);
    to_f64(&re).hypot(to_f64(&im))
}

fn is_zero(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re == Real::ZERO && im == Real::ZERO
}

fn log2_size(z: &Complex) -> f64 {
    if is_zero(z) {
        return f64::NEG_INFINITY;
    }
    crate::integrals::quadrature::log2_size(&parts(z))
}

/// The integer which `s` is, if it is one of a moderate size.
fn integer_of(s: &Complex) -> Option<i64> {
    let (re, im) = parts(s);
    let value: f64 = to_f64(&re);
    if im != Real::ZERO || value.abs() > LARGEST_INTEGER || re != real_int(&Int::from(value.round() as i64), 64) {
        return None;
    }
    Some(value.round() as i64)
}

/// The principal logarithm, `log(-x) = log(x) + I*pi` on the negative axis.
fn ln(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    if im == Real::ZERO {
        if re < Real::ZERO {
            return complex((-re).ln(), Real::pi(wp));
        }
        return complex_real(re.ln(), wp);
    }
    z.ln()
}

/// `z**n` for an integer `n` (1 for `n = 0`).
fn power(z: &Complex, n: i64, wp: usize) -> Complex {
    if n == 0 {
        return c_int(1, wp);
    }
    let positive: Complex = z.powi(Int::from(n.unsigned_abs()));
    if n < 0 {
        &c_int(1, wp) / &positive
    } else {
        positive
    }
}

/// `z**w` on the principal branch, for `z` not zero.
fn c_pow(z: &Complex, w: &Complex, wp: usize) -> Complex {
    match integer_of(w) {
        Some(n) => power(z, n, wp),
        None => (w * &ln(z, wp)).exp(),
    }
}

fn factorial(n: i64) -> Int {
    (2..=n).fold(Int::ONE, |product, k| product * Int::from(k))
}

/// `Phi(z, s, a)` with `log_z = log(z)` by the formula of Abel and Plana:
/// the terms before a shift `A` with `re(A) >= 1`, then `1/(2*A**s) +
/// int_0^oo z**t/(A + t)**s dt + 2*int_0^oo sin(s*atan(t/A) - t*log(z))/((A**2
/// + t**2)**(s/2)*(exp(2*pi*t) - 1)) dt`, where the first integral is
/// `(-log(z))**(s - 1)*z**(-A)*Gamma(1 - s, -A*log(z))`, the incomplete gamma
/// function on the sheet of `arg(A) + arg(-log(z))`.
// PORTED FROM MPMATH: mpmath/functions/zeta.py:lerchphi (without the sheet)
fn integrated_lerch(z: &Complex, s: &Complex, a: &Complex, log_z: &Complex, prec: usize, wp: usize) -> Option<Sized> {
    use crate::integrals::quadrature::{quad, Point, Value};
    let (zero, one, two): (Complex, Complex, Complex) = (c_int(0, wp), c_int(1, wp), c_int(2, wp));
    let minus_s: Complex = &zero - s;
    let mut total: Complex = zero.clone();
    let mut largest: f64 = f64::NEG_INFINITY;
    let mut weight: Complex = one.clone();
    let mut shifted: Complex = a.clone();
    let count: f64 = (1.0 - to_f64(&parts(a).0)).ceil().max(0.0);
    if count > LARGEST_INTEGER {
        return None;
    }
    for _ in 0..(count as i64) {
        let term: Complex = &weight * &c_pow(&shifted, &minus_s, wp);
        largest = largest.max(log2_size(&term));
        total = &total + &term;
        weight = &weight * z;
        shifted = &shifted + &one;
    }
    let a: Complex = shifted;
    let mut pieces: Vec<Complex> = vec![&c_pow(&a, &minus_s, wp) / &two];
    // the incomplete gamma function on its sheet
    let minus_g: Complex = &zero - log_z;
    let argument: Complex = &a * &minus_g;
    let order: Complex = &one - s;
    let turn = |v: &Complex| -> f64 { to_f64(&parts(&ln(v, 64)).1) };
    let sheet: f64 = ((turn(&a) + turn(&minus_g) - turn(&argument)) / (2.0 * std::f64::consts::PI)).round();
    let mut tail: Complex = super::gamma_numeric::upper_gamma(&order, &argument, wp)?;
    if sheet != 0.0 {
        // Gamma(c, x*exp(2*pi*I*n)) = exp(2*pi*I*n*c)*Gamma(c, x) + (1 - exp(2*pi*I*n*c))*Gamma(c)
        let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
        let angle: Complex = &(&i * &complex_real(Real::pi(wp), wp)) * &c_int(2 * sheet as i64, wp);
        let factor: Complex = (&angle * &order).exp();
        tail = &(&factor * &tail) + &(&(&one - &factor) * &gamma(&order, wp)?);
    }
    let scale: Complex = &(&(s - &one) * &ln(&minus_g, wp)) - &(&a * log_z);
    pieces.push(&tail * &scale.exp());
    // the integral
    let work: usize = wp + 25;
    let (long_a, long_s, long_g) = (raise_to(&a, work), raise_to(s, work), raise_to(log_z, work));
    let half_s: Complex = &long_s / &c_int(2, work);
    let i: Complex = complex(real_int(&Int::ZERO, work), real_int(&Int::ONE, work));
    let two_pi: Real = Real::pi(work) * Real::from(2);
    let far: f64 = (work as f64 + 200.0) / 2.0;
    let mut integrand = |t: &Real| -> Option<Value> {
        let none = || -> Value { (real_int(&Int::ZERO, work), real_int(&Int::ZERO, work)) };
        if to_f64(t) > far {
            return Some(none()); // below exp(-(2*pi - |arg(z)|)*t)
        }
        let time: Complex = complex_real(t.clone().with_precision(work).value(), work);
        let (above, below): (Complex, Complex) = (&long_a + &(&i * &time), &long_a - &(&i * &time));
        let (up, down): (Complex, Complex) = (ln(&above, work), ln(&below, work));
        // atan(t/a) = (log(a + I*t) - log(a - I*t))/(2*I)
        let angle: Complex = &(&up - &down) / &(&i * &c_int(2, work));
        let phase: Complex = &(&long_s * &angle) - &(&time * &long_g);
        let wave: Complex = &(&(&i * &phase).exp() - &(-&(&i * &phase)).exp()) / &(&i * &c_int(2, work));
        let power: Complex = (&half_s * &(&up + &down)).exp();
        let bottom: Complex = &power * &complex_real(exp_minus_one(&(&two_pi * &parts(&time).0), work), work);
        if is_zero(&bottom) {
            return Some(none());
        }
        Some(parts(&(&wave / &bottom)))
    };
    let points: [Point; 2] = [Point::Finite(real_int(&Int::ZERO, work)), Point::PosInf];
    let ((re, im), _) = quad(&mut integrand, &points, prec + 40 + (wp - prec.min(wp)))?;
    pieces.push(&complex(re, im) * &two);
    for piece in &pieces {
        let term: Complex = &weight * piece;
        largest = largest.max(log2_size(&term));
        total = &total + &term;
    }
    Some((total, largest))
}

/// `exp(x) - 1` of a positive real number.
pub(super) fn exp_minus_one(x: &Real, wp: usize) -> Real {
    let size: isize = if *x == Real::ZERO {
        return real_int(&Int::ZERO, wp);
    } else {
        crate::core::evalf::exponent_of(x) as isize
    };
    let long: usize = wp + 10 + (-size).max(0) as usize;
    if size < -(wp as isize) {
        return x.clone();
    }
    (x.clone().with_precision(long).value().exp() - real_int(&Int::ONE, long))
        .with_precision(wp)
        .value()
}

/// The value of `compute(wp)` with `prec` bits: the working precision is
/// raised by the bits which the terms lost to cancellation; the imaginary
/// part is 0 for a `real` value. A value below `floor` (a binary
/// logarithm, [`rational_floor`]) is an exact zero.
fn settled(prec: usize, real: bool, floor: f64, compute: &dyn Fn(usize) -> Option<Sized>) -> Option<Complex> {
    let mut wp: usize = prec + 40;
    for _ in 0..6 {
        let (value, largest) = compute(wp)?;
        let value: Complex = if real { complex_real(parts(&value).0, wp) } else { value };
        let size: f64 = log2_size(&value);
        let lost: f64 = (largest - size).max(0.0);
        if lost + (prec + 20) as f64 <= wp as f64 {
            let (re, im) = parts(&value);
            let im: Real = if real { real_int(&Int::ZERO, prec) } else { im };
            return Some(complex(
                re.with_precision(prec).value(),
                im.with_precision(prec).value(),
            ));
        }
        if size < floor && largest - wp as f64 + 20.0 < floor {
            return Some(c_int(0, prec));
        }
        wp = if lost.is_finite() {
            prec + 50 + lost.ceil() as usize
        } else {
            2 * wp
        };
    }
    None
}

/// The number of binary places of `x`.
fn binary_places(x: &Real) -> f64 {
    (-x.repr().exponent()).max(0) as f64
}

/// The binary logarithm of a number below which `Phi(z, -m, a)` is 0:
/// `(1 - z)**(m + 1)*Phi(z, -m, a)` is a polynomial with integer
/// coefficients, of the degree `m` in `z` and in `a`, at binary fractions
/// (`polylog(-2, -1)` is 0, where the terms cancel at every precision).
/// `-oo` for another order.
fn rational_floor(z: &Complex, order: Option<i64>, a: Option<&Complex>) -> f64 {
    let Some(m) = order.filter(|n| *n <= 0).map(|n| -n as f64) else {
        return f64::NEG_INFINITY;
    };
    let places = |v: &Complex| -> f64 {
        let (re, im) = parts(v);
        binary_places(&re).max(binary_places(&im))
    };
    let distance: f64 = log2_size(&(&c_int(1, 64) - z)).max(0.0);
    -(m * (places(z) + a.map_or(0.0, places)) + (m + 1.0) * distance) - 2.0
}

/// `zeta(w)` for `re(w) < 0` by the functional equation, with the size of
/// the product without the sine (which has an absolute error).
fn reflected_zeta(w: &Complex, wp: usize) -> Option<Sized> {
    let one: Complex = c_int(1, wp);
    let pi: Complex = complex_real(Real::pi(wp), wp);
    let v: Complex = &one - w;
    let angle: Complex = &(&pi * w) / &c_int(2, wp);
    let turned: Complex = (&angle * &complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp))).exp();
    let sine: Complex =
        &(&turned - &(&one / &turned)) / &complex(real_int(&Int::ZERO, wp), real_int(&Int::from(2), wp));
    let two_power: Complex = c_pow(&c_int(2, wp), w, wp);
    let pi_power: Complex = &c_pow(&pi, w, wp) / &pi;
    let rest: Complex = &(&(&two_power * &pi_power) * &gamma(&v, wp)?) * &hurwitz_zeta(&v, &one, wp)?;
    Some((&rest * &sine, log2_size(&rest)))
}

/// The Bernoulli polynomial `B_n(a)`.
fn bernoulli_polynomial(n: i64, a: &Complex, wp: usize) -> Sized {
    let mut total: Complex = c_int(0, wp);
    let mut largest: f64 = f64::NEG_INFINITY;
    let mut binomial: Int = Int::ONE;
    let mut power_of_a: Complex = c_int(1, wp);
    for k in 0..=n {
        let b: Rat = bernoulli((n - k) as usize) * Rat::from(binomial.clone());
        if b != Rat::ZERO {
            let term: Complex = &c_rat(&b, wp) * &power_of_a;
            largest = largest.max(log2_size(&term));
            total = &total + &term;
        }
        binomial = binomial * Int::from(n - k) / Int::from(k + 1);
        power_of_a = &power_of_a * a;
    }
    (total, largest)
}

/// `zeta(s - r, a)` (`order` is the integer `s`, if it is one; `a` `None`
/// for 1).
fn shifted_zeta(s: &Complex, order: Option<i64>, r: i64, a: Option<&Complex>, wp: usize) -> Option<Sized> {
    let one: Complex = c_int(1, wp);
    if let Some(n) = order.map(|n| n - r).filter(|n| *n <= 0) {
        // zeta(-j, a) = -B_{j+1}(a)/(j + 1)
        let degree: i64 = 1 - n;
        let (value, largest) = match a {
            Some(a) => bernoulli_polynomial(degree, a, wp),
            None => {
                let b: Rat = bernoulli(degree as usize);
                let value: Complex = c_rat(&if degree == 1 { -b } else { b }, wp);
                let size: f64 = log2_size(&value);
                (value, size)
            }
        };
        return Some((&value / &c_int(-degree, wp), largest));
    }
    let w: Complex = s - &c_int(r, wp);
    if a.is_none() && parts(&w).0 < Real::ZERO {
        return reflected_zeta(&w, wp);
    }
    let value: Complex = hurwitz_zeta(&w, a.unwrap_or(&one), wp)?;
    let size: f64 = log2_size(&value);
    Some((value, size))
}

/// `z**a*Phi(z, s, a)` by the expansion at `z = 1`, `log_z = log(z)` not
/// zero with `|log(z)| < 2*pi` (`a` `None` for 1: `polylog(s, z)`).
fn expansion_at_one(s: &Complex, order: Option<i64>, a: Option<&Complex>, log_z: &Complex, wp: usize) -> Option<Sized> {
    let one: Complex = c_int(1, wp);
    let minus: Complex = &c_int(0, wp) - log_z;
    let positive: Option<i64> = order.filter(|n| *n >= 1);
    let first: Complex = match positive {
        Some(n) => {
            let psi: Complex = &polygamma(0, &c_int(n, wp), wp)? - &polygamma(0, a.unwrap_or(&one), wp)?;
            let bracket: Complex = &psi - &ln(&minus, wp);
            let scale: Complex = &power(log_z, n - 1, wp) / &complex_real(real_int(&factorial(n - 1), wp), wp);
            &scale * &bracket
        }
        None => &gamma(&(&one - s), wp)? * &c_pow(&minus, &(s - &one), wp),
    };
    let mut largest: f64 = log2_size(&first);
    let mut total: Complex = first;
    // L**r/r!
    let mut weight: Complex = one.clone();
    let mut quiet: usize = 0;
    let mut r: i64 = 0;
    loop {
        if positive != Some(r + 1) {
            let (value, size) = shifted_zeta(s, order, r, a, wp)?;
            let term: Complex = &value * &weight;
            largest = largest.max(size + log2_size(&weight));
            total = &total + &term;
            // (one term of two is zero for an integer order and a = 1)
            quiet = if log2_size(&term) < largest - (wp + 10) as f64 {
                quiet + 1
            } else {
                0
            };
            if quiet >= 4 && positive.map_or(true, |n| r >= n) {
                return Some((total, largest));
            }
        }
        r += 1;
        if r > 40 * wp as i64 {
            return None;
        }
        weight = &(&weight * log_z) / &c_int(r, wp);
    }
}

/// `polylog(n, z)` for an integer `n` and `|z| > 1`: `(-1)**(n + 1)*
/// polylog(n, 1/z)` and Jonquière's Bernoulli polynomial of `log(z)`, on
/// the cut and below the real line with the term which continues it.
fn inverted_polylog(n: i64, z: &Complex, wp: usize) -> Option<Sized> {
    let inverse: Complex = polylog_series(&c_int(n, wp), &(&c_int(1, wp) / z), wp)?;
    let mut total: Complex = if n % 2 == 0 { &c_int(0, wp) - &inverse } else { inverse };
    let mut largest: f64 = log2_size(&total);
    if n < 0 {
        return Some((total, largest));
    }
    let log_z: Complex = ln(z, wp);
    let turn: Complex = complex(real_int(&Int::ZERO, wp), Real::pi(wp) * real_int(&Int::from(2), wp));
    let mut add = |term: Complex| {
        largest = largest.max(log2_size(&term));
        total = &total + &term;
    };
    for k in 0..=n {
        // -(2*pi*I)**(n - k)*B_{n-k}/(n - k)!*log(z)**k/k!
        let coefficient: Rat = -bernoulli((n - k) as usize) / Rat::from(factorial(n - k)) / Rat::from(factorial(k));
        if coefficient != Rat::ZERO {
            add(&(&c_rat(&coefficient, wp) * &power(&turn, n - k, wp)) * &power(&log_z, k, wp));
        }
    }
    let (re, im) = parts(z);
    if n >= 1 && (im < Real::ZERO || (im == Real::ZERO && re >= Real::ONE)) {
        let scale: Complex = &turn / &complex_real(real_int(&factorial(n - 1), wp), wp);
        add(&c_int(0, wp) - &(&scale * &power(&log_z, n - 1, wp)));
    }
    Some((total, largest))
}

/// `polylog(s, z)` by Hurwitz's formula, for an order which is not an
/// integer (mpmath's `polylog_general`).
fn hurwitz_polylog(s: &Complex, z: &Complex, wp: usize) -> Option<Sized> {
    let zero: Complex = c_int(0, wp);
    let unit: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let two_pi: Complex = complex_real(Real::pi(wp) * real_int(&Int::from(2), wp), wp);
    let half: Complex = &c_int(1, wp) / &c_int(2, wp);
    let v: Complex = &c_int(1, wp) - s;
    let y: Complex = &ln(&(&zero - z), wp) / &(&two_pi * &unit);
    let factor: Complex = &gamma(&v, wp)? / &c_pow(&two_pi, &v, wp);
    let first: Complex = &(&factor * &c_pow(&unit, &v, wp)) * &hurwitz_zeta(&v, &(&half + &y), wp)?;
    let second: Complex = &(&factor / &c_pow(&unit, &v, wp)) * &hurwitz_zeta(&v, &(&half - &y), wp)?;
    // (one of the arguments is small next to z = 1, with an absolute error)
    let lost: f64 = -(log2_size(&(&half + &y)).min(log2_size(&(&half - &y))).min(0.0));
    let largest: f64 = log2_size(&first).max(log2_size(&second)) + lost * (1.0 + modulus(&v));
    Some((&first + &second, largest))
}

fn on_the_real_line_below_one(z: &Complex) -> bool {
    let (re, im) = parts(z);
    im == Real::ZERO && re < Real::ONE
}

fn is_real(z: &Complex) -> bool {
    parts(z).1 == Real::ZERO
}

/// `polylog(s, z)` to `prec` bits, `None` at the pole `z = 1` of the order
/// 1 (`PolyLog.numeric`, mpmath's `polylog`).
pub fn polylog_value(s: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let size: f64 = modulus(z);
    let order: Option<i64> = integer_of(s);
    if is_zero(z) || order == Some(1) || size < 0.75 {
        return polylog_series(s, z, prec);
    }
    if *z == c_int(1, prec) {
        if order.is_some_and(|n| n <= 0) {
            // (zeta(-2) is exactly 0)
            return shifted_zeta(s, order, 0, None, prec + 10).map(|(value, _)| raise_to(&value, prec));
        }
        return hurwitz_zeta(s, &c_int(1, prec + 40), prec);
    }
    let real: bool = is_real(s) && on_the_real_line_below_one(z);
    if order == Some(0) {
        return settled(prec, real, f64::NEG_INFINITY, &|wp| {
            let z: Complex = raise_to(z, wp);
            let value: Complex = &z / &(&c_int(1, wp) - &z);
            let size: f64 = log2_size(&value);
            Some((value, size))
        });
    }
    settled(prec, real, rational_floor(z, order, None), &|wp| {
        let (s, z) = (raise_to(s, wp), raise_to(z, wp));
        if let Some(n) = order.filter(|_| size >= 1.4) {
            return inverted_polylog(n, &z, wp);
        }
        let log_z: Complex = ln(&z, wp);
        if order.is_some() || modulus(&log_z) < HURWITZ_FROM {
            return expansion_at_one(&s, order, None, &log_z, wp);
        }
        hurwitz_polylog(&s, &z, wp)
    })
}

/// `Phi(z, s, a)` by the defining series, `|z| < 3/4`.
fn lerch_series(z: &Complex, s: &Complex, a: &Complex, wp: usize) -> Option<Sized> {
    let minus_s: Complex = &c_int(0, wp) - s;
    let settled_from: i64 = (2.0 * modulus(a) + 2.0 * modulus(s) + 4.0) as i64;
    let mut total: Complex = c_int(0, wp);
    let mut largest: f64 = f64::NEG_INFINITY;
    let mut weight: Complex = c_int(1, wp);
    for k in 0..(200 * wp as i64 + 10 * settled_from) {
        let at: Complex = a + &c_int(k, wp);
        if !is_zero(&at) || integer_of(s).map_or(true, |n| n >= 0) {
            let term: Complex = &weight * &c_pow(&at, &minus_s, wp);
            largest = largest.max(log2_size(&term));
            total = &total + &term;
            if k > settled_from && log2_size(&term) < largest - (wp + 10) as f64 {
                return Some((total, largest));
            }
        }
        weight = &weight * z;
    }
    None
}

/// `Phi(z, s, a)` for an order which is not an integer and `|log(z)| <
/// 2*pi`: the terms before a large `A = a + n`, and `z**(-a)` times the
/// expansion at `z = 1` of `z**A*Phi(z, s, A)`, whose `zeta(s - r, A)` have
/// Euler and Maclaurin's sum alone (`A**(1 - w)/(w - 1) + A**(-w)/2 + sum_j
/// B_{2j}/(2*j)!*w*(w + 1)*...*(w + 2*j - 2)*A**(1 - w - 2*j)`): each zeta
/// function on its own takes a hundred times longer. `A` is that for `prec`
/// bits of the value.
fn shifted_expansion(z: &Complex, s: &Complex, a: &Complex, log_z: &Complex, prec: usize, wp: usize) -> Option<Sized> {
    let one: Complex = c_int(1, wp);
    let minus_s: Complex = &c_int(0, wp) - s;
    let mut count: i64 = (0.12 * (prec + 40) as f64 + 2.0 * modulus(s) + modulus(a) + 4.0) as i64;
    for _ in 0..4 {
        let mut head: Complex = c_int(0, wp);
        let mut largest: f64 = f64::NEG_INFINITY;
        let mut power_of_z: Complex = one.clone();
        for k in 0..count {
            let term: Complex = &power_of_z * &c_pow(&(a + &c_int(k, wp)), &minus_s, wp);
            largest = largest.max(log2_size(&term));
            head = &head + &term;
            power_of_z = &power_of_z * z;
        }
        let scale: Complex = (&(&c_int(0, wp) - a) * log_z).exp();
        let scale_size: f64 = log2_size(&scale);
        let far: Complex = a + &c_int(count, wp);
        let inverse_square: Complex = &one / &(&far * &far);
        let first: Complex = &gamma(&(&one - s), wp)? * &c_pow(&(&c_int(0, wp) - log_z), &(s - &one), wp);
        // (the sizes of the terms in the brackets, then those of the value)
        let mut inner: f64 = log2_size(&first);
        let mut total: Complex = first;
        let mut error: f64 = f64::NEG_INFINITY;
        let mut coefficients: Vec<Complex> = Vec::new();
        // A**(r - s) and L**r/r!
        let mut power_of_far: Complex = c_pow(&far, &minus_s, wp);
        let mut weight: Complex = one.clone();
        let mut quiet: usize = 0;
        let mut r: i64 = 0;
        while quiet < 4 {
            let w: Complex = s - &c_int(r, wp);
            let weighted: Complex = &power_of_far * &weight;
            let mut sum: Complex = &(&(&weighted * &far) / &(&w - &one)) + &(&weighted / &c_int(2, wp));
            inner = inner.max(log2_size(&(&weighted * &far)) - log2_size(&(&w - &one)));
            // w*(w + 1)*...*(w + 2*j - 2)*A**(1 - w - 2*j)*L**r/r!
            let mut rising: Complex = &(&weighted * &w) / &far;
            let mut smallest: f64 = f64::INFINITY;
            for j in 1i64.. {
                if coefficients.len() < j as usize {
                    let coefficient: Rat = bernoulli(2 * j as usize) / Rat::from(factorial(2 * j));
                    coefficients.push(c_rat(&coefficient, wp));
                }
                let term: Complex = &rising * &coefficients[j as usize - 1];
                let size: f64 = log2_size(&term);
                if size < inner - (wp + 10) as f64 {
                    break;
                }
                if size > smallest && 2 * j > r + 2 + 2 * modulus(s) as i64 {
                    // (the asymptotic series is at its best)
                    error = error.max(smallest);
                    break;
                }
                smallest = smallest.min(size);
                inner = inner.max(size);
                sum = &sum + &term;
                let next: Complex = &(&w + &c_int(2 * j - 1, wp)) * &(&w + &c_int(2 * j, wp));
                rising = &(&rising * &next) * &inverse_square;
            }
            total = &total + &sum;
            quiet = if log2_size(&sum) < inner - (wp + 10) as f64 {
                quiet + 1
            } else {
                0
            };
            r += 1;
            if r > 40 * wp as i64 {
                return None;
            }
            power_of_far = &power_of_far * &far;
            weight = &(&weight * log_z) / &c_int(r, wp);
        }
        let value: Complex = &head + &(&total * &scale);
        if error + scale_size < log2_size(&value) - (prec + 20) as f64 {
            return Some((value, largest.max(inner + scale_size)));
        }
        count *= 2;
    }
    None
}

/// `Phi(z, s, a)` with `log_z = log(z)`: the terms before a large `A = a +
/// n`, and the asymptotic series of `Phi(z, s, A)` in `1/A`, `sum_m
/// (-1)**m*s*(s + 1)*...*(s + m - 1)*g_m*A**(-s - m)` where `1/(1 -
/// z*exp(t)) = sum_m g_m*t**m` (the terms decrease up to `m = A*|log(z)|`,
/// to about `exp(-A*|log(z)|)`, beside the factor `z**n`). Not next to the
/// cut, across which the series is the same. The number of the terms is that
/// for `prec` bits of the value, whatever the bits `wp` which the terms with
/// `|z| > 1` lose.
fn far_terms(z: &Complex, s: &Complex, a: &Complex, log_z: &Complex, prec: usize, wp: usize) -> Option<Sized> {
    let one: Complex = c_int(1, wp);
    let minus_s: Complex = &c_int(0, wp) - s;
    let bits: f64 = (prec + 30) as f64;
    let decay: f64 = modulus(log_z) - to_f64(&parts(log_z).0).max(0.0);
    let mut count: i64 = ((0.8 * bits + 2.0 * modulus(s)) / decay + 2.0 * modulus(a) + 4.0) as i64;
    for _ in 0..4 {
        let mut total: Complex = c_int(0, wp);
        let mut largest: f64 = f64::NEG_INFINITY;
        let mut weight: Complex = one.clone();
        for k in 0..count {
            let term: Complex = &weight * &c_pow(&(a + &c_int(k, wp)), &minus_s, wp);
            largest = largest.max(log2_size(&term));
            total = &total + &term;
            weight = &weight * z;
        }
        let far: Complex = a + &c_int(count, wp);
        // z**n*(-1)**m*s*...*(s + m - 1)*A**(-s - m)
        let mut scale: Complex = &weight * &c_pow(&far, &minus_s, wp);
        let ratio: Complex = z / &(&one - z);
        let mut series: Vec<Complex> = vec![&one / &(&one - z)];
        let mut reciprocals: Vec<Complex> = vec![one.clone()];
        let mut previous: f64 = f64::INFINITY;
        loop {
            let m: usize = series.len() - 1;
            let term: Complex = &scale * &series[m];
            let size: f64 = log2_size(&term);
            largest = largest.max(size);
            total = &total + &term;
            if size.max(previous) < log2_size(&total) - bits {
                return Some((total, largest));
            }
            if m as f64 > modulus(&far) * modulus(log_z) + 10.0 {
                break;
            }
            previous = size;
            let next: Complex = c_int(m as i64 + 1, wp);
            reciprocals.push(&reciprocals[m] / &next);
            let mut sum: Complex = c_int(0, wp);
            for j in 1..=(m + 1) {
                sum = &sum + &(&series[m + 1 - j] * &reciprocals[j]);
            }
            series.push(&sum * &ratio);
            scale = &(&scale * &(&minus_s - &c_int(m as i64, wp))) / &far;
        }
        count *= 2;
    }
    None
}

/// `Phi(z, n, a)` for an integer `n`, `|z| >= 1.4` and `a` not an integer
/// when `n` is positive: the sum over the poles `t = -1, -2, ...` of
/// `pi/sin(pi*t)*(-z)**t/(a + t)**n` and the residue at `t = -a`.
fn inverted_lerch(z: &Complex, n: i64, a: &Complex, wp: usize) -> Option<Sized> {
    let one: Complex = c_int(1, wp);
    let inverse: Complex = &one / z;
    let settled_from: i64 = (2.0 * modulus(a) + 2.0 * n.unsigned_abs() as f64 + 4.0) as i64;
    let mut total: Complex = c_int(0, wp);
    let mut largest: f64 = f64::NEG_INFINITY;
    let mut weight: Complex = one.clone();
    let mut k: i64 = 1;
    loop {
        weight = &weight * &inverse;
        let at: Complex = a - &c_int(k, wp);
        let term: Complex = &c_int(0, wp) - &(&weight * &power(&at, -n, wp));
        largest = largest.max(log2_size(&term));
        total = &total + &term;
        if k > settled_from && log2_size(&term) < largest - (wp + 10) as f64 {
            break;
        }
        k += 1;
        if k > 200 * wp as i64 + 10 * settled_from {
            return None;
        }
    }
    if n < 1 {
        return Some((total, largest));
    }
    // the coefficient of u**(n - 1) of pi*(-z)**(u - a)/sin(pi*(a - u))
    let count: usize = n as usize;
    let pi: Complex = complex_real(Real::pi(wp), wp);
    let turned: Complex = (&(&pi * a) * &complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp))).exp();
    let reversed: Complex = &one / &turned;
    let sine: Complex = &(&turned - &reversed) / &complex(real_int(&Int::ZERO, wp), real_int(&Int::from(2), wp));
    let cosine: Complex = &(&turned + &reversed) / &c_int(2, wp);
    // (the size of the sine beside that of its terms: its relative error near an integer a)
    let lost: f64 = (log2_size(&turned).max(log2_size(&reversed)) - log2_size(&sine)).max(0.0);
    let logarithm: Complex = ln(&(&c_int(0, wp) - z), wp);
    // the Taylor coefficients of sin(pi*(a - u)): sin, -pi*cos, -pi**2*sin/2, ...
    let mut below: Vec<Complex> = Vec::new();
    let mut above: Vec<Complex> = Vec::new();
    let (mut pi_weight, mut log_weight) = (one.clone(), one.clone());
    for j in 0..count {
        let of: &Complex = if j % 2 == 0 { &sine } else { &cosine };
        let term: Complex = of * &pi_weight;
        below.push(if matches!(j % 4, 1 | 2) {
            &c_int(0, wp) - &term
        } else {
            term
        });
        above.push(log_weight.clone());
        let next: Complex = c_int(j as i64 + 1, wp);
        pi_weight = &(&pi_weight * &pi) / &next;
        log_weight = &(&log_weight * &logarithm) / &next;
    }
    let mut quotient: Vec<Complex> = Vec::new();
    let mut size_of_quotient: f64 = f64::NEG_INFINITY;
    for j in 0..count {
        let mut rest: Complex = above[j].clone();
        let mut size: f64 = log2_size(&rest);
        for (i, q) in quotient.iter().enumerate() {
            let term: Complex = q * &below[j - i];
            size = size.max(log2_size(&term));
            rest = &rest - &term;
        }
        quotient.push(&rest / &sine);
        size_of_quotient = size_of_quotient.max(size - log2_size(&sine));
    }
    let scale: Complex = &pi * &(&(&c_int(0, wp) - a) * &logarithm).exp();
    let residue: Complex = &scale * &quotient[count - 1];
    // (each step divides by the sine again)
    let error: f64 = size_of_quotient + log2_size(&scale) + count as f64 * lost;
    Some((&total + &residue, largest.max(error)))
}

/// `lerchphi(z, s, a)` to `prec` bits, `None` at the poles `a = 0, -1, ...`
/// (`LerchPhi.numeric`, mpmath's `lerchphi`).
pub fn lerchphi_value(z: &Complex, s: &Complex, a: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 40;
    let (real_a, shift) = (is_real(a), integer_of(a));
    if is_zero(z) {
        if is_zero(a) {
            return None;
        }
        return Some(raise_to(
            &c_pow(&raise_to(a, wp), &(&c_int(0, wp) - &raise_to(s, wp)), wp),
            prec,
        ));
    }
    if *z == c_int(1, prec) {
        return hurwitz_zeta(s, a, prec);
    }
    if shift == Some(1) {
        return Some(raise_to(&(&polylog_value(s, z, wp)? / &raise_to(z, wp)), prec));
    }
    if shift.is_some_and(|k| k <= 0) {
        return None;
    }
    let order: Option<i64> = integer_of(s);
    if let Some(n) = order.filter(|n| *n >= 1 && *z == c_int(-1, prec)) {
        // (the alternating series by the Hurwitz zeta function, by the digamma function for s = 1)
        return settled(prec, real_a, f64::NEG_INFINITY, &|wp| {
            let two: Complex = c_int(2, wp);
            let a: Complex = raise_to(a, wp);
            let (even, odd): (Complex, Complex) = (&a / &two, &(&a + &c_int(1, wp)) / &two);
            let (first, second): (Complex, Complex) = if n == 1 {
                (polygamma(0, &odd, wp)?, polygamma(0, &even, wp)?)
            } else {
                let s: Complex = c_int(n, wp);
                (hurwitz_zeta(&s, &even, wp)?, hurwitz_zeta(&s, &odd, wp)?)
            };
            let size: f64 = log2_size(&first).max(log2_size(&second));
            Some((&(&first - &second) / &power(&two, n, wp), size - n as f64))
        });
    }
    let size: f64 = modulus(z);
    let positive: bool = parts(a).0 > Real::ZERO;
    let real: bool = is_real(s) && real_a && (positive || order.is_some()) && on_the_real_line_below_one(z);
    settled(prec, real, rational_floor(z, order, Some(a)), &|wp| {
        let (z, s, a) = (raise_to(z, wp), raise_to(s, wp), raise_to(a, wp));
        if size < 0.75 {
            return lerch_series(&z, &s, &a, wp);
        }
        if let Some(n) = order.filter(|_| size >= 1.4) {
            if let Some(k) = shift.filter(|_| n >= 1) {
                // z**(-k)*(polylog(n, z) - the terms before z**k)
                let mut total: Complex = polylog_value(&s, &z, wp)?;
                let mut largest: f64 = log2_size(&total);
                let mut weight: Complex = c_int(1, wp);
                for j in 1..k {
                    weight = &weight * &z;
                    let term: Complex = &weight / &power(&c_int(j, wp), n, wp);
                    largest = largest.max(log2_size(&term));
                    total = &total - &term;
                }
                weight = &weight * &z;
                return Some((&total / &weight, largest - log2_size(&weight)));
            }
            return inverted_lerch(&z, n, &a, wp);
        }
        let log_z: Complex = ln(&z, wp);
        let (growth, turn) = parts(&log_z);
        // (4: the terms lose 45 bits for each one of the value at most)
        let (growth, turn, distance) = (to_f64(&growth), to_f64(&turn).abs(), modulus(&log_z));
        let away: bool = (distance > 0.05 && growth <= turn) || (distance >= EXPANSION_RADIUS && growth <= 4.0 * turn);
        if order.is_none() && away {
            return far_terms(&z, &s, &a, &log_z, prec, wp);
        }
        if modulus(&log_z) >= EXPANSION_RADIUS {
            return integrated_lerch(&z, &s, &a, &log_z, prec, wp);
        }
        if order.is_none() {
            return shifted_expansion(&z, &s, &a, &log_z, prec, wp);
        }
        let (value, largest) = expansion_at_one(&s, order, Some(&a), &log_z, wp)?;
        let scale: Complex = (&(&c_int(0, wp) - &a) * &log_z).exp();
        Some((&value * &scale, largest + log2_size(&scale)))
    })
}
