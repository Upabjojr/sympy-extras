//! Port of the numerical part of `sympy_extras/functions/special/foxh.py`: the
//! values of the H-function, of the Wright function and of the Mittag-Leffler
//! function.
//!
//! The numerical value of the H-function ([`foxh_value`]) is, by the
//! expansions of [KS] chapter 1, the sum of the residues at the left poles
//! when `Delta > 0` (or `Delta = 0` and `|z| < radius`), minus that at the
//! right poles when `Delta < 0` (or `Delta = 0` and `|z| > radius`); a simple
//! pole has the residue of its gamma function in closed form, coinciding poles
//! (the logarithmic cases, `gamma(s)*gamma(sqrt(2)*s)` at `s = 0`) the
//! integral over a small circle around them by the trapezoidal rule, which
//! converges geometrically. The working precision grows with the cancellation
//! in the sum. When neither series applies, or the series cancels too much,
//! the integral along a vertical line is computed by the tanh-sinh quadrature:
//! it converges absolutely when `a* > 0` and `|arg z| < a* pi/2` ([KS] chapter
//! 1). Commensurable scales are reduced to a G-function.
//!
//! The values of the Wright and the Mittag-Leffler function are the power
//! series, summed at a precision raised by the cancellation, then the
//! H-function's.
//!
//! References
//! ==========
//!
//! - [KS] A. A. Kilbas, M. Saigo, *H-Transforms: Theory and Applications*,
//!   Chapman & Hall/CRC, 2004.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::core::basic::{Basic, Function};
use crate::core::evalf::{complex, complex_real, exponent_of, numeric_value, parts, real_int, real_rat, Complex, Real};
use crate::integrals::quadrature::{quad, Point, Value};
use crate::numbers::{rat, Int};

use super::foxh::{as_meijerg, foxh_lists, meijerg_size, wright_phi_as_foxh, HLists, HPair};
use super::gamma_numeric::{gamma, loggamma, polygamma};
use super::hyper::{c_int, expj, is_zero_value, log2_size, raise_to};

/// The most parameters of the G-function of commensurable scales which is
/// evaluated in place of the series here (a G-function of 41 parameters took
/// minutes).
const SMALL_MEIJERG: i64 = 12;

/// The most poles a residue series sums.
const MAX_POLES: usize = 6000;

/// The most bits of working precision the series is summed at, beyond the
/// target.
const MAX_EXTRA_BITS: usize = 1500;

/// A numerical parameter and its (positive) scale.
#[derive(Clone, Debug)]
struct NumPair {
    parameter: Complex,
    scale: Real,
}

pub(super) fn number(n: i64, wp: usize) -> Real {
    real_int(&Int::from(n), wp)
}

/// `2**k`.
pub(super) fn two_to(k: i64, wp: usize) -> Real {
    let one: Real = number(1, wp);
    let power: Real = real_int(&(Int::ONE << k.unsigned_abs() as usize), wp);
    if k >= 0 {
        power
    } else {
        one / power
    }
}

pub(super) fn absolute(z: &Complex, wp: usize) -> Real {
    let (re, im) = parts(z);
    if im == Real::ZERO {
        return if re < Real::ZERO { -re } else { re };
    }
    if re == Real::ZERO {
        return if im < Real::ZERO { -im } else { im };
    }
    (&re * &re + &im * &im).sqrt().with_precision(wp).value()
}

pub(super) fn size(x: &Real) -> Real {
    if *x < Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

pub(super) fn larger(a: Real, b: Real) -> Real {
    if a < b {
        b
    } else {
        a
    }
}

pub(super) fn smaller(a: Real, b: Real) -> Real {
    if b < a {
        b
    } else {
        a
    }
}

/// `x*z` for a real `x`.
fn times(x: &Real, z: &Complex) -> Complex {
    let (re, im) = parts(z);
    complex(x * &re, x * &im)
}

pub(super) fn finite(z: Complex) -> Option<Complex> {
    let (re, im) = parts(&z);
    (!re.repr().is_infinite() && !im.repr().is_infinite()).then_some(z)
}

/// `exp(z)`; `None` beyond the exponents of the floats (mpmath's are
/// unbounded).
pub(super) fn exp_of(z: &Complex) -> Option<Complex> {
    let (re, im) = parts(z);
    if re.repr().exponent() > 40 || im.repr().exponent() > 40 || exponent_of_or_zero(&re) > 50 {
        return None;
    }
    finite(z.exp())
}

fn exponent_of_or_zero(x: &Real) -> i64 {
    if *x == Real::ZERO {
        0
    } else {
        exponent_of(x)
    }
}

/// `1/gamma(u)`, 0 at a pole of the gamma function; `None` where the value of
/// gamma is beyond the exponents of the floats.
pub(super) fn rgamma(u: &Complex, wp: usize) -> Option<Complex> {
    let (re, im) = parts(u);
    if im == Real::ZERO && re <= Real::ZERO && re == re.floor() {
        return Some(c_int(0, wp));
    }
    let value: Complex = gamma(u, wp)?;
    if value == c_int(0, wp) {
        return None;
    }
    Some(&c_int(1, wp) / &value)
}

fn digamma(u: &Complex, wp: usize) -> Option<Complex> {
    polygamma(0, u, wp)
}

/// The numbers of an H-function: its four lists of `(parameter, scale)` and
/// the integrand of its Mellin-Barnes integral (`_NumericH`).
struct NumericH {
    an: Vec<NumPair>,
    aother: Vec<NumPair>,
    bm: Vec<NumPair>,
    bother: Vec<NumPair>,
}

impl NumericH {
    /// `parameter + scale*s`.
    fn plus(p: &NumPair, s: &Complex) -> Complex {
        &p.parameter + &times(&p.scale, s)
    }

    /// `1 - parameter - scale*s`.
    fn one_less(p: &NumPair, s: &Complex, wp: usize) -> Complex {
        &c_int(1, wp) - &NumericH::plus(p, s)
    }

    /// The integrand without `z**(-s)`, without the gamma function of the left
    /// pole family `skip_left` or the right one `skip_right`; `None` at a
    /// pole.
    fn theta(&self, s: &Complex, skip_left: Option<usize>, skip_right: Option<usize>, wp: usize) -> Option<Complex> {
        let mut value: Complex = c_int(1, wp);
        for (j, p) in self.bm.iter().enumerate() {
            if Some(j) != skip_left {
                value = &value * &gamma(&NumericH::plus(p, s), wp)?;
            }
        }
        for (j, p) in self.an.iter().enumerate() {
            if Some(j) != skip_right {
                value = &value * &gamma(&NumericH::one_less(p, s, wp), wp)?;
            }
        }
        for p in &self.bother {
            value = &value * &rgamma(&NumericH::one_less(p, s, wp), wp)?;
        }
        for p in &self.aother {
            value = &value * &rgamma(&NumericH::plus(p, s), wp)?;
        }
        finite(value)
    }

    fn sum_of(pairs: &[NumPair], wp: usize) -> Real {
        pairs.iter().fold(number(0, wp), |t, p| t + &p.scale)
    }

    fn delta(&self, wp: usize) -> Real {
        let of = |pairs: &[NumPair]| NumericH::sum_of(pairs, wp);
        // (one rounded sum: 0 for scales which cancel)
        (of(&self.bm) + of(&self.bother)) - (of(&self.an) + of(&self.aother))
    }

    fn a_star(&self, wp: usize) -> Real {
        let of = |pairs: &[NumPair]| NumericH::sum_of(pairs, wp);
        of(&self.an) - of(&self.aother) + of(&self.bm) - of(&self.bother)
    }

    fn log_radius(&self, wp: usize) -> Real {
        let mut total: Real = number(0, wp);
        let one: Real = number(1, wp);
        let entropy = |p: &NumPair| -> Real {
            if p.scale == one {
                return number(0, wp);
            }
            let scale: Real = p.scale.clone().with_precision(wp).value();
            &scale * scale.ln()
        };
        for p in self.an.iter().chain(&self.aother) {
            total -= entropy(p);
        }
        for p in self.bm.iter().chain(&self.bother) {
            total += entropy(p);
        }
        total
    }

    fn left_pole(&self, j: usize, k: i64, wp: usize) -> Complex {
        let p: &NumPair = &self.bm[j];
        let (re, im) = parts(&(&p.parameter + &c_int(k, wp)));
        complex(-(re / &p.scale), -(im / &p.scale))
    }

    fn right_pole(&self, j: usize, k: i64, wp: usize) -> Complex {
        let p: &NumPair = &self.an[j];
        let (re, im) = parts(&(&c_int(1 + k, wp) - &p.parameter));
        complex(re / &p.scale, im / &p.scale)
    }

    fn has_real_parameters(&self) -> bool {
        self.an
            .iter()
            .chain(&self.aother)
            .chain(&self.bm)
            .chain(&self.bother)
            .all(|p| parts(&p.parameter).1 == Real::ZERO)
    }

    /// The numbers with the working precision `wp`.
    fn raised(&self, wp: usize) -> NumericH {
        let of = |pairs: &[NumPair]| -> Vec<NumPair> {
            pairs
                .iter()
                .map(|p| NumPair {
                    parameter: raise_to(&p.parameter, wp),
                    scale: p.scale.clone().with_precision(wp).value(),
                })
                .collect()
        };
        NumericH {
            an: of(&self.an),
            aother: of(&self.aother),
            bm: of(&self.bm),
            bother: of(&self.bother),
        }
    }
}

/// The floor of a number as an index, saturated.
fn floor_index(x: &Real) -> i64 {
    let f: f64 = x.floor().to_f64().value();
    f.clamp(-9.0e18, 9.0e18) as i64
}

/// Whether a left pole coincides with a right pole (no contour separates
/// them: the function is not defined) (`_poles_meet`).
fn poles_meet(h: &NumericH, tol: &Real, wp: usize) -> bool {
    let one: Real = number(1, wp);
    for left in &h.bm {
        for right in &h.an {
            // A*k + B*l = R for integers k, l >= 0
            let (a, b): (&Real, &Real) = (&right.scale, &left.scale);
            let shifted: Complex = &times(a, &left.parameter) + &times(b, &(&c_int(1, wp) - &right.parameter));
            let (re, im) = parts(&-&shifted);
            if size(&im) > *tol {
                continue;
            }
            if re < -tol.clone() {
                continue;
            }
            let kmax: i64 = floor_index(&((&re + tol) / a));
            if kmax > 10000 {
                return true;
            }
            for k in 0..=kmax {
                let rest: Real = (&re - a * &number(k, wp)) / b;
                let half: Real = real_rat(&rat(1, 2), wp);
                let nearest: Real = (&rest + half).floor();
                if size(&(&rest - &nearest)) <= tol * &(&one + &size(&rest)) {
                    return true;
                }
            }
        }
    }
    false
}

/// The value at `z = 0`: 0 when every left exponent `b/B` has a positive real
/// part, or without left poles when `Delta >= 0` or `a* > 0`; `None` otherwise
/// (`_value_at_zero`).
fn value_at_zero(h: &NumericH, wp: usize) -> Option<Complex> {
    let vanishes: bool = if h.bm.is_empty() {
        h.delta(wp) >= Real::ZERO || h.a_star(wp) > Real::ZERO
    } else {
        h.bm.iter().all(|p| parts(&p.parameter).0 > Real::ZERO)
    };
    vanishes.then(|| c_int(0, wp))
}

/// The sum of the residues so far and the size of its largest term.
struct SeriesState {
    total: Complex,
    largest: Real,
}

/// The poles (left and right) near `c` (`_pole_neighbours`).
fn pole_neighbours(h: &NumericH, c: &Complex, wp: usize) -> Vec<Complex> {
    let mut found: Vec<Complex> = Vec::new();
    let re: Real = parts(c).0;
    let start_at = |k_real: &Real| -> i64 { (floor_index(k_real) - 1).max(0) };
    for (j, p) in h.bm.iter().enumerate() {
        let k_real: Real = -(&re * &p.scale + parts(&p.parameter).0);
        let start: i64 = start_at(&k_real);
        for k in start..start + 4 {
            found.push(h.left_pole(j, k, wp));
        }
    }
    for (j, p) in h.an.iter().enumerate() {
        let k_real: Real = &re * &p.scale - number(1, wp) + parts(&p.parameter).0;
        let start: i64 = start_at(&k_real);
        for k in start..start + 4 {
            found.push(h.right_pole(j, k, wp));
        }
    }
    found
}

/// The sum of the residues of `theta(s)*z**(-s)` at the poles `members` (which
/// coincide, or nearly): its integral over a circle around them by the
/// trapezoidal rule (the points of `N` reused for `2*N`), `None` when it does
/// not converge (`_circle_residue`).
fn circle_residue(h: &NumericH, logz: &Complex, members: &[Complex], tol: &Real, wp: usize) -> Option<Complex> {
    let distance = |a: &Complex, b: &Complex| -> Real { absolute(&(a - b), wp) };
    let sum: Complex = members.iter().fold(c_int(0, wp), |t, s| &t + s);
    let c: Complex = &sum / &c_int(members.len() as i64, wp);
    let inner: Real = members.iter().fold(number(0, wp), |r, s| larger(r, distance(s, &c)));
    let outer: Real = pole_neighbours(h, &c, wp)
        .iter()
        .filter(|s| members.iter().all(|t| distance(s, t) > *tol))
        .map(|s| distance(s, &c))
        .reduce(smaller)
        .unwrap_or_else(|| number(1, wp));
    if outer <= number(8, wp) * &inner {
        return None;
    }
    let r: Real = if inner > Real::ZERO {
        (inner * outer).sqrt()
    } else {
        outer / number(8, wp)
    };
    let mut total: Complex = c_int(0, wp);
    let mut largest: Real = number(0, wp);
    let two_pi: Real = Real::pi(wp) * number(2, wp);
    let point = |k: i64, n: i64| -> Option<Complex> {
        let angle: Real = &two_pi * number(k, wp) / number(n, wp);
        let turned: Complex = times(&r, &expj(&complex_real(angle, wp), wp));
        let s: Complex = &c + &turned;
        Some(&(&h.theta(&s, None, None, wp)? * &exp_of(&-&(&s * logz))?) * &turned)
    };
    let mut n: i64 = 16;
    let mut previous: Option<Complex> = None;
    loop {
        crate::timeout::check_infallible();
        // all the points of the first rule, the new ones (of odd index) of the next
        let (first, step) = if previous.is_none() { (0, 1) } else { (1, 2) };
        let mut k: i64 = first;
        while k < n {
            let term: Complex = point(k, n)?;
            total = &total + &term;
            largest = larger(largest, absolute(&term, wp));
            k += step;
        }
        let current: Complex = &total / &c_int(n, wp);
        if let Some(last) = previous {
            if distance(&current, &last) <= &largest * two_to(8 - wp as i64, wp) {
                return Some(current);
            }
        }
        if n >= 8192 {
            return None;
        }
        previous = Some(current);
        n *= 2;
    }
}

/// `(-1)**k`.
fn alternating(k: i64) -> i64 {
    if k % 2 == 0 {
        1
    } else {
        -1
    }
}

/// The residue of `theta(s)*z**(-s)` at a double pole `s0` of two gamma
/// functions of the same side, `cluster` their (family, index) pairs, in
/// closed form by the digamma functions: `c1*c2*z**(-s0)*R*(B1*psi(k1 + 1) +
/// B2*psi(k2 + 1) + R'/R - log z)` with `gamma(-k + B*e) = (-1)**k/(k!*B*e)*(1 +
/// B*psi(k + 1)*e + ...)`; `None` when another factor vanishes or has a pole
/// there (the circle then) (`_double_residue`).
fn double_residue(
    h: &NumericH,
    logz: &Complex,
    left: bool,
    cluster: &[(usize, i64)],
    s0: &Complex,
    wp: usize,
) -> Option<Complex> {
    let [(j1, k1), (j2, k2)] = cluster else {
        return None;
    };
    // the residue of the gamma functions, and the first order of their Laurent series
    let (b1, b2): (Real, Real) = if left {
        (h.bm[*j1].scale.clone(), h.bm[*j2].scale.clone())
    } else {
        (-h.an[*j1].scale.clone(), -h.an[*j2].scale.clone())
    };
    let factorials: Complex = &rgamma(&c_int(k1 + 1, wp), wp)? * &rgamma(&c_int(k2 + 1, wp), wp)?;
    let front: Complex = &(&c_int(alternating(k1 + k2), wp) * &factorials) / &complex_real(&b1 * &b2, wp);
    let mut log_derivative: Complex =
        &(&times(&b1, &digamma(&c_int(k1 + 1, wp), wp)?) + &times(&b2, &digamma(&c_int(k2 + 1, wp), wp)?)) - logz;
    let mut rest: Complex = c_int(1, wp);
    for (j, p) in h.bm.iter().enumerate() {
        if left && (j == *j1 || j == *j2) {
            continue;
        }
        let u: Complex = NumericH::plus(p, s0);
        rest = &rest * &gamma(&u, wp)?;
        log_derivative = &log_derivative + &times(&p.scale, &digamma(&u, wp)?);
    }
    for (j, p) in h.an.iter().enumerate() {
        if !left && (j == *j1 || j == *j2) {
            continue;
        }
        let u: Complex = NumericH::one_less(p, s0, wp);
        rest = &rest * &gamma(&u, wp)?;
        log_derivative = &log_derivative - &times(&p.scale, &digamma(&u, wp)?);
    }
    for (pairs, bother) in [(&h.bother, true), (&h.aother, false)] {
        for p in pairs {
            let u: Complex = if bother {
                NumericH::one_less(p, s0, wp)
            } else {
                NumericH::plus(p, s0)
            };
            let value: Complex = rgamma(&u, wp)?;
            if is_zero_value(&value) {
                return None;
            }
            rest = &rest * &value;
            let term: Complex = times(&p.scale, &digamma(&u, wp)?);
            log_derivative = if bother {
                &log_derivative + &term
            } else {
                &log_derivative - &term
            };
        }
    }
    finite(&(&(&front * &rest) * &exp_of(&-&(s0 * logz))?) * &log_derivative)
}

/// The sum of the residues at the left poles (`left`) or minus that at the
/// right poles, at `wp` bits, stopped when the terms are below the precision
/// `prec` of the sum for a while past `peak` (the distance from the first pole
/// beyond which the terms decrease); `None` when a cluster of poles is not
/// summed or the budget of poles is spent (`_series`).
fn series(h: &NumericH, logz: &Complex, left: bool, prec: usize, wp: usize, peak: &Real) -> Option<SeriesState> {
    let mut state: SeriesState = SeriesState {
        total: c_int(0, wp),
        largest: number(0, wp),
    };
    let h: NumericH = h.raised(wp);
    let logz: &Complex = &raise_to(logz, wp);
    let count: usize = if left { h.bm.len() } else { h.an.len() };
    if count == 0 {
        return Some(state);
    }
    let tol: Real = two_to(-((wp / 3) as i64), wp);
    let eps: Real = two_to(-(prec as i64) - 8, wp);
    let location = |j: usize, k: i64| -> Complex {
        if left {
            h.left_pole(j, k, wp)
        } else {
            h.right_pole(j, k, wp)
        }
    };
    let key = |j: usize, k: i64| -> Real {
        let re: Real = parts(&location(j, k)).0;
        if left {
            -re
        } else {
            re
        }
    };
    let mut heap: BinaryHeap<Reverse<(Real, usize, i64)>> = (0..count).map(|j| Reverse((key(j, 0), j, 0))).collect();
    let first: Real = heap.peek().map(|top| top.0 .0.clone())?;
    let window: usize = 2 * count + 3;
    let mut recent: Vec<Real> = Vec::new();
    let mut poles: usize = 0;
    while let Some(Reverse((k0, j0, i0))) = heap.pop() {
        crate::timeout::check_infallible();
        heap.push(Reverse((key(j0, i0 + 1), j0, i0 + 1)));
        let mut slab: Vec<(usize, i64)> = vec![(j0, i0)];
        while heap.peek().is_some_and(|top| top.0 .0 <= &k0 + &tol) {
            let Some(Reverse((_, j1, i1))) = heap.pop() else {
                break;
            };
            heap.push(Reverse((key(j1, i1 + 1), j1, i1 + 1)));
            slab.push((j1, i1));
        }
        poles += slab.len();
        if poles > MAX_POLES {
            return None;
        }
        // the clusters of the slab, by distance
        let mut clusters: Vec<Vec<(usize, i64)>> = Vec::new();
        for item in slab {
            let s: Complex = location(item.0, item.1);
            let near = |cluster: &Vec<(usize, i64)>| {
                cluster
                    .iter()
                    .any(|(j, i)| absolute(&(&s - &location(*j, *i)), wp) <= tol)
            };
            match clusters.iter().position(near) {
                Some(at) => clusters[at].push(item),
                None => clusters.push(vec![item]),
            }
        }
        let mut magnitude: Real = number(0, wp);
        for cluster in &clusters {
            let simple = || -> Option<Complex> {
                // (`None` at a pole of another gamma function within the tolerance)
                let [(j, k)] = cluster.as_slice() else {
                    return None;
                };
                let s: Complex = location(*j, *k);
                let (rest, scale): (Complex, &Real) = if left {
                    (h.theta(&s, Some(*j), None, wp)?, &h.bm[*j].scale)
                } else {
                    (h.theta(&s, None, Some(*j), wp)?, &h.an[*j].scale)
                };
                let front: Complex =
                    &(&c_int(alternating(*k), wp) * &rgamma(&c_int(k + 1, wp), wp)?) / &complex_real(scale.clone(), wp);
                finite(&(&front * &rest) * &exp_of(&-&(&s * logz))?)
            };
            let signed = |v: Complex| -> Complex {
                if left {
                    v
                } else {
                    -v
                }
            };
            let double = || -> Option<Complex> {
                let (j, k) = cluster[0];
                double_residue(&h, logz, left, cluster, &location(j, k), wp).map(signed)
            };
            let circle = || -> Option<Complex> {
                let members: Vec<Complex> = cluster.iter().map(|(j, i)| location(*j, *i)).collect();
                circle_residue(&h, logz, &members, &tol, wp).map(signed)
            };
            let term: Complex = simple().or_else(double).or_else(circle)?;
            state.total = &state.total + &term;
            magnitude = larger(magnitude, absolute(&term, wp));
        }
        state.largest = larger(state.largest, magnitude.clone());
        recent.push(magnitude);
        if recent.len() >= 2 * window && &(&k0 - &first) > peak {
            let largest_of = |v: &[Real]| -> Real { v.iter().cloned().fold(number(0, wp), larger) };
            let n: usize = recent.len();
            let last: Real = largest_of(&recent[n - window..]);
            let before: Real = largest_of(&recent[n - 2 * window..n - window]);
            if last <= &eps * &absolute(&state.total, wp) && last <= before {
                return Some(state);
            }
            if is_zero_value(&state.total) && last == Real::ZERO && before == Real::ZERO {
                return Some(state);
            }
        }
    }
    Some(state)
}

/// The distance from the first pole beyond which the terms of the series
/// decrease (by a factor 2 or more), `None` when the series does not converge
/// (`_peak`).
fn peak_of(h: &NumericH, logz: &Complex, left: bool, wp: usize) -> Option<Real> {
    let delta: Real = h.delta(wp);
    let mut excess: Real = parts(logz).0 - h.log_radius(wp);
    if !left {
        excess = -excess;
    }
    if delta == Real::ZERO {
        if excess >= -real_rat(&rat(1, 1000), wp) {
            return None;
        }
        return Some(number(4, wp) / -excess);
    }
    if (delta > Real::ZERO) != left {
        return None;
    }
    let growth: Real = larger(excess + number(2, wp).ln(), number(0, wp)) / size(&delta);
    if exponent_of_or_zero(&growth) > 30 {
        // more poles than the budget (`_MAX_POLES`)
        return None;
    }
    Some(growth.exp() + number(2, wp))
}

/// The binary exponent of `|z|`.
fn mag(x: &Real) -> i64 {
    exponent_of_or_zero(x)
}

/// The next working precision of a sum which has lost `lost` bits.
fn raised_precision(wp: usize, prec: usize, lost: usize, most: usize) -> usize {
    (prec + most).min((2 * wp - prec).max(prec + lost + 40))
}

/// The series of the residues at the working precision raised by the
/// cancellation, `None` when it does not converge or needs more than
/// [`MAX_EXTRA_BITS`] more bits (`_residue_sum`).
fn residue_sum(h: &NumericH, logz: &Complex, left: bool, prec: usize) -> Option<Complex> {
    let peak: Real = peak_of(h, logz, left, prec + 60)?;
    let mut wp: usize = prec + 30;
    loop {
        let state: SeriesState = series(h, logz, left, prec, wp, &peak)?;
        if state.largest == Real::ZERO {
            return Some(c_int(0, prec));
        }
        let lost: usize = if is_zero_value(&state.total) {
            wp
        } else {
            (mag(&state.largest) - mag(&absolute(&state.total, wp))).max(0) as usize
        };
        if wp >= prec + 12 + lost {
            return Some(state.total);
        }
        if wp - prec >= MAX_EXTRA_BITS {
            return None;
        }
        wp = raised_precision(wp, prec, lost, MAX_EXTRA_BITS);
    }
}

/// `log|theta(gamma)*z**(-gamma)|` on the real axis, `None` at a pole
/// (`_log_size`).
fn log_size(h: &NumericH, line: &Real, logz: &Complex, wp: usize) -> Option<Real> {
    let s: Complex = complex_real(line.clone(), wp);
    let of = |u: Complex| -> Option<Real> { Some(parts(&loggamma(&u, wp)?).0) };
    let mut total: Real = -(line * &parts(logz).0);
    for p in &h.bm {
        total += of(NumericH::plus(p, &s))?;
    }
    for p in &h.an {
        total += of(NumericH::one_less(p, &s, wp))?;
    }
    for p in &h.bother {
        total -= of(NumericH::one_less(p, &s, wp))?;
    }
    for p in &h.aother {
        total -= of(NumericH::plus(p, &s))?;
    }
    (!total.repr().is_infinite()).then_some(total)
}

/// A line `Re(s) = gamma` between the left poles (`> lower`) and the right
/// ones (`< upper`) near the minimum of the integrand on the real axis (the
/// saddle point): the integral along it does not cancel when the value is
/// exponentially small (`_saddle_line`).
fn saddle_line(h: &NumericH, logz: &Complex, lower: Option<&Real>, upper: Option<&Real>, wp: usize) -> Real {
    let sixteenth = |k: i64| -> Real { two_to(k - 4, wp) };
    let candidates: Vec<Real> = match (lower, upper) {
        (Some(lo), Some(hi)) => {
            let width: Real = hi - lo;
            (1..32)
                .map(|k| lo + &(&width * number(k, wp) / number(32, wp)))
                .collect()
        }
        (Some(lo), None) => (0..20).map(|k| lo + &sixteenth(k)).collect(),
        (None, Some(hi)) => (0..20).map(|k| hi - &sixteenth(k)).collect(),
        (None, None) => (0..20)
            .map(sixteenth)
            .chain((0..20).map(|k| -sixteenth(k)))
            .chain(std::iter::once(number(0, wp)))
            .collect(),
    };
    // (`None` is infinite)
    let less = |a: &Option<Real>, b: &Option<Real>| -> bool {
        match (a, b) {
            (Some(a), Some(b)) => a < b,
            (Some(_), None) => true,
            _ => false,
        }
    };
    let height = |g: &Real| -> Option<Real> { log_size(h, g, logz, wp) };
    let sizes: Vec<Option<Real>> = candidates.iter().map(height).collect();
    let mut best: usize = 0;
    for i in 1..sizes.len() {
        if less(&sizes[i], &sizes[best]) {
            best = i;
        }
    }
    // a few steps of golden section between the neighbours of the best candidate
    let one: Real = number(1, wp);
    let mut lo: Real = if best > 0 {
        candidates[best - 1].clone()
    } else {
        lower.cloned().unwrap_or_else(|| &candidates[best] - &one)
    };
    let mut hi: Real = if best + 1 < candidates.len() {
        candidates[best + 1].clone()
    } else {
        upper.cloned().unwrap_or_else(|| &candidates[best] + &one)
    };
    let ratio: Real = (number(5, wp).sqrt() - &one) / number(2, wp);
    for _ in 0..30 {
        let step: Real = &ratio * &(&hi - &lo);
        let (g1, g2): (Real, Real) = (&hi - &step, &lo + &step);
        if less(&height(&g2), &height(&g1)) {
            lo = g1;
        } else {
            hi = g2;
        }
    }
    let mut middle: Real = (lo + hi) / number(2, wp);
    // away from the poles by a little
    let little: Real = two_to(-6, wp);
    if let Some(bound) = lower {
        middle = larger(middle, bound + &little);
    }
    if let Some(bound) = upper {
        middle = smaller(middle, bound - &little);
    }
    middle
}

/// The Mellin-Barnes integral along a vertical line between the left and the
/// right poles, at the saddle point of the integrand on the real axis, by the
/// tanh-sinh quadrature: when `a* > 0` and `|arg z| < a* pi/2` ([KS] chapter 1);
/// `None` otherwise or when the error estimate is too large (computed at
/// `prec + 60` bits: at fewer, mpmath's tanh-sinh rule stopped at its highest
/// degree with an error estimate far above the error) (`_line_integral`).
fn line_integral(h: &NumericH, logz: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 60;
    // (the quadrature evaluates the integrand with 20 bits more)
    let inner: usize = wp + 20;
    let h: NumericH = h.raised(inner);
    let logz: &Complex = &raise_to(logz, inner);
    let (log_modulus, angle) = parts(logz);
    let rate: Real = h.a_star(inner) * Real::pi(inner) / number(2, inner) - size(&angle);
    if rate <= Real::ZERO {
        return None;
    }
    let lower: Option<Real> = h.bm.iter().map(|p| -(parts(&p.parameter).0 / &p.scale)).reduce(larger);
    let upper: Option<Real> =
        h.an.iter()
            .map(|p| (number(1, inner) - parts(&p.parameter).0) / &p.scale)
            .reduce(smaller);
    if let (Some(lo), Some(hi)) = (&lower, &upper) {
        if lo >= hi {
            return None;
        }
    }
    let line: Real = saddle_line(&h, logz, lower.as_ref(), upper.as_ref(), inner);
    let integrand = |t: &Real| -> Option<Value> {
        if (&rate * &size(t)).to_f64().value() > 1.0e8 {
            // below 2**(-10**8), beyond the exponents of the floats further out (mpmath's are unbounded)
            return Some((number(0, inner), number(0, inner)));
        }
        let s: Complex = complex(line.clone(), t.clone().with_precision(inner).value());
        let value: Complex = &h.theta(&s, None, None, inner)? * &exp_of(&-&(&s * logz))?;
        Some(parts(&finite(value)?))
    };
    let modulus = |v: Value| -> Real { absolute(&complex(v.0, v.1), inner) };
    let peak: Real = modulus(integrand(&number(0, inner))?);
    // the integrand decays like exp(-rate*|t|) times a power of |t|
    let mut far: Real = number(8, inner) / &rate;
    let threshold: Real = peak * two_to(-(wp as i64) - 10, inner);
    let (million, factor): (Real, Real) = (number(1_000_000, inner), real_rat(&rat(3, 2), inner));
    while far < million && larger(modulus(integrand(&far)?), modulus(integrand(&-far.clone())?)) > threshold {
        far *= &factor;
    }
    let one: Real = number(1, inner);
    let frequency: Real = size(&log_modulus) + size(&h.delta(inner)) * (&one + &far).ln() + &one;
    let pieces: i64 = ((&far * &frequency).to_f64().value() / 16.0).ceil().clamp(2.0, 40.0) as i64;
    let two: Real = number(2, inner);
    let (value, error): (Value, Real) = if h.has_real_parameters() && angle == Real::ZERO {
        // the integrand at -t is the conjugate of that at t
        let mut points: Vec<Point> = (0..=pieces)
            .map(|k| {
                Point::Finite(
                    (&far * number(k, inner) / number(pieces, inner))
                        .with_precision(wp)
                        .value(),
                )
            })
            .collect();
        points.push(Point::PosInf);
        let (half, error) = quad(&mut |t: &Real| integrand(t), &points, wp)?;
        ((half.0 * &two, number(0, inner)), error * &two)
    } else {
        let mut points: Vec<Point> = vec![Point::NegInf];
        points.extend((0..=2 * pieces).map(|k| {
            let part: Real = &two * &far * number(k, inner) / number(2 * pieces, inner);
            Point::Finite((part - &far).with_precision(wp).value())
        }));
        points.push(Point::PosInf);
        quad(&mut |t: &Real| integrand(t), &points, wp)?
    };
    let turn: Real = Real::pi(inner) * &two;
    let value: Complex = finite(complex(value.0 / &turn, value.1 / &turn))?;
    let error: Real = error / turn;
    if error > absolute(&value, inner) * two_to(-(prec as i64) - 2, inner) {
        return None;
    }
    Some(raise_to(&value, wp))
}

/// The value of the H-function of the numbers `h` at the point of logarithm
/// `logz` (on the Riemann surface of the logarithm) to `prec` bits: the series
/// of the residues which converges, else the integral along a vertical line;
/// `None` when neither is available (or the poles are not separated).
fn foxh_value(h: &NumericH, logz: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 60;
    let raised: NumericH = h.raised(wp);
    if poles_meet(&raised, &two_to(-(prec as i64), wp), wp) {
        return None;
    }
    let delta: Real = raised.delta(wp);
    let left: bool = delta > Real::ZERO || (delta == Real::ZERO && parts(logz).0 < raised.log_radius(wp));
    residue_sum(&raised, logz, left, prec).or_else(|| line_integral(&raised, logz, prec))
}

/// The values of a list of pairs, `None` for a scale which is not a positive
/// number (`_numeric_pairs`).
fn numeric_pairs(pairs: &[HPair], prec: usize) -> Option<Vec<NumPair>> {
    pairs
        .iter()
        .map(|(a, scale)| {
            let wp: usize = prec + 20;
            let (re, im) = parts(&raise_to(&numeric_value(scale, wp)?, wp));
            if im != Real::ZERO || re <= Real::ZERO {
                return None;
            }
            Some(NumPair {
                parameter: raise_to(&numeric_value(a, wp)?, wp),
                scale: re,
            })
        })
        .collect()
}

/// The value of a `FoxH` node (`FoxH._numeric_node`).
pub(crate) fn node_value(e: &Basic, prec: usize) -> Option<Complex> {
    let lists: HLists = foxh_lists(e);
    let z: &Basic = &e.args()[2];
    if lists.iter().flatten().all(|(_, scale)| *scale == Basic::one()) {
        let plain: [Vec<Basic>; 4] = lists.map(|l| l.into_iter().map(|p| p.0).collect());
        return super::hyper::meijerg_node_value(&super::hyper::meijerg_node(plain, z.clone()), prec);
    }
    if meijerg_size(&lists)
        .ok()?
        .is_some_and(|n| n <= Int::from(SMALL_MEIJERG))
    {
        if let Some(reduced) = as_meijerg(e).ok()? {
            return numeric_value(&reduced, prec);
        }
    }
    let h: NumericH = NumericH {
        an: numeric_pairs(&lists[0], prec)?,
        aother: numeric_pairs(&lists[1], prec)?,
        bm: numeric_pairs(&lists[2], prec)?,
        bother: numeric_pairs(&lists[3], prec)?,
    };
    let wp: usize = prec + 20;
    let logz: Complex = match crate::functions::elementary::polar::polar_sheet(z, prec) {
        Some((w, k)) => {
            if is_zero_value(&w) {
                return None;
            }
            let (re, im) = parts(&raise_to(&w, wp).ln());
            complex(re, im + Real::pi(wp) * number(2 * k, wp))
        }
        None => {
            let value: Complex = raise_to(&numeric_value(z, wp)?, wp);
            if is_zero_value(&value) {
                return value_at_zero(&h.raised(wp + 20), wp);
            }
            value.ln()
        }
    };
    foxh_value(&h, &logz, prec)
}

// ---------------------------------------------------------------------------
// the Wright function and the Mittag-Leffler function
// ---------------------------------------------------------------------------

/// `sum(coefficient(k)*z**k)` at a precision raised by the cancellation;
/// `growth` is `1/rho` of the terms `|z|**k/k!**rho`, for the position of the
/// largest term. `None` beyond the budget, found at once from the size of the
/// largest term when `z` is not near the positive axis (`E(1/3, -30)` has
/// terms of `2**39000`: the budget was exhausted in a minute and a half)
/// (`_series_value`).
fn series_value(
    coefficient: &dyn Fn(i64, usize) -> Option<Complex>,
    z: &Complex,
    prec: usize,
    growth: f64,
) -> Option<Complex> {
    /// The most terms of the series.
    const MOST: i64 = 100_000;
    let zero: bool = is_zero_value(z);
    // the position of the largest term, saturated
    let log_z: f64 = if zero { 0.0 } else { log2_size(z) };
    let place: f64 = if zero { 0.0 } else { (log_z * growth).exp2().ceil() };
    if !zero {
        let angle: f64 = parts(&raise_to(z, 64).ln()).1.to_f64().value().abs();
        if angle > 0.125 {
            if place > 1.0e15 {
                return None;
            }
            let at: i64 = place as i64;
            let mut estimate: f64 = f64::NEG_INFINITY;
            for k in [at / 2, at, 2 * at] {
                let c: f64 = log2_size(&coefficient(k, 53)?).max(-1.0e6);
                estimate = estimate.max(c + k as f64 * log_z);
            }
            if estimate > 600.0 {
                return None;
            }
        }
    }
    let peak: i64 = if zero { 0 } else { place.min(1.0e15) as i64 + 10 };
    if peak > MOST {
        // (the sum does not stop before the largest term)
        return None;
    }
    let mut wp: usize = prec + 30;
    loop {
        let zz: Complex = raise_to(z, wp);
        let mut total: Complex = c_int(0, wp);
        let mut largest: Real = number(0, wp);
        let mut power: Complex = c_int(1, wp);
        let eps: Real = two_to(-(wp as i64), wp);
        let mut small: usize = 0;
        let mut k: i64 = 0;
        loop {
            crate::timeout::check_infallible();
            let term: Complex = &coefficient(k, wp)? * &power;
            total = &total + &term;
            let size: Real = absolute(&term, wp);
            largest = larger(largest, size.clone());
            if k > peak && size <= &eps * &absolute(&total, wp) {
                small += 1;
                if small >= 3 {
                    break;
                }
            } else {
                small = 0;
            }
            k += 1;
            if k > MOST {
                return None;
            }
            power = finite(&power * &zz)?;
        }
        if largest == Real::ZERO {
            return Some(c_int(0, prec));
        }
        let lost: usize = if is_zero_value(&total) {
            wp
        } else {
            (mag(&largest) - mag(&absolute(&total, wp))).max(0) as usize
        };
        if wp >= prec + 12 + lost {
            return Some(total);
        }
        if wp - prec >= 600 {
            return None;
        }
        wp = raised_precision(wp, prec, lost, 600);
    }
}

/// The value of `wright_phi`, `mittag_leffler` at the values of the arguments
/// (`numeric`).
pub(crate) fn applied_value(f: Function, e: &Basic, values: &[Complex], prec: usize) -> Option<Complex> {
    let (first, beta, z) = (&values[0], &values[1], &values[2]);
    let (r, im) = parts(first);
    let shifted = |k: i64, wp: usize| -> Option<Complex> {
        // 1/gamma(r*k + beta)
        let real: Real = r.clone().with_precision(wp).value() * number(k, wp);
        rgamma(&(&complex_real(real, wp) + &raise_to(beta, wp)), wp)
    };
    let one: Real = number(1, prec + 20);
    if f == Function::WrightPhi {
        if im != Real::ZERO || r <= -&one {
            return None;
        }
        let coefficient =
            |k: i64, wp: usize| -> Option<Complex> { Some(&rgamma(&c_int(k + 1, wp), wp)? * &shifted(k, wp)?) };
        let growth: f64 = 1.0 / (1.0 + r.to_f64().value());
        if let Some(value) = series_value(&coefficient, z, prec, growth) {
            return Some(value);
        }
        let h: Basic = wright_phi_as_foxh(e).ok()??;
        if !h.free_symbols().is_empty() {
            return None;
        }
        return numeric_value(&h, prec);
    }
    if im != Real::ZERO || r <= Real::ZERO {
        return None;
    }
    if let Some(value) = series_value(&shifted, z, prec, 1.0 / r.to_f64().value()) {
        return Some(value);
    }
    // the line integral of the H-function: no cancellation (a* = 2 - alpha)
    if is_zero_value(z) {
        return None;
    }
    let wp: usize = prec + 30;
    let unit = || NumPair {
        parameter: c_int(0, wp),
        scale: number(1, wp),
    };
    let h: NumericH = NumericH {
        an: vec![unit()],
        aother: vec![],
        bm: vec![unit()],
        bother: vec![NumPair {
            parameter: &c_int(1, wp) - &raise_to(beta, wp),
            scale: r.with_precision(wp).value(),
        }],
    };
    let logz: Complex = (-&raise_to(z, wp)).ln();
    line_integral(&h, &logz, prec)
}

#[cfg(test)]
mod tests {
    use super::super::hyper::meijerg_value;
    use super::*;

    type Pairs = &'static [(f64, f64)];

    fn list(pairs: &[(f64, f64)]) -> Vec<NumPair> {
        let real = |x: f64| -> Real { Real::try_from(x).expect("a finite float").with_precision(83).value() };
        pairs
            .iter()
            .map(|(a, scale)| NumPair {
                parameter: complex_real(real(*a), 83),
                scale: real(*scale),
            })
            .collect()
    }

    /// `_value_of` of the tests.
    fn value_of(lists: [Pairs; 4], z: f64, line: bool) -> f64 {
        let h: NumericH = NumericH {
            an: list(lists[0]),
            aother: list(lists[1]),
            bm: list(lists[2]),
            bother: list(lists[3]),
        };
        let z: Real = Real::try_from(z).expect("a finite float").with_precision(83).value();
        let logz: Complex = complex_real(z, 83).ln();
        let value: Option<Complex> = if line {
            line_integral(&h, &logz, 53)
        } else {
            foxh_value(&h, &logz, 53)
        };
        parts(&value.expect("a value")).0.to_f64().value()
    }

    /// The series of the residues and the line integral at the G-functions of
    /// unit scales (coincident poles included) against the values of
    /// [`meijerg_value`].
    #[test]
    fn unit_scales_against_the_g_function() {
        let cases: [([Pairs; 4], f64, bool); 9] = [
            ([&[], &[], &[(0.0, 1.0)], &[]], 2.5, false),
            ([&[], &[], &[(0.0, 1.0)], &[]], 30.0, true),
            ([&[], &[], &[(0.25, 1.0)], &[(-0.25, 1.0)]], 3.0, false),
            ([&[], &[], &[(0.0, 1.0), (0.0, 1.0)], &[]], 1.3, false),
            ([&[(0.0, 1.0)], &[], &[(0.0, 1.0)], &[]], 3.7, false),
            ([&[(0.0, 1.0)], &[], &[(0.0, 1.0)], &[]], 0.7, false),
            ([&[(0.3, 1.0)], &[(0.9, 1.0)], &[(0.1, 1.0)], &[(0.6, 1.0)]], 2.5, false),
            ([&[], &[], &[(0.0, 1.0), (1.0, 1.0), (0.5, 1.0)], &[]], 2.0, false),
            ([&[], &[(1.5, 1.0)], &[(0.0, 1.0), (0.0, 1.0)], &[]], 0.4, false),
        ];
        for (lists, z, line) in cases {
            let numbers: Vec<Vec<Complex>> = lists
                .iter()
                .map(|l| list(l).into_iter().map(|p| p.parameter).collect())
                .collect();
            let point: Complex = complex_real(Real::try_from(z).expect("finite").with_precision(83).value(), 83);
            let reference: Complex =
                meijerg_value(&numbers[0], &numbers[1], &numbers[2], &numbers[3], &point, 60).expect("a value");
            let reference: f64 = parts(&reference).0.to_f64().value();
            let near = |v: f64| (v - reference).abs() <= 1e-12 * reference.abs().max(1.0);
            assert!(near(value_of(lists, z, false)), "{:?} {}", lists, z);
            if line {
                assert!(near(value_of(lists, z, true)), "line {:?} {}", lists, z);
            }
        }
    }

    /// `H^{1,0}_{0,1}[z | (b, B)] = z**(b/B)*exp(-z**(1/B))/B` ([KS]
    /// (2.9.4)), irrational scales.
    #[test]
    fn one_gamma_function() {
        for (b, scale, x) in [
            (0.0, 2f64.sqrt(), 2.0),
            (0.3, 0.7, 1.5),
            (0.0, 3.3, 40.0),
            (0.5, 0.4, 0.3),
        ] {
            let pairs: [(f64, f64); 1] = [(b, scale)];
            let pairs: Pairs = Box::leak(Box::new(pairs));
            let reference: f64 = f64::powf(x, b / scale) * (-f64::powf(x, 1.0 / scale)).exp() / scale;
            // (the line integral of one of them: a second each without optimisation)
            for line in [false, true].into_iter().take(if scale == 0.7 { 2 } else { 1 }) {
                let v: f64 = value_of([&[], &[], pairs, &[]], x, line);
                assert!(
                    (v - reference).abs() <= 1e-12 * reference.abs().max(1.0),
                    "{} {} {}",
                    b,
                    scale,
                    x
                );
            }
        }
    }
}
