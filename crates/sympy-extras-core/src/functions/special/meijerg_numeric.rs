//! Port of `sympy_extras/functions/special/_meijerg_numeric.py`: numerical
//! values of the Meijer G-function by its Mellin-Barnes integral, where the
//! series do not give one: on the circle `|z| = 1` of a function with `p = q`
//! (the singular point `(-1)**(p - m - n)` included, where the series diverge
//! or converge too slowly), and for the generalised hypergeometric functions
//! there through their G-function.
//!
//! The integral ([DLMF] 16.17.1)
//!
//! ```text
//! G(z) = 1/(2*pi*I)*Integral(Phi(s)*z**s, (s, L))
//! ```
//!
//! converges along a vertical line `re(s) = c` when `|arg(z)| < delta*pi`,
//! `delta = m + n - (p + q)/2` (the integrand decreases there as
//! `exp(-(delta*pi - |arg(z)|)*|im(s)|)`, [DLMF] 5.11.9), and on the edge
//! `|arg(z)| = delta*pi` when the power `|im(s)|**(re(nu) + (c + 1/2)*(p - q))`
//! of the integrand, `nu = sum(b) - sum(a)`, is integrable. `L` separates the
//! poles `b_j + k` (`j <= m`), on its right, from the poles `a_j - 1 - k` (`j <=
//! n`), on its left; where no vertical line does, or where another line
//! converges better, the line is taken with the residues of the poles on its
//! wrong side, each the integral on a small circle around it (so that poles of
//! any order are taken alike):
//!
//! ```text
//! G(z) = (1/(2*pi))*Integral(Phi(c + I*t)*z**(c + I*t), (t, -oo, oo)) - sum(Res, right poles left of the line)
//!        + sum(Res, left poles right of it).
//! ```
//!
//! The argument is given by its modulus and its argument on the Riemann surface
//! of the logarithm (`z**s = exp(s*(log|z| + I*arg))`), so that the other sheets
//! of a polar argument are evaluated alike. The quadrature is the tanh-sinh
//! rule, and a value is returned only when its error estimate is small against
//! the value.
//!
//! References
//! ==========
//!
//! - [DLMF] NIST Digital Library of Mathematical Functions, 5.11.9, 16.17.1,
//!   16.18.1.
//! - [Luke] Y. L. Luke, The Special Functions and Their Approximations, vol. 1,
//!   Academic Press, 1969, 5.2.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::core::evalf::{complex, complex_real, parts, real_rat, Complex, Real};
use crate::integrals::quadrature::{quad, Point, Value};
use crate::numbers::rat;

use super::foxh_numeric::{absolute, exp_of, finite, larger, number, rgamma, size, smaller, two_to};
use super::gamma_numeric::{gamma, gamma_factors, is_pole, GammaFactors};
use super::hyper::{c_int, expj, is_zero_value, raise_to};

/// The most residues taken on the wrong side of the line.
const MOST_RESIDUES: usize = 64;

/// The numbers of a G-function and the logarithm of its argument.
struct Integrand {
    an: Vec<Complex>,
    aother: Vec<Complex>,
    bm: Vec<Complex>,
    bother: Vec<Complex>,
    log_z: Complex,
    wp: usize,
}

impl Integrand {
    /// `Phi(s)*z**s`, `None` at a pole (`_integrand`): the exponential of the
    /// sum of the logarithms of the factors, taken once.
    fn at(&self, s: &Complex) -> Option<Complex> {
        // (the guard bits of `gamma`)
        let wp: usize = self.wp + 40;
        let one: Complex = c_int(1, wp);
        let lift = |v: &Complex| raise_to(v, wp);
        let s: Complex = lift(s);
        let mut log: Complex = &s * &lift(&self.log_z);
        let (mut numerator, mut denominator): (Complex, Complex) = (one.clone(), one.clone());
        let above = self.bm.iter().map(|b| &lift(b) - &s);
        for u in above.chain(self.an.iter().map(|a| &(&one - &lift(a)) + &s)) {
            let g: GammaFactors = gamma_factors(&u, wp)?;
            log = &log + &g.log;
            numerator = &numerator * &g.numerator;
            denominator = &denominator * &g.denominator;
        }
        let below = self.bother.iter().map(|b| &(&one - &lift(b)) + &s);
        for u in below.chain(self.aother.iter().map(|a| &lift(a) - &s)) {
            if is_pole(&u) {
                return Some(c_int(0, self.wp));
            }
            let g: GammaFactors = gamma_factors(&u, wp)?;
            log = &log - &g.log;
            numerator = &numerator * &g.denominator;
            denominator = &denominator * &g.numerator;
        }
        let value: Complex = finite(exp_of(&log)?)?;
        let value: Complex = finite(&(&value * &numerator) / &denominator)?;
        Some(raise_to(&value, self.wp))
    }

    /// The residue at `point` and its error: the integral on the circle of
    /// `radius` around it (`_residue`).
    fn residue(&self, point: &Complex, radius: &Real) -> Option<(Complex, Real)> {
        let wp: usize = self.wp;
        let mut on_circle = |phi: &Real| -> Option<Value> {
            let turn: Complex = expj(&complex_real(phi.clone(), wp), wp);
            let (re, im) = parts(&turn);
            let w: Complex = complex(re * radius, im * radius);
            Some(parts(&(&self.at(&(point + &w))? * &w)))
        };
        let pi: Real = Real::pi(wp);
        let points: Vec<Point> = (0..=4)
            .map(|k| Point::Finite(&pi * number(k, wp) / number(2, wp)))
            .collect();
        let (value, error) = quad(&mut on_circle, &points, wp - 20)?;
        let turn: Real = &pi * number(2, wp);
        Some((complex(value.0 / &turn, value.1 / &turn), error / &turn))
    }
}

/// The points `start + sign*k` (`k >= 0`) with a real part in `(below,
/// above)`, `None` for an infinite bound (`_poles`).
fn poles(starts: &[Complex], sign: i64, below: Option<&Real>, above: Option<&Real>, wp: usize) -> Vec<Complex> {
    let mut points: Vec<Complex> = Vec::new();
    for start in starts {
        for k in 0..=MOST_RESIDUES as i64 {
            let point: Complex = start + &c_int(sign * k, wp);
            let re: Real = parts(&point).0;
            let (over, under): (bool, bool) = (above.is_some_and(|a| re >= *a), below.is_some_and(|b| re <= *b));
            if (sign > 0 && over) || (sign < 0 && under) {
                break;
            }
            if !over && !under {
                points.push(point);
            }
        }
    }
    points
}

fn distinct(points: &[Complex], tolerance: &Real, wp: usize) -> Vec<Complex> {
    let mut found: Vec<Complex> = Vec::new();
    for point in points {
        if found.iter().all(|other| absolute(&(point - other), wp) > *tolerance) {
            found.push(point.clone());
        }
    }
    found
}

/// Whether the integral is tried before the series: near the circle `|z| = 1`
/// of a function with `p = q` and `delta > 0` (`mn = m + n`) inside the sector
/// of the integral, where the series are those of `pF(p-1)` on or near their
/// circle of convergence (mpmath has `nan` for `meijerg([[1/3, 1/5], []],
/// [[1/7, 2/7], []], 1)`, and took 25 s at `z = 101/100` for a function with `p
/// = q = 6`).
pub(crate) fn integral_first(p: usize, q: usize, mn: usize, modulus: &Real, angle: &Real) -> bool {
    if p != q || 2 * mn <= p + q {
        return false;
    }
    let delta: f64 = (2 * mn - p - q) as f64 / 2.0;
    (modulus.to_f64().value() - 1.0).abs() < 0.125 && angle.to_f64().value().abs() < delta * std::f64::consts::PI - 0.25
}

/// The most values kept by [`mellin_barnes_value`].
const MOST_KEPT: usize = 256;

thread_local! {
    /// The values found by [`mellin_barnes_value`], each from a second to a minute of quadrature, by the numbers they
    /// depend on: the checks of a formula ask for the same ones again, after a time limit too.
    static KEPT: RefCell<HashMap<String, Option<Complex>>> = RefCell::new(HashMap::new());
}

/// The value of `G^{m,n}_{p,q}` (the lists `an`, `aother`, `bm`, `bother`) at the
/// point of the modulus `modulus` and the argument `angle` (on the Riemann
/// surface of the logarithm) by its Mellin-Barnes integral, at the precision
/// `prec` (bits); `None` where the integral does not converge or the error
/// estimate is not small.
pub(crate) fn mellin_barnes_value(
    lists: [&[Complex]; 4],
    modulus: &Real,
    angle: &Real,
    prec: usize,
) -> Option<Complex> {
    let key: String = format!("{:?} {:?} {:?} {prec}", lists, modulus.repr(), angle.repr());
    if let Some(found) = KEPT.with(|cell| cell.borrow().get(&key).cloned()) {
        return found;
    }
    let value: Option<Complex> = mellin_barnes_integral(lists, modulus, angle, prec);
    KEPT.with(|cell| {
        let mut kept = cell.borrow_mut();
        if kept.len() >= MOST_KEPT {
            kept.clear();
        }
        kept.insert(key, value.clone());
    });
    value
}

/// [`mellin_barnes_value`], computed.
fn mellin_barnes_integral(lists: [&[Complex]; 4], modulus: &Real, angle: &Real, prec: usize) -> Option<Complex> {
    if *modulus == Real::ZERO {
        return None;
    }
    let quad_precision: usize = prec + 30;
    // (the quadrature evaluates the integrand with 20 bits more)
    let wp: usize = quad_precision + 20;
    let [an, aother, bm, bother] = lists.map(|l| l.iter().map(|v| raise_to(v, wp)).collect::<Vec<Complex>>());
    let (m, n) = (bm.len(), an.len());
    let (p, q) = (n + aother.len(), m + bother.len());
    if m + n == 0 {
        return None;
    }
    let real = |x: &Real| -> Real { x.clone().with_precision(wp).value() };
    let (modulus, angle): (Real, Real) = (real(modulus), real(angle));
    let half: Real = real_rat(&rat(1, 2), wp);
    let delta: Real = number(2 * (m + n) as i64 - p as i64 - q as i64, wp) * &half;
    let excess: Real = delta * Real::pi(wp) - size(&angle);
    let sum = |lists: [&[Complex]; 2]| -> Real {
        lists
            .iter()
            .flat_map(|l| l.iter())
            .fold(number(0, wp), |t, v| t + parts(v).0)
    };
    let nu: Real = sum([&bm, &bother]) - sum([&an, &aother]);
    let tolerance: Real = two_to(-((prec as i64 + 1) / 2), wp);
    if excess < -tolerance.clone() {
        return None;
    }
    let edge: bool = size(&excess) <= tolerance;
    if edge && p == q {
        // (on the edge the integrand decreases like a power of |t| only, and the quadrature of such a tail is not
        // reliable: G(r*exp(I*pi)) of meijerg(((2,), ()), ((1/2,), ()), z) had no value)
        return None;
    }
    let one: Complex = c_int(1, wp);
    let lefts: Vec<Complex> = an.iter().map(|a| a - &one).collect();
    let rights: Vec<Complex> = bm.clone();
    let lo: Option<Real> = lefts.iter().map(|a| parts(a).0).reduce(larger);
    let hi: Option<Real> = rights.iter().map(|b| parts(b).0).reduce(smaller);
    let mut c: Real = match (lo, hi) {
        (Some(lo), Some(hi)) => (lo + hi) * &half,
        (None, Some(hi)) => hi - &half,
        (Some(lo), None) => lo + &half,
        (None, None) => return None,
    };
    if edge {
        // on the edge of the sector the power of |t| decides, re(nu) + (c + 1/2)*(p - q): the line is moved until it
        // is -4
        let wanted: Real = (number(-4, wp) - &nu) / number(p as i64 - q as i64, wp) - &half;
        c = if p > q { smaller(c, wanted) } else { larger(c, wanted) };
    }
    // away from the real parts of the poles near the line (the integrand is large next to them)
    let four: Real = number(4, wp);
    let (below, above): (Real, Real) = (&c - &four, &c + &four);
    let mut nearby: Vec<Complex> = poles(&lefts, -1, Some(&below), Some(&above), wp);
    nearby.extend(poles(&rights, 1, Some(&below), Some(&above), wp));
    let (eighth, quarter): (Real, Real) = (two_to(-3, wp), two_to(-2, wp));
    for _ in 0..8 {
        let close = |point: &Complex| {
            let (re, im) = parts(point);
            size(&(re - &c)) < eighth && size(&im) < four
        };
        if !nearby.iter().any(close) {
            break;
        }
        c += &quarter;
    }
    let two: Real = number(2, wp);
    let span: Real = nearby
        .iter()
        .map(|point| size(&parts(point).1) + &two)
        .fold(two.clone(), larger);
    let real_valued: bool = angle == Real::ZERO
        && [&an, &aother, &bm, &bother]
            .iter()
            .flat_map(|l| l.iter())
            .all(|v| parts(v).1 == Real::ZERO);
    let integrand: Integrand = Integrand {
        an,
        aother,
        bm,
        bother,
        log_z: complex(modulus.ln(), angle),
        wp,
    };
    let rate: f64 = excess.to_f64().value();
    // (with real parameters and a positive argument the values at t and -t are conjugate, and the nodes of the
    // quadrature symmetric: each is computed once)
    let mut known: HashMap<String, Value> = HashMap::new();
    let mut on_line = |t: &Real| -> Option<Value> {
        // beyond the exponents of the floats, far below the precision (mpmath's exponents are unbounded): at the
        // edge of the sector a power of |t| below -4
        let far: f64 = size(t).to_f64().value();
        if (!edge && rate * far > 1.0e8) || far > 1.0e100 {
            return Some((number(0, wp), number(0, wp)));
        }
        if !real_valued {
            return integrand.at(&complex(c.clone(), real(t))).map(|v| parts(&v));
        }
        let up: Real = size(&real(t));
        let key: String = format!("{:?}", up.repr());
        let (re, im): Value = match known.get(&key) {
            Some(found) => found.clone(),
            None => {
                let found: Value = parts(&integrand.at(&complex(c.clone(), up))?);
                known.insert(key, found.clone());
                found
            }
        };
        Some(if *t < Real::ZERO { (re, -im) } else { (re, im) })
    };
    let points: [Point; 5] = [
        Point::NegInf,
        Point::Finite(-span.clone()),
        Point::Finite(number(0, wp)),
        Point::Finite(span),
        Point::PosInf,
    ];
    let (integral, error) = quad(&mut on_line, &points, quad_precision)?;
    let turn: Real = Real::pi(wp) * &two;
    let mut value: Complex = complex(integral.0 / &turn, integral.1 / &turn);
    let mut error: Real = error / &turn;
    // the poles on the wrong side of the line
    let wrong_right: Vec<Complex> = poles(&rights, 1, None, Some(&c), wp);
    let wrong_left: Vec<Complex> = poles(&lefts, -1, Some(&c), None, wp);
    if wrong_right.len() + wrong_left.len() > MOST_RESIDUES {
        return None;
    }
    let mut every: Vec<Complex> = poles(&rights, 1, None, Some(&(&c + &two)), wp);
    every.extend(poles(&lefts, -1, Some(&(&c - &two)), None, wp));
    let two_fifths: Real = real_rat(&rat(2, 5), wp);
    for (points, right) in [(&wrong_right, true), (&wrong_left, false)] {
        for point in distinct(points, &tolerance, wp) {
            let radius: Real = every
                .iter()
                .map(|other| absolute(&(&point - other), wp))
                .filter(|d| *d > tolerance)
                .map(|d| d * &two_fifths)
                .fold(quarter.clone(), smaller);
            let (residue, residue_error) = integrand.residue(&point, &radius)?;
            value = if right { &value - &residue } else { &value + &residue };
            error += residue_error;
        }
    }
    let value: Complex = finite(value)?;
    let scale: Real = larger(absolute(&value, wp), two_to(-(prec as i64), wp));
    if error > scale * two_to(8 - prec as i64, wp) {
        return None;
    }
    if real_valued {
        // real parameters and a positive argument: a real value (the imaginary part is the error)
        return Some(complex_real(parts(&value).0, wp));
    }
    Some(value)
}

/// `hyper(ap, bq, z)` for `p <= q + 1` by the G-function
/// `prod(gamma(b))/prod(gamma(a))*G^{1,p}_{p,q+1}(-z | 1 - a; 0, 1 - b)` ([DLMF]
/// 16.18.1), on the principal branch (the argument of `-z` in `(-pi, pi]`: on
/// the cut beyond 1 the limit from below); `None` where the integral does not
/// give a value (a parameter at a pole of the gamma functions among them).
pub(crate) fn hyper_by_mellin_barnes(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    if ap.len() > bq.len() + 1 {
        return None;
    }
    let wp: usize = prec + 30;
    let mut constant: Complex = c_int(1, wp);
    for b in bq {
        constant = &constant * &gamma(&raise_to(b, wp), wp)?;
    }
    for a in ap {
        constant = &constant * &rgamma(&raise_to(a, wp), wp)?;
    }
    if is_zero_value(&constant) || is_zero_value(z) {
        return None;
    }
    let constant: Complex = finite(constant)?;
    let w: Complex = -&raise_to(z, wp);
    let (re, im) = parts(z);
    let angle: Real = if im == Real::ZERO && re > Real::ZERO {
        // (-z on the negative axis: the argument pi, the limit from below the cut of z)
        Real::pi(wp)
    } else if im == Real::ZERO {
        number(0, wp)
    } else {
        parts(&w.ln()).1
    };
    let one: Complex = c_int(1, wp);
    let less = |list: &[Complex]| -> Vec<Complex> { list.iter().map(|a| &one - a).collect() };
    let zero: Complex = c_int(0, wp);
    let value: Complex = mellin_barnes_value([&less(ap), &[], &[zero], &less(bq)], &absolute(&w, wp), &angle, prec)?;
    Some(&constant * &value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: &Complex, b: &Complex) -> bool {
        absolute(&(a - b), 80) < two_to(-40, 80)
    }

    /// On the edge of the sector the gamma functions leave the exponents of
    /// the floats far out: no value, as in Python, where dashu panicked.
    #[test]
    fn no_value_on_the_edge_of_the_sector() {
        let half: Complex = complex_real(real_rat(&rat(1, 2), 80), 80);
        for (bm, turns) in [(vec![c_int(0, 80)], rat(1, 2)), (vec![c_int(0, 80), half], rat(1, 1))] {
            let angle: Real = Real::pi(80) * real_rat(&turns, 80);
            assert!(mellin_barnes_value([&[], &[], &bm, &[]], &number(1, 80), &angle, 53).is_none());
        }
    }

    /// The examples of the docstrings.
    #[test]
    fn values_on_the_unit_circle() {
        let (zero, one): (Complex, Complex) = (c_int(0, 80), c_int(1, 80));
        let v: Complex = mellin_barnes_value([&[], &[], &[zero], &[]], &number(1, 80), &number(0, 80), 53).unwrap();
        assert!(near(&v, &(-&one).exp()));
        let i: Complex = complex(number(0, 80), number(1, 80));
        let v: Complex = hyper_by_mellin_barnes(&[one.clone(), one.clone()], &[c_int(2, 80)], &i, 53).unwrap();
        assert!(near(&v, &-&(&(&one - &i).ln() / &i)));
    }
}
