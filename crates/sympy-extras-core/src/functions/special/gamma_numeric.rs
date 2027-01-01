//! The gamma function of a complex number at a given precision (what
//! mpmath's `gamma` gives the numerical values of the factorials): the
//! Stirling series of `log(gamma(w))` after shifting the argument to a
//! large real part, the reflection formula for a real part below 1/2.
//! `None` at the poles (the nonpositive integers).

use std::cell::RefCell;

use crate::core::evalf::{complex, complex_real, parts, real_int, real_rat, Complex, Real};
use crate::numbers::{bits, denom, numer, rat, Int, Rat};

thread_local! {
    /// `B_0, B_1, B_2, ...`, computed as far as needed.
    static BERNOULLI: RefCell<Vec<Rat>> = const { RefCell::new(Vec::new()) };
    /// The coefficients of the Stirling series at the last precision asked for, and that precision.
    static STIRLING: RefCell<(usize, Vec<(Real, f64)>)> = const { RefCell::new((0, Vec::new())) };
    /// `log(2*pi)/2` at the last precision asked for, and that precision.
    static HALF_LOG_TWO_PI: RefCell<Option<(usize, Real)>> = const { RefCell::new(None) };
}

/// `B_2k/(2*k*(2*k - 1))` (`k >= 1`), a coefficient of the Stirling series of
/// `log(gamma(w))`, to `wp` bits, and the binary logarithm of its size.
fn stirling_coefficient(k: usize, wp: usize) -> (Real, f64) {
    STIRLING.with(|cell| {
        let mut table = cell.borrow_mut();
        if table.0 != wp {
            *table = (wp, Vec::new());
        }
        while table.1.len() < k {
            let j: usize = table.1.len() + 1;
            let b: Rat = bernoulli(2 * j);
            let size: f64 = log2_abs(&b) - ((2 * j * (2 * j - 1)) as f64).log2();
            let scale: Rat = Rat::from(Int::from(2 * j)) * Rat::from(Int::from(2 * j - 1));
            table.1.push((real_rat(&(b / scale), wp), size));
        }
        table.1[k - 1].clone()
    })
}

/// The Bernoulli number `B_m` (`B_1 = -1/2`), from a table which is doubled
/// when it is too short.
pub(crate) fn bernoulli(m: usize) -> Rat {
    if m > 1 && m % 2 == 1 {
        return Rat::ZERO;
    }
    if let Some(found) = BERNOULLI.with(|cell| cell.borrow().get(m).cloned()) {
        return found;
    }
    let table: Vec<Rat> = crate::functions::combinatorial::exact::bernoulli_table((2 * m).max(64));
    let found: Rat = table[m].clone();
    BERNOULLI.with(|cell| *cell.borrow_mut() = table);
    found
}

fn log2_abs(r: &Rat) -> f64 {
    bits(&numer(r)) as f64 - bits(&denom(r)) as f64
}

fn to_f64(x: &Real) -> f64 {
    x.to_f64().value()
}

/// Whether `z` is a pole of gamma (a nonpositive integer).
pub(crate) fn is_pole(z: &Complex) -> bool {
    let (re, im) = parts(z);
    im == Real::ZERO && re <= Real::ZERO && re.clone() == re.floor()
}

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

/// `gamma(z)` to `prec` bits, `None` at a pole and beyond the exponents of
/// the floats (mpmath's are unbounded).
pub fn gamma(z: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 40;
    let (re, im) = parts(z);
    let real_argument: bool = im == Real::ZERO;
    let z: Complex = complex(re.with_precision(wp).value(), im.with_precision(wp).value());
    let factors: GammaFactors = gamma_factors(&z, wp)?;
    let value: Complex = factors.log.exp();
    if is_infinite_complex(&value) {
        // beyond the exponents of the floats (a node of a quadrature far out): dashu panics on arithmetic with
        // an infinity
        return None;
    }
    let value: Complex = &(&value * &factors.numerator) / &factors.denominator;
    if is_infinite_complex(&value) {
        return None;
    }
    let (vr, vi) = parts(&value);
    let vr: Real = vr.with_precision(prec).value();
    let vi: Real = if real_argument {
        real_int(&Int::ZERO, prec)
    } else {
        vi.with_precision(prec).value()
    };
    Some(complex(vr, vi))
}

fn is_infinite_complex(e: &Complex) -> bool {
    let (er, ei) = parts(e);
    er.repr().is_infinite() || ei.repr().is_infinite()
}

/// A value of the gamma function, `exp(log)*numerator/denominator`: a product
/// of several (the integrand of a Mellin-Barnes integral) takes the exponential
/// of the sum of the logarithms, once.
pub(crate) struct GammaFactors {
    pub(crate) log: Complex,
    pub(crate) numerator: Complex,
    pub(crate) denominator: Complex,
}

/// The factors of `gamma(z)` for a `z` at `wp` bits, `None` at a pole and
/// where `sin(pi*z)` is beyond the exponents of the floats.
pub(crate) fn gamma_factors(z: &Complex, wp: usize) -> Option<GammaFactors> {
    if is_pole(z) {
        return None;
    }
    let one: Complex = c_int(1, wp);
    if parts(z).0 >= real_rat(&rat(1, 2), wp) {
        let (log, product) = gamma_shifted(z, wp);
        return Some(GammaFactors {
            log,
            numerator: one,
            denominator: product,
        });
    }
    // gamma(z) = pi / (sin(pi*z) * gamma(1 - z))
    let pi: Complex = complex_real(Real::pi(wp), wp);
    let pz: Complex = &pi * z;
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let a: Complex = (&i * &pz).exp();
    if is_infinite_complex(&a) || is_zero_complex(&a) {
        // far from the real axis: dashu panics on arithmetic with an infinity
        return None;
    }
    let b: Complex = &one / &a;
    if is_infinite_complex(&b) {
        return None;
    }
    let sin: Complex = &(&a - &b) / &(&c_int(2, wp) * &i);
    if is_zero_complex(&sin) {
        return None;
    }
    let (log, product) = gamma_shifted(&(&one - z), wp);
    Some(GammaFactors {
        log: -&log,
        numerator: &pi * &product,
        denominator: sin,
    })
}

/// `(L, P)` with `gamma(z) = exp(L)/P` for a real part at least 1/2: the
/// Stirling series at `w = z + N` and the recurrence back. Far from the real
/// axis the modulus of `w` is large without a shift: there, the remainder is
/// at most `2**k` times the term `k` (DLMF 5.11.10-11: `sec(arg(w)/2)**(2*k)`,
/// `abs(arg(w)) <= pi/2`), and the modulus asked for is larger by half.
fn gamma_shifted(z: &Complex, wp: usize) -> (Complex, Complex) {
    let threshold: f64 = (wp as f64) * 0.2 + 10.0;
    let far: f64 = (wp as f64) * 0.3 + 10.0;
    let (re, im) = parts(z);
    let (re, im): (f64, f64) = (to_f64(&re), to_f64(&im));
    let aside: f64 = (far * far - im * im).max(0.0).sqrt();
    let turned: bool = aside < threshold;
    let shift: i64 = (aside.min(threshold) - re).ceil().max(0.0) as i64;
    let bits: usize = wp + 20;
    let mut factor: Mantissas = Mantissas::of(z, bits);
    let mut product: Mantissas = Mantissas::one();
    for _ in 0..shift {
        product = product.times(&factor, bits);
        factor.add_one();
    }
    let w: Complex = z + &c_int(shift, wp);
    let half: Complex = complex_real(real_rat(&rat(1, 2), wp), wp);
    let mut total: Complex = &(&(&w - &half) * &log_of_large(&w, wp)) - &w;
    total = &total + &complex_real(half_log_two_pi(wp), wp);
    let modulus: f64 = modulus(&w);
    let inverse: Mantissas = Mantissas::of(&(&c_int(1, wp) / &w), bits);
    let inverse2: Mantissas = inverse.times(&inverse, bits);
    let mut power: Mantissas = inverse;
    // (the sum of the series in units of 2**(-bits))
    let (mut re, mut im): (Int, Int) = (Int::ZERO, Int::ZERO);
    for k in 1..4 * wp {
        let (coefficient, size) = stirling_coefficient(k, wp);
        let (mantissa, exponent) = (coefficient.repr().significand(), coefficient.repr().exponent());
        let shift: isize = power.exponent + exponent + bits as isize;
        re += shifted(&power.re * mantissa, shift);
        im += shifted(&power.im * mantissa, shift);
        let slack: f64 = if turned { k as f64 } else { 0.0 };
        if size - (2 * k - 1) as f64 * modulus.log2() + slack < -(wp as f64) {
            break;
        }
        power = power.times(&inverse2, bits);
    }
    let series: Mantissas = Mantissas {
        re,
        im,
        exponent: -(bits as isize),
    };
    (&total + &series.value(wp), product.value(wp))
}

/// `log(w)` of a `w` away from 0 and 1, to `wp` bits: with `L` the value of the
/// hardware floats, `L + log(1 + d)` for `1 + d = w*exp(-L)`, `d` below
/// `2**(-40)`, by a few terms of its series (the logarithm of the floats took
/// two thirds of the time of a gamma function).
fn log_of_large(w: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(w);
    let (x, y): (f64, f64) = (to_f64(&re), to_f64(&im));
    let size: f64 = x.hypot(y);
    if !size.is_finite() || size < 2.0 {
        return w.ln();
    }
    let work: usize = wp + 10;
    let (Ok(a), Ok(b)) = (Real::try_from(size.ln()), Real::try_from(y.atan2(x))) else {
        return w.ln();
    };
    let first: Complex = complex(a.with_precision(work).value(), b.with_precision(work).value());
    let w: Complex = complex(re.with_precision(work).value(), im.with_precision(work).value());
    let d: Complex = &(&w * &(-&first).exp()) - &c_int(1, work);
    let mut total: Complex = first;
    let mut power: Complex = d.clone();
    for k in 1..=work / 40 + 1 {
        let scale: Real = real_rat(&rat(if k % 2 == 1 { 1 } else { -1 }, k as i64), work);
        let (pr, pi) = parts(&power);
        total = &total + &complex(pr * &scale, pi * &scale);
        power = &power * &d;
    }
    let (tr, ti) = parts(&total);
    complex(tr.with_precision(wp).value(), ti.with_precision(wp).value())
}

/// `n*2**shift`, rounded down.
fn shifted(n: Int, shift: isize) -> Int {
    if shift >= 0 {
        n << shift as usize
    } else {
        n >> shift.unsigned_abs()
    }
}

/// The complex number `(re + I*im)*2**exponent`: integers with one exponent,
/// for the loops of [`gamma_shifted`], where the floats spent most of the time
/// on their rounding.
struct Mantissas {
    re: Int,
    im: Int,
    exponent: isize,
}

impl Mantissas {
    fn one() -> Mantissas {
        Mantissas {
            re: Int::ONE,
            im: Int::ZERO,
            exponent: 0,
        }
    }

    /// `z` to `size` bits of the larger of its parts.
    fn of(z: &Complex, size: usize) -> Mantissas {
        let (re, im) = parts(z);
        let top = |x: &Real| -> Option<isize> {
            let mantissa: &Int = x.repr().significand();
            (*mantissa != Int::ZERO).then(|| x.repr().exponent() + bits(mantissa) as isize)
        };
        let Some(largest) = top(&re).into_iter().chain(top(&im)).max() else {
            return Mantissas {
                re: Int::ZERO,
                im: Int::ZERO,
                exponent: 0,
            };
        };
        let exponent: isize = largest - size as isize;
        let part = |x: &Real| shifted(x.repr().significand().clone(), x.repr().exponent() - exponent);
        Mantissas {
            re: part(&re),
            im: part(&im),
            exponent,
        }
    }

    /// The product, cut to `size` bits.
    fn times(&self, other: &Mantissas, size: usize) -> Mantissas {
        let re: Int = &self.re * &other.re - &self.im * &other.im;
        let im: Int = &self.re * &other.im + &self.im * &other.re;
        let excess: isize = (bits(&re).max(bits(&im)) as isize - size as isize).max(0);
        Mantissas {
            re: shifted(re, -excess),
            im: shifted(im, -excess),
            exponent: self.exponent + other.exponent + excess,
        }
    }

    /// Adds 1 (to a number below `2**size`, whose exponent is not positive).
    fn add_one(&mut self) {
        self.re += shifted(Int::ONE, -self.exponent);
    }

    fn value(&self, prec: usize) -> Complex {
        let part = |n: &Int| Real::from_parts(n.clone(), self.exponent).with_precision(prec).value();
        complex(part(&self.re), part(&self.im))
    }
}

/// `log(2*pi)/2` to `wp` bits, kept for the last precision asked for.
fn half_log_two_pi(wp: usize) -> Real {
    HALF_LOG_TWO_PI.with(|cell| {
        let mut kept = cell.borrow_mut();
        if let Some((at, value)) = kept.as_ref() {
            if *at == wp {
                return value.clone();
            }
        }
        let two_pi: Real = Real::pi(wp) * real_int(&Int::from(2u8), wp);
        let value: Real = two_pi.ln() * real_rat(&rat(1, 2), wp);
        *kept = Some((wp, value.clone()));
        value
    })
}

fn shift_for(z: &Complex, wp: usize) -> i64 {
    let threshold: f64 = (wp as f64) * 0.2 + 10.0;
    let (re, _) = parts(z);
    (threshold - to_f64(&re)).ceil().max(0.0) as i64
}

fn modulus(w: &Complex) -> f64 {
    let (wr, wi) = parts(w);
    (to_f64(&wr).powi(2) + to_f64(&wi).powi(2)).sqrt()
}

fn finish(value: &Complex, prec: usize, real: bool) -> Complex {
    let (vr, vi) = parts(value);
    let vi: Real = if real {
        real_int(&Int::ZERO, prec)
    } else {
        vi.with_precision(prec).value()
    };
    complex(vr.with_precision(prec).value(), vi)
}

/// `loggamma(z)` (mpmath's: the branch continuous from the positive real
/// axis, `loggamma(z + 1) = loggamma(z) + log(z)`) to `prec` bits, `None`
/// at a pole.
pub fn loggamma(z: &Complex, prec: usize) -> Option<Complex> {
    if is_pole(z) {
        return None;
    }
    let wp: usize = prec + 40;
    let (re, im) = parts(z);
    let positive_real: bool = im == Real::ZERO && re > Real::ZERO;
    let mut w: Complex = complex(re.with_precision(wp).value(), im.with_precision(wp).value());
    let mut logs: Complex = c_int(0, wp);
    for _ in 0..shift_for(&w, wp) {
        logs = &logs + &w.ln();
        w = &w + &c_int(1, wp);
    }
    let half: Complex = complex_real(real_rat(&rat(1, 2), wp), wp);
    let two_pi: Real = Real::pi(wp) * real_int(&Int::from(2u8), wp);
    let mut total: Complex = &(&(&w - &half) * &w.ln()) - &w;
    total = &total + &complex_real(two_pi.ln() * real_rat(&rat(1, 2), wp), wp);
    let size_w: f64 = modulus(&w);
    let w2: Complex = &w * &w;
    let mut power: Complex = w.clone();
    for k in 1..4 * wp {
        let b: Rat = bernoulli(2 * k);
        let scale: Rat = Rat::from(Int::from(2 * k)) * Rat::from(Int::from(2 * k - 1));
        let size: f64 = log2_abs(&b) - ((2 * k * (2 * k - 1)) as f64).log2() - (2 * k - 1) as f64 * size_w.log2();
        total = &total + &(&complex_real(real_rat(&(b / scale), wp), wp) / &power);
        if size < -(wp as f64) {
            break;
        }
        power = &power * &w2;
    }
    Some(finish(&(&total - &logs), prec, positive_real))
}

fn factorial_f(n: u64) -> Int {
    let mut r: Int = Int::ONE;
    for i in 2..=n {
        r *= Int::from(i);
    }
    r
}

/// `polygamma(m, z)` for an integer `m >= 0` to `prec` bits, `None` at a
/// pole: the asymptotic series at `w = z + N` and the recurrence
/// `polygamma(m, z + 1) = polygamma(m, z) + (-1)**m*m!/z**(m + 1)`.
pub fn polygamma(m: u64, z: &Complex, prec: usize) -> Option<Complex> {
    if is_pole(z) {
        return None;
    }
    let wp: usize = prec + 40 + 2 * m as usize;
    let (re, im) = parts(z);
    let real: bool = im == Real::ZERO;
    let z: Complex = complex(re.with_precision(wp).value(), im.with_precision(wp).value());
    let mut w: Complex = z.clone();
    let mut correction: Complex = c_int(0, wp);
    let shift: i64 = shift_for(&w, wp) + m as i64;
    for _ in 0..shift {
        correction = &correction + &(&c_int(1, wp) / &w.powi(Int::from(m + 1)));
        w = &w + &c_int(1, wp);
    }
    let mfact: Int = factorial_f(m);
    let size_w: f64 = modulus(&w);
    let total: Complex = if m == 0 {
        // log(w) - 1/(2w) - sum B_2k/(2k w**2k)
        let mut t: Complex = &w.ln() - &(&c_int(1, wp) / &(&c_int(2, wp) * &w));
        let w2: Complex = &w * &w;
        let mut power: Complex = w2.clone();
        for k in 1..4 * wp {
            let b: Rat = bernoulli(2 * k);
            let size: f64 = log2_abs(&b) - ((2 * k) as f64).log2() - (2 * k) as f64 * size_w.log2();
            let c: Rat = b / Rat::from(Int::from(2 * k));
            t = &t - &(&complex_real(real_rat(&c, wp), wp) / &power);
            if size < -(wp as f64) {
                break;
            }
            power = &power * &w2;
        }
        t
    } else {
        // (-1)**(m + 1) * [(m - 1)!/w**m + m!/(2 w**(m + 1)) + sum B_2k (2k + m - 1)!/((2k)! w**(2k + m))]
        let mut t: Complex = &complex_real(real_int(&factorial_f(m - 1), wp), wp) / &w.powi(Int::from(m));
        t = &t + &(&complex_real(real_int(&mfact, wp), wp) / &(&c_int(2, wp) * &w.powi(Int::from(m + 1))));
        let w2: Complex = &w * &w;
        let mut power: Complex = w.powi(Int::from(m + 2));
        for k in 1..4 * wp as u64 {
            let b: Rat = bernoulli(2 * k as usize);
            let c: Rat = b * Rat::from(factorial_f(2 * k + m - 1)) / Rat::from(factorial_f(2 * k));
            let size: f64 = log2_abs(&c) - (2 * k + m) as f64 * size_w.log2();
            t = &t + &(&complex_real(real_rat(&c, wp), wp) / &power);
            if size < -(wp as f64) {
                break;
            }
            power = &power * &w2;
        }
        if m % 2 == 0 {
            -t
        } else {
            t
        }
    };
    // polygamma(m, z) = polygamma(m, w) - (-1)**m m! sum 1/(z + j)**(m + 1)
    let factor: Complex = complex_real(real_int(&mfact, wp), wp);
    let back: Complex = &factor * &correction;
    let value: Complex = if m % 2 == 0 { &total - &back } else { &total + &back };
    Some(finish(&value, prec, real))
}

fn c_pow(base: &Complex, s: &Complex) -> Complex {
    (s * &base.ln()).exp()
}

/// `zeta(s)` for `re(s) < 0` by the functional equation `2*(2*pi)**(s -
/// 1)*sin(pi*s/2)*gamma(1 - s)*zeta(1 - s)`: the terms of the
/// Euler-Maclaurin sum cancel there (`zeta(-30.7)` had no correct digit).
fn zeta_reflected(s: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 40 + modulus(s).log2().max(0.0) as usize;
    let s: Complex = raise_to(s, wp);
    let (sr, si) = parts(&s);
    let real: bool = si == Real::ZERO;
    let two: Complex = c_int(2, wp);
    let half: Complex = &s / &two;
    if real && parts(&half).0 == parts(&half).0.floor() {
        return Some(complex(real_int(&Int::ZERO, prec), real_int(&Int::ZERO, prec)));
    }
    let size: f64 = -to_f64(&sr);
    if real && size < 400.0 && sr.clone() == sr.floor() {
        // zeta(-n) = -B_(n + 1)/(n + 1)
        let next: usize = size as usize + 1;
        let value: Rat = -bernoulli(next) / Rat::from(Int::from(next));
        return Some(finish(&complex_real(real_rat(&value, wp), wp), prec, true));
    }
    let pi: Complex = complex_real(Real::pi(wp), wp);
    let one: Complex = c_int(1, wp);
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    // (the angle from the nearest even integer: the sine of a small one keeps its digits)
    let turns: Real = (&sr / real_int(&Int::from(2), wp) + real_rat(&rat(1, 2), wp)).floor();
    let odd: bool = {
        let halved: Real = &turns / real_int(&Int::from(2), wp);
        halved.clone() != halved.floor()
    };
    let angle: Complex = &(&half - &complex_real(turns, wp)) * &pi;
    let forward: Complex = (&i * &angle).exp();
    let mut sine: Complex = &(&forward - &(&one / &forward)) / &(&i * &two);
    if odd {
        sine = -sine;
    }
    let mirrored: Complex = &one - &s;
    let scale: Complex = &two * &(&(&s - &one) * &(&two * &pi).ln()).exp();
    let value: Complex = &(&scale * &sine) * &(&gamma(&mirrored, wp)? * &hurwitz_zeta(&mirrored, &one, wp)?);
    Some(finish(&value, prec, real))
}

/// The Hurwitz zeta `zeta(s, a)` to `prec` bits (the Riemann zeta for
/// `a = 1`) by Euler-Maclaurin summation; `None` at `s = 1` and at a
/// nonpositive integer `a`.
pub fn hurwitz_zeta(s: &Complex, a: &Complex, prec: usize) -> Option<Complex> {
    let (sr, si) = parts(s);
    if si == Real::ZERO && sr == real_int(&Int::ONE, prec) {
        return None;
    }
    if is_pole(a) {
        return hurwitz_at_nonpositive_integer(s, a, prec);
    }
    let (ar, ai) = parts(a);
    if ai == Real::ZERO && ar == real_int(&Int::ONE, prec) && to_f64(&sr) < -2.0 {
        return zeta_reflected(s, prec);
    }
    let real: bool = si == Real::ZERO && ai == Real::ZERO && ar > Real::ZERO;
    let s_size: f64 = (to_f64(&sr).powi(2) + to_f64(&si).powi(2)).sqrt();
    let mut wp: usize = prec + 40 + (s_size.log2().max(0.0) as usize) * 4;
    if to_f64(&sr) < 0.0 {
        // (the terms (a + n)**(-s) are far larger than the value)
        let last: f64 = wp as f64 + s_size + modulus(a) + 10.0;
        wp += (-to_f64(&sr) * last.log2()) as usize;
    }
    let s: Complex = complex(sr.clone().with_precision(wp).value(), si.with_precision(wp).value());
    let a: Complex = complex(
        ar.clone().with_precision(wp).value(),
        ai.clone().with_precision(wp).value(),
    );
    let n: i64 = (wp as f64 * 0.25 + s_size + 10.0 - to_f64(&ar).min(0.0)).ceil() as i64;
    let minus_s: Complex = -&s;
    let mut total: Complex = c_int(0, wp);
    if ai == Real::ZERO && ar >= real_int(&Int::ONE, wp) && to_f64(&sr) > 10.0 {
        // (a large s: the sum itself, whose terms are soon nothing beside the first one)
        let enough: f64 = to_f64(&ar) * ((wp as f64 + 4.0) / (to_f64(&sr) - 1.0)).exp2() + 2.0;
        if enough < n as f64 {
            for k in 0..enough.ceil() as i64 {
                total = &total + &c_pow(&(&a + &c_int(k, wp)), &minus_s);
            }
            return Some(finish(&total, prec, real));
        }
    }
    for k in 0..n {
        total = &total + &c_pow(&(&a + &c_int(k, wp)), &minus_s);
    }
    let an: Complex = &a + &c_int(n, wp);
    let one: Complex = c_int(1, wp);
    total = &total + &(&c_pow(&an, &(&one - &s)) / &(&s - &one));
    let an_minus_s: Complex = c_pow(&an, &minus_s);
    total = &total + &(&an_minus_s * &complex_real(real_rat(&rat(1, 2), wp), wp));
    // sum_j B_2j/(2j)! * s(s+1)...(s+2j-2) * an**(-s-2j+1)
    let an_size: f64 = modulus(&an);
    let mut rising: Complex = s.clone();
    let mut power: Complex = &an_minus_s / &an;
    let inverse_square: Complex = &one / &(&an * &an);
    let mut factorial: Int = Int::from(2u8);
    let mut magnitude: f64 = s_size.max(1.0).log2();
    for j in 1..4 * wp {
        let b: Rat = bernoulli(2 * j);
        let coefficient: Rat = b / Rat::from(factorial.clone());
        let term: Complex = &(&complex_real(real_rat(&coefficient, wp), wp) * &rising) * &power;
        total = &total + &term;
        let size: f64 = log2_abs(&coefficient) + magnitude - (2 * j) as f64 * an_size.log2();
        if size < -(wp as f64) {
            break;
        }
        // the next rising factorial s(s+1)...(s+2j)
        let next1: Complex = &s + &c_int(2 * j as i64 - 1, wp);
        let next2: Complex = &s + &c_int(2 * j as i64, wp);
        magnitude += modulus(&next1).max(1.0).log2() + modulus(&next2).max(1.0).log2();
        rising = &(&rising * &next1) * &next2;
        power = &power * &inverse_square;
        factorial = factorial * Int::from(2 * j + 1) * Int::from(2 * j + 2);
    }
    Some(finish(&total, prec, real))
}

/// `polylog(s, z)` by its series `sum z**k/k**s` for `|z| < 3/4`; `None`
/// elsewhere (the other formulas are in [`super::lerch_numeric`]).
pub fn polylog_series(s: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let size: f64 = modulus(z);
    let (sr, si) = parts(s);
    if si == Real::ZERO && sr == real_int(&Int::from(1), prec + 40) {
        // polylog(1, z) = -log(1 - z) on the whole plane, as in mpmath; 1 - z with the digits of a small z (the
        // logarithm of the rounded 1 - z: polylog(1, 10**-20) was 9.99999322e-21 in Python, sympy/sympy#32168 EC15)
        let tiny: f64 = -crate::integrals::quadrature::log2_size(&parts(z));
        let wp: usize = prec
            + 40
            + if tiny.is_finite() {
                2 * tiny.max(0.0) as usize
            } else {
                0
            };
        let (zr, zi) = parts(z);
        let real: bool = zi == Real::ZERO;
        let w: Complex = &c_int(1, wp) - &complex(zr.with_precision(wp).value(), zi.with_precision(wp).value());
        let (wr, wi) = parts(&w);
        if wr == Real::ZERO && wi == Real::ZERO {
            return None;
        }
        return Some(finish(&(-&w.ln()), prec, real && wr > Real::ZERO));
    }
    if size >= 0.75 {
        return None;
    }
    let (sr, si) = parts(s);
    let (zr, zi) = parts(z);
    let real: bool = si == Real::ZERO && zi == Real::ZERO;
    let wp: usize = prec + 40;
    if size == 0.0 {
        return Some(complex(real_int(&Int::ZERO, prec), real_int(&Int::ZERO, prec)));
    }
    let re_s: f64 = to_f64(&sr);
    // the order when it is a small integer
    let order: Option<i64> = if si == Real::ZERO && re_s.fract() == 0.0 && re_s.abs() <= 64.0 {
        Some(re_s as i64).filter(|order| sr == real_int(&Int::from(*order), wp))
    } else {
        None
    };
    let s: Complex = complex(sr.with_precision(wp).value(), si.with_precision(wp).value());
    let z: Complex = complex(zr.with_precision(wp).value(), zi.with_precision(wp).value());
    let minus_s: Complex = -&s;
    let mut total: Complex = c_int(0, wp);
    let mut power: Complex = z.clone();
    for k in 1..(100 * wp as i64) {
        let term: Complex = match order {
            // (k**s exactly, as mpmath: the complex power by a logarithm and an exponential for each term took
            // seconds for the limits of log(2)*log(t) - log(3)*log(t + 1) - polylog(2, t/2) + polylog(2, (t + 1)/3))
            Some(order) => {
                let weight: Real = real_int(&Int::from(k).pow(order.unsigned_abs() as usize), wp);
                let (re, im) = parts(&power);
                if order >= 0 {
                    complex(re / &weight, im / &weight)
                } else {
                    complex(re * &weight, im * &weight)
                }
            }
            None => &power * &c_pow(&c_int(k, wp), &minus_s),
        };
        total = &total + &term;
        let estimate: f64 = k as f64 * size.log2() - re_s * (k as f64).log2();
        if estimate < -((wp + 10) as f64) && k > 2 {
            break;
        }
        power = &power * &z;
    }
    Some(finish(&total, prec, real))
}

/// `zeta(s, -m)` for an integer `m >= 0` (`_mp_hurwitz`): the terms
/// `(-j)**(-s)` on the principal branch, and the term of `0`: zero for
/// `re(-s) > 0` (the limit from the right in `a`), one for `re(-s) = 0`, a
/// pole otherwise.
fn hurwitz_at_nonpositive_integer(s: &Complex, a: &Complex, prec: usize) -> Option<Complex> {
    let (sr, si) = parts(s);
    if sr > Real::ZERO {
        return None;
    }
    let wp: usize = prec + 40;
    let m: i64 = (-parts(a).0).to_int().value().try_into().ok()?;
    if m > 0 && sr == Real::ZERO && si != Real::ZERO {
        // mpmath's fast sum for an imaginary s takes the log of a negative
        // integer there (ComplexResult): no value
        return None;
    }
    let s_wp: Complex = complex(sr.clone().with_precision(wp).value(), si.with_precision(wp).value());
    let minus_s: Complex = -&s_wp;
    let mut total: Complex = hurwitz_zeta(&s_wp, &c_int(1, wp), wp)?;
    if sr == Real::ZERO {
        total = &total + &c_int(1, wp);
    }
    for j in 1..=m {
        total = &total + &c_pow(&c_int(-j, wp), &minus_s);
    }
    Some(finish(&total, prec, false))
}

fn raise_to(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    complex(re.with_precision(wp).value(), im.with_precision(wp).value())
}

fn is_zero_complex(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re == Real::ZERO && im == Real::ZERO
}

/// `sum_k x**k/(a(a+1)...(a+k))`, the series of the lower incomplete
/// gamma.
fn lower_series(a: &Complex, x: &Complex, wp: usize) -> Complex {
    let mut term: Complex = &c_int(1, wp) / a;
    let mut total: Complex = term.clone();
    let mut k: i64 = 1;
    loop {
        term = &(&term * x) / &(a + &c_int(k, wp));
        total = &total + &term;
        let size: f64 = modulus(&term);
        if size == 0.0 || (k > 2 && size.log2() < -((wp + 10) as f64) && modulus(x) < k as f64) || k > 400_000 {
            break;
        }
        k += 1;
    }
    total
}

/// `sum((a - 1)(a - 2)...(a - k)/x**k)`, the asymptotic series of
/// `uppergamma(a, x)*exp(x)*x**(1 - a)` at a large `x`; `None` where its
/// terms grow before they are below `2**(-wp)`.
pub(super) fn upper_tail(a: &Complex, x: &Complex, wp: usize) -> Option<Complex> {
    if modulus(x) * 1.443 < wp as f64 {
        // (the smallest term is about exp(-|x|))
        return None;
    }
    let mut term: Complex = c_int(1, wp);
    let mut total: Complex = c_int(1, wp);
    let mut previous: f64 = 0.0;
    for k in 1..400_000i64 {
        term = &(&term * &(a - &c_int(k, wp))) / x;
        // (the logarithm: the terms are below the range of the f64)
        let size: f64 = crate::integrals::quadrature::log2_size(&parts(&term));
        if size < -((wp + 5) as f64) {
            return Some(&total + &term);
        }
        if size > previous {
            return None;
        }
        total = &total + &term;
        previous = size;
    }
    None
}

/// The largest exponent of `e` in a value: dashu's exponents are machine
/// words, mpmath's are unbounded.
pub(crate) const LARGEST_EXPONENT: f64 = 1e15;

/// `uppergamma(a, x) = x**(a - 1)*exp(-x)*(1 + (a - 1)/x + ...)` of a large
/// `x` with `re(x) >= 0` (the bug: no value beyond 2000, three seconds at
/// 1500).
fn upper_gamma_large(a: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    let (re, _) = parts(x);
    if re < Real::ZERO || re.to_f64().value() > LARGEST_EXPONENT {
        return None;
    }
    let wp: usize = prec + 40 + (modulus(a) + 2.0).log2() as usize + modulus(x).log2().max(0.0) as usize;
    let (a, x) = (raise_to(a, wp), raise_to(x, wp));
    let tail: Complex = upper_tail(&a, &x, wp)?;
    let scale: Complex = (&(&(&a - &c_int(1, wp)) * &x.ln()) - &x).exp();
    Some(&scale * &tail)
}

/// mpmath's `gammainc(a, 0, x)`, the lower incomplete gamma; `None` at a
/// pole of `gamma(a)`.
pub fn lower_gamma(a: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    if is_zero_complex(x) {
        return Some(complex(real_int(&Int::ZERO, prec), real_int(&Int::ZERO, prec)));
    }
    if is_pole(a) {
        return None;
    }
    let real: bool = parts(a).1 == Real::ZERO && parts(x).1 == Real::ZERO && parts(x).0 > Real::ZERO;
    if let Some(upper) = upper_gamma_large(a, x, prec) {
        let wp: usize = prec + 40;
        return Some(finish(&(&gamma(&raise_to(a, wp), wp)? - &upper), prec, real));
    }
    if modulus(x) > 2000.0 {
        return None;
    }
    let wp: usize = prec + 40 + (modulus(x) * 1.443) as usize;
    let (a, x) = (raise_to(a, wp), raise_to(x, wp));
    let power: Complex = (&a * &x.ln()).exp();
    let value: Complex = &(&power * &(-&x).exp()) * &lower_series(&a, &x, wp);
    Some(finish(&value, prec, real))
}

/// mpmath's `gammainc(a, x)`, the upper incomplete gamma: `gamma(a)` minus
/// the lower one, and at a pole `a = -N` of gamma the form
/// `(-1)**N/N!*(E1(x) - exp(-x)*sum_{k<N} (-1)**k*k!/x**(k+1))`.
pub fn upper_gamma(a: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    let (ar, ai) = parts(a);
    if is_zero_complex(x) {
        if ar > Real::ZERO {
            return gamma(a, prec);
        }
        return None;
    }
    let real: bool = ai == Real::ZERO && parts(x).1 == Real::ZERO && parts(x).0 > Real::ZERO;
    if let Some(value) = upper_gamma_large(a, x, prec) {
        return Some(finish(&value, prec, real));
    }
    if modulus(x) > 2000.0 {
        return None;
    }
    let wp: usize = prec + 40 + (modulus(x) * 1.443) as usize * 2;
    let (aa, xx) = (raise_to(a, wp), raise_to(x, wp));
    let value: Complex = if is_pole(a) {
        let n: u64 = (-ar).to_int().value().try_into().ok()?;
        // E1(x) = -EulerGamma - log(x) - sum (-x)**k/(k*k!)
        let minus_x: Complex = -&xx;
        let mut term: Complex = c_int(1, wp);
        let mut series: Complex = c_int(0, wp);
        let mut k: i64 = 1;
        loop {
            term = &(&term * &minus_x) / &c_int(k, wp);
            let t: Complex = &term / &c_int(k, wp);
            series = &series + &t;
            let size: f64 = modulus(&t);
            if size == 0.0 || (k > 2 && size.log2() < -((wp + 10) as f64) && modulus(&xx) < k as f64) || k > 400_000 {
                break;
            }
            k += 1;
        }
        let g: Complex = complex_real(crate::core::evalf::euler_gamma(wp), wp);
        let e1: Complex = &(&(-&g) - &xx.ln()) - &series;
        let mut sum: Complex = c_int(0, wp);
        let mut factorial: Int = Int::ONE;
        let mut power: Complex = xx.clone();
        for k in 0..n {
            if k > 0 {
                factorial *= Int::from(k);
                power = &power * &xx;
            }
            let t: Complex = &complex_real(real_int(&factorial, wp), wp) / &power;
            sum = if k % 2 == 0 { &sum + &t } else { &sum - &t };
        }
        let mut nf: Int = Int::ONE;
        for k in 2..=n {
            nf *= Int::from(k);
        }
        let sign: i64 = if n % 2 == 1 { -1 } else { 1 };
        let inner: Complex = &e1 - &(&(-&xx).exp() * &sum);
        &inner * &complex_real(real_int(&Int::from(sign), wp) / real_int(&nf, wp), wp)
    } else {
        let lower: Complex = lower_gamma(&aa, &xx, wp)?;
        &gamma(&aa, wp)? - &lower
    };
    Some(finish(&value, prec, real))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far from the real axis `sin(pi*z)` is beyond the exponents of the
    /// floats: no value, where dashu panicked.
    #[test]
    fn no_gamma_beyond_the_exponents_of_the_floats() {
        let far = |sign: i64| complex(real_rat(&rat(1, 4), 100), real_int(&(Int::from(sign) << 70), 100));
        assert!(gamma(&far(1), 80).is_none());
        assert!(gamma(&far(-1), 80).is_none());
        assert!(gamma(&c_int(-3, 100), 80).is_none());
        assert!(gamma(&complex_real(real_rat(&rat(-1, 2), 100), 100), 80).is_some());
    }

    /// The logarithm of the Stirling series is that of the floats.
    #[test]
    fn the_logarithm_of_a_large_number() {
        for (re, im) in [(50, 0), (3, 70), (47, -2), (1, 100_000), (900, -900)] {
            for wp in [90, 170, 420] {
                let w: Complex = complex(real_rat(&rat(re, 3), wp), real_rat(&rat(im, 7), wp));
                let error: f64 = modulus(&(&log_of_large(&w, wp) - &w.ln()));
                assert!(error < 2f64.powi(6 - wp as i32), "{re} {im} {wp} {error}");
            }
        }
    }

    /// The values at two precisions agree, `gamma(z + 1) = z*gamma(z)`, and
    /// `gamma(1/2)**2 = pi`, on both sides of the reflection.
    #[test]
    fn gamma_is_right_to_its_precision() {
        let close = |a: &Complex, b: &Complex, bits: usize| {
            let (difference, size): (f64, f64) = (modulus(&(a - b)), modulus(b));
            difference <= size * 2f64.powi(-(bits as i32))
        };
        let at = |re: (i64, i64), im: (i64, i64), wp: usize| {
            complex(real_rat(&rat(re.0, re.1), wp), real_rat(&rat(im.0, im.1), wp))
        };
        for re in [(1, 3), (-7, 5), (5, 2), (-41, 4), (30, 7)] {
            for im in [(0, 1), (1, 9), (-13, 4), (37, 1), (-75, 1), (400, 1)] {
                let fine: Complex = gamma(&at(re, im, 400), 300).unwrap();
                for prec in [53, 120, 220] {
                    let value: Complex = gamma(&at(re, im, prec + 40), prec).unwrap();
                    assert!(close(&value, &fine, prec - 4), "{re:?} {im:?} {prec}");
                }
                let next: Complex = gamma(&at((re.0 + re.1, re.1), im, 400), 300).unwrap();
                assert!(close(&(&at(re, im, 400) * &fine), &next, 280), "{re:?} {im:?}");
            }
        }
        let half: Complex = gamma(&at((1, 2), (0, 1), 300), 200).unwrap();
        assert!(close(&(&half * &half), &complex_real(Real::pi(300), 300), 190));
    }
}
