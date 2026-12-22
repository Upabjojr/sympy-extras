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
    static BERNOULLI: RefCell<Vec<Rat>> = RefCell::new(vec![Rat::ONE]);
}

/// The Bernoulli number `B_m` (`B_1 = -1/2`).
pub(crate) fn bernoulli(m: usize) -> Rat {
    BERNOULLI.with(|cell| {
        let mut b = cell.borrow_mut();
        while b.len() <= m {
            let n: usize = b.len();
            // B_n = -1/(n + 1) * sum_{j < n} C(n + 1, j) B_j
            let mut total: Rat = Rat::ZERO;
            let mut c: Int = Int::ONE;
            for (j, bj) in b.iter().enumerate() {
                total += Rat::from(c.clone()) * bj;
                c = c * Int::from(n + 1 - j) / Int::from(j + 1);
            }
            let value: Rat = -total / Rat::from(Int::from(n + 1));
            b.push(value);
        }
        b[m].clone()
    })
}

fn log2_abs(r: &Rat) -> f64 {
    bits(&numer(r)) as f64 - bits(&denom(r)) as f64
}

fn to_f64(x: &Real) -> f64 {
    x.to_f64().value()
}

/// Whether `z` is a pole of gamma (a nonpositive integer).
fn is_pole(z: &Complex) -> bool {
    let (re, im) = parts(z);
    im == Real::ZERO && re <= Real::ZERO && re.clone() == re.floor()
}

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

/// `gamma(z)` to `prec` bits, `None` at a pole.
pub fn gamma(z: &Complex, prec: usize) -> Option<Complex> {
    if is_pole(z) {
        return None;
    }
    let wp: usize = prec + 40;
    let (re, im) = parts(z);
    let real_argument: bool = im == Real::ZERO;
    let z: Complex = complex(re.clone().with_precision(wp).value(), im.with_precision(wp).value());
    let value: Complex = if re < real_rat(&rat(1, 2), wp) {
        // gamma(z) = pi / (sin(pi*z) * gamma(1 - z))
        let pi: Complex = complex_real(Real::pi(wp), wp);
        let one_minus: Complex = &c_int(1, wp) - &z;
        let g: Complex = gamma_shifted(&one_minus, wp)?;
        let pz: Complex = &pi * &z;
        let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
        let (a, b) = ((&i * &pz).exp(), (-(&i * &pz)).exp());
        let sin: Complex = &(&a - &b) / &(&c_int(2, wp) * &i);
        &pi / &(&sin * &g)
    } else {
        gamma_shifted(&z, wp)?
    };
    let (vr, vi) = parts(&value);
    let vr: Real = vr.with_precision(prec).value();
    let vi: Real = if real_argument {
        real_int(&Int::ZERO, prec)
    } else {
        vi.with_precision(prec).value()
    };
    Some(complex(vr, vi))
}

/// `gamma(z)` for a real part at least 1/2: the Stirling series at
/// `w = z + N` and the recurrence back.
fn gamma_shifted(z: &Complex, wp: usize) -> Option<Complex> {
    let threshold: f64 = (wp as f64) * 0.2 + 10.0;
    let (re, _) = parts(z);
    let shift: i64 = (threshold - to_f64(&re)).ceil().max(0.0) as i64;
    let mut w: Complex = z.clone();
    let mut product: Complex = c_int(1, wp);
    for _ in 0..shift {
        product = &product * &w;
        w = &w + &c_int(1, wp);
    }
    let half: Complex = complex_real(real_rat(&rat(1, 2), wp), wp);
    let two_pi: Real = Real::pi(wp) * real_int(&Int::from(2u8), wp);
    let log_w: Complex = w.ln();
    let mut total: Complex = &(&(&w - &half) * &log_w) - &w;
    total = &total + &complex_real(two_pi.ln() * real_rat(&rat(1, 2), wp), wp);
    let (wr, wi) = parts(&w);
    let modulus: f64 = (to_f64(&wr).powi(2) + to_f64(&wi).powi(2)).sqrt();
    let w2: Complex = &w * &w;
    let mut power: Complex = w.clone();
    for k in 1..4 * wp {
        let b: Rat = bernoulli(2 * k);
        let scale: Rat = Rat::from(Int::from(2 * k)) * Rat::from(Int::from(2 * k - 1));
        let size: f64 = log2_abs(&b) - ((2 * k * (2 * k - 1)) as f64).log2() - (2 * k - 1) as f64 * modulus.log2();
        let coefficient: Complex = complex_real(real_rat(&(b / scale), wp), wp);
        total = &total + &(&coefficient / &power);
        if size < -(wp as f64) {
            break;
        }
        power = &power * &w2;
    }
    let value: Complex = total.exp();
    let (vr, vi) = parts(&value);
    if vr.repr().is_infinite() || vi.repr().is_infinite() {
        // beyond the exponents of the floats (a node of a quadrature far out): dashu panics on arithmetic with
        // an infinity
        return None;
    }
    Some(&value / &product)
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

/// `-z`, with no negative zero as its imaginary part: the logarithm of a
/// negative number is that of the principal branch.
fn negated(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    let im: Real = if im == Real::ZERO {
        real_int(&Int::ZERO, wp)
    } else {
        -im
    };
    complex(-re, im)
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

/// `polylog(n, z)` of an integer `n` for `|z| >= 4/3` by the inversion formula
/// `-(-1)**n*polylog(n, 1/z) - (2*pi*I)**n/n!*B_n(1/2 + log(-z)/(2*pi*I))`.
fn polylog_inverted(n: i64, z: &Complex, wp: usize) -> Option<Complex> {
    let one: Complex = c_int(1, wp);
    let mirrored: Complex = polylog_series(&c_int(n, wp), &(&one / z), wp)?;
    let mirrored: Complex = if n % 2 == 0 { -mirrored } else { mirrored };
    if n < 0 {
        return Some(mirrored);
    }
    if n > 200 {
        return None;
    }
    let turn: Complex = complex(real_int(&Int::ZERO, wp), Real::pi(wp) * real_int(&Int::from(2), wp));
    let x: Complex = &complex_real(real_rat(&rat(1, 2), wp), wp) + &(&negated(z, wp).ln() / &turn);
    // B_n(x) = sum C(n, k)*B_k*x**(n - k), by Horner's rule
    let mut polynomial: Complex = c_int(0, wp);
    let mut binomial: Int = Int::ONE;
    let mut factor: Complex = one;
    for k in 0..=n {
        let c: Rat = bernoulli(k as usize) * Rat::from(binomial.clone());
        polynomial = &(&polynomial * &x) + &complex_real(real_rat(&c, wp), wp);
        binomial = binomial * Int::from(n - k) / Int::from(k + 1);
        if k > 0 {
            factor = &(&factor * &turn) / &c_int(k, wp);
        }
    }
    Some(&mirrored - &(&factor * &polynomial))
}

/// `polylog(s, z)` by the expansion in `L = log(z)`, `|L| < 2*pi`:
/// `gamma(1 - s)*(-L)**(s - 1) + sum zeta(s - k)*L**k/k!`, where for an
/// integer `s = m >= 1` the terms with a pole give
/// `L**(m - 1)/(m - 1)!*(harmonic(m - 1) - log(-L))`.
fn polylog_near_one(s: &Complex, z: &Complex, wp: usize) -> Option<Complex> {
    let one: Complex = c_int(1, wp);
    let l: Complex = z.ln();
    let ratio: f64 = modulus(&l) / 6.3;
    let (sr, si) = parts(s);
    if modulus(&l) == 0.0 {
        return if sr > real_int(&Int::ONE, wp) {
            hurwitz_zeta(s, &one, wp)
        } else {
            None
        };
    }
    if ratio > 0.8 || modulus(s) > 100.0 {
        return None;
    }
    let nearest: i64 = to_f64(&sr).round() as i64;
    let whole: bool = si == Real::ZERO && sr == real_int(&Int::from(nearest), wp);
    if !whole && modulus(&(s - &c_int(nearest, wp))) < 1e-3 {
        return None; // (two large terms cancel there)
    }
    let pole: Option<i64> = (whole && nearest >= 1).then_some(nearest - 1);
    let minus_l: Complex = negated(&l, wp);
    let mut total: Complex = match pole {
        Some(_) => c_int(0, wp),
        None => &gamma(&(&one - s), wp)? * &(&(s - &one) * &minus_l.ln()).exp(),
    };
    let mut power: Complex = one.clone();
    let mut harmonic: Rat = Rat::ZERO;
    for k in 0..(20 * wp as i64) {
        if k > 0 {
            power = &(&power * &l) / &c_int(k, wp);
        }
        let factor: Complex = if pole == Some(k) {
            &complex_real(real_rat(&harmonic, wp), wp) - &minus_l.ln()
        } else {
            hurwitz_zeta(&(s - &c_int(k, wp)), &one, wp)?
        };
        total = &total + &(&power * &factor);
        harmonic += rat(1, k + 1);
        let after: f64 = k as f64 - to_f64(&sr);
        if after > 4.0 && k as f64 * ratio.log2() + to_f64(&sr).abs() * (k as f64 + 2.0).log2() < -(wp as f64) {
            break;
        }
    }
    Some(total)
}

/// `polylog(s, z)` by its series `sum z**k/k**s` for `|z| < 3/4`, by the
/// expansions next to 1 and at infinity elsewhere; `None` for a large `z`
/// and an `s` which is no integer.
pub fn polylog_series(s: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let size: f64 = modulus(z);
    let (sr, si) = parts(s);
    if si == Real::ZERO && sr == real_int(&Int::from(1), prec + 40) {
        // polylog(1, z) = -log(1 - z) on the whole plane, as in mpmath
        let wp: usize = prec + 40;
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
        let wp: usize = prec + 60;
        let (s, z) = (raise_to(s, wp), raise_to(z, wp));
        let real: bool =
            parts(&s).1 == Real::ZERO && parts(&z).1 == Real::ZERO && parts(&z).0 <= real_int(&Int::ONE, wp);
        let n: i64 = to_f64(&sr).round() as i64;
        let whole: bool = si == Real::ZERO && sr == real_int(&Int::from(n), wp);
        let value: Complex = if whole && size >= 4.0 / 3.0 {
            polylog_inverted(n, &z, wp)?
        } else {
            polylog_near_one(&s, &z, wp)?
        };
        return Some(finish(&value, prec, real));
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

/// `zeta(s, -m)` for an integer `m >= 0` as mpmath extends the sum: the
/// terms `(-j)**(-s)` on the principal branch, and the term of `0`: zero
/// for `re(-s) > 0`, one for `re(-s) = 0`, a pole otherwise.
fn hurwitz_at_nonpositive_integer(s: &Complex, a: &Complex, prec: usize) -> Option<Complex> {
    let (sr, si) = parts(s);
    if sr > Real::ZERO {
        return None;
    }
    let wp: usize = prec + 40;
    let m: i64 = (-parts(a).0).to_int().value().try_into().ok()?;
    if m > 0 && si != Real::ZERO {
        // mpmath's fast sum for a complex s takes the log of a negative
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

/// mpmath's `gammainc(a, 0, x)`, the lower incomplete gamma; `None` at a
/// pole of `gamma(a)`.
pub fn lower_gamma(a: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    if is_zero_complex(x) {
        return Some(complex(real_int(&Int::ZERO, prec), real_int(&Int::ZERO, prec)));
    }
    if is_pole(a) || modulus(x) > 2000.0 {
        return None;
    }
    let real: bool = parts(a).1 == Real::ZERO && parts(x).1 == Real::ZERO && parts(x).0 > Real::ZERO;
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
    if modulus(x) > 2000.0 {
        return None;
    }
    let real: bool = ai == Real::ZERO && parts(x).1 == Real::ZERO && parts(x).0 > Real::ZERO;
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
