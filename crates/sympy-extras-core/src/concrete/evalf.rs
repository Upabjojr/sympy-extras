//! Port of `sympy_extras/concrete/_evalf.py` (SymPy's `evalf_sum`,
//! `hypsum`, `check_convergence` and `Sum.euler_maclaurin`): the value of
//! `Sum(f, (i, a, b))` in `numeric_value`. A hypergeometric term summed
//! to infinity in fixed point (geometric or faster convergence) or by
//! mpmath's Richardson extrapolation (`nsum`, polynomial convergence); a
//! short finite range term by term; the rest by Euler–Maclaurin summation
//! with the quadrature of the remaining integral, within the time limit of
//! the settings.
//!
//! Not in SymPy: the series of quotients of gamma functions less their
//! equivalents (the coefficients of a hypergeometric series at 1 less
//! `C/n`), by their expansions in powers of `1/n`
//! ([`gamma_quotient_sum`]); the other infinite series whose terms decrease
//! geometrically or faster, by their terms at the integers only
//! ([`direct_sum`]: Euler–Maclaurin's summation evaluates the summand between
//! the integers, where `(-1)**n` is not real and mpmath's `hermite(2*n, 1)`
//! does not converge).
//!
//! References: F. Johansson, mpmath: a Python library for
//! arbitrary-precision floating-point arithmetic, http://mpmath.org
//! (`nsum`); [DLMF] NIST Digital Library of Mathematical Functions, 5.11.8
//! (Stirling's series of `log(gamma(z + h))` with Bernoulli's polynomials),
//! 25.11 (the Hurwitz zeta function).

#![allow(clippy::mutable_key_type)]

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, numeric_value, parts, real_int, real_rat, Complex, Real};
use crate::core::expr::is;
use crate::error::PolyResult;
use crate::integrals::quadrature::log10_abs;
use crate::numbers::{Int, Rat};

/// The most terms of a finite sum added one by one (`_DIRECT_TERMS * prec`
/// or `_MOST_DIRECT`).
const DIRECT_TERMS: i64 = 2;
const MOST_DIRECT: i64 = 4000;
/// The most times a hypergeometric sum is summed again with more bits because
/// its terms cancel (one repetition is enough unless the sum is 0;
/// `_CANCELLATIONS`).
const CANCELLATIONS: usize = 6;
/// The bits by which the error counted for such a sum may exceed the last one
/// asked for ([`evalf_sum`] asks for ten more than it needs; `_GUARD`).
const GUARD: i64 = 8;
/// The most times the precision of Richardson's extrapolation in [`hypsum`] is
/// doubled for two values which agree (`_RICHARDSON_DOUBLINGS`).
const RICHARDSON_DOUBLINGS: usize = 6;

fn real(n: i64, p: usize) -> Real {
    real_int(&Int::from(n), p)
}

fn rint(n: &Int, p: usize) -> Real {
    real_int(n, p)
}

fn at(x: &Real, p: usize) -> Real {
    x.clone().with_precision(p).value()
}

fn is_zero_real(r: &Real) -> bool {
    r.repr().significand().is_zero()
}

fn abs_real(r: &Real) -> Real {
    if *r < Real::ZERO {
        -r.clone()
    } else {
        r.clone()
    }
}

fn two_pow_neg(k: usize, p: usize) -> Real {
    real(1, p) / rint(&(Int::ONE << k), p)
}

fn as_int(e: &Basic) -> Option<i64> {
    match e.head() {
        Head::Rational {
            integer_class: true, ..
        } => i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok(),
        _ => None,
    }
}

fn subs(e: &Basic, old: &Basic, new: &Basic) -> PolyResult<Basic> {
    crate::core::subs::subs(e, old, new)
}

fn plus(a: &Basic, n: i64) -> PolyResult<Basic> {
    crate::core::add::add(&[a.clone(), Basic::int(n)])
}

/// The coefficients of the polynomial `e` in `n`, highest degree first,
/// when they are integers (`_integer_coefficients`).
fn integer_coefficients(e: &Basic, n: &Basic) -> Option<Vec<Int>> {
    let p = crate::polys::polytools::Poly::new(e, std::slice::from_ref(n)).ok()?;
    let coeffs: Vec<Basic> = p.all_coeffs().ok()?;
    let mut out: Vec<Int> = Vec::new();
    for c in coeffs {
        if !matches!(
            c.head(),
            Head::Rational {
                integer_class: true,
                ..
            }
        ) {
            return None;
        }
        out.push(crate::numbers::numer(c.as_rational()?));
    }
    Some(out)
}

/// The degree in `n` of a polynomial with numerical coefficients (`_degree`).
fn degree(e: &Basic, n: &Basic) -> Option<i64> {
    let ex: Basic = crate::core::function::expand_default(e).ok()?;
    let mut d: i64 = -1;
    for t in crate::core::expr::terms_of(&ex) {
        let (c, k) = crate::solvers::solvers::as_coeff_exponent(&t, n).ok()?;
        let k: i64 = as_int(&k)?;
        if c.has(n) || !crate::core::assumptions::is_number(&c) || k < 0 {
            return None;
        }
        if is(&c, Predicate::zero) != Some(true) {
            d = d.max(k);
        }
    }
    if d >= 0 {
        Some(d)
    } else {
        None
    }
}

fn real_value(e: &Basic, prec: usize) -> Option<Real> {
    let (re, im) = parts(&numeric_value(e, prec)?);
    if !is_zero_real(&im) {
        return None;
    }
    Some(re)
}

/// The sum over `n >= 0` of a term whose ratio `num/den` converges like a
/// power of `1/n!`, term by term (`_factorial_rate_sum`).
fn factorial_rate_sum(expr: &Basic, num: &Basic, den: &Basic, n: &Basic, prec: usize) -> Option<Real> {
    let (p, q) = (degree(num, n)?, degree(den, n)?);
    if q <= p {
        return None;
    }
    let first: Basic = subs(expr, n, &Basic::zero()).ok()?;
    let mut work: usize = prec + 20;
    let mut total: Option<Real> = None;
    for _ in 0..CANCELLATIONS {
        let (value, lost) = factorial_rate_value(&first, num, den, n, work)?;
        total = Some(value);
        if lost <= work as i64 - prec as i64 - 10 {
            break;
        }
        // the terms cancel: summed again with the bits they lose
        work = prec + 20 + lost as usize;
    }
    total
}

/// The sum of [`factorial_rate_sum`] at `prec` bits and the number of leading
/// bits lost by the cancellation of its terms (`_factorial_rate_value`).
fn factorial_rate_value(first: &Basic, num: &Basic, den: &Basic, n: &Basic, prec: usize) -> Option<(Real, i64)> {
    use crate::core::evalf::exponent_of;
    let term: Real = real_value(first, prec)?;
    if is_zero_real(&term) {
        return None;
    }
    let mut total: Real = at(&term, prec);
    let mut current: Real = total.clone();
    let mut largest: Real = abs_real(&total);
    let bound: Real = real(5, prec) * two_pow_neg(prec, prec);
    let mut k: i64 = 1;
    while abs_real(&current) > &bound * abs_real(&total).max(&largest * two_pow_neg(prec, prec)) {
        crate::timeout::check().ok()?;
        let a: Basic = subs(num, n, &Basic::int(k - 1)).ok()?;
        let b: Basic = subs(den, n, &Basic::int(k - 1)).ok()?;
        let (va, vb) = (real_value(&a, prec)?, real_value(&b, prec)?);
        if is_zero_real(&vb) {
            return None;
        }
        current = at(&(&current * &va / &vb), prec);
        total = at(&(&total + &current), prec);
        largest = largest.max(abs_real(&current));
        k += 1;
    }
    let lost: i64 = if is_zero_real(&total) {
        prec as i64
    } else {
        (exponent_of(&largest) - exponent_of(&total)).max(0)
    };
    Some((total, lost))
}

fn horner(coeffs: &[Int], k: i64) -> Int {
    let mut value: Int = Int::ZERO;
    let kk: Int = Int::from(k);
    for c in coeffs {
        value = value * &kk + c;
    }
    value
}

fn has_natural_root(coeffs: &[Int]) -> bool {
    use dashu_base::Abs;
    let lead: Int = coeffs[0].clone().abs();
    let largest: Int = coeffs[1..].iter().map(|c| c.clone().abs()).max().unwrap_or(Int::ZERO);
    let bound: Int = Int::ONE + largest / lead + Int::ONE;
    let limit: i64 = i64::try_from(&bound).unwrap_or(i64::MAX).min(100_000);
    (0..=limit).any(|k| horner(coeffs, k) == Int::ZERO)
}

/// SymPy's `(h, g, p)`, with the exponent `p` of the decay of the terms for
/// alternating series too (`check_convergence`).
pub fn check_convergence(numer: &[Int], denom: &[Int]) -> (i64, Option<Rat>, Option<Rat>) {
    let (p, q) = (numer.len() as i64 - 1, denom.len() as i64 - 1);
    let rate: i64 = q - p;
    if rate != 0 {
        return (rate, None, None);
    }
    let constant: Rat = Rat::from_parts(denom[0].clone(), dashu_int::UBig::ONE) / Rat::from(numer[0].clone());
    let one: Rat = Rat::ONE;
    let magnitude: Rat = if constant < Rat::ZERO {
        -constant.clone()
    } else {
        constant.clone()
    };
    if magnitude != one {
        return (rate, Some(constant), None);
    }
    if p == 0 && q == 0 {
        return (rate, Some(constant), Some(Rat::ZERO));
    }
    // the terms decay like n**(-p) with p = d1/d0 - n1/n0, for the ratio
    // (n0*k**q + n1*k**(q - 1) + ...)/(d0*k**q + d1*k**(q - 1) + ...); SymPy's
    // (d1 - n1)/d0 takes n0 = d0, and got the sign of n1 wrong for an
    // alternating series (n0 = -d0): the divergent sum of
    // (-1)**k*(k + 3)/(k + 2) was 1.30685281944005, and the convergent one
    // of (-1)**k/(k - 1/2) raised "Sum diverges" (sympy/sympy#32058 SC2)
    let pp: Rat = Rat::from(denom[1].clone()) / Rat::from(denom[0].clone())
        - Rat::from(numer[1].clone()) / Rat::from(numer[0].clone());
    (rate, Some(constant), Some(pp))
}

fn floor_div(a: &Int, b: &Int) -> Int {
    let q: Int = a / b;
    let r: Int = a - &q * b;
    if r != Int::ZERO && ((r < Int::ZERO) != (*b < Int::ZERO)) {
        q - Int::ONE
    } else {
        q
    }
}

/// mpmath's `nstr(v, n)`: the value to `n` significant digits.
fn nstr(v: &Real, n: usize) -> String {
    if is_zero_real(v) {
        return "0".to_string();
    }
    let e: i64 = log10_abs(v).floor() as i64;
    let exact: Rat = crate::integrals::evalf::exact(v);
    let shift: i64 = n as i64 - 1 - e;
    let ten: Rat = Rat::from(Int::from(10));
    let mut scaled: Rat = exact;
    for _ in 0..shift.abs() {
        scaled = if shift > 0 { scaled * &ten } else { scaled / &ten };
    }
    let rounded: Int = scaled.round();
    format!("{}e{}", rounded, e)
}

/// `richardson(seq)`: the extrapolated limit and the largest weight.
fn richardson(seq: &[Real], p: usize) -> (Real, Real) {
    let sign = |r: Real| -> i8 {
        if is_zero_real(&r) {
            0
        } else if r < Real::ZERO {
            -1
        } else {
            1
        }
    };
    let n0: usize = seq.len();
    let s1: i8 = sign(&seq[n0 - 1] - &seq[n0 - 2]);
    let s2: i8 = sign(&seq[n0 - 2] - &seq[n0 - 3]);
    let seq: Vec<Real> = if s1 != s2 {
        seq.iter().step_by(2).cloned().collect()
    } else {
        seq.to_vec()
    };
    let n: usize = seq.len() / 2 - 1;
    let ni: i64 = n as i64;
    let mut fact: Int = Int::ONE;
    for k in 2..=n {
        fact *= Int::from(k);
    }
    let nn: Int = Int::from(ni).pow(n);
    let signed: Int = if n % 2 == 1 { -nn } else { nn };
    let mut c: Real = at(&(rint(&signed, p) / rint(&fact, p)), p);
    let mut s: Real = real(0, p);
    let mut maxc: Real = real(1, p);
    for k in 0..=n {
        let ki: i64 = k as i64;
        s = at(&(&s + &c * &seq[n + k]), p);
        let ac: Real = abs_real(&c);
        if ac > maxc {
            maxc = ac;
        }
        let up: Real = at(&rint(&Int::from(ki + ni + 1).pow(n), p), p);
        c = at(&(&c * real(ki - ni, p) * up), p);
        let down: Real = at(&rint(&Int::from(ki + ni).pow(n), p), p);
        c = at(&(&c / (real(1 + ki, p) * down)), p);
    }
    (s, maxc)
}

/// mpmath's `nsum(summand, [0, inf], method='richardson')` at `prec`
/// bits (`adaptive_extrapolation` with Richardson's method only).
fn nsum_richardson(summand: &mut dyn FnMut(i64, usize) -> Real, prec: usize) -> Real {
    let tol: Real = two_pow_neg(prec + 9, prec + 20);
    let dps: i64 = ((prec as f64 / std::f64::consts::LOG2_10).round() as i64 - 1).max(1);
    let maxterms: i64 = dps * 10;
    let wp: usize = (prec + 10) * 4;
    let eps_w: Real = two_pow_neg(wp - 1, wp);
    let mut try_richardson: bool = true;
    let mut last_richardson: Real = real(0, wp);
    let mut partial: Vec<Real> = Vec::new();
    let mut index: i64 = 0;
    let mut step: i64 = 0;
    let mut best: Real = real(0, wp);
    loop {
        if index >= maxterms {
            break;
        }
        step += 10;
        let mut psum: Real = partial.last().cloned().unwrap_or_else(|| real(0, wp));
        for k in index..index + step {
            psum = at(&(&psum + summand(k, wp)), wp);
            partial.push(psum.clone());
        }
        index += step;
        best = partial[partial.len() - 1].clone();
        let mut error: Real = abs_real(&(&best - &partial[partial.len() - 2]));
        if error <= tol {
            return at(&best, prec);
        }
        if try_richardson {
            let (value, maxc) = richardson(&partial, wp);
            let richardson_error: Real = abs_real(&(&value - &last_richardson));
            if richardson_error <= tol {
                return at(&value, prec);
            }
            last_richardson = value.clone();
            if &eps_w * &maxc > tol {
                try_richardson = false;
            }
            if richardson_error < error {
                error = richardson_error;
                best = value;
            }
        }
        let _ = error;
    }
    at(&best, prec)
}

/// What [`hypsum`] says of a sum.
pub enum HypergeometricValue {
    Value(Real),
    /// Not decided there (the Python's `None`).
    Undecided,
    /// The sum diverges (SymPy's `ValueError`).
    Diverges,
}

/// The sum over `n >= start` of a hypergeometric term at `prec` bits
/// (`hypsum`); undecided when the ratio of its terms is not a quotient of
/// integer polynomials or its first term not rational (SymPy's
/// `NotImplementedError`), and for terms decaying like a fractional power of
/// `1/n` (Richardson's extrapolation, which assumes integer powers, gives
/// wrong digits there: see docs/conventions.md, "Numerical values of slowly
/// converging alternating series"). An alternating series converges when its
/// terms tend to 0.
pub fn hypsum(expr: &Basic, n: &Basic, start: i64, prec: usize) -> HypergeometricValue {
    hypergeometric_value(expr, n, start, prec).unwrap_or(HypergeometricValue::Undecided)
}

/// [`hypsum`], `None` for an undecided sum.
fn hypergeometric_value(expr: &Basic, n: &Basic, start: i64, prec: usize) -> Option<HypergeometricValue> {
    use HypergeometricValue::{Diverges, Value};
    let expr: Basic = if start != 0 {
        subs(expr, n, &plus(n, start).ok()?).ok()?
    } else {
        expr.clone()
    };
    let hs: Basic = crate::concrete::gosper::hypersimp(&expr, n).ok()??;
    let (num, den) = crate::core::expr::as_numer_denom(&hs).ok()?;
    let (Some(numer), Some(denom)) = (integer_coefficients(&num, n), integer_coefficients(&den, n)) else {
        return factorial_rate_sum(&expr, &num, &den, n, prec).map(Value);
    };
    if numer.is_empty() || denom.is_empty() || numer[0] == Int::ZERO || denom[0] == Int::ZERO {
        return None;
    }
    let (h, g, p) = check_convergence(&numer, &denom);
    if h < 0 {
        return Some(Diverges); // like (n!)^-h
    }
    if has_natural_root(&denom) {
        return None;
    }
    let eterm: Basic = subs(&expr, n, &Basic::zero()).ok()?;
    let value: Rat = match eterm.head() {
        Head::Rational { .. } => eterm.as_rational()?.clone(),
        _ => return None,
    };
    let (tp, tq): (Int, Int) = (crate::numbers::numer(&value), crate::numbers::denom(&value));
    let one: Rat = Rat::ONE;
    let gabs: Option<Rat> = g.as_ref().map(|v| if *v < Rat::ZERO { -v.clone() } else { v.clone() });
    if h > 0 || gabs.as_ref().is_some_and(|v| *v > one) {
        // direct summation if geometric or faster (fixed point, as SymPy); the
        // error of the sum is counted, and the summation repeated with the bits
        // which the terms have lost by cancelling: the sum of (-100)**n/n! was
        // -9.9e-44, exp(-100) is 3.7e-44
        let magnitude = |v: &Int| -> Int {
            if *v < Int::ZERO {
                -v.clone()
            } else {
                v.clone()
            }
        };
        let five: Int = Int::from(5);
        let tail: Int = match &gabs {
            None => five.clone(),
            Some(v) => {
                let bound: Rat = Rat::from(five.clone()) * v / (v - &one);
                floor_div(&crate::numbers::numer(&bound), &crate::numbers::denom(&bound)) + &five
            }
        };
        let mut work: usize = prec;
        let mut s: Int = Int::ZERO;
        let mut summed: usize = work;
        for _ in 0..CANCELLATIONS {
            let mut term: Int = floor_div(&(&tp << work), &tq);
            s = term.clone();
            summed = work;
            let mut error: Int = Int::ONE;
            let mut total_error: Int = &error + &tail;
            let mut k: i64 = 1;
            while magnitude(&term) > five {
                crate::timeout::check().ok()?;
                let (a, b) = (horner(&numer, k - 1), horner(&denom, k - 1));
                term *= &a;
                term = floor_div(&term, &b);
                s += &term;
                error = floor_div(&(error * magnitude(&a)), &magnitude(&b)) + Int::from(2);
                total_error += &error;
                k += 1;
            }
            let missing: i64 =
                crate::numbers::bits(&total_error) as i64 + prec as i64 - crate::numbers::bits(&s) as i64;
            if missing <= GUARD {
                break;
            }
            work += missing as usize;
        }
        return Some(Value(rint(&s, prec) * two_pow_neg(summed, prec)));
    }
    let g: Rat = g?;
    let alt: bool = g < Rat::ZERO;
    if gabs.as_ref().is_some_and(|v| *v < one) {
        return Some(Diverges); // geometrically
    }
    let p: Rat = p?;
    // (an alternating series converges when its terms tend to 0, p > 0; SymPy takes p < 1 for divergence in both
    // cases)
    if p <= Rat::ZERO || (p <= one && !alt) {
        return Some(Diverges); // like n^-p
    }
    if !p.is_int() {
        // Richardson's extrapolation takes the partial sums for a series in integer powers of 1/n: with terms like
        // n**(-3/2) (binomial(2*n, n)/(4**n*(n + 1))) the values never agreed and the loop below did not end; left to
        // the gamma quotients (gamma_quotient_sum)
        return None;
    }
    let mut prec: usize = prec;
    let ndig: usize = ((prec as f64 / std::f64::consts::LOG2_10).round() as i64 - 1).max(1) as usize;
    let mut vold: Option<String> = None;
    // polynomial convergence: Richardson extrapolation, at quadruple precision and doubling it until two answers agree
    // to the digits
    for _ in 0..RICHARDSON_DOUBLINGS {
        let prec2: usize = 4 * prec;
        let mut current: Int = floor_div(&(&tp << prec2), &tq);
        let mut summand = |k: i64, wp: usize| -> Real {
            if k != 0 {
                current *= horner(&numer, k - 1);
                current = floor_div(&current, &horner(&denom, k - 1));
            }
            at(&(rint(&current, wp) * two_pow_neg(prec2, wp)), wp)
        };
        let v: Real = nsum_richardson(&mut summand, prec);
        let vf: String = nstr(&v, ndig);
        if vold.as_ref() == Some(&vf) {
            return Some(Value(v));
        }
        crate::timeout::check().ok()?;
        prec += prec;
        vold = Some(vf);
    }
    None
}

/// `B_0, ..., B_count` (`B_1 = -1/2`), by their recurrence
/// (`_bernoulli_numbers`).
fn bernoulli_numbers(count: usize) -> Vec<Rat> {
    let mut numbers: Vec<Rat> = vec![Rat::ONE];
    for m in 1..=count {
        let mut total: Rat = Rat::ZERO;
        let mut binomial: Int = Int::ONE; // comb(m + 1, j)
        for (j, number) in numbers.iter().enumerate() {
            total += number * Rat::from(binomial.clone());
            binomial = binomial * Int::from(m + 1 - j) / Int::from(j + 1);
        }
        numbers.push(-total / Rat::from(Int::from(m + 1)));
    }
    numbers
}

/// Bernoulli's polynomial `B_k(x)` (`_bernoulli_polynomial`).
fn bernoulli_polynomial(k: usize, x: &Rat, numbers: &[Rat]) -> Rat {
    let mut total: Rat = Rat::ZERO;
    let mut power: Rat = Rat::ONE;
    let mut binomial: Int = Int::ONE; // comb(k, j)
    for j in (0..=k).rev() {
        total += &numbers[j] * Rat::from(binomial.clone()) * &power;
        power *= x;
        binomial = binomial * Int::from(j) / Int::from(k - j + 1);
    }
    total
}

/// The product of two series cut at the shorter one (`_series_product`).
fn series_product(a: &[Rat], b: &[Rat]) -> Vec<Rat> {
    let size: usize = a.len().min(b.len());
    (0..size)
        .map(|k| (0..=k).fold(Rat::ZERO, |total, j| total + &a[j] * &b[k - j]))
        .collect()
}

/// A term of a summand in its asymptotic form `coefficient*n**exponent*
/// sum(series[k]/n**k)` at infinity, with `reach` the largest shift of a
/// gamma function or root of the denominator in it (the expansion is used
/// beyond it) (`_PowerTail`).
struct PowerTail {
    coefficient: Basic,
    exponent: Rat,
    series: Vec<Rat>,
    reach: i64,
}

/// The coefficients of the polynomial `e` in `n`, highest degree first, when
/// they are rational numbers (`_rational_coefficients`).
fn rational_coefficients(e: &Basic, n: &Basic) -> Option<Vec<Rat>> {
    let p = crate::polys::polytools::Poly::new(e, std::slice::from_ref(n)).ok()?;
    p.all_coeffs().ok()?.iter().map(|c| c.as_rational().cloned()).collect()
}

/// `argument - n` when it is a real number (`_constant_shift`).
fn constant_shift(argument: &Basic, n: &Basic) -> Option<Basic> {
    let difference: Basic = crate::core::add::sub(argument, n).ok()?;
    let shift: Basic = crate::core::function::expand_method(&difference).ok()?;
    (crate::core::assumptions::is_number(&shift) && is(&shift, Predicate::real) == Some(true)).then_some(shift)
}

fn is_gamma_function(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(Function::Gamma | Function::Factorial | Function::RisingFactorial)
    )
}

/// The integer part (towards 0) of the modulus.
fn whole_modulus(x: &Rat) -> Option<i64> {
    let size: Rat = if *x < Rat::ZERO { -x.clone() } else { x.clone() };
    i64::try_from(&crate::numbers::rat_floor(&size)).ok()
}

/// A term `coefficient*numerator/denominator*prod(gamma(n + a)**m)` of a
/// summand with polynomials in `n`, `shifts` the pairs `(a, m)`, the sum of
/// the `m` being 0 (`_GammaTerm`).
struct GammaTerm {
    coefficient: Basic,
    shifts: Vec<(Basic, i64)>,
    numerator: Basic,
    denominator: Basic,
}

impl GammaTerm {
    /// Whether the shifts are rational numbers.
    fn rational(&self) -> bool {
        self.shifts.iter().all(|(shift, _)| shift.as_rational().is_some())
    }
}

/// The parts of a term, `None` for another one. Factorials and rising
/// factorials `rf(a, n)` are gamma functions (`_gamma_term`).
fn gamma_term(term: &Basic, n: &Basic) -> Option<GammaTerm> {
    use crate::core::add::add;
    use crate::core::mul::{div, mul};
    let (mut coefficient, dependent) = crate::core::expr::as_independent(term, n, false).ok()?;
    let mut shifts: Vec<(Basic, i64)> = Vec::new();
    let mut rational: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(&dependent) {
        let (mut base, mut exponent): (Basic, i64) = (factor.clone(), 1);
        if factor.is_pow() && factor.args()[1].is_integer_value() {
            exponent = as_int(&factor.args()[1])?;
            base = factor.args()[0].clone();
        }
        let shift: Option<Basic> = match base.head() {
            Head::Function(Function::Gamma) => constant_shift(&base.args()[0], n),
            Head::Function(Function::Factorial) => constant_shift(&plus(&base.args()[0], 1).ok()?, n),
            Head::Function(Function::RisingFactorial) if base.args()[1] == *n => {
                let shift: Option<Basic> = constant_shift(&add(&[base.args()[0].clone(), n.clone()]).ok()?, n);
                if let Some(shift) = &shift {
                    if shift.as_rational().is_some_and(|q| q.is_int() && *q <= Rat::ZERO) {
                        return None;
                    }
                    let first: Basic = crate::functions::special::gamma_functions::gamma(&base.args()[0]).ok()?;
                    let first: Basic = crate::core::power::pow(&first, &Basic::int(exponent)).ok()?;
                    coefficient = div(&coefficient, &first).ok()?;
                }
                shift
            }
            _ => None,
        };
        match shift {
            None => {
                if base.preorder().iter().any(is_gamma_function) {
                    return None;
                }
                rational.push(factor);
            }
            Some(shift) => shifts.push((shift, exponent)),
        }
    }
    if shifts.iter().map(|(_, exponent)| *exponent).sum::<i64>() != 0 {
        return None;
    }
    let rest: Basic = mul(&rational).ok()?;
    if crate::core::expr::polynomial_like(
        &rest,
        std::slice::from_ref(n),
        crate::core::expr::PolynomialKind::Rational,
    ) != Some(true)
    {
        return None;
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&rest).ok()?;
    Some(GammaTerm {
        coefficient,
        shifts,
        numerator,
        denominator,
    })
}

/// The first `order` coefficients of the quotient of two polynomials as a
/// series in `1/n`.
fn quotient_series(above: &[Rat], below: &[Rat], order: usize) -> Vec<Rat> {
    let mut quotient: Vec<Rat> = Vec::new();
    let mut remainder: Vec<Rat> = above.to_vec();
    remainder.resize(above.len() + order, Rat::ZERO);
    for k in 0..order {
        let q: Rat = &remainder[k] / &below[0];
        for (j, c) in below.iter().enumerate() {
            if k + j < remainder.len() {
                remainder[k + j] -= &q * c;
            }
        }
        quotient.push(q);
    }
    quotient
}

/// The roots of a polynomial are below this number: the sum of the moduli
/// of its coefficients over the leading one.
fn root_bound(below: &[Rat]) -> Option<i64> {
    let modulus_of = |c: &Rat| if *c < Rat::ZERO { -c.clone() } else { c.clone() };
    let total: Rat = below.iter().fold(Rat::ZERO, |total, c| total + modulus_of(c));
    Some(whole_modulus(&(total / modulus_of(&below[0])))? + 1)
}

/// The asymptotic form of a term `c*R(n)*prod(gamma(n + a))/prod(gamma(n +
/// b))` with as many gamma functions above as below, rational shifts and a
/// rational function `R` with rational coefficients, to `order` terms, from
/// Stirling's series ([DLMF] 5.11.8)
///
/// `log(gamma(n + a)) ~ (n + a - 1/2)*log(n) - n + log(2*pi)/2 + sum((-1)**(k + 1)*B_(k+1)(a)/(k*(k + 1)*n**k))`
///
/// with Bernoulli's polynomials; `None` for another term. Factorials and
/// rising factorials `rf(a, n)` are gamma functions (`_power_tail`).
fn power_tail(part: &GammaTerm, n: &Basic, order: usize, numbers: &[Rat]) -> Option<PowerTail> {
    let coefficient: &Basic = &part.coefficient;
    let mut shifts: Vec<(Rat, i64)> = Vec::new();
    for (a, exponent) in &part.shifts {
        shifts.push((a.as_rational().cloned()?, *exponent));
    }
    let above: Vec<Rat> = rational_coefficients(&part.numerator, n)?;
    let below: Vec<Rat> = rational_coefficients(&part.denominator, n)?;
    if above.is_empty() || below.is_empty() || above[0] == Rat::ZERO || below[0] == Rat::ZERO {
        return None;
    }
    // the rational function: n**(deg above - deg below) times a series in 1/n
    let quotient: Vec<Rat> = quotient_series(&above, &below, order);
    let whole = |k: i64| Rat::from(Int::from(k));
    let power: Rat = shifts.iter().fold(
        whole(above.len() as i64 - below.len() as i64),
        |total, (shift, exponent)| total + shift * whole(*exponent),
    );
    // the gamma functions: n**(sum of the shifts) times the exponential of a series in 1/n
    let mut logarithm: Vec<Rat> = vec![Rat::ZERO; order];
    for (k, entry) in logarithm.iter_mut().enumerate().skip(1) {
        let total: Rat = shifts.iter().fold(Rat::ZERO, |total, (shift, exponent)| {
            total + whole(*exponent) * bernoulli_polynomial(k + 1, shift, numbers)
        });
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        *entry = total * whole(sign) / whole((k * (k + 1)) as i64);
    }
    let mut exponential: Vec<Rat> = vec![Rat::ONE];
    for k in 1..order {
        let total: Rat = (1..=k).fold(Rat::ZERO, |total, m| {
            total + whole(m as i64) * &logarithm[m] * &exponential[k - m]
        });
        exponential.push(total / whole(k as i64));
    }
    let mut reach: i64 = 0;
    for (shift, _) in &shifts {
        reach = reach.max(whole_modulus(shift)? + 1);
    }
    reach = reach.max(root_bound(&below)?);
    // (the rational number of the coefficient goes to the series: the terms of one group cancel exactly)
    let (number, symbolic) = crate::core::expr::as_coeff_mul(coefficient);
    let series: Vec<Rat> = series_product(&quotient, &exponential);
    let Some(scale) = number.as_rational() else {
        if is(&number, Predicate::negative) == Some(true) {
            // (a float: its sign, so that C*g(n) and -C/n are terms of one group)
            return Some(PowerTail {
                coefficient: crate::core::mul::neg(coefficient).ok()?,
                exponent: power,
                series: series.into_iter().map(|c| -c).collect(),
                reach,
            });
        }
        return Some(PowerTail {
            coefficient: coefficient.clone(),
            exponent: power,
            series,
            reach,
        });
    };
    Some(PowerTail {
        coefficient: symbolic,
        exponent: power,
        series: series.iter().map(|c| scale * c).collect(),
        reach,
    })
}

/// A term as [`PowerTail`] with real shifts: the exponent and the first
/// coefficients exact, `exact[k]` that of `1/n**k`, all the coefficients to
/// a precision (`_RealTail`).
struct RealTail {
    coefficient: Basic,
    exponent: Basic,
    exact: Vec<Basic>,
    series: Vec<Real>,
    reach: i64,
}

fn rational_basic(q: &Rat) -> Basic {
    Basic::from_rational(q.clone())
}

fn real_rational(q: &Rat, p: usize) -> Real {
    at(&real_rat(q, p), p)
}

/// The row `comb(m, 0), ..., comb(m, m)`.
fn binomial_row(m: usize) -> Vec<Int> {
    let mut row: Vec<Int> = vec![Int::ONE];
    for j in 0..m {
        let next: Int = row[j].clone() * Int::from(m - j) / Int::from(j + 1);
        row.push(next);
    }
    row
}

/// [`power_tail`] for real shifts, the coefficients of the series at `wp`
/// bits and exactly for the exponents which do not converge (`_real_tail`).
fn real_tail(part: &GammaTerm, n: &Basic, order: usize, numbers: &[Rat], wp: usize) -> Option<RealTail> {
    use crate::core::add::add;
    use crate::core::function::expand_method;
    use crate::core::mul::{div, mul};
    use crate::core::power::pow;
    let above: Vec<Rat> = rational_coefficients(&part.numerator, n)?;
    let below: Vec<Rat> = rational_coefficients(&part.denominator, n)?;
    if above.is_empty() || below.is_empty() || above[0] == Rat::ZERO || below[0] == Rat::ZERO {
        return None;
    }
    let quotient: Vec<Rat> = quotient_series(&above, &below, order);
    let mut exponents: Vec<Basic> = vec![Basic::int(above.len() as i64 - below.len() as i64)];
    let mut values: Vec<(Real, i64)> = Vec::new();
    for (shift, m) in &part.shifts {
        exponents.push(mul(&[Basic::int(*m), shift.clone()]).ok()?);
        values.push((parts(&numeric_value(shift, wp)?).0, *m));
    }
    let exponent: Basic = expand_method(&add(&exponents).ok()?).ok()?;
    let size: Real = parts(&numeric_value(&exponent, wp)?).0;
    // the number of the exponents k - exponent which are at most 1
    let bound: Real = at(&(size + real(1, wp) + two_pow_neg(wp / 2, wp)), wp).floor();
    let divergent: i64 = bound.to_f64().value() as i64 + 1;
    if divergent > 8 {
        return None;
    }
    let divergent: usize = divergent.max(0) as usize;
    let (number, rest) = crate::core::expr::as_coeff_mul(&part.coefficient);
    let (scale, symbolic): (Rat, Basic) = match number.as_rational() {
        Some(q) => (q.clone(), rest),
        None => (Rat::ONE, part.coefficient.clone()),
    };
    // exact: log(n**-exponent*term) = sum(l_k/n**k), then its exponential
    let mut logarithm: Vec<Basic> = vec![Basic::zero()];
    let mut exponential: Vec<Basic> = vec![Basic::one()];
    for k in 1..divergent {
        let binomials: Vec<Int> = binomial_row(k + 1);
        let mut total: Vec<Basic> = Vec::new();
        for (shift, m) in &part.shifts {
            for (j, binomial) in binomials.iter().enumerate() {
                total.push(
                    mul(&[
                        Basic::int(*m),
                        Basic::integer(binomial.clone()),
                        rational_basic(&numbers[j]),
                        pow(shift, &Basic::int((k + 1 - j) as i64)).ok()?,
                    ])
                    .ok()?,
                );
            }
        }
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        let factor: Basic = Basic::rational(Int::from(sign), Int::from(k * (k + 1))).ok()?;
        logarithm.push(expand_method(&mul(&[factor, add(&total).ok()?]).ok()?).ok()?);
        let mut grown: Vec<Basic> = Vec::new();
        for m in 1..=k {
            grown.push(mul(&[Basic::int(m as i64), logarithm[m].clone(), exponential[k - m].clone()]).ok()?);
        }
        exponential.push(expand_method(&div(&add(&grown).ok()?, &Basic::int(k as i64)).ok()?).ok()?);
    }
    let mut exact: Vec<Basic> = Vec::new();
    for k in 0..divergent {
        let mut total: Vec<Basic> = Vec::new();
        for j in 0..=k {
            total.push(mul(&[rational_basic(&(&scale * &quotient[j])), exponential[k - j].clone()]).ok()?);
        }
        exact.push(expand_method(&add(&total).ok()?).ok()?);
    }
    // numerically, Bernoulli's polynomials by Horner's rule
    let mut approximate: Vec<Real> = vec![real(0, wp)];
    let mut grown: Vec<Real> = vec![real(1, wp)];
    let exact_numbers: Vec<Real> = numbers.iter().map(|b| real_rational(b, wp)).collect();
    for k in 1..order {
        crate::timeout::check().ok()?;
        let binomials: Vec<Real> = binomial_row(k + 1).iter().map(|c| rint(c, wp)).collect();
        let mut added: Real = real(0, wp);
        for (x, m) in &values {
            let mut power: Real = real(0, wp);
            for (j, binomial) in binomials.iter().enumerate() {
                power = at(&(&power * x + binomial * &exact_numbers[j]), wp);
            }
            added = at(&(added + real(*m, wp) * power), wp);
        }
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        approximate.push(at(&(added * real(sign, wp) / real((k * (k + 1)) as i64, wp)), wp));
        let mut total: Real = real(0, wp);
        for m in 1..=k {
            total = at(&(total + real(m as i64, wp) * &approximate[m] * &grown[k - m]), wp);
        }
        grown.push(at(&(total / real(k as i64, wp)), wp));
    }
    let scaled: Vec<Real> = quotient.iter().map(|q| real_rational(&(&scale * q), wp)).collect();
    let mut series: Vec<Real> = Vec::new();
    for k in 0..order {
        let mut total: Real = real(0, wp);
        for j in 0..=k {
            total = at(&(total + &scaled[j] * &grown[k - j]), wp);
        }
        series.push(total);
    }
    let mut reach: i64 = 0;
    for (x, _) in &values {
        reach = reach.max(abs_real(x).to_f64().value() as i64 + 1);
    }
    reach = reach.max(root_bound(&below)?);
    Some(RealTail {
        coefficient: symbolic,
        exponent,
        exact,
        series,
        reach,
    })
}

/// [`gamma_quotient_sum`] with irrational shifts (`gamma(n + sqrt(2))`): the
/// coefficients of the expansions are real numbers, which are computed at a
/// higher precision; those of the exponents which do not converge are exact,
/// and their sum must be proved to be 0 (`_real_gamma_quotient_sum`).
fn real_gamma_quotient_sum(
    function: &Basic,
    terms: &[GammaTerm],
    n: &Basic,
    start: i64,
    prec: usize,
) -> Option<Complex> {
    use crate::core::add::{add, sub};
    use crate::core::function::expand_method;
    use crate::core::mul::mul;
    use std::collections::HashMap;
    let order: usize = prec / 3 + 24;
    let numbers: Vec<Rat> = bernoulli_numbers(order + 1);
    let wp: usize = prec + 30;
    // (the sums of Bernoulli's polynomials lose a few bits by order)
    let high: usize = 2 * wp + 4 * order;
    let mut tails: Vec<RealTail> = Vec::new();
    for part in terms {
        tails.push(real_tail(part, n, order, &numbers, high)?);
    }
    let mut exact: Vec<(Basic, HashMap<Basic, Basic>)> = Vec::new();
    let mut powers: Vec<(Basic, HashMap<Basic, Real>)> = Vec::new();
    for tail in &tails {
        let position: usize = match powers.iter().position(|(c, _)| *c == tail.coefficient) {
            Some(position) => position,
            None => {
                powers.push((tail.coefficient.clone(), HashMap::new()));
                exact.push((tail.coefficient.clone(), HashMap::new()));
                powers.len() - 1
            }
        };
        for (k, c) in tail.series.iter().enumerate() {
            let s: Basic = expand_method(&sub(&Basic::int(k as i64), &tail.exponent).ok()?).ok()?;
            if let Some(leading) = tail.exact.get(k) {
                let known: Basic = exact[position].1.remove(&s).unwrap_or_else(Basic::zero);
                let total: Basic = add(&[known, leading.clone()]).ok()?;
                exact[position].1.insert(s.clone(), total);
            }
            let entry: &mut Real = powers[position].1.entry(s).or_insert_with(|| real(0, high));
            *entry = at(&(&*entry + c), high);
        }
    }
    // the exponents which do not converge, over all the coefficients: (3*sqrt(2) + 1)/(2*n) may cancel
    // the term of 1/n of a quotient of the coefficient 1
    let mut leading_exponents: Vec<Basic> = Vec::new();
    for (_, leading) in &exact {
        for s in leading.keys() {
            if !leading_exponents.contains(s) {
                leading_exponents.push(s.clone());
            }
        }
    }
    for s in &leading_exponents {
        let mut total: Vec<Basic> = Vec::new();
        for (coefficient, leading) in &exact {
            if let Some(c) = leading.get(s) {
                total.push(mul(&[coefficient.clone(), c.clone()]).ok()?);
            }
        }
        let total: Basic = expand_method(&add(&total).ok()?).ok()?;
        let (re, im) = parts(&numeric_value(&total, wp)?);
        let small: Real = two_pow_neg(prec / 2, wp);
        if abs_real(&re) > small || abs_real(&im) > small {
            return None;
        }
        if is(&total, Predicate::zero) != Some(true) && !crate::numeric::proved_zero(&total) {
            return None;
        }
        for (_, group) in &mut powers {
            group.remove(s);
        }
    }
    let mut groups: Vec<(Basic, Vec<(Real, Real)>)> = Vec::new();
    for (coefficient, group) in powers {
        let mut pairs: Vec<(Real, Real)> = Vec::new();
        for (s, c) in group {
            let size: Real = parts(&numeric_value(&s, 2 * wp)?).0;
            if size <= real(1, 2 * wp) {
                return None;
            }
            pairs.push((size, c));
        }
        pairs.sort_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        groups.push((coefficient, pairs));
    }
    let reach: i64 = tails.iter().map(|tail| tail.reach).max()?;
    let mut first: i64 = start.max(1) + reach + (prec / 3) as i64 + 8;
    'larger: for _ in 0..3 {
        let mut rest: Complex = complex(real(0, wp), real(0, wp));
        for (coefficient, pairs) in &groups {
            let weight: Complex = numeric_value(coefficient, wp).filter(finite)?;
            let Some(part) = asymptotic_sum(pairs, first, prec, wp)? else {
                first *= 2;
                continue 'larger;
            };
            rest = &rest + &(&weight * &complex(part, real(0, wp)));
        }
        for k in start..first {
            crate::timeout::check().ok()?;
            let value: Basic = subs(function, n, &Basic::int(k)).ok()?;
            rest = &rest + &numeric_value(&value, wp).filter(finite)?;
        }
        return Some(rest);
    }
    None
}

/// `sum(c*zeta(s, first))` over the pairs `(s, c)` in the order of `s`, an
/// asymptotic series, until its terms are below `2**-prec`; `None` inside
/// when they grow before (`_asymptotic_sum`); `None` when the time is up.
fn asymptotic_sum(terms: &[(Real, Real)], first: i64, prec: usize, wp: usize) -> Option<Option<Real>> {
    let eps: Real = two_pow_neg(prec + 8, wp);
    let square: Real = two_pow_neg(2 * (prec + 8), wp);
    let negligible: Real = two_pow_neg(prec + 28, wp);
    let from: Complex = complex(real(first, wp), real(0, wp));
    let mut total: Real = real(0, wp);
    let mut small: usize = 0;
    let mut smallest: Option<Real> = None;
    // (the coefficients which have cancelled, but for the rounding, are left out)
    let kept: Vec<usize> = (0..terms.len()).filter(|k| abs_real(&terms[*k].1) >= square).collect();
    // an expansion which ends (1/n**3, a quotient of gamma functions which is a polynomial) is its sum
    let ends: bool = kept
        .last()
        .map_or(true, |last| terms.len() - 1 - last >= (terms.len() / 4).max(8));
    for k in kept {
        crate::timeout::check().ok()?;
        let (s, c) = &terms[k];
        let exponent: Complex = complex(at(s, wp), real(0, wp));
        let zeta: Complex = crate::functions::special::gamma_numeric::hurwitz_zeta(&exponent, &from, wp)?;
        let piece: Real = at(&(c * parts(&zeta).0), wp);
        let size: Real = abs_real(&piece);
        if let Some(least) = &smallest {
            if size > real(4, wp) * least && *least <= eps {
                return Some(Some(total));
            }
        }
        total = at(&(&total + &piece), wp);
        // (two in a row: one coefficient may be small)
        small = if size <= negligible { small + 1 } else { 0 };
        smallest = Some(match smallest {
            Some(least) if least <= size => least,
            _ => size,
        });
        if small == 2 {
            return Some(Some(total));
        }
    }
    let settled: bool = ends || smallest.is_some_and(|least| least <= eps);
    Some(settled.then_some(total))
}

/// The sum over `n >= start` of a combination of terms
/// `c*R(n)*prod(gamma(n + a))/prod(gamma(n + b))` (as many gamma functions
/// above as below, real shifts, `R` a rational function with rational coefficients, `c`
/// without `n`) which is of the order `n**-s` with `s > 1` once the leading
/// terms have cancelled, as the coefficients of a hypergeometric series at 1
/// less their equivalent `C/n` are; `None` for another summand, or when the
/// cancellation is not exact.
///
/// The first terms are added one by one, the rest is the sum of the
/// asymptotic expansion in powers of `1/n`, exact in the rational numbers
/// ([`power_tail`]), term by term: `sum(n**-s, n >= N) = zeta(s, N)`
/// (Hurwitz), `N` growing with the precision so that the terms of the
/// expansion, which is asymptotic, fall below `2**-prec` before they grow.
/// Richardson's extrapolation (`mpmath.nsum`) is wrong in the sixth digit
/// on such a series (`gamma_quotient_sum`).
pub fn gamma_quotient_sum(function: &Basic, n: &Basic, start: i64, prec: usize) -> Option<Complex> {
    if prec > 20000 {
        return None;
    }
    let order: usize = prec / 3 + 24;
    let numbers: Vec<Rat> = bernoulli_numbers(order + 1);
    // the coefficients of the powers n**-s of the terms with one coefficient
    let mut groups: Vec<(Basic, std::collections::BTreeMap<Rat, Rat>)> = Vec::new();
    let mut reach: i64 = 0;
    // (a product as it is when it is one term: expand multiplies the denominator out, gamma functions and all)
    let terms: Vec<Basic> = crate::core::expr::terms_of(function);
    let mut found: Vec<Option<GammaTerm>> = terms.iter().map(|term| gamma_term(term, n)).collect();
    if terms.len() == 1 && found[0].is_none() {
        let expanded: Basic = crate::core::function::expand_method(function).ok()?;
        found = crate::core::expr::terms_of(&expanded)
            .iter()
            .map(|term| gamma_term(term, n))
            .collect();
    }
    let known: Vec<GammaTerm> = found.into_iter().collect::<Option<Vec<GammaTerm>>>()?;
    if known.iter().any(|part| !part.rational()) {
        return real_gamma_quotient_sum(function, &known, n, start, prec);
    }
    for part in &known {
        crate::timeout::check().ok()?;
        let tail: PowerTail = power_tail(part, n, order, &numbers)?;
        reach = reach.max(tail.reach);
        let position: usize = match groups.iter().position(|(c, _)| *c == tail.coefficient) {
            Some(position) => position,
            None => {
                groups.push((tail.coefficient.clone(), std::collections::BTreeMap::new()));
                groups.len() - 1
            }
        };
        for (k, c) in tail.series.iter().enumerate() {
            let s: Rat = Rat::from(Int::from(k)) - &tail.exponent;
            *groups[position].1.entry(s).or_insert(Rat::ZERO) += c;
        }
    }
    if groups
        .iter()
        .any(|(_, powers)| powers.iter().any(|(s, c)| *c != Rat::ZERO && *s <= Rat::ONE))
    {
        // divergent, or convergent by a cancellation between different coefficients
        return real_gamma_quotient_sum(function, &known, n, start, prec);
    }
    let wp: usize = prec + 30;
    let eps: Real = two_pow_neg(prec + 8, wp);
    let negligible: Real = two_pow_neg(prec + 28, wp);
    let mut first: i64 = start.max(1) + reach + (prec / 3) as i64 + 8;
    for _ in 0..3 {
        let mut total: Complex = complex(real(0, wp), real(0, wp));
        let mut settled: bool = true;
        let from: Complex = complex(real(first, wp), real(0, wp));
        for (coefficient, powers) in &groups {
            let weight: Complex = numeric_value(coefficient, wp).filter(finite)?;
            let mut smallest: Option<Real> = None;
            let mut part: Real = real(0, wp);
            // an expansion which ends (the gamma functions cancel next to a polynomial in 1/n): its last
            // coefficients are 0, and the sum of its terms is the tail itself
            let trailing: usize = powers.values().rev().take_while(|c| **c == Rat::ZERO).count();
            let ends: bool = trailing >= (powers.len() / 4).max(8);
            for (s, c) in powers {
                if *c == Rat::ZERO {
                    continue;
                }
                crate::timeout::check().ok()?;
                let exponent: Complex = complex(at(&real_rat(s, wp), wp), real(0, wp));
                let zeta: Complex = crate::functions::special::gamma_numeric::hurwitz_zeta(&exponent, &from, wp)?;
                let piece: Real = at(&(real_rat(c, wp) * parts(&zeta).0), wp);
                let size: Real = abs_real(&piece);
                if let Some(smallest) = &smallest {
                    if size > real(4, wp) * smallest && *smallest <= eps {
                        break;
                    }
                }
                part = at(&(&part + &piece), wp);
                let done: bool = size <= negligible;
                smallest = Some(match smallest {
                    Some(smallest) if smallest <= size => smallest,
                    _ => size,
                });
                if done {
                    break;
                }
            }
            if smallest.is_some_and(|smallest| smallest > eps) && !ends {
                settled = false;
            }
            total = &total + &(&weight * &complex(part, real(0, wp)));
        }
        if settled {
            for k in start..first {
                crate::timeout::check().ok()?;
                let value: Basic = subs(function, n, &Basic::int(k)).ok()?;
                total = &total + &numeric_value(&value, wp).filter(finite)?;
            }
            return Some(total);
        }
        first *= 2;
    }
    None
}

fn fastlog(x: &Real) -> i64 {
    use dashu_base::{BitTest, UnsignedAbs};
    let r = x.repr();
    if r.significand().is_zero() {
        return -1_000_000_000;
    }
    r.exponent() as i64 + r.significand().unsigned_abs().bit_len() as i64
}

/// The value of `Sum(function, (i, a, b))` at `prec` bits (`evalf_sum`).
pub fn evalf_sum(function: &Basic, i: &Basic, a: &Basic, b: &Basic, prec: usize) -> Option<Complex> {
    let zero = |p: usize| complex(real(0, p), real(0, p));
    if is(function, Predicate::zero) == Some(true) {
        return Some(zero(prec));
    }
    let (ai, bi) = (as_int(a), as_int(b));
    if let (true, Some(start)) = (matches!(b.head(), Head::Infinity), ai) {
        match hypsum(function, i, start, prec + 10) {
            HypergeometricValue::Value(mut v) => {
                if is_zero_real(&v) {
                    return None;
                }
                if fastlog(&v) < -10 {
                    let delta: i64 = prec as i64 - fastlog(&v);
                    let HypergeometricValue::Value(again) = hypsum(function, i, start, delta.max(1) as usize) else {
                        return None;
                    };
                    v = again;
                }
                return Some(complex(at(&v, prec), real(0, prec)));
            }
            // (a divergent sum: the ValueError of the Python, no value here)
            HypergeometricValue::Diverges => return None,
            HypergeometricValue::Undecided => {}
        }
        // not SymPy's: the gamma quotients less their equivalents, by their expansions at infinity
        if let Some(quotients) = gamma_quotient_sum(function, i, start, prec) {
            return Some(quotients);
        }
        // not SymPy's: the terms at the integers, for a summand which
        // Euler-Maclaurin's summation would evaluate between them
        // (an enclosing limit which expired ends the evaluation)
        let direct: Option<Complex> = within_the_time_limit(|| direct_sum(function, i, start, prec)).ok()?;
        if direct.is_some() {
            return direct;
        }
    } else if let (Some(lo), Some(hi)) = (ai, bi) {
        if hi - lo == -1 {
            return Some(zero(prec));
        }
        if 0 <= hi - lo && hi - lo < (DIRECT_TERMS * prec as i64).max(MOST_DIRECT) {
            let mut total: Complex = zero(prec + 10);
            let mut values: Vec<Complex> = Vec::new();
            for k in lo..=hi {
                crate::timeout::check().ok()?;
                let term: Basic = subs(function, i, &Basic::int(k)).ok()?;
                let value: Complex = numeric_value(&term, prec + 10)?;
                total = &total + &value;
                values.push(value);
            }
            // (the terms (-40)**n/n! cancel: the precision is raised by evalf)
            crate::core::evalf::record_cancellation(&values, &total, prec);
            return Some(total);
        }
    }
    if is(a, Predicate::extended_real) == Some(false) || is(b, Predicate::extended_real) == Some(false) {
        // (no summation runs to a complex bound: Sum(x, (x, 0, y)).equals(0)
        // tried 17/16 + I/2 for y and did not return)
        return None;
    }
    // not SymPy's: within the time limit of the settings (the derivatives of a quotient of gamma functions
    // grow at every order: Sum(gamma(i + 1/2)/(gamma(i + 1)*i**2), (i, 1, oo)).evalf() did not return)
    within_the_time_limit(|| Ok(euler_maclaurin_value(function, i, a, b, prec)))
        .ok()
        .flatten()
}

/// `summation()` within the time limit of the settings, `None` when it runs
/// out (`_within_time_limit`; mpmath's `NoConvergence` on a value of the
/// summand is a value `None` of `numeric_value` here).
fn within_the_time_limit(summation: impl FnOnce() -> PolyResult<Option<Complex>>) -> PolyResult<Option<Complex>> {
    Ok(crate::timeout::within_time_limit(crate::settings::settings().timeout, summation)?.flatten())
}

/// The terms of a block of [`direct_sum`] (`_BLOCK`).
const BLOCK: i64 = 8;
/// The consecutive blocks whose largest terms decrease by the ratio 3/4
/// (`_BLOCK_RATIO`) at least before the tail is bounded
/// (`_DECREASING_BLOCKS`).
const DECREASING_BLOCKS: usize = 4;
/// The most terms added by [`direct_sum`] (`_MOST_DIRECT_TERMS`).
const MOST_DIRECT_TERMS: i64 = 2048;
/// The blocks after which [`direct_sum`] gives up a series whose block
/// ratios stay between 3/4 and 1 (`1/n**2`: Euler and Maclaurin sum it)
/// (`_GIVE_UP_BLOCKS`).
const GIVE_UP_BLOCKS: usize = 16;
/// The bits of the working precision of [`direct_sum`] above the precision
/// asked for (the rounding of up to 2048 terms) (`_DIRECT_GUARD`).
const DIRECT_GUARD: i64 = 24;

/// The term of index `k` (unevaluated: `hermite(160, 1)` is not expanded to an
/// integer before its numerical value is taken; a summand with a bound
/// variable of its own by substitution) (`_term_at`).
fn term_at(function: &Basic, i: &Basic, k: i64) -> PolyResult<Basic> {
    let at: Basic = Basic::int(k);
    if function
        .preorder()
        .iter()
        .any(crate::concrete::expr_with_limits::is_expr_with_limits)
    {
        return subs(function, i, &at);
    }
    let rule: std::collections::HashMap<Basic, Basic> = [(i.clone(), at)].into_iter().collect();
    Ok(function.xreplace(&rule))
}

/// The value of `Sum(function, (i, start, oo))` at `prec` bits, its terms
/// added one by one, evaluated at the integers only; `None` unless they
/// decrease geometrically or faster (`direct_sum`).
///
/// The terms are taken in blocks of [`BLOCK`]. When the largest terms `m_j`
/// of the last [`DECREASING_BLOCKS`] blocks decrease by a ratio
/// `m_(j+1)/m_j <= rho <= 3/4` which does not grow, the tail is taken as
/// bounded by `BLOCK*m_J*rho/(1 - rho)`, the geometric series of the blocks
/// after the last one `J` (the largest terms of the blocks, and not the terms,
/// are compared: a term near a zero of an oscillating factor, `hermite(2*n,
/// 1)`, would stop the ratios of consecutive terms), and the sum ends when that
/// bound is below `2**-(prec + 10)` times the sum. The bound is an
/// extrapolation of the ratios seen, which do not grow, and not a proof: a
/// series whose block ratios stay between `3/4` and `1` for [`GIVE_UP_BLOCKS`]
/// blocks (`Sum(1/n**2, (n, 1, oo))`) is not summed here. The terms are
/// evaluated with [`DIRECT_GUARD`] more bits; a sum which cancels more bits
/// than those is `None` (and the cancellation is recorded for `evalf` to raise
/// the precision).
pub fn direct_sum(function: &Basic, i: &Basic, start: i64, prec: usize) -> PolyResult<Option<Complex>> {
    let wp: usize = prec + DIRECT_GUARD as usize;
    let one: Real = real(1, wp);
    let block_ratio: Real = real(3, wp) / real(4, wp);
    let growth: Real = real(17, wp) / real(16, wp);
    let least: Real = two_pow_neg(prec + 10, wp);
    let mut total: Complex = complex(real(0, wp), real(0, wp));
    let mut values: Vec<Complex> = Vec::new();
    let mut maxima: Vec<Real> = Vec::new();
    let mut block: Real = real(0, wp);
    for k in start..start.saturating_add(MOST_DIRECT_TERMS) {
        crate::timeout::check()?;
        let Some(value) = numeric_value(&term_at(function, i, k)?, wp).filter(finite) else {
            return Ok(None);
        };
        let size: Real = at(&modulus(&value), wp);
        total = &total + &value;
        values.push(value);
        if size > block {
            block = size;
        }
        if (k - start + 1) % BLOCK != 0 {
            continue;
        }
        maxima.push(std::mem::replace(&mut block, real(0, wp)));
        if maxima.len() <= DECREASING_BLOCKS {
            continue;
        }
        let last: &[Real] = &maxima[maxima.len() - DECREASING_BLOCKS - 1..];
        if last.iter().any(is_zero_real) {
            continue;
        }
        let ratios: Vec<Real> = last.windows(2).map(|w| &w[1] / &w[0]).collect();
        let mut rho: Real = ratios[0].clone();
        for r in &ratios[1..] {
            if *r > rho {
                rho = r.clone();
            }
        }
        if maxima.len() >= GIVE_UP_BLOCKS && ratios.iter().all(|r| block_ratio < *r && *r <= one) {
            // slower than geometrically with the ratio 3/4 per block (a power
            // of n, for Euler-Maclaurin; not after the peak of terms which
            // grow first, n**20/2**n)
            return Ok(None);
        }
        if rho > block_ratio || ratios[ratios.len() - 1] > &ratios[0] * &growth {
            continue;
        }
        let tail: Real = real(BLOCK, wp) * &last[last.len() - 1] * &rho / (&one - &rho);
        let sum_size: Real = at(&modulus(&total), wp);
        if is_zero_real(&sum_size) || tail > &sum_size * &least {
            continue;
        }
        crate::core::evalf::record_cancellation(&values, &total, prec);
        let mut top: Real = real(0, wp);
        for m in &maxima {
            if *m > top {
                top = m.clone();
            }
        }
        if fastlog(&top) - fastlog(&sum_size) > DIRECT_GUARD - 4 {
            return Ok(None);
        }
        return Ok(Some(total));
    }
    Ok(None)
}

fn finite(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re.repr().is_finite() && im.repr().is_finite()
}

fn modulus(z: &Complex) -> Real {
    let (re, im) = parts(z);
    crate::integrals::quadrature::modulus(&(re, im))
}

/// The most times a sum of Euler and Maclaurin is summed again with more bits
/// for a value which has fewer good bits than asked (`_RESUMMATIONS`).
const RESUMMATIONS: usize = 2;
/// The good bits which a value of Euler and Maclaurin may lack and still be
/// returned (`_SLACK_BITS`).
const SLACK_BITS: i64 = 8;

/// SymPy's Euler-Maclaurin branch of `evalf_sum`. Not SymPy's: the value has no
/// digit below its error. The error is absolute, so that a small value has
/// fewer good bits than asked: when the error reached `2**-prec`, it is summed
/// again with as many more bits as are missing, at most [`RESUMMATIONS`] times,
/// and a value which stays below its error at every precision is `0` (the sum
/// of `(k - 1)/2**k` from 0 was `-6.70016296167952e-23`). When the error did not
/// reach `2**-prec`, a value below its error is `None` and another is returned
/// as SymPy does (`_euler_maclaurin_value`).
fn euler_maclaurin_value(function: &Basic, i: &Basic, a: &Basic, b: &Basic, prec: usize) -> Option<Complex> {
    if matches!(a.head(), Head::NegativeInfinity) {
        return None;
    }
    if !monotone_tail(function, i, &plus(a, 2 * prec as i64).ok()?, b) {
        return None;
    }
    let mut work: usize = prec;
    let mut last: Option<Complex> = None;
    for _ in 0..=RESUMMATIONS {
        let (value, error, converged) = euler_maclaurin_at(function, i, a, b, work)?;
        let size: Real = modulus(&value);
        let below: bool = size <= error;
        // the bits of the value above its absolute error (`_good_bits`)
        let good_bits = || fastlog(&size) - fastlog(&error);
        if is_zero_real(&error) || (!below && good_bits() >= prec as i64 - SLACK_BITS) {
            return Some(value);
        }
        if !converged {
            // (summed again with more bits, the error would not reach its bound either)
            return if below { None } else { Some(value) };
        }
        work += if below {
            prec + 10
        } else {
            (prec as i64 - good_bits()).max(0) as usize + 10
        };
        last = if below { None } else { Some(value) };
    }
    Some(last.unwrap_or_else(|| complex(real(0, prec), real(0, prec))))
}

/// The value of the sum of Euler and Maclaurin at `prec` bits, the size of its
/// estimated error (the first correction left out) and whether that error is
/// below `2**-prec` (`_euler_maclaurin_at`).
fn euler_maclaurin_at(function: &Basic, i: &Basic, a: &Basic, b: &Basic, prec: usize) -> Option<(Complex, Real, bool)> {
    let eps: Basic = Basic::from_rational(Rat::from_parts(Int::ONE, dashu_int::UBig::ONE << prec));
    let bound: Real = two_pow_neg(prec, prec + 10);
    let mut s: Basic = Basic::zero();
    let mut error: Real = real(0, prec + 10);
    for k in 1..5u32 {
        let m: i64 = (1i64 << k) * prec as i64;
        let (sum, err) = euler_maclaurin(function, i, a, b, m, m, &eps, false).ok()??;
        s = sum;
        if matches!(err.head(), Head::NaN) {
            return None;
        }
        let err_value: Complex = value3(&err)?;
        error = modulus(&err_value);
        if error <= bound {
            break;
        }
    }
    let value: Complex = numeric_value(&s, prec + 10)?;
    if !finite(&value) {
        return None;
    }
    let converged: bool = error <= bound;
    Some((value, error, converged))
}

/// Whether `|f|` decreases at sample points of `(lo, hi)`, real and of one
/// sign (`_monotone_tail`).
fn monotone_tail(f: &Basic, i: &Basic, lo: &Basic, hi: &Basic) -> bool {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::real, true)]).0;
    let Ok(g) = subs(f, i, &t) else { return false };
    let p: usize = 60;
    let Some(start) = numeric_value(lo, p) else {
        return false;
    };
    let infinite: bool = matches!(hi.head(), Head::Infinity);
    let end: Option<Complex> = if infinite { None } else { numeric_value(hi, p) };
    if end.is_none() && !infinite {
        return false;
    }
    let a0: Real = parts(&start).0;
    let points: Vec<Real> = match &end {
        Some(e) => {
            let b0: Real = parts(e).0;
            if b0 <= a0 {
                return true;
            }
            (0..=200)
                .map(|k| &a0 + (&b0 - &a0) * real(k, p) / real(200, p))
                .collect()
        }
        None => (0..48).map(|j| &a0 + rint(&(Int::ONE << j), p) - real(1, p)).collect(),
    };
    let tiny: Real = real(1, p) / rint(&Int::from(10_000_000_000i64), p);
    let mut values: Vec<Real> = Vec::new();
    for x in points {
        let z: Complex = complex(x, real(0, p));
        let Some(v) = crate::integrals::evalf::value_at(&g, &t, z, p) else {
            return false;
        };
        if !finite(&v) {
            return false;
        }
        let (re, im) = parts(&v);
        if abs_real(&im) > abs_real(&re) * &tiny {
            return false;
        }
        values.push(re);
    }
    let nonzero: Vec<&Real> = values.iter().filter(|v| !is_zero_real(v)).collect();
    if !nonzero.is_empty() && !(nonzero.iter().all(|v| **v > Real::ZERO) || nonzero.iter().all(|v| **v < Real::ZERO)) {
        return false;
    }
    let slack: Real = real(1, p) + real(1, p) / rint(&Int::from(1_000_000_000_000i64), p);
    values.windows(2).all(|w| abs_real(&w[1]) <= abs_real(&w[0]) * &slack)
}

/// SymPy's `e.evalf(3)` (`_value3`): the precision doubled until two values
/// agree to three digits.
fn value3(e: &Basic) -> Option<Complex> {
    let mut prec: usize = 40;
    let mut low: Complex = numeric_value(e, prec)?;
    while prec < 4000 {
        let high: Complex = numeric_value(e, 2 * prec)?;
        let d: Complex = &high - &low;
        let scale: Real = modulus(&high) / rint(&Int::from(10_000), 2 * prec);
        if modulus(&d) <= scale {
            return Some(high);
        }
        low = high;
        prec *= 2;
    }
    Some(low)
}

fn is_less(e: &Basic, eps: &Real) -> Option<bool> {
    let value: Complex = value3(e)?;
    if !finite(&value) {
        return Some(false);
    }
    Some(modulus(&value) < *eps)
}

/// The blocks of the condensed sum of the tail, at most and at least
/// (`_CONDENSED`, `_CONDENSED_LEAST`).
const CONDENSED: u32 = 20;
const CONDENSED_LEAST: u32 = 5;

/// A bound below `eps` of the sum of the terms from `f(k)` on, or `None`.
/// SymPy stops the direct summation at the first term below `eps`, whatever the
/// terms after it: its `Sum(exp(-i**2), (i, -50, 50)).evalf()` is `0`
/// (sympy-extras#25), and `Sum(1/k**2, (k, 1, oo))` with `eps = 0.1` was
/// `49/36`, 0.28 less than the sum, with the error 1/16 (sympy/sympy#31288,
/// S3).
///
/// For terms which decrease the sum is at most `2**j*|f(k + 2**j - 1)|` summed
/// over `j` (Cauchy's condensation), whose tail is taken as a geometric series;
/// a term which is larger than one before it, at these points, gives `None`
/// (`_negligible_tail`).
fn negligible_tail(f: &Basic, i: &Basic, k: &Basic, b: &Basic, eps: &Real) -> PolyResult<Option<Real>> {
    let p: usize = 80;
    let mut total: Real = real(0, p);
    let mut before: Option<Real> = None;
    let mut block: Real = real(0, p);
    for j in 0..CONDENSED {
        crate::timeout::check()?;
        let weight: i64 = 1i64 << j;
        let point: Basic = plus(k, weight - 1)?;
        if j > 0 && is(&crate::core::add::sub(b, &point)?, Predicate::extended_negative) == Some(true) {
            return Ok(Some(total));
        }
        let Some(value) = value3(&subs(f, i, &point)?).filter(finite) else {
            return Ok(None);
        };
        let size: Real = at(&modulus(&value), p);
        if before.as_ref().is_some_and(|earlier| size > *earlier) {
            return Ok(None);
        }
        let last: Real = std::mem::replace(&mut block, real(weight, p) * &size);
        total += &block;
        if total >= *eps {
            return Ok(None);
        }
        if j >= CONDENSED_LEAST && block <= last / real(2, p) {
            total += &block;
            return Ok(if total < *eps { Some(total) } else { None });
        }
        before = Some(size);
    }
    Ok(None)
}

/// The bound of the terms left as a float, `eps` for one out of its range.
fn tail_error(left: &Real, eps: &Basic) -> PolyResult<Basic> {
    let least: Real = real(1, 80) / rint(&Int::from(10).pow(300), 80);
    if *left <= least {
        return Ok(eps.clone());
    }
    Ok(Basic::float(&crate::core::evalf::real_to_fraction(left)?, 53))
}

/// `Sum(function, (i, a, b)).euler_maclaurin(m, n, eps, eval_integral)`:
/// `(s, e)`, the approximation and the estimated error. With a nonzero `eps`
/// the summation ends when the terms left add up to less than `eps`, their
/// bound being the error, and the corrections end as soon as one is below it; a
/// symbolic term, which is not compared with `eps`, ends nothing
/// (`euler_maclaurin`).
#[allow(clippy::too_many_arguments)]
pub fn euler_maclaurin(
    function: &Basic,
    i: &Basic,
    a: &Basic,
    b: &Basic,
    m: i64,
    n: i64,
    eps: &Basic,
    eval_integral: bool,
) -> PolyResult<Option<(Basic, Basic)>> {
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul, neg};
    let eps_value: Option<Complex> = value3(eps);
    let eps_zero: bool = eps_value.as_ref().map_or(true, |v| v.is_zero());
    let eps_mpf: Real = eps_value.as_ref().map(modulus).unwrap_or_else(|| real(0, 60));
    let mut f: Basic = function.clone();
    let (mut a, mut b): (Basic, Basic) = (a.clone(), b.clone());
    let difference: Basic = sub(&a, &b)?;
    if is(&difference, Predicate::extended_positive) == Some(true) {
        if difference == Basic::one() {
            return Ok(Some((Basic::zero(), Basic::zero())));
        }
        let (na, nb) = (plus(&b, 1)?, plus(&a, -1)?);
        a = na;
        b = nb;
        f = neg(&f)?;
    }
    let at_ = |e: &Basic, v: &Basic| subs(e, i, v);
    let mut s: Basic = Basic::zero();
    let mut m: i64 = m;
    if m != 0 {
        if let (Some(lo), Some(hi)) = (as_int(&a), as_int(&b)) {
            m = m.min(hi - lo + 1);
        }
        let polynomial: bool = crate::core::expr::polynomial_like(
            &f,
            std::slice::from_ref(i),
            crate::core::expr::PolynomialKind::Polynomial,
        ) == Some(true);
        if eps_zero || polynomial {
            let mut terms: Vec<Basic> = Vec::new();
            for k in 0..m {
                crate::timeout::check()?;
                terms.push(at_(&f, &plus(&a, k)?)?);
            }
            s = add(&terms)?;
        } else {
            for k in 0..m {
                crate::timeout::check()?;
                let point: Basic = plus(&a, k)?;
                let term: Basic = at_(&f, &point)?;
                if term != Basic::zero() && is_less(&term, &eps_mpf) == Some(true) {
                    if let Some(left) = negligible_tail(&f, i, &point, &b, &eps_mpf)? {
                        return Ok(Some((s, tail_error(&left, eps)?)));
                    }
                }
                s = add(&[s, term])?;
            }
        }
        if plus(&sub(&b, &a)?, 1)? == Basic::int(m) {
            return Ok(Some((s, Basic::zero())));
        }
        a = plus(&a, m)?;
    }
    let x: Basic = crate::core::symbol::Dummy::new("x", &[]).0;
    let integrand: Basic = at_(&f, &x)?;
    let mut integral: Basic = crate::integrals::integral::integral(&integrand, &x, Some((&a, &b)))?;
    if eval_integral {
        integral = crate::core::function::doit(&integral)?;
    }
    s = add(&[s, integral])?;
    let infinite_b: bool = matches!(b.head(), Head::Infinity);
    let fpoint = |e: &Basic| -> PolyResult<(Basic, Basic)> {
        if infinite_b {
            return Ok((at_(e, &a)?, Basic::zero()));
        }
        Ok((at_(e, &a)?, at_(e, &b)?))
    };
    let (fa, fb) = fpoint(&f)?;
    let iterm: Basic = div(&add(&[fa, fb])?, &Basic::int(2))?;
    let mut g: Basic = crate::core::function::derivative(&f, i)?;
    let mut term: Basic = Basic::zero();
    for k in 1..=n + 1 {
        crate::timeout::check()?;
        let (ga, gb) = fpoint(&g)?;
        let coefficient: Basic = div(
            &crate::functions::combinatorial::numbers::bernoulli(&Basic::int(2 * k), None)?,
            &crate::functions::combinatorial::factorials::factorial(&Basic::int(2 * k))?,
        )?;
        term = mul(&[coefficient, sub(&gb, &ga)?])?;
        if k > n {
            break;
        }
        if !eps_zero && term != Basic::zero() {
            if matches!(term.head(), Head::NaN) {
                return Ok(Some((Basic::nan(), Basic::nan())));
            }
            if let Some(value) = value3(&term) {
                if modulus(&value) < eps_mpf {
                    break;
                }
            }
        }
        s = add(&[s, term.clone()])?;
        g = crate::core::function::derivative(&crate::core::function::derivative(&g, i)?, i)?;
    }
    Ok(Some((
        add(&[s, iterm])?,
        crate::functions::elementary::complexes::abs_(&term)?,
    )))
}

/// The most factors which the numerical value of a `Product` multiplies one
/// by one (`_DIRECT_FACTORS`).
const DIRECT_FACTORS: i64 = 10000;

/// The value of a `Product` node in `numeric_value`
/// (`Product._numeric_node`, SymPy's `evalf_prod`): the product with integer
/// bounds, term by term; the other products stay (`Product(n, (n, 1,
/// 4)).evalf()` was the node, sympy/sympy#30925).
pub fn product_value(e: &Basic, prec: usize) -> Option<Complex> {
    let lims = crate::concrete::expr_with_limits::limits(e);
    if lims.len() != 1 {
        return None;
    }
    let (i, a, b) = &lims[0];
    let bound = |e: &Basic| -> Option<Int> {
        let e: Basic = crate::core::function::doit(e).ok()?;
        if !crate::core::expr::is_integer_class(&e) {
            return None;
        }
        e.as_rational().map(crate::numbers::numer)
    };
    let (a, b): (Int, Int) = (bound(a)?, bound(b)?);
    let count: i64 = i64::try_from(&b - &a).ok()?;
    if !(-1..DIRECT_FACTORS).contains(&count) {
        return None;
    }
    let work: usize = prec + 10 + crate::numbers::bits(&Int::from(count + 2)) as usize;
    let mut total: Complex = crate::core::evalf::complex_real(real_int(&Int::ONE, work), work);
    for k in 0..=count {
        let at: Basic = Basic::from_rational(crate::numbers::rat_from_int(&(&a + Int::from(k))));
        let factor: Basic = crate::core::subs::subs(&e.args()[0], i, &at).ok()?;
        if !crate::core::expr::is_expr(&factor) {
            return None;
        }
        let value: Complex = numeric_value(&factor, work)?;
        total = &total * &value;
    }
    Some(total)
}

/// The value of a `Sum` node in `numeric_value` (`Sum._numeric_node`): one
/// limit only.
pub fn sum_value(e: &Basic, prec: usize) -> Option<Complex> {
    let lims = crate::concrete::expr_with_limits::limits(e);
    if lims.len() != 1 {
        return None;
    }
    let (i, a, b) = &lims[0];
    // (the limits evaluated: with the unevaluated upper limit -1 + 1, no
    // integer, the Euler-Maclaurin summation added its 2*prec terms past it,
    // 1/k! summed to e instead of 1)
    let a: Basic = crate::core::function::doit(a).ok()?;
    let b: Basic = crate::core::function::doit(b).ok()?;
    evalf_sum(&e.args()[0], i, &a, &b, prec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    fn value(text: &str, prec: usize) -> f64 {
        let k: Basic = parse("k", true).unwrap();
        let f: Basic = parse(text, true).unwrap();
        let found: Complex = euler_maclaurin_value(&f, &k, &Basic::zero(), &Basic::oo(), prec).unwrap();
        parts(&found).0.to_f64().value()
    }

    #[test]
    fn a_value_below_its_error_is_zero() {
        // the rounding noise of the method, -6.0e-20 at 63 bits, was printed as digits
        for prec in [53, 63, 100] {
            assert_eq!(value("(k - 1)/2**k", prec), 0.0);
        }
    }

    #[test]
    fn a_small_sum_keeps_its_digits() {
        let found: f64 = value("(k - 1)/2**k + 1/(10**25*2**k)", 53);
        assert!((found - 2e-25).abs() < 2e-39, "{}", found);
        let found: f64 = value("1/(k**2 + 1)", 53);
        assert!((found - 2.076674047468581).abs() < 1e-14, "{}", found);
    }

    #[test]
    fn terms_at_the_integers() {
        // Bernoulli's alternating series: Euler and Maclaurin's summation evaluates (-1)**k between the integers
        let k: Basic = parse("k", true).unwrap();
        let sum = |text: &str, start: i64| direct_sum(&parse(text, true).unwrap(), &k, start, 53).unwrap();
        let found: Complex = sum("(-1)**(k + 1)/k**k", 1).unwrap();
        assert!((parts(&found).0.to_f64().value() - 0.783430510712134).abs() < 1e-14);
        // left to Euler and Maclaurin, or without a value
        assert!(sum("1/k**2", 1).is_none());
        assert!(sum("(-1)**k/(k + 1)", 0).is_none());
    }
}
