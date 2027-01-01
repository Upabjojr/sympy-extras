//! Port of `sympy_extras/solvers/exponential_diophantine.py`: Pillai's
//! equation `r a**x - s b**y = c`, the integer zeros of exponential
//! polynomials, sums of powers (`S`-unit equations such as `a**x + b**y =
//! c**z`) and equations of Ramanujan–Nagell type `X**2 + D = K c**n`.
//!
//! **Pillai's equation.** For multiplicatively dependent bases the
//! equation is a question about powers of one integer; otherwise the
//! linear form in logarithms `x log a - y log b (+ log(r/s))` bounds the
//! exponents by the theorem of Baker and Wüstholz, the bound is reduced by
//! the continued fraction of `log b/log a` (Legendre) or by the lemma of
//! Baker and Davenport (in the form of Dujella and Pethő) for three
//! logarithms, and the remaining exponents are tried in exact integer
//! arithmetic: the list of solutions is complete.
//!
//! The floating-point steps (the logarithms, the partial quotients) run on
//! `dashu-float` instead of `mpmath`, at the binary precision of the same
//! numbers of decimal digits; the bounds keep their safety margins and the
//! partial quotients are checked at twice the digits, so the solutions are
//! those of Python.
//!
//! **Exponential polynomials.** All the integers `n` with
//! `sum p_i(n) a_i**n = 0` for polynomials `p_i` with rational
//! coefficients and distinct positive rational bases `a_i`: beyond an
//! explicit bound the term of the largest base dominates wherever its
//! polynomial does not vanish.
//!
//! **Sums of powers.** [`power_sum_solutions`]: the directions along which
//! all the terms scale alike are split off as families; the rest is a
//! linear system of valuations, Pillai's equation, equal valuations at the
//! shared primes, or a sieve by congruences modulo prime powers which bounds
//! one exponent.
//!
//! **Two cancelling pairs.** `c1 a**x + c2 a**z + c3 b**y + c4 b**w = 0` with
//! coprime bases and pairs which cancel (`-c2/c1` a power of `a`, `-c4/c3` one of
//! `b`; `2**x + 3**y = 2**z + 3**w`) has the family on which both pairs vanish,
//! with all the exponents large, so that no congruence bounds them. After shifting
//! `z` and `w` it is `C (a**x - a**z) = D (b**w - b**y)`;
//! [`cancelling_pair_solutions`] finds the other solutions, `C a**z (a**u - 1) = D
//! b**y (b**v - 1)` with `u, v >= 1`: the valuations at the primes of `a` and `b`
//! (lifting the exponent) make `z` and `y` logarithmic in `v` and `u`, so that `C
//! a**X - D b**Y` is at most polynomial in the exponents, and Baker's method with
//! continued fractions bounds them, as for Pillai's equation with a constant which
//! grows slowly.
//!
//! **Ramanujan–Nagell equations.** [`ramanujan_nagell`]: classes of
//! solutions of Pell equations, a term of a binary recurrence being a power
//! only below a bound of Baker and Wüstholz, reduced as above.
//!
//! References
//! ==========
//!
//! 1. A. Baker, G. Wüstholz, *Logarithmic forms and group varieties*,
//!    Journal für die reine und angewandte Mathematik 442 (1993), 19-62.
//! 2. B. M. M. de Weger, *Algorithms for Diophantine equations*, CWI Tract
//!    65, 1989, Chapters 3 and 4.
//! 3. A. Dujella, A. Pethő, *A generalization of a theorem of Baker and
//!    Davenport*, Quarterly Journal of Mathematics 49 (1998), 291-306.
//! 4. Cs. Bertók, L. Hajdu, *A Hasse-type principle for exponential
//!    Diophantine equations and its applications*, Mathematics of
//!    Computation 85 (2016), 849-860.
//! 5. K. Mahler, *Zur Approximation algebraischer Zahlen I*, Mathematische
//!    Annalen 107 (1933), 691-730.
//! 6. T. Nagell, *Introduction to Number Theory*, Wiley, 1951.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use crate::core::evalf::{real_int, real_rat, Real};
use crate::error::{arithmetic_error, value_error, PolyError, PolyResult};
use crate::ntheory::primetest::powmod;
use crate::ntheory::{divisors, factorint, primerange};
use crate::numbers::*;
use crate::polys::domains::QQ;
use crate::polys::rootisolation::dup_isolate_real_roots_sqf;
use crate::polys::sqfreetools::dup_sqf_part;
use crate::solvers::integers::{hermite_normal_form_with_transform, IntMatrix};
use crate::solvers::thue_equation::AtPrecision;

/// How many convergents beyond the first large enough one are tried in the
/// reduction with three logarithms.
const CONVERGENTS: usize = 60;

/// A term `p(n) * base**n`: the coefficients of `p` (highest degree first)
/// and the positive rational base.
pub type ExponentialTerm = (Vec<Rat>, Rat);

// ---------------------------------------------------------------------------
// the floating-point helpers (mpmath's workdps)

/// mpmath's `dps_to_prec`: the bits of a precision of `dps` decimal digits.
fn dps_to_prec(dps: usize) -> usize {
    std::cmp::max(1, (((dps + 1) as f64) * std::f64::consts::LOG2_10).round() as usize)
}

/// Floats at a fixed precision.
struct Floats {
    prec: usize,
}

impl Floats {
    fn digits(dps: usize) -> Floats {
        Floats { prec: dps_to_prec(dps) }
    }

    fn int(&self, n: &Int) -> Real {
        real_int(n, self.prec)
    }

    fn small(&self, n: i64) -> Real {
        self.int(&Int::from(n))
    }

    fn rational(&self, r: &Rat) -> Real {
        real_rat(r, self.prec).with_precision(self.prec).value()
    }

    fn ln_int(&self, n: &Int) -> Real {
        self.int(n).ln()
    }

    fn max(&self, a: Real, b: Real) -> Real {
        if a >= b {
            a
        } else {
            b
        }
    }

    fn one(&self) -> Real {
        self.small(1)
    }
}

fn floor_int(x: &Real) -> Int {
    x.floor().to_int().value()
}

fn ceil_int(x: &Real) -> Int {
    x.ceil().to_int().value()
}

fn abs_real(x: Real) -> Real {
    if x < Real::ZERO {
        -x
    } else {
        x
    }
}

/// The decimal length of a non-negative integer (Python's `len(str(n))`).
fn decimal_length(n: &Int) -> usize {
    n.to_string().trim_start_matches('-').len()
}

fn to_usize(n: &Int) -> PolyResult<usize> {
    usize::try_from(n.clone()).map_err(|_| arithmetic_error(format!("the bound {} is too large", n)))
}

// ---------------------------------------------------------------------------
// Pillai's equation

/// `x >= 0` with `base**x == value`, or `None`.
pub(crate) fn exponent_of(value: &Int, base: &Int) -> Option<u64> {
    if *value < Int::ONE {
        return None;
    }
    let mut value: Int = value.clone();
    let mut x: u64 = 0;
    loop {
        let (q, r) = div_mod_floor(&value, base);
        if !r.is_zero() {
            break;
        }
        value = q;
        x += 1;
    }
    if value == Int::ONE {
        Some(x)
    } else {
        None
    }
}

/// `(g, i, j)` with `a = g**i` and `b = g**j` when `a` and `b` are
/// multiplicatively dependent, `None` otherwise.
fn common_base(a: &Int, b: &Int) -> Option<(Int, u64, u64)> {
    let (fa, fb) = (factorint(a, None), factorint(b, None));
    if !fa.keys().eq(fb.keys()) {
        return None;
    }
    let gcd_u = |x: u64, y: u64| -> u64 {
        let (mut x, mut y) = (x, y);
        while y != 0 {
            let t = x % y;
            x = y;
            y = t;
        }
        x
    };
    let ea: u64 = fa.values().fold(0, |g, e| gcd_u(g, *e));
    let eb: u64 = fb.values().fold(0, |g, e| gcd_u(g, *e));
    // a = ra**ea and b = rb**eb with ra, rb not perfect powers: dependent
    // exactly when ra == rb
    if fa.iter().any(|(p, e)| e * eb != fb[p] * ea) {
        return None;
    }
    let mut g: Int = Int::ONE;
    for (p, e) in &fa {
        g *= p.pow((e / ea) as usize);
    }
    Some((g, ea, eb))
}

/// The solutions of `g**(i x) - g**(j y) = c`.
fn dependent_solutions(g: &Int, i: u64, j: u64, c: &Int) -> Vec<(u64, u64)> {
    let mut solutions: Vec<(u64, u64)> = Vec::new();
    let size: Int = abs(c);
    let mut v: u64 = 0;
    while g.pow(v as usize) <= size {
        let mut w: u64 = 1;
        while g.pow(w as usize) - Int::ONE <= size {
            if g.pow(v as usize) * (g.pow(w as usize) - Int::ONE) == size {
                // the larger exponent is v + w
                let (u, low) = if *c > Int::ZERO { (v + w, v) } else { (v, v + w) };
                if u % i == 0 && low % j == 0 {
                    solutions.push((u / i, low / j));
                }
            }
            w += 1;
        }
        v += 1;
    }
    solutions
}

/// `Y0` such that no solution with `x, y >= 1` and `b**y >= 2 |c|` has
/// `y >= Y0` (Baker–Wüstholz for two logarithms).
fn baker_bound(a: &Int, b: &Int, c: &Int) -> PolyResult<Int> {
    let f: Floats = Floats::digits(50);
    let (log_a, log_b) = (f.ln_int(a), f.ln_int(b));
    let constant: Real = f.int(&(Int::from(18 * 6 * 8) * Int::from(32u8).pow(4)))
        * f.small(4).ln()
        * f.max(log_a.clone(), f.one())
        * f.max(log_b.clone(), f.one());
    let kappa: Real = f.max(f.one(), (&log_b + f.one()) / &log_a);
    let offset: Real = f.ln_int(&(Int::from(2u8) * abs(c)));
    // y log b - log(2 |c|) < C max(log(kappa y), 1): the largest solution of
    // the equality, by iteration from above
    let mut y: Real = f.int(&Int::from(10u8).pow(40));
    for _ in 0..200 {
        y = (&constant * f.max((&kappa * &y).ln(), f.one()) + &offset) / &log_b;
    }
    let bound: Int = ceil_int(&(y * f.rational(&rat(1001, 1000)))) + Int::from(2u8);
    let bound_real: Real = f.int(&bound);
    // beyond the bound the left-hand side grows faster
    if !(bound_real > &constant / &log_b
        && &bound_real * &log_b - &offset > &constant * f.max((&kappa * &bound_real).ln(), f.one()))
    {
        return Err(arithmetic_error("the Baker bound was not established".to_string()));
    }
    Ok(bound)
}

/// The partial quotients `a_0, ..., a_k` of `log b/log a`, `k` the first
/// index with a denominator `q_k >= limit`.
fn partial_quotients(a: &Int, b: &Int, limit: &Int, digits: usize) -> PolyResult<Vec<Int>> {
    let f: Floats = Floats::digits(digits);
    let mut theta: Real = f.ln_int(b) / f.ln_int(a);
    let mut quotients: Vec<Int> = Vec::new();
    let (mut q_previous, mut q): (Int, Int) = (Int::ONE, Int::ZERO);
    loop {
        let term: Int = floor_int(&theta);
        quotients.push(term.clone());
        let next: Int = &term * &q + &q_previous;
        q_previous = q;
        q = next;
        if q >= *limit {
            return Ok(quotients);
        }
        let fraction: Real = theta - f.int(&term);
        if fraction == Real::ZERO {
            return Err(arithmetic_error("the continued fraction ended".to_string()));
        }
        theta = f.one() / fraction;
    }
}

/// The digits at which the partial quotients are given up (they start at
/// three times the digits of the bound, plus 60) (`_MAX_QUOTIENT_DIGITS`).
const MAX_QUOTIENT_DIGITS: usize = 1 << 16;

/// [`partial_quotients`] with digits enough for them: the same at twice the
/// digits. `ArithmeticError` when they are not settled at
/// [`MAX_QUOTIENT_DIGITS`] digits (the loop had no end: each round doubles
/// the digits and the cost of the logarithms with them)
/// (`_settled_quotients`).
fn stable_partial_quotients(a: &Int, b: &Int, limit: &Int) -> PolyResult<Vec<Int>> {
    let start: usize = 3 * decimal_length(limit) + 60;
    let mut digits: usize = start;
    let mut quotients: Vec<Int> = partial_quotients(a, b, limit, digits)?;
    while quotients != partial_quotients(a, b, limit, 2 * digits)? {
        // not enough digits for these partial quotients
        digits *= 2;
        if digits > MAX_QUOTIENT_DIGITS.max(8 * start) {
            return Err(arithmetic_error(format!(
                "the partial quotients of log({})/log({}) are not settled at {} digits",
                b, a, digits
            )));
        }
        quotients = partial_quotients(a, b, limit, digits)?;
    }
    Ok(quotients)
}

fn largest_after_first(quotients: &[Int]) -> PolyResult<Int> {
    quotients[1..]
        .iter()
        .max()
        .cloned()
        .ok_or_else(|| value_error("max() arg is an empty sequence".to_string()))
}

/// A bound on `y` for the solutions with `x, y >= 1` and `b**y >= 2 |c|`,
/// from the continued fraction of `log b/log a`.
fn reduced_bound(a: &Int, b: &Int, c: &Int, bound: &Int) -> PolyResult<Int> {
    let quotients: Vec<Int> = stable_partial_quotients(a, b, bound)?;
    let largest: Int = largest_after_first(&quotients)?;
    let f: Floats = Floats::digits(50);
    let (log_a, log_b) = (f.ln_int(a), f.ln_int(b));
    // x/y a convergent: b**y < 2 |c| (A + 2) Y0/log a
    let product: Int = Int::from(2u8) * abs(c) * (&largest + Int::from(2u8)) * bound;
    let y: Int = ceil_int(&((f.int(&product) / &log_a).ln() / &log_b)) + Int::ONE;
    // x/y no convergent: b**y <= 4 |c| y/log a, false from some y on; with
    // log a > 1/2 it is enough that b**y > 8 |c| y
    let mut small: usize = 1;
    while b.pow(small) <= Int::from(8u8) * abs(c) * Int::from(small) {
        small += 1;
    }
    Ok(std::cmp::max(y, Int::from(small)))
}

/// `(k, i, j)` with `k > 0` and `(r/s)**k = a**i b**j` when `r/s` is
/// multiplicatively dependent on the independent `a` and `b`, `None`
/// otherwise.
fn dependence(a: &Int, b: &Int, r: &Int, s: &Int) -> Option<(Int, Int, Int)> {
    let (fa, fb) = (factorint(a, None), factorint(b, None));
    let mut exponents: BTreeMap<Int, i64> = BTreeMap::new();
    for (prime, e) in factorint(r, None) {
        *exponents.entry(prime).or_insert(0) += e as i64;
    }
    for (prime, e) in factorint(s, None) {
        *exponents.entry(prime).or_insert(0) -= e as i64;
    }
    let primes: BTreeSet<Int> = fa.keys().chain(fb.keys()).cloned().collect();
    if exponents.iter().any(|(prime, e)| *e != 0 && !primes.contains(prime)) {
        return None;
    }
    let get = |map: &BTreeMap<Int, u64>, p: &Int| -> i64 { map.get(p).map_or(0, |e| *e as i64) };
    for p1 in &primes {
        for p2 in &primes {
            let determinant: i64 = get(&fa, p1) * get(&fb, p2) - get(&fa, p2) * get(&fb, p1);
            if determinant == 0 {
                continue;
            }
            let e1: i64 = exponents.get(p1).copied().unwrap_or(0);
            let e2: i64 = exponents.get(p2).copied().unwrap_or(0);
            let u: Rat = rat(e1 * get(&fb, p2) - e2 * get(&fb, p1), determinant);
            let v: Rat = rat(get(&fa, p1) * e2 - get(&fa, p2) * e1, determinant);
            for prime in &primes {
                let value: Rat = &u * rat(get(&fa, prime), 1) + &v * rat(get(&fb, prime), 1);
                if value != rat(exponents.get(prime).copied().unwrap_or(0), 1) {
                    return None;
                }
            }
            let k: Int = lcm(&denom(&u), &denom(&v));
            let scale: Rat = rat_from_int(&k);
            return Some((k.clone(), numer(&(&u * &scale)), numer(&(&v * &scale))));
        }
    }
    None
}

/// `(Y0, M)`: no solution of `r a**x - s b**y = c` with `y >= 1` and
/// `s b**y >= 2 |c|` has `y >= Y0`, and those below have `x <= M`
/// (Baker–Wüstholz for the three logarithms of `a`, `b` and `r/s`).
fn three_logarithms_baker(a: &Int, b: &Int, c: &Int, r: &Int, s: &Int) -> PolyResult<(Int, Int)> {
    let f: Floats = Floats::digits(50);
    let (log_a, log_b) = (f.ln_int(a), f.ln_int(b));
    let log_ratio: Real = abs_real((f.int(r) / f.int(s)).ln());
    let largest: &Int = if r > s { r } else { s };
    let constant: Real = f.int(&(Int::from(18 * 24 * 81) * Int::from(32u8).pow(5)))
        * f.small(6).ln()
        * f.max(log_a.clone(), f.one())
        * f.max(log_b.clone(), f.one())
        * f.max(f.ln_int(largest), f.one());
    let kappa: Real = f.max(f.one(), (&log_b + &log_ratio + f.one()) / &log_a);
    let offset: Real = f.ln_int(&(Int::from(2u8) * abs(c))) - f.ln_int(s);
    let mut y: Real = f.int(&Int::from(10u8).pow(60));
    for _ in 0..300 {
        y = (&constant * f.max((&kappa * &y).ln(), f.one()) + &offset) / &log_b;
    }
    let bound: Int = ceil_int(&(y * f.rational(&rat(1001, 1000)))) + Int::from(2u8);
    let bound_real: Real = f.int(&bound);
    if !(bound_real > &constant / &log_b
        && &bound_real * &log_b - &offset > &constant * f.max((&kappa * &bound_real).ln(), f.one()))
    {
        return Err(arithmetic_error("the Baker bound was not established".to_string()));
    }
    let largest_x: Int = ceil_int(&(&kappa * &bound_real)) + Int::ONE;
    Ok((bound, largest_x))
}

/// A bound on `y` when `(r/s)**k = a**i b**j`: the form has two logarithms
/// and continued fractions do.
fn dependent_coefficient_bound(a: &Int, b: &Int, c: &Int, s: &Int, k: &Int, j: &Int, bound: &Int) -> PolyResult<Int> {
    let largest: Int = k * bound + abs(j) + Int::ONE;
    let quotients: Vec<Int> = stable_partial_quotients(a, b, &largest)?;
    let top: Int = largest_after_first(&quotients)?;
    let f: Floats = Floats::digits(50);
    let product: Int = Int::from(2u8) * k * abs(c) * (&top + Int::from(2u8)) * &largest;
    let argument: Real = f.int(&product) / (f.int(s) * f.ln_int(a));
    let y: Int = ceil_int(&(argument.ln() / f.ln_int(b))) + Int::ONE;
    let mut small: usize = 1;
    while s * b.pow(small) <= Int::from(8u8) * k * abs(c) * (k * Int::from(small) + abs(j)) {
        small += 1;
    }
    Ok(std::cmp::max(std::cmp::max(y, Int::from(small)), abs(j) + Int::ONE))
}

/// A bound on `y` for the solutions of `r a**x - s b**y = c` with `y >= 1`
/// and `s b**y >= 2 |c|`, `r != s` coprime (the lemma of Baker and
/// Davenport in the form of Dujella and Pethő).
fn three_logarithms_bound(a: &Int, b: &Int, c: &Int, r: &Int, s: &Int) -> PolyResult<Int> {
    let (bound, largest_x) = three_logarithms_baker(a, b, c, r, s)?;
    if let Some((k, _, j)) = dependence(a, b, r, s) {
        return dependent_coefficient_bound(a, b, c, s, &k, &j, &bound);
    }
    let digits: usize = 2 * decimal_length(&largest_x) + 260;
    let f: Floats = Floats::digits(digits);
    let log_b: Real = f.ln_int(b);
    let theta: Real = f.ln_int(a) / &log_b;
    let mu: Real = (f.int(r) / f.int(s)).ln() / &log_b;
    let weight: Real = f.int(&(Int::from(2u8) * abs(c))) / (f.int(s) * &log_b);
    let tolerance: Real = f.one() / f.int(&Int::from(10u8).pow(30));
    let largest_x_real: Real = f.int(&largest_x);
    let six_x: Int = Int::from(6u8) * &largest_x;
    let mut rest: Real = theta.clone();
    let (mut q_previous, mut q): (Int, Int) = (Int::ONE, Int::ZERO);
    let mut tried: usize = 0;
    while tried < CONVERGENTS {
        let term: Int = floor_int(&rest);
        let next: Int = &term * &q + &q_previous;
        q_previous = q;
        q = next;
        let fraction: Real = rest - f.int(&term);
        if fraction == Real::ZERO {
            break;
        }
        rest = f.one() / fraction;
        if q <= six_x {
            continue;
        }
        tried += 1;
        if decimal_length(&q) + 40 > digits / 2 {
            break;
        }
        let q_real: Real = f.int(&q);
        let q_mu: Real = &q_real * &mu;
        let q_theta: Real = &q_real * &theta;
        let nearest_mu: Real = f.int(&q_mu.round().to_int().value());
        let nearest_theta: Real = f.int(&q_theta.round().to_int().value());
        let eps: Real = abs_real(&q_mu - nearest_mu) - &largest_x_real * abs_real(&q_theta - nearest_theta);
        if eps > tolerance {
            return Ok(floor_int(&((&weight * &q_real / eps).ln() / &log_b)) + Int::from(2u8));
        }
    }
    Err(arithmetic_error(format!(
        "the reduction with the convergents of log {}/log {} fails for {}/{}",
        a, b, r, s
    )))
}

/// All the pairs of integers `x, y >= 0` with `r*a**x - s*b**y == c`, for
/// integers `a, b >= 2`, `r, s >= 1` and `c != 0`, sorted; the list is
/// complete. `ValueError` for other arguments.
pub fn pillai(a: &Int, b: &Int, c: &Int, r: &Int, s: &Int) -> PolyResult<Vec<(u64, u64)>> {
    let two: Int = Int::from(2u8);
    if *a < two || *b < two {
        return Err(value_error("the bases must be at least 2".to_string()));
    }
    if *r < Int::ONE || *s < Int::ONE {
        return Err(value_error("the coefficients must be positive".to_string()));
    }
    if c.is_zero() {
        return Err(value_error(
            "c must not be zero (a**x = b**y has (0, 0) and, for dependent bases, infinitely many solutions)"
                .to_string(),
        ));
    }
    let common_factor: Int = gcd(r, s);
    if !mod_floor(c, &common_factor).is_zero() {
        return Ok(Vec::new());
    }
    let (r, s, c) = (
        div_floor(r, &common_factor),
        div_floor(s, &common_factor),
        div_floor(c, &common_factor),
    );
    let mut solutions: BTreeSet<(u64, u64)> = BTreeSet::new();
    let common: Option<(Int, u64, u64)> = common_base(a, b);
    if let Some((g, i, j)) = &common {
        if r == Int::ONE && s == Int::ONE {
            return Ok(dependent_solutions(g, *i, *j, &c)
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect());
        }
        // a = g**i, b = g**j: the smaller of g**(i x), g**(j y) divides c
        let (mut x, mut power): (u64, Int) = (0, Int::ONE);
        while power <= abs(&c) {
            let (quotient, remainder) = div_mod_floor(&(&r * &power - &c), &s);
            if remainder.is_zero() {
                if let Some(y) = exponent_of(&quotient, b) {
                    solutions.insert((x, y));
                }
            }
            x += 1;
            power *= a;
        }
        let (mut y, mut power): (u64, Int) = (0, Int::ONE);
        while power <= abs(&c) {
            let (quotient, remainder) = div_mod_floor(&(&c + &s * &power), &r);
            if remainder.is_zero() {
                if let Some(x) = exponent_of(&quotient, a) {
                    solutions.insert((x, y));
                }
            }
            y += 1;
            power *= b;
        }
        return Ok(solutions.into_iter().collect());
    }
    let mut limit: Int = if r == Int::ONE && s == Int::ONE {
        reduced_bound(a, b, &c, &baker_bound(a, b, &c)?)?
    } else {
        three_logarithms_bound(a, b, &c, &r, &s)?
    };
    // the y with s b**y < 2 |c| are not covered by the bounds
    while &s * b.pow(to_usize(&limit)?) < &two * abs(&c) {
        limit += Int::ONE;
    }
    let mut power: Int = Int::ONE;
    for y in 0..=to_usize(&limit)? as u64 {
        let (quotient, remainder) = div_mod_floor(&(&c + &s * &power), &r);
        if remainder.is_zero() {
            if let Some(x) = exponent_of(&quotient, a) {
                solutions.insert((x, y));
            }
        }
        power *= b;
    }
    Ok(solutions.into_iter().collect())
}

// ---------------------------------------------------------------------------
// exponential polynomials

fn evaluate(p: &[Rat], n: i64) -> Rat {
    evaluate_at(p, &rat(n, 1))
}

/// The value of a polynomial (`_evaluate`).
pub(crate) fn evaluate_at(p: &[Rat], point: &Rat) -> Rat {
    let mut value: Rat = Rat::ZERO;
    for coefficient in p {
        value = value * point + coefficient;
    }
    value
}

/// The terms with equal bases added, the zero terms dropped, sorted by
/// decreasing base; `ValueError` for a base which is not positive.
fn merged(terms: &[ExponentialTerm]) -> PolyResult<Vec<ExponentialTerm>> {
    let mut by_base: BTreeMap<Rat, Vec<Rat>> = BTreeMap::new();
    for (p, base) in terms {
        if *base <= Rat::ZERO {
            return Err(value_error("the bases must be positive".to_string()));
        }
        let current: Vec<Rat> = by_base.get(base).cloned().unwrap_or_default();
        let size: usize = std::cmp::max(current.len(), p.len());
        let mut total: Vec<Rat> = vec![Rat::ZERO; size];
        for (k, coefficient) in current.iter().rev().enumerate() {
            total[size - 1 - k] += coefficient;
        }
        for (k, coefficient) in p.iter().rev().enumerate() {
            total[size - 1 - k] += coefficient;
        }
        let start: usize = total.iter().position(|c| !c.is_zero()).unwrap_or(total.len());
        by_base.insert(base.clone(), total[start..].to_vec());
    }
    Ok(by_base
        .into_iter()
        .rev()
        .filter(|(_, p)| !p.is_empty())
        .map(|(base, p)| (p, base))
        .collect())
}

fn floor_rat(v: &Rat) -> Int {
    div_floor(&numer(v), &denom(v))
}

fn ceil_rat(v: &Rat) -> Int {
    -floor_rat(&-v)
}

fn small_int(n: &Int) -> PolyResult<i64> {
    i64::try_from(n.clone()).map_err(|_| arithmetic_error(format!("the root bound {} is too large", n)))
}

/// The integer roots of a nonzero polynomial: its real roots are isolated
/// in intervals shorter than one, whose integers are tried (`_integer_roots`).
pub(crate) fn integer_roots(p: &[Rat]) -> PolyResult<Vec<Int>> {
    if p.len() <= 1 {
        return Ok(Vec::new());
    }
    let mut found: BTreeSet<Int> = BTreeSet::new();
    for (low, high) in dup_isolate_real_roots_sqf(&dup_sqf_part(p, &QQ), Some(&rat(1, 2))) {
        let mut candidate: Int = floor_rat(&low);
        let last: Int = ceil_rat(&high);
        while candidate <= last {
            if evaluate_at(p, &rat_from_int(&candidate)).is_zero() {
                found.insert(candidate.clone());
            }
            candidate += Int::ONE;
        }
    }
    Ok(found.into_iter().collect())
}

fn rat_abs(v: &Rat) -> Rat {
    if *v < Rat::ZERO {
        -v
    } else {
        v.clone()
    }
}

fn rat_pow(v: &Rat, n: usize) -> Rat {
    rat_from_parts(numer(v).pow(n), denom(v).pow(n))
}

/// `N >= 1` such that for every integer `n >= N` which is not a root of the
/// polynomial of the first term (the largest base), that term is larger in
/// absolute value than the sum of the others.
fn dominance_bound(terms: &[ExponentialTerm]) -> PolyResult<i64> {
    let (lead, base) = &terms[0];
    let mut denominator: Int = Int::ONE;
    for c in lead {
        denominator = lcm(&denominator, &denom(c));
    }
    let ratio: Rat = base / &terms[1].1;
    let excess: usize = terms[1..].iter().map(|(q, _)| q.len() - 1).max().expect("other terms");
    let mut norm: Rat = Rat::ZERO;
    for (q, _) in &terms[1..] {
        for c in q {
            norm += rat_abs(c);
        }
    }
    let weight: Rat = rat_from_int(&denominator) * norm;
    // log(ratio) >= 1 - 1/ratio
    let quotient: Rat = rat(excess as i64, 1) / (Rat::ONE - recip(&ratio));
    let mut n: i64 = std::cmp::max(small_int(&floor_rat(&quotient))? + 1, 1);
    while rat_pow(&ratio, n as usize) <= &weight * rat_pow(&rat(n, 1), excess) {
        n *= 2;
    }
    Ok(n)
}

/// The integers `n >= 0` at which the sum of the terms (merged, by
/// decreasing base, not empty) vanishes.
fn nonnegative_zeros(terms: &[ExponentialTerm]) -> PolyResult<Vec<i64>> {
    let lead: &[Rat] = &terms[0].0;
    if terms.len() == 1 {
        return integer_roots(lead)?
            .iter()
            .filter(|n| !is_negative(n))
            .map(small_int)
            .collect();
    }
    let bound: i64 = dominance_bound(terms)?;
    let mut zeros: Vec<i64> = Vec::new();
    let mut powers: Vec<Rat> = vec![Rat::ONE; terms.len()];
    for n in 0..bound {
        let mut total: Rat = Rat::ZERO;
        for ((q, _), power) in terms.iter().zip(&powers) {
            total += evaluate(q, n) * power;
        }
        if total.is_zero() {
            zeros.push(n);
        }
        powers = powers
            .iter()
            .zip(terms)
            .map(|(power, (_, base))| power * base)
            .collect();
    }
    // beyond the bound the sum can vanish only where the first polynomial
    // does, and there it is the sum of the other terms
    for n in nonnegative_zeros(&terms[1..])? {
        if n >= bound && evaluate(lead, n).is_zero() {
            zeros.push(n);
        }
    }
    Ok(zeros)
}

/// All the integers `n` (of either sign) with `sum p_i(n) a_i**n == 0`;
/// terms with the same base are added. `ValueError` when the sum is
/// identically zero or a base is not positive.
pub fn exponential_polynomial_roots(terms: &[ExponentialTerm]) -> PolyResult<Vec<i64>> {
    let merged_terms: Vec<ExponentialTerm> = merged(terms)?;
    if merged_terms.is_empty() {
        return Err(value_error("the sum is identically zero".to_string()));
    }
    let mut zeros: BTreeSet<i64> = nonnegative_zeros(&merged_terms)?.into_iter().collect();
    // n -> -n: the bases inverted, the polynomials reflected
    let reflected: Vec<ExponentialTerm> = merged_terms
        .iter()
        .map(|(p, base)| {
            let degree: usize = p.len() - 1;
            let q: Vec<Rat> = p
                .iter()
                .enumerate()
                .map(|(k, c)| if (degree - k) % 2 == 1 { -c } else { c.clone() })
                .collect();
            (q, recip(base))
        })
        .collect();
    let mirrored: Vec<ExponentialTerm> = merged(&reflected)?;
    for n in nonnegative_zeros(&mirrored)? {
        zeros.insert(-n);
    }
    Ok(zeros.into_iter().collect())
}

// ---------------------------------------------------------------------------
// sums of powers in several exponents: S-unit equations

/// A term `c * prod_k bases[k]**m_k` of a sum of powers: an integer
/// coefficient and one positive integer base for each unknown exponent
/// (1 where the term does not depend on it).
pub type PowerTerm = (Int, Vec<Int>);
/// A term with a rational coefficient and positive rational bases.
pub type RationalPowerTerm = (Rat, Vec<Rat>);
/// A value of every unknown exponent.
pub type Exponents = Vec<i64>;
/// The least and the greatest value of an unknown, `None` for no bound.
pub type Bounds = (Option<i64>, Option<i64>);
/// A family of solutions `offset + sum_j t_j*directions[j]`, the parameters
/// `t_j` integers, nonnegative when the flag is set.
pub type ExponentFamily = (Exponents, Vec<Exponents>, bool);

/// The auxiliary primes of the sieve are below this (`_SIEVE_PRIME_LIMIT`).
const SIEVE_PRIME_LIMIT: i64 = 4000;
/// The moduli of the sieve are below this (`_SIEVE_MODULUS_LIMIT`).
const SIEVE_MODULUS_LIMIT: u64 = 1_000_000_000;
/// The factors by which the common period of the exponents grows
/// (`_SIEVE_SCHEDULE`).
const SIEVE_SCHEDULE: [u64; 21] = [2, 2, 3, 2, 5, 3, 2, 7, 2, 3, 5, 11, 13, 2, 3, 7, 17, 19, 2, 5, 23];
/// The most residue vectors the sieve keeps (`_SIEVE_CANDIDATES`).
const SIEVE_CANDIDATES: usize = 60000;
/// The most values tried by the sieve at one step (candidates times lifts)
/// (`_SIEVE_WORK`).
const SIEVE_WORK: u128 = 3_000_000;
/// The largest period of a modulus of the sieve (`_SIEVE_PERIOD_LIMIT`).
const SIEVE_PERIOD_LIMIT: u64 = 100_000;

fn not_implemented(message: &str) -> PolyError {
    PolyError::NotImplemented(message.to_string())
}

/// `except ArithmeticError as error: raise NotImplementedError(str(error))`.
pub(crate) fn arithmetic_as_not_implemented(e: PolyError) -> PolyError {
    match e {
        PolyError::Arithmetic(m) | PolyError::ZeroDivision(m) => PolyError::NotImplemented(m),
        other => other,
    }
}

fn power_exponent(e: i64) -> PolyResult<usize> {
    usize::try_from(e).map_err(|_| arithmetic_error(format!("a negative exponent {}", e)))
}

/// `b**e` for an integer `b` and `e >= 0`.
fn int_pow(b: &Int, e: i64) -> PolyResult<Int> {
    if b.is_one() {
        return Ok(Int::ONE);
    }
    Ok(b.pow(power_exponent(e)?))
}

/// `r**e` for a nonzero rational `r` and an integer `e` of either sign.
pub(crate) fn rat_power(r: &Rat, e: i64) -> Rat {
    if *r == Rat::ONE {
        return Rat::ONE;
    }
    let n: usize = e.unsigned_abs() as usize;
    if e < 0 {
        rat_pow(&recip(r), n)
    } else {
        rat_pow(r, n)
    }
}

fn gcd_u64(a: u64, b: u64) -> u64 {
    let (mut a, mut b): (u64, u64) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The next tuple of `itertools.product(range(size), repeat=d)`; `false`
/// after the last one.
fn next_vector(vector: &mut [u64], size: u64) -> bool {
    for v in vector.iter_mut().rev() {
        *v += 1;
        if *v < size {
            return true;
        }
        *v = 0;
    }
    false
}

/// The next choice of one index below each of the `sizes` (all positive),
/// the last one fastest (`itertools.product`); `false` after the last one.
pub(crate) fn next_choice(choice: &mut [usize], sizes: &[usize]) -> bool {
    for (c, size) in choice.iter_mut().zip(sizes).rev() {
        *c += 1;
        if *c < *size {
            return true;
        }
        *c = 0;
    }
    false
}

/// The exponent of the prime `p` in the nonzero integer `n` (`_valuation`).
pub(crate) fn valuation(n: &Int, p: &Int) -> i64 {
    let mut n: Int = abs(n);
    let mut v: i64 = 0;
    loop {
        let (q, r) = div_mod_floor(&n, p);
        if !r.is_zero() || n.is_zero() {
            return v;
        }
        n = q;
        v += 1;
    }
}

/// The factorisation of Carmichael's function of `p**e`: the exponent of the
/// group of units modulo `p**e` (`_carmichael_factors`).
fn carmichael_factors(p: u64, e: u64) -> BTreeMap<u64, u64> {
    if p == 2 {
        return match e {
            1 => BTreeMap::new(),
            2 => BTreeMap::from([(2, 1)]),
            _ => BTreeMap::from([(2, e - 2)]),
        };
    }
    let mut factors: BTreeMap<u64, u64> = BTreeMap::new();
    for (q, k) in factorint(&Int::from(p - 1), None) {
        let q: u64 = u64::try_from(q).expect("a factor of a small number");
        if q > 1 {
            factors.insert(q, k);
        }
    }
    if e > 1 {
        *factors.entry(p).or_insert(0) += e - 1;
    }
    factors
}

fn pow_u64(a: u64, e: u64, modulus: u64) -> u64 {
    // (the moduli of the sieve are small; a prime of a base may pass 2**32)
    let product = |x: u64, y: u64| -> u64 {
        if modulus <= u64::from(u32::MAX) {
            x * y % modulus
        } else {
            (u128::from(x) * u128::from(y) % u128::from(modulus)) as u64
        }
    };
    let (mut base, mut e): (u64, u64) = (a % modulus, e);
    let mut result: u64 = 1 % modulus;
    while e > 0 {
        if e & 1 == 1 {
            result = product(result, base);
        }
        base = product(base, base);
        e >>= 1;
    }
    result
}

/// The multiplicative order of `a` (coprime to `modulus`), given the
/// factorisation of a multiple of it (`_order_modulo`).
fn order_modulo(a: u64, modulus: u64, exponent_factors: &BTreeMap<u64, u64>) -> u64 {
    let mut order: u64 = exponent_factors.iter().map(|(q, e)| q.pow(*e as u32)).product();
    for q in exponent_factors.keys() {
        while order % q == 0 && pow_u64(a, order / q, modulus) == 1 % modulus {
            order /= q;
        }
    }
    order
}

thread_local! {
    /// The orders found by [`order_of`] (Python's `lru_cache` of the same size).
    static ORDERS: RefCell<HashMap<(u64, u64, u64), u64>> = RefCell::new(HashMap::new());
}

/// The multiplicative order of `a` modulo `p**e` (`p` does not divide `a`)
/// (`_order_of`).
pub(crate) fn order_of(a: u64, p: u64, e: u64) -> u64 {
    let key: (u64, u64, u64) = (a, p, e);
    if let Some(found) = ORDERS.with(|o| o.borrow().get(&key).copied()) {
        return found;
    }
    let order: u64 = order_modulo(a, p.pow(e as u32), &carmichael_factors(p, e));
    ORDERS.with(|o| {
        let mut o = o.borrow_mut();
        if o.len() >= 65536 {
            o.clear();
        }
        o.insert(key, order);
    });
    order
}

/// The primes below [`SIEVE_PRIME_LIMIT`] whose `p - 1` divides the largest
/// period of the sieve (only for them is every order of a base sure to
/// divide it) (`_auxiliary_primes`).
fn auxiliary_primes() -> &'static [u64] {
    static PRIMES: OnceLock<Vec<u64>> = OnceLock::new();
    PRIMES.get_or_init(|| {
        let largest: u64 = SIEVE_SCHEDULE.iter().product();
        primerange(&int(2), &int(SIEVE_PRIME_LIMIT))
            .filter_map(|p| u64::try_from(p).ok())
            .filter(|p| largest % (p - 1) == 0)
            .collect()
    })
}

/// The terms with the same bases added and the zero ones dropped, in a fixed
/// order (`_merge_power_terms`).
fn merge_power_terms(terms: &[PowerTerm]) -> Vec<PowerTerm> {
    let mut total: BTreeMap<Vec<Int>, Int> = BTreeMap::new();
    for (c, bases) in terms {
        *total.entry(bases.clone()).or_insert(Int::ZERO) += c;
    }
    total
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(bases, c)| (c, bases))
        .collect()
}

/// The terms with the `k`-th unknown replaced by `value >= 0`
/// (`_fix_exponent`).
fn fix_exponent(terms: &[PowerTerm], k: usize, value: i64) -> PolyResult<Vec<PowerTerm>> {
    terms
        .iter()
        .map(|(c, bases)| {
            let mut rest: Vec<Int> = bases.clone();
            let base: Int = rest.remove(k);
            Ok((c * int_pow(&base, value)?, rest))
        })
        .collect()
}

/// `_insert`.
fn insert(solution: &[i64], k: usize, value: i64) -> Exponents {
    let mut result: Exponents = solution.to_vec();
    result.insert(k, value);
    result
}

fn exponents_of(values: &[Int]) -> PolyResult<Exponents> {
    values
        .iter()
        .map(|v| i64::try_from(v.clone()).map_err(|_| arithmetic_error(format!("the exponent {} is too large", v))))
        .collect()
}

/// A particular integer solution of `A m = b` and a basis of the integer
/// solutions of `A m = 0` (by the Hermite normal form), or `None` when there
/// is no integer solution (`_integer_linear_solution`).
pub(crate) fn integer_linear_solution(a: &[Vec<i64>], b: &[i64]) -> PolyResult<Option<(Exponents, Vec<Exponents>)>> {
    let n: usize = a.first().map_or(0, |row| row.len());
    let matrix: IntMatrix = a
        .iter()
        .map(|row| row.iter().map(|v| Int::from(*v)).collect())
        .collect();
    let (h, u) = hermite_normal_form_with_transform(&matrix);
    let mut y: Vec<Option<Int>> = vec![None; n];
    for i in 0..a.len() {
        let pivot: Option<usize> = (0..n).find(|j| !h[i][*j].is_zero() && (0..i).all(|r| h[r][*j].is_zero()));
        let mut residual: Int = Int::from(b[i]);
        for j in 0..n {
            if let Some(value) = &y[j] {
                residual -= &h[i][j] * value;
            }
        }
        let Some(p) = pivot else {
            if !residual.is_zero() {
                return Ok(None);
            }
            continue;
        };
        let (quotient, remainder) = div_mod_floor(&residual, &h[i][p]);
        if !remainder.is_zero() {
            return Ok(None);
        }
        y[p] = Some(quotient);
    }
    let particular: Vec<Int> = (0..n)
        .map(|i| {
            let mut total: Int = Int::ZERO;
            for (j, value) in y.iter().enumerate() {
                if let Some(value) = value {
                    total += &u[i][j] * value;
                }
            }
            total
        })
        .collect();
    let mut kernel: Vec<Exponents> = Vec::new();
    for j in 0..n {
        if y[j].is_none() {
            let column: Vec<Int> = (0..n).map(|i| u[i][j].clone()).collect();
            kernel.push(exponents_of(&column)?);
        }
    }
    Ok(Some((exponents_of(&particular)?, kernel)))
}

/// `_primes_of`.
fn primes_of(values: &[Int]) -> Vec<Int> {
    let mut primes: BTreeSet<Int> = BTreeSet::new();
    for v in values {
        if !v.is_zero() && !abs(v).is_one() {
            primes.extend(factorint(&abs(v), None).into_keys());
        }
    }
    primes.into_iter().collect()
}

/// The solutions `m >= 0` of `c1 P1(m) + c2 P2(m) = 0`: the prime exponents
/// of `P1/P2 = -c2/c1` are a linear system. `NotImplementedError` when the
/// solutions are infinitely many (`_two_power_terms`).
fn two_power_terms(terms: &[PowerTerm], d: usize) -> PolyResult<BTreeSet<Exponents>> {
    let ((c1, b1), (c2, b2)) = (&terms[0], &terms[1]);
    if is_negative(c1) == is_negative(c2) {
        return Ok(BTreeSet::new());
    }
    let ratio: Rat = rat_from_parts(-c2.clone(), c1.clone());
    let (top, bottom): (Int, Int) = (numer(&ratio), denom(&ratio));
    let mut values: Vec<Int> = b1.iter().chain(b2).cloned().collect();
    values.extend([top.clone(), bottom.clone()]);
    let primes: Vec<Int> = primes_of(&values);
    if primes.is_empty() {
        return Ok(if d == 0 {
            BTreeSet::from([Vec::new()])
        } else {
            BTreeSet::new()
        });
    }
    let a: Vec<Vec<i64>> = primes
        .iter()
        .map(|p| (0..d).map(|k| valuation(&b1[k], p) - valuation(&b2[k], p)).collect())
        .collect();
    let rhs: Vec<i64> = primes
        .iter()
        .map(|p| valuation(&top, p) - valuation(&bottom, p))
        .collect();
    let Some((particular, kernel)) = integer_linear_solution(&a, &rhs)? else {
        return Ok(BTreeSet::new());
    };
    if kernel.is_empty() {
        return Ok(if particular.iter().all(|v| *v >= 0) {
            BTreeSet::from([particular])
        } else {
            BTreeSet::new()
        });
    }
    if kernel.len() > 1 {
        return Err(not_implemented("a product of powers with more than one free direction"));
    }
    let direction: &Exponents = &kernel[0];
    // particular + t*direction >= 0
    let mut low: Option<i64> = None;
    let mut high: Option<i64> = None;
    for (p, v) in particular.iter().zip(direction) {
        if *v > 0 {
            let bound: i64 = -p.div_euclid(*v);
            low = Some(low.map_or(bound, |l| l.max(bound)));
        } else if *v < 0 {
            let bound: i64 = p.div_euclid(-v);
            high = Some(high.map_or(bound, |h| h.min(bound)));
        } else if *p < 0 {
            return Ok(BTreeSet::new());
        }
    }
    match (low, high) {
        (Some(low), Some(high)) => Ok((low..=high).map(|t| along(&particular, direction, t)).collect()),
        _ => Err(not_implemented("infinitely many solutions")),
    }
}

/// `start + t*direction`.
fn along(start: &[i64], direction: &[i64], t: i64) -> Exponents {
    start.iter().zip(direction).map(|(v, w)| v + t * w).collect()
}

/// The `x, y >= 0` with `c1 b1**x + c2 b2**y = c0` when `c1` and `c2` have
/// the same sign: both terms are below `|c0|` (`_same_sign_pair`).
fn same_sign_pair(c0: &Int, c1: &Int, b1: &Int, c2: &Int, b2: &Int) -> Vec<(u64, u64)> {
    let (c0, c1, c2): (Int, Int, Int) = if is_negative(c1) {
        (-c0.clone(), -c1.clone(), -c2.clone())
    } else {
        (c0.clone(), c1.clone(), c2.clone())
    };
    let mut found: Vec<(u64, u64)> = Vec::new();
    let (mut x, mut power): (u64, Int) = (0, c1);
    while power < c0 {
        let (quotient, remainder) = div_mod_floor(&(&c0 - &power), &c2);
        if remainder.is_zero() {
            if let Some(y) = exponent_of(&quotient, b2) {
                found.push((x, y));
            }
        }
        x += 1;
        power *= b1;
    }
    found
}

/// The solutions of `c0 + c1 a**x + c2 b**y = 0` (two unknowns, each in one
/// term) by [`pillai`]; `None` for other shapes (`_pillai_shape`).
fn pillai_shape(terms: &[PowerTerm], d: usize) -> PolyResult<Option<BTreeSet<Exponents>>> {
    if d != 2 || terms.len() != 3 {
        return Ok(None);
    }
    let (constants, powers): (Vec<&PowerTerm>, Vec<&PowerTerm>) =
        terms.iter().partition(|(_, bases)| bases.iter().all(|b| b.is_one()));
    let ([(c0, _)], [(c1, bases1), (c2, bases2)]) = (constants.as_slice(), powers.as_slice()) else {
        return Ok(None);
    };
    let used = |bases: &[Int]| -> Vec<usize> { (0..d).filter(|k| !bases[*k].is_one()).collect() };
    let (k1, k2): (Vec<usize>, Vec<usize>) = (used(bases1), used(bases2));
    if k1.len() != 1 || k2.len() != 1 || k1[0] == k2[0] {
        return Ok(None);
    }
    let (i, j): (usize, usize) = (k1[0], k2[0]);
    let (a, b): (&Int, &Int) = (&bases1[i], &bases2[j]);
    let opposite: Int = -c0.clone();
    let pairs: Vec<(u64, u64)> = if is_negative(c1) == is_negative(c2) {
        same_sign_pair(&opposite, c1, a, c2, b)
    } else if !is_negative(c1) {
        pillai(a, b, &opposite, c1, &-c2.clone()).map_err(arithmetic_as_not_implemented)?
    } else {
        pillai(b, a, &opposite, c2, &-c1.clone())
            .map_err(arithmetic_as_not_implemented)?
            .into_iter()
            .map(|(y, x)| (x, y))
            .collect()
    };
    let mut solutions: BTreeSet<Exponents> = BTreeSet::new();
    for (x, y) in pairs {
        let mut m: Exponents = vec![0, 0];
        m[i] = x as i64;
        m[j] = y as i64;
        solutions.insert(m);
    }
    Ok(Some(solutions))
}

/// `_power_sum`.
fn power_sum(terms: &[PowerTerm], m: &[i64]) -> PolyResult<Int> {
    let mut total: Int = Int::ZERO;
    for (c, bases) in terms {
        let mut value: Int = c.clone();
        for (b, e) in bases.iter().zip(m) {
            value *= int_pow(b, *e)?;
        }
        total += value;
    }
    Ok(total)
}

/// The nonnegative residue of an integer modulo a modulus of the sieve.
fn residue(n: &Int, modulus: u64) -> u64 {
    u64::try_from(mod_floor(n, &Int::from(modulus))).expect("a residue of a small modulus")
}

/// The order of the base of an unknown: its index, the residue of the base and
/// the order.
type BaseOrder = (usize, u64, u64);
/// The residue of a coefficient and the tables of the powers of its bases, by
/// the index of the unknown.
type PowerTables = (u64, Vec<(usize, Vec<u64>)>);

/// A modulus `p**e` of the sieve: the terms which do not vanish modulo it, and
/// the orders of their bases (the tables of the powers are built when the
/// modulus is first used) (`_Modulus`).
struct Modulus {
    modulus: u64,
    /// The least common multiple of the orders of the bases.
    period: u64,
    active: Vec<(u64, Vec<BaseOrder>)>,
    tables: OnceCell<Vec<PowerTables>>,
}

impl Modulus {
    fn new(terms: &[PowerTerm], p: u64, e: u64, d: usize) -> Modulus {
        let modulus: u64 = p.pow(e as u32);
        let mut period: u64 = 1;
        let mut active: Vec<(u64, Vec<BaseOrder>)> = Vec::new();
        for (c, bases) in terms {
            if bases.iter().any(|b| residue(b, p) == 0) {
                continue;
            }
            let mut orders: Vec<BaseOrder> = Vec::new();
            for (k, base) in bases.iter().enumerate().take(d) {
                if base.is_one() {
                    continue;
                }
                let reduced: u64 = residue(base, modulus);
                let order: u64 = order_of(reduced, p, e);
                period = period / gcd_u64(period, order) * order;
                orders.push((k, reduced, order));
            }
            active.push((residue(c, modulus), orders));
        }
        Modulus {
            modulus,
            period,
            active,
            tables: OnceCell::new(),
        }
    }

    /// `_build`.
    fn build(&self) -> Vec<PowerTables> {
        self.active
            .iter()
            .map(|(c, orders)| {
                let tables: Vec<(usize, Vec<u64>)> = orders
                    .iter()
                    .map(|(k, base, order)| {
                        let mut power: u64 = 1;
                        let mut table: Vec<u64> = Vec::with_capacity(*order as usize);
                        for _ in 0..*order {
                            table.push(power);
                            power = power * base % self.modulus;
                        }
                        (*k, table)
                    })
                    .collect();
                (*c, tables)
            })
            .collect()
    }

    /// Whether the sum can vanish modulo `p**e` for exponents with these
    /// residues modulo a multiple of the period.
    fn allows(&self, residues: &[u64]) -> bool {
        let mut total: u64 = 0;
        for (c, tables) in self.tables.get_or_init(|| self.build()) {
            let mut value: u64 = *c;
            for (k, table) in tables {
                value = value * table[(residues[*k] % table.len() as u64) as usize] % self.modulus;
            }
            total += value;
        }
        total % self.modulus == 0
    }
}

/// For each prime the moduli `p**e` (increasing `e`) at which the terms with a
/// base divisible by `p` vanish for all the exponents `m_k >= thresholds[k]`,
/// with a period below [`SIEVE_PERIOD_LIMIT`] (`_sieve_moduli`).
fn sieve_moduli(terms: &[PowerTerm], d: usize, thresholds: &[i64]) -> PolyResult<Vec<Vec<Modulus>>> {
    let bases: Vec<Int> = terms.iter().flat_map(|(_, b)| b.iter().cloned()).collect();
    let mut primes: BTreeSet<u64> = auxiliary_primes().iter().copied().collect();
    // (a prime above the largest modulus gives none)
    primes.extend(primes_of(&bases).into_iter().filter_map(|p| u64::try_from(p).ok()));
    let mut result: Vec<Vec<Modulus>> = Vec::new();
    for p in primes {
        crate::timeout::check()?;
        let prime: Int = Int::from(p);
        let divisible: Vec<&PowerTerm> = terms
            .iter()
            .filter(|(_, b)| b.iter().any(|v| mod_floor(v, &prime).is_zero()))
            .collect();
        let cap: Option<i64> = divisible
            .iter()
            .map(|(c, b)| {
                valuation(c, &prime)
                    + thresholds
                        .iter()
                        .zip(b)
                        .map(|(t, v)| t * valuation(v, &prime))
                        .sum::<i64>()
            })
            .min();
        if cap == Some(0) || divisible.len() == terms.len() {
            continue;
        }
        let mut moduli: Vec<Modulus> = Vec::new();
        let mut e: u64 = 1;
        while p.checked_pow(e as u32).is_some_and(|m| m <= SIEVE_MODULUS_LIMIT) && cap.map_or(true, |c| e as i64 <= c) {
            let modulus: Modulus = Modulus::new(terms, p, e, d);
            if modulus.period > SIEVE_PERIOD_LIMIT {
                break;
            }
            moduli.push(modulus);
            e += 1;
        }
        if !moduli.is_empty() {
            result.push(moduli);
        }
    }
    Ok(result)
}

/// The moduli of each family whose period divides `period` and which were not
/// used yet, the largest of each, the most selective ones (the largest) first
/// (`new_moduli` of `_sieve_excludes`).
fn new_moduli<'a>(families: &'a [Vec<Modulus>], used: &mut [usize], period: u64) -> Vec<&'a Modulus> {
    let mut fresh: Vec<&Modulus> = Vec::new();
    for (moduli, used) in families.iter().zip(used) {
        let mut best: usize = *used;
        while best < moduli.len() && period % moduli[best].period == 0 {
            best += 1;
        }
        if best > *used {
            fresh.push(&moduli[best - 1]);
            *used = best;
        }
    }
    fresh.sort_by_key(|m| std::cmp::Reverse(m.modulus));
    fresh
}

/// Whether congruences prove that the sum of the terms vanishes at no `m` with
/// `m_k >= thresholds[k]` for every `k`.
///
/// The exponents are taken modulo a common period `L`. A modulus `p**e` is used
/// when the terms with a base divisible by `p` vanish modulo it for all such
/// `m` (their `p`-adic valuation is at least `e`) and the orders of the other
/// bases divide `L`: then the sum modulo `p**e` depends on `m` modulo `L` only.
/// `L` grows by the factors of [`SIEVE_SCHEDULE`]; the residue vectors which
/// pass every usable modulus are kept, and the answer is `true` when none is
/// left (the method of Bertók and Hajdu) (`_sieve_excludes`).
fn sieve_excludes(terms: &[PowerTerm], d: usize, thresholds: &[i64]) -> PolyResult<bool> {
    let families: Vec<Vec<Modulus>> = sieve_moduli(terms, d, thresholds)?;
    let mut used: Vec<usize> = vec![0; families.len()];
    let mut period: u64 = 1;
    let checks: Vec<&Modulus> = new_moduli(&families, &mut used, period);
    let mut candidates: Vec<Vec<u64>> = vec![vec![0; d]];
    candidates.retain(|r| checks.iter().all(|m| m.allows(r)));
    for factor in SIEVE_SCHEDULE {
        if candidates.is_empty() {
            return Ok(true);
        }
        let lifts: u128 = u128::from(factor).checked_pow(d as u32).unwrap_or(u128::MAX);
        if lifts.saturating_mul(candidates.len() as u128) > SIEVE_WORK {
            return Ok(false);
        }
        let previous: u64 = period;
        period *= factor;
        let checks: Vec<&Modulus> = new_moduli(&families, &mut used, period);
        let mut lifted: Vec<Vec<u64>> = Vec::new();
        for residues in &candidates {
            crate::timeout::check()?;
            let mut steps: Vec<u64> = vec![0; d];
            let mut vector: Vec<u64> = residues.clone();
            loop {
                for ((v, r), s) in vector.iter_mut().zip(residues).zip(&steps) {
                    *v = r + previous * s;
                }
                if checks.iter().all(|m| m.allows(&vector)) {
                    lifted.push(vector.clone());
                }
                if !next_vector(&mut steps, factor) {
                    break;
                }
            }
        }
        if lifted.len() > SIEVE_CANDIDATES {
            return Ok(false);
        }
        candidates = lifted;
    }
    Ok(candidates.is_empty())
}

/// `_small_solutions`.
fn small_solutions(terms: &[PowerTerm], d: usize, size: u64) -> PolyResult<Vec<Exponents>> {
    let mut found: Vec<Exponents> = Vec::new();
    let mut vector: Vec<u64> = vec![0; d];
    loop {
        crate::timeout::check()?;
        let m: Exponents = vector.iter().map(|v| *v as i64).collect();
        if power_sum(terms, &m)?.is_zero() {
            found.push(m);
        }
        if !next_vector(&mut vector, size) {
            return Ok(found);
        }
    }
}

/// The solutions `m >= 0` (finitely many) of a sum of at least three terms:
/// congruences show that every solution has some `m_k` below a threshold `T`,
/// and the equations with `m_k = 0, ..., T - 1` have one unknown less
/// (`_sieved_solutions`).
fn sieved_solutions(terms: &[PowerTerm], d: usize) -> PolyResult<BTreeSet<Exponents>> {
    let size: u64 = if d <= 3 { 6 } else { 4 };
    let found: Vec<Exponents> = small_solutions(terms, d, size)?;
    let start: i64 = 1 + found.iter().filter_map(|m| m.iter().min().copied()).max().unwrap_or(0);
    for threshold in BTreeSet::from([start, start + 1, start + 3, 2 * start + 4, 3 * start + 8]) {
        if !sieve_excludes(terms, d, &vec![threshold; d])? {
            continue;
        }
        let mut solutions: BTreeSet<Exponents> = BTreeSet::new();
        for k in 0..d {
            for value in 0..threshold {
                for rest in natural_solutions(&fix_exponent(terms, k, value)?, d - 1)? {
                    solutions.insert(insert(&rest, k, value));
                }
            }
        }
        return Ok(solutions);
    }
    Err(PolyError::NotImplemented(format!(
        "no congruence bounds the exponents of {}",
        shown_terms(terms)
    )))
}

/// The terms as Python prints them.
fn shown_terms(terms: &[PowerTerm]) -> String {
    let shown: Vec<String> = terms
        .iter()
        .map(|(c, bases)| {
            let values: Vec<String> = bases.iter().map(|b| b.to_string()).collect();
            let comma: &str = if values.len() == 1 { "," } else { "" };
            format!("({}, ({}{}))", c, values.join(", "), comma)
        })
        .collect();
    format!("[{}]", shown.join(", "))
}

/// The primes dividing a base of every term (the sieve cannot use them)
/// (`_shared_primes`).
fn shared_primes(terms: &[PowerTerm]) -> Vec<Int> {
    let mut common: Option<BTreeSet<Int>> = None;
    for (_, bases) in terms {
        let primes: BTreeSet<Int> = primes_of(bases).into_iter().collect();
        common = Some(match common {
            None => primes,
            Some(c) => c.intersection(&primes).cloned().collect(),
        });
    }
    common.unwrap_or_default().into_iter().collect()
}

/// The solutions `m >= 0` on the line `start + t*direction`: an interval of
/// `t`, or a half-line on which the sum is an exponential polynomial in one
/// unknown (`_on_line`).
fn on_line(terms: &[PowerTerm], start: &[i64], direction: &[i64]) -> PolyResult<BTreeSet<Exponents>> {
    let orthant: Vec<Bounds> = vec![(Some(0), None); start.len()];
    let mut solutions: BTreeSet<Exponents> = BTreeSet::new();
    // m = base + s*step, s >= 0
    let (t0, step): (i64, Exponents) = match parameter_interval(start, direction, &orthant) {
        None => return Ok(solutions),
        Some((Some(low), Some(high))) => {
            for t in low..=high {
                let m: Exponents = along(start, direction, t);
                if power_sum(terms, &m)?.is_zero() {
                    solutions.insert(m);
                }
            }
            return Ok(solutions);
        }
        Some((Some(low), None)) => (low, direction.to_vec()),
        Some((None, Some(high))) => (high, direction.iter().map(|w| -w).collect()),
        Some((None, None)) => return Err(arithmetic_error("a line in the orthant has an end".to_string())),
    };
    let base: Exponents = along(start, direction, t0);
    let mut line: Vec<ExponentialTerm> = Vec::new();
    for (c, bases) in terms {
        let mut coefficient: Rat = rat_from_int(c);
        let mut ratio: Rat = Rat::ONE;
        for ((b, e), w) in bases.iter().zip(&base).zip(&step) {
            coefficient *= rat_from_int(&int_pow(b, *e)?);
            ratio *= rat_power(&rat_from_int(b), *w);
        }
        line.push((vec![coefficient], ratio));
    }
    let roots: Vec<i64> = match exponential_polynomial_roots(&line) {
        Ok(roots) => roots,
        Err(PolyError::Value(_)) => return Err(not_implemented("infinitely many solutions")),
        Err(e) => return Err(e),
    };
    solutions.extend(roots.into_iter().filter(|r| *r >= 0).map(|r| along(&base, &step, r)));
    Ok(solutions)
}

/// A linear equation `row . m = r`.
type LinearEquation = (Vec<i64>, i64);

/// The solutions `m >= 0` when the primes divide a base of every term: at each
/// prime the two smallest valuations of the terms are equal (the valuation of a
/// sum of terms of distinct valuations is the least one), a linear equation in
/// `m` for one of the pairs of terms. The equations of the chosen pairs, one for
/// each prime, leave a point or a line ([`on_line`]). `None` when they leave
/// more, or when the valuations of two terms agree identically at every prime
/// (`_valuation_cases`).
fn valuation_cases(terms: &[PowerTerm], d: usize, primes: &[Int]) -> PolyResult<Option<BTreeSet<Exponents>>> {
    let mut alternatives: Vec<Vec<LinearEquation>> = Vec::new();
    for p in primes {
        let valuations: Vec<(i64, Vec<i64>)> = terms
            .iter()
            .map(|(c, bases)| (valuation(c, p), bases.iter().map(|b| valuation(b, p)).collect()))
            .collect();
        let mut equations: Vec<LinearEquation> = Vec::new();
        let mut useful: bool = true;
        for (i, (r1, w1)) in valuations.iter().enumerate() {
            for (r2, w2) in &valuations[i + 1..] {
                let row: Vec<i64> = w1.iter().zip(w2).map(|(a, b)| a - b).collect();
                if row.iter().all(|w| *w == 0) {
                    if r1 == r2 {
                        useful = false;
                    }
                    continue;
                }
                equations.push((row, r2 - r1));
            }
        }
        if useful {
            alternatives.push(equations);
        }
    }
    if alternatives.is_empty() {
        return Ok(None);
    }
    let mut solutions: BTreeSet<Exponents> = BTreeSet::new();
    let sizes: Vec<usize> = alternatives.iter().map(|a| a.len()).collect();
    if sizes.contains(&0) {
        return Ok(Some(solutions));
    }
    let mut indices: Vec<usize> = vec![0; sizes.len()];
    loop {
        crate::timeout::check()?;
        let choice: Vec<&LinearEquation> = indices.iter().zip(&alternatives).map(|(i, a)| &a[*i]).collect();
        if !choice.iter().any(|(row, r)| no_nonnegative_solution(row, *r)) {
            let rows: Vec<Vec<i64>> = choice.iter().map(|(row, _)| row.clone()).collect();
            let rhs: Vec<i64> = choice.iter().map(|(_, r)| *r).collect();
            if let Some((start, kernel)) = integer_linear_solution(&rows, &rhs)? {
                match kernel.as_slice() {
                    [] => {
                        if start.iter().all(|v| *v >= 0) && power_sum(terms, &start)?.is_zero() {
                            solutions.insert(start);
                        }
                    }
                    [direction] => solutions.extend(on_line(terms, &start, direction)?),
                    _ => {
                        let short: Option<&&LinearEquation> = choice
                            .iter()
                            .find(|(row, _)| row.iter().filter(|w| **w != 0).count() <= 2);
                        let Some((row, r)) = short else {
                            return Ok(None);
                        };
                        solutions.extend(reduced_by_equation(terms, d, row, *r)?);
                    }
                }
            }
        }
        if !next_choice(&mut indices, &sizes) {
            return Ok(Some(solutions));
        }
    }
}

/// The solutions `m >= 0` with `row . m = r`, an equation in one or two
/// unknowns: one unknown is fixed; two with coefficients of the same sign have
/// finitely many values; two of opposite signs are `m_i = i0 + p*s`, `m_j = j0 +
/// q*s` for `s >= 0`, one unknown (`_reduced_by_equation`).
fn reduced_by_equation(terms: &[PowerTerm], d: usize, row: &[i64], r: i64) -> PolyResult<BTreeSet<Exponents>> {
    let used: Vec<usize> = (0..row.len()).filter(|k| row[*k] != 0).collect();
    let mut solutions: BTreeSet<Exponents> = BTreeSet::new();
    if let [k] = used.as_slice() {
        let value: i64 = r / row[*k];
        if r % row[*k] == 0 && value >= 0 {
            for rest in natural_solutions(&fix_exponent(terms, *k, value)?, d - 1)? {
                solutions.insert(insert(&rest, *k, value));
            }
        }
        return Ok(solutions);
    }
    let (i, j): (usize, usize) = (used[0], used[1]);
    let (mut a, mut b, mut r): (i64, i64, i64) = (row[i], row[j], r);
    if a < 0 {
        (a, b, r) = (-a, -b, -r);
    }
    if b > 0 {
        let count: i64 = if r >= 0 { r / a + 1 } else { 0 };
        for vi in 0..count {
            if (r - a * vi) % b == 0 {
                let vj: i64 = (r - a * vi) / b;
                let fixed: Vec<PowerTerm> = fix_exponent(&fix_exponent(terms, j, vj)?, i, vi)?;
                for rest in natural_solutions(&fixed, d - 2)? {
                    solutions.insert(insert(&insert(&rest, i, vi), j, vj));
                }
            }
        }
        return Ok(solutions);
    }
    // a m_i - |b| m_j = r
    let g: i64 = gcd_u64(a.unsigned_abs(), b.unsigned_abs()) as i64;
    if r % g != 0 {
        return Ok(solutions);
    }
    let (p, q): (i64, i64) = (-b / g, a / g);
    let Some(start_i) = (0..p).find(|v| (a * v - r) % (-b) == 0) else {
        return Ok(solutions);
    };
    let start_j: i64 = (a * start_i - r) / (-b);
    // m_i = start_i + p*s, m_j = start_j + q*s >= 0 from s = shift on
    let shift: i64 = std::cmp::max(0, ceil_div(-start_j, q));
    let (base_i, base_j): (i64, i64) = (start_i + p * shift, start_j + q * shift);
    let mut combined: Vec<PowerTerm> = Vec::new();
    for (c, bases) in terms {
        let mut rest: Vec<Int> = vec![int_pow(&bases[i], p)? * int_pow(&bases[j], q)?];
        rest.extend((0..d).filter(|k| *k != i && *k != j).map(|k| bases[k].clone()));
        combined.push((c * int_pow(&bases[i], base_i)? * int_pow(&bases[j], base_j)?, rest));
    }
    for found in natural_solutions(&combined, d - 1)? {
        // (i < j: the entries are inserted in increasing order)
        let values: Exponents = insert(&found[1..], i, base_i + p * found[0]);
        solutions.insert(insert(&values, j, base_j + q * found[0]));
    }
    Ok(solutions)
}

/// Whether `row . m = r` has visibly no solution `m >= 0`: the coefficients of
/// one sign and `r` of the other (`_no_nonnegative_solution`).
fn no_nonnegative_solution(row: &[i64], r: i64) -> bool {
    (row.iter().all(|w| *w >= 0) && r < 0) || (row.iter().all(|w| *w <= 0) && r > 0)
}

/// All the `m` in `N**d` with `sum c prod_k b_k**m_k = 0`, when they are
/// finitely many (`NotImplementedError` otherwise, or when no method applies)
/// (`_natural_solutions`).
fn natural_solutions(terms: &[PowerTerm], d: usize) -> PolyResult<BTreeSet<Exponents>> {
    crate::timeout::check()?;
    let merged: Vec<PowerTerm> = merge_power_terms(terms);
    if d == 0 {
        return Ok(if merged.is_empty() {
            BTreeSet::from([Vec::new()])
        } else {
            BTreeSet::new()
        });
    }
    if merged.is_empty() {
        return Err(not_implemented("infinitely many solutions"));
    }
    for k in 0..d {
        if merged.iter().all(|(_, bases)| bases[k].is_one()) {
            // the sum does not depend on m_k: no solution, or infinitely many
            if !natural_solutions(&fix_exponent(&merged, k, 0)?, d - 1)?.is_empty() {
                return Err(not_implemented("infinitely many solutions"));
            }
            return Ok(BTreeSet::new());
        }
    }
    if merged.len() == 1 {
        return Ok(BTreeSet::new());
    }
    if merged.len() == 2 {
        return two_power_terms(&merged, d);
    }
    if d == 1 {
        let line: Vec<ExponentialTerm> = merged
            .iter()
            .map(|(c, bases)| (vec![rat_from_int(c)], rat_from_int(&bases[0])))
            .collect();
        let roots: Vec<i64> = exponential_polynomial_roots(&line)?;
        return Ok(roots.into_iter().filter(|n| *n >= 0).map(|n| vec![n]).collect());
    }
    if let Some(found) = pillai_shape(&merged, d)? {
        return Ok(found);
    }
    let shared: Vec<Int> = shared_primes(&merged);
    if !shared.is_empty() {
        if let Some(found) = valuation_cases(&merged, d, &shared)? {
            return Ok(found);
        }
    }
    sieved_solutions(&merged, d)
}

/// The equation multiplied by `prod_k Q_k**m_k` and a constant so that the bases
/// and the coefficients are integers (`Q_k` the least common multiple of the
/// denominators of the bases of `m_k`) (`_integral_terms`).
fn integral_terms(terms: &[RationalPowerTerm]) -> Vec<PowerTerm> {
    let d: usize = terms.first().map_or(0, |(_, bases)| bases.len());
    let common = |values: &mut dyn Iterator<Item = Int>| values.fold(Int::ONE, |a, b| lcm(&a, &b));
    let scales: Vec<Int> = (0..d)
        .map(|k| common(&mut terms.iter().map(|(_, bases)| denom(&bases[k]))))
        .collect();
    let denominator: Int = common(&mut terms.iter().map(|(c, _)| denom(c)));
    let scaled = |v: &Rat, s: &Int| -> Int { numer(v) * (s / denom(v)) };
    terms
        .iter()
        .map(|(c, bases)| {
            let bases: Vec<Int> = bases.iter().zip(&scales).map(|(b, s)| scaled(b, s)).collect();
            (scaled(c, &denominator), bases)
        })
        .collect()
}

/// `(offset, sign)` pairs, the unknown being `offset + sign*m` for `m >= 0`,
/// which cover its range (`_ranges`).
fn ranges(bounds: &Bounds) -> Vec<(i64, i64)> {
    match bounds {
        (Some(low), _) => vec![(*low, 1)],
        (None, Some(high)) => vec![(*high, -1)],
        (None, None) => vec![(0, 1), (-1, -1)],
    }
}

/// The solutions (finitely many) in the given ranges, the unknowns of either
/// sign split into `n >= 0` and `n <= -1` (`_independent_solutions`).
fn independent_solutions(terms: &[RationalPowerTerm], bounds: &[Bounds]) -> PolyResult<BTreeSet<Exponents>> {
    let d: usize = bounds.len();
    let mut solutions: BTreeSet<Exponents> = BTreeSet::new();
    let choices: Vec<Vec<(i64, i64)>> = bounds.iter().map(ranges).collect();
    let sizes: Vec<usize> = choices.iter().map(|c| c.len()).collect();
    let mut indices: Vec<usize> = vec![0; d];
    loop {
        let pieces: Vec<(i64, i64)> = indices.iter().zip(&choices).map(|(i, c)| c[*i]).collect();
        let shifted: Vec<RationalPowerTerm> = terms
            .iter()
            .map(|(c, bases)| {
                let mut coefficient: Rat = c.clone();
                for ((offset, _), b) in pieces.iter().zip(bases) {
                    coefficient *= rat_power(b, *offset);
                }
                let bases: Vec<Rat> = pieces
                    .iter()
                    .zip(bases)
                    .map(|((_, sign), b)| rat_power(b, *sign))
                    .collect();
                (coefficient, bases)
            })
            .collect();
        for m in natural_solutions(&integral_terms(&shifted), d)? {
            let n: Exponents = pieces
                .iter()
                .zip(&m)
                .map(|((offset, sign), v)| offset + sign * v)
                .collect();
            let inside: bool = n
                .iter()
                .zip(bounds)
                .all(|(v, (low, high))| low.map_or(true, |low| *v >= low) && high.map_or(true, |high| *v <= high));
            if inside {
                solutions.insert(n);
            }
        }
        if !next_choice(&mut indices, &sizes) {
            return Ok(solutions);
        }
    }
}

/// `_rational_valuation`.
fn rational_valuation(r: &Rat, p: &Int) -> i64 {
    valuation(&numer(r), p) - valuation(&denom(r), p)
}

/// The sign of the first nonzero entry (`_leading_sign`).
fn leading_sign(vector: &[i64]) -> i64 {
    vector.iter().find(|v| **v != 0).map_or(1, |v| v.signum())
}

/// `ceil(a/b)` for `b > 0` (`_ceil_div`).
pub(crate) fn ceil_div(a: i64, b: i64) -> i64 {
    -(-a).div_euclid(b)
}

/// The integers `t` with `offset + t*direction` in the ranges: an interval
/// (`None` ends unbounded), or `None` when it is empty (`_parameter_interval`).
fn parameter_interval(offset: &[i64], direction: &[i64], bounds: &[Bounds]) -> Option<Bounds> {
    let mut low_t: Option<i64> = None;
    let mut high_t: Option<i64> = None;
    for ((v, w), (low, high)) in offset.iter().zip(direction).zip(bounds) {
        for (limit, upper) in [(low, false), (high, true)] {
            let Some(limit) = limit else { continue };
            if *w == 0 {
                if (upper && v > limit) || (!upper && v < limit) {
                    return None;
                }
                continue;
            }
            // v + t*w >= limit, or v + t*w <= limit (upper)
            if (*w > 0) != upper {
                let t: i64 = if *w > 0 {
                    ceil_div(limit - v, *w)
                } else {
                    ceil_div(v - limit, -w)
                };
                low_t = Some(low_t.map_or(t, |l| l.max(t)));
            } else {
                let t: i64 = if *w > 0 {
                    (limit - v).div_euclid(*w)
                } else {
                    (v - limit).div_euclid(-w)
                };
                high_t = Some(high_t.map_or(t, |h| h.min(t)));
            }
        }
    }
    if let (Some(low), Some(high)) = (low_t, high_t) {
        if low > high {
            return None;
        }
    }
    Some((low_t, high_t))
}

/// All the integer vectors `n` in the given ranges with `sum_i c_i prod_k
/// b_ik**n_k = 0`, for nonzero rational coefficients `c_i` and positive rational
/// bases `b_ik`: the isolated solutions and the families.
///
/// Dividing by the first term turns the equation into an S-unit equation `u_2 +
/// ... + u_t = -1`; for three terms it has finitely many solutions `(u_2, u_3)`
/// (Mahler), so the solutions `n` are finitely many unless the map `n -> (u_2,
/// u_3)` has a kernel, the directions along which all the terms scale alike
/// (`2**x + 2**y = 2**z`); the kernel is split off by a unimodular change of the
/// unknowns and its directions are the free parameters of the families. The
/// equation without kernel is solved in each range `n_k >= 0`, `n_k <= -1`
/// (multiplied by powers of the denominators of the bases, the bases and
/// coefficients integers) by:
///
/// * two terms: the prime exponents of the quotient, a linear system;
/// * one unknown: [`exponential_polynomial_roots`];
/// * `c0 + c1 a**x + c2 b**y = 0`: [`pillai`];
/// * otherwise congruences modulo prime powers (the method of Bertók and Hajdu)
///   show that some exponent is below a threshold, and the equations with that
///   exponent fixed have one unknown less.
///
/// `NotImplementedError` when the congruences give no bound, or for families on
/// which the ranges impose more than a half-line (`power_sum_solutions`).
pub fn power_sum_solutions(
    terms: &[RationalPowerTerm],
    bounds: &[Bounds],
) -> PolyResult<(BTreeSet<Exponents>, Vec<ExponentFamily>)> {
    let mut by_bases: BTreeMap<Vec<Rat>, Rat> = BTreeMap::new();
    for (c, bases) in terms {
        if bases.iter().any(|b| *b <= Rat::ZERO) {
            return Err(value_error("the bases must be positive".to_string()));
        }
        *by_bases.entry(bases.clone()).or_insert(Rat::ZERO) += c;
    }
    let items: Vec<RationalPowerTerm> = by_bases
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(bases, c)| (c, bases))
        .collect();
    let d: usize = bounds.len();
    if items.is_empty() {
        return Err(value_error("the sum is identically zero".to_string()));
    }
    if items.len() == 1 {
        return Ok((BTreeSet::new(), Vec::new()));
    }
    if let Some(paired) = cancelling_pairs(&items, bounds)? {
        return Ok(paired);
    }
    let first: &Vec<Rat> = &items[0].1;
    let parts: Vec<Int> = items
        .iter()
        .flat_map(|(_, bases)| bases.iter().flat_map(|b| [numer(b), denom(b)]))
        .collect();
    let primes: Vec<Int> = primes_of(&parts);
    let mut rows: IntMatrix = Vec::new();
    for (_, bases) in &items[1..] {
        for p in &primes {
            rows.push(
                (0..d)
                    .map(|k| Int::from(rational_valuation(&bases[k], p) - rational_valuation(&first[k], p)))
                    .collect(),
            );
        }
    }
    if rows.is_empty() {
        rows = vec![vec![Int::ZERO; d]];
    }
    let (h, transform) = hermite_normal_form_with_transform(&rows);
    let rank: usize = (0..d).filter(|j| h.iter().any(|row| !row[*j].is_zero())).count();
    if rank == d {
        return Ok((independent_solutions(&items, bounds)?, Vec::new()));
    }
    // n = U y: y_0 .. y_(rank - 1) remain, the others are free (the kernel)
    let u: Vec<Exponents> = transform
        .iter()
        .map(|row| exponents_of(row))
        .collect::<PolyResult<_>>()?;
    let reduced: Vec<RationalPowerTerm> = items
        .iter()
        .map(|(c, bases)| {
            let new_bases: Vec<Rat> = (0..rank)
                .map(|j| {
                    let mut value: Rat = Rat::ONE;
                    for k in 0..d {
                        value *= rat_power(&bases[k], u[k][j]);
                    }
                    value
                })
                .collect();
            (c.clone(), new_bases)
        })
        .collect();
    // each direction with its first nonzero entry positive
    let directions: Vec<Exponents> = (rank..d)
        .map(|j| {
            let column: Exponents = (0..d).map(|k| u[k][j]).collect();
            let sign: i64 = leading_sign(&column);
            column.iter().map(|v| v * sign).collect()
        })
        .collect();
    let unbounded: bool = bounds.iter().all(|(low, high)| low.is_none() && high.is_none());
    if !unbounded && directions.len() > 1 {
        return Err(not_implemented("a family with several parameters in a bounded range"));
    }
    let mut families: Vec<ExponentFamily> = Vec::new();
    let mut points: BTreeSet<Exponents> = BTreeSet::new();
    for y in independent_solutions(&reduced, &vec![(None, None); rank])? {
        let offset: Exponents = (0..d).map(|k| (0..rank).map(|j| u[k][j] * y[j]).sum()).collect();
        if unbounded {
            families.push((offset, directions.clone(), false));
            continue;
        }
        let direction: &Exponents = &directions[0];
        match parameter_interval(&offset, direction, bounds) {
            None => {}
            Some((Some(low), Some(high))) => points.extend((low..=high).map(|t| along(&offset, direction, t))),
            Some((Some(low), None)) => {
                families.push((along(&offset, direction, low), vec![direction.clone()], true));
            }
            Some((None, Some(high))) => {
                let opposite: Exponents = direction.iter().map(|w| -w).collect();
                families.push((along(&offset, direction, high), vec![opposite], true));
            }
            Some((None, None)) => families.push((offset, vec![direction.clone()], false)),
        }
    }
    Ok((points, families))
}

// ---------------------------------------------------------------------------
// two cancelling pairs of powers: c*(a**x - a**z) = d*(b**w - b**y)

/// A solution `(z, u, y, v)` of `c a**z (a**u - 1) = d b**y (b**v - 1)`
/// (`PairSolution`).
pub type PairSolution = (i64, i64, i64, i64);

/// The most points of the family of two cancelling pairs listed one by one in a
/// bounded range (`_PAIR_POINTS`).
const PAIR_POINTS: i64 = 10000;

/// `lambda` with `v_p(b**v - 1) <= lambda + v_p(v)` for every `v >= 1`, `p` a
/// prime which does not divide `b` (the lifting of the exponent): for an odd `p`
/// the valuation is 0 unless the order `o` of `b` modulo `p` divides `v`, and
/// then it is `v_p(b**o - 1) + v_p(v)` (`p` does not divide `o`); for `p = 2` it
/// is `v_2(b - 1)` at an odd `v` and `v_2(b**2 - 1) + v_2(v) - 1` at an even one
/// (`_lifting_excess`).
fn lifting_excess(p: &Int, b: &Int) -> PolyResult<i64> {
    if *p == int(2) {
        return Ok(valuation(&(b * b - Int::ONE), p) - 1);
    }
    let small: u64 =
        u64::try_from(p.clone()).map_err(|_| arithmetic_error(format!("the prime {} is too large", p)))?;
    let residue: u64 = u64::try_from(mod_floor(b, p)).expect("a residue");
    let order: Int = Int::from(order_of(residue, small, 1));
    // v_p(b**o - 1) by the powers modulo p**k: the Python writes b**o down, which for a large p is a number
    // of o*log2(b) bits
    let mut excess: i64 = 0;
    let mut modulus: Int = p.clone();
    while powmod(b, &order, &modulus).is_one() {
        crate::timeout::check()?;
        excess += 1;
        modulus *= p;
    }
    Ok(excess)
}

/// The `z` with `v_p(c) + z v_p(a) = v_p(d) + v_p(value)` at every prime `p` of
/// `a`, or `None` when there is none (`_valuation_exponent`).
fn valuation_exponent(c: &Int, d: &Int, a: &Int, value: &Int) -> Option<i64> {
    let mut found: Option<i64> = None;
    for (p, k) in &factorint(a, None) {
        let k: i64 = *k as i64;
        let numerator: i64 = valuation(d, p) + valuation(value, p) - valuation(c, p);
        let quotient: i64 = numerator.div_euclid(k);
        if numerator.rem_euclid(k) != 0 || found.map_or(false, |z| z != quotient) {
            return None;
        }
        found = Some(quotient);
    }
    found
}

/// `x**e` for a real `x > 0` (`mpmath.power`).
fn real_power(x: &Real, e: &Real) -> Real {
    (e * x.lnp()).expp()
}

/// `(M, e)` with `c a**z <= M v**e` for every solution of `c a**z (a**u - 1) = d
/// b**y (b**v - 1)` (`v >= 1`): at a prime `p` of `a`, with `k = v_p(a)`, `k z =
/// v_p(d) - v_p(c) + v_p(b**v - 1) <= v_p(d) - v_p(c) + lambda + log_p(v)`
/// ([`lifting_excess`]), so that `a**z <= a**((v_p(d) - v_p(c) + lambda)/k)
/// v**(log a/(k log p))`; the prime with the least exponent (`_pair_growth`).
fn pair_growth(f: &Floats, c: &Int, d: &Int, a: &Int, b: &Int) -> PolyResult<(Real, Real)> {
    let mut best: Option<(Real, Real)> = None;
    for (p, k) in &factorint(a, None) {
        let k: Real = f.small(*k as i64);
        let top: Real = f.small(valuation(d, p) - valuation(c, p) + lifting_excess(p, b)?) / &k;
        let exponent: Real = f.int(a).lnp() / (&k * f.int(p).lnp());
        let bound: Real = f.int(c) * real_power(&f.int(a), &top);
        let better: bool = match &best {
            None => true,
            Some((least, e)) => exponent < *e || (exponent == *e && bound < *least),
        };
        if better {
            best = Some((bound, exponent));
        }
    }
    best.ok_or_else(|| value_error("the base must be at least 2".to_string()))
}

/// The least `N >= 1` with `M log_base - e log M > offset` for every `M >= N`
/// (the left side increases from `M = e/log_base` on) (`_first_beyond`).
fn first_beyond(f: &Floats, log_base: &Real, e: &Real, offset: &Real) -> PolyResult<i64> {
    let mut n: i64 = small_int(&ceil_int(&(e / log_base)))?.max(1);
    loop {
        crate::timeout::check()?;
        let size: Real = f.small(n);
        if &size * log_base - e * size.lnp() > *offset {
            return Ok(n);
        }
        n += 1;
    }
}

/// The growth of `|K|` in the equation `c a**X - d b**Y = K` of two cancelling
/// pairs: `|K| <= R N**e`, `N = max(X, Y)`, and `X <= kappa Y` where `|K| <= d
/// b**Y/2`.
struct PairGrowth {
    r: Real,
    e: Real,
    kappa: Real,
}

/// `Y0`: no solution of `c a**X - d b**Y = K` with `0 < |K| <= d b**Y/2`, `|K| <=
/// R (kappa Y)**e` and `X <= kappa Y` has `Y >= Y0`. `Lambda = X log a - Y log b +
/// log(c/d) = log(1 + K/(d b**Y))` is not zero and `|Lambda| <= 2 |K|/(d b**Y)`;
/// the theorem of Baker and Wüstholz bounds `-log |Lambda|` by `C max(log(kappa
/// Y), 1)` (two logarithms when `c = d`, three otherwise) (`_pair_baker_bound`).
fn pair_baker_bound(f: &Floats, c: &Int, a: &Int, d: &Int, b: &Int, growth: &PairGrowth) -> PolyResult<Int> {
    let PairGrowth { r, e, kappa } = growth;
    let (log_a, log_b) = (f.int(a).lnp(), f.int(b).lnp());
    let one: Real = f.one();
    let heights: Real = f.max(log_a, f.one()) * f.max(log_b.clone(), f.one());
    let constant: Real = if c == d {
        f.int(&(Int::from(18 * 6 * 8) * Int::from(32u8).pow(4))) * f.small(4).lnp() * heights
    } else {
        let largest: &Int = if c > d { c } else { d };
        f.int(&(Int::from(18 * 24 * 81) * Int::from(32u8).pow(5)))
            * f.small(6).lnp()
            * heights
            * f.max(f.int(largest).lnp(), f.one())
    };
    let offset: Real = (f.small(2) * r / f.int(d)).lnp();
    // Y log b - offset - e log(kappa Y) <= -log |Lambda| < C max(log(kappa Y), 1):
    // the largest solution of the equality, by iteration from above
    let mut y: Real = f.int(&Int::from(10u8).pow(60));
    for _ in 0..300 {
        let logarithm: Real = (kappa * &y).lnp();
        y = (&constant * f.max(logarithm.clone(), one.clone()) + e * &logarithm + &offset) / &log_b;
    }
    let bound: Int = ceil_int(&(y * f.rational(&rat(1001, 1000)))) + Int::from(2u8);
    let bound_real: Real = f.int(&bound);
    let logarithm: Real = (kappa * &bound_real).lnp();
    // beyond the bound the left-hand side grows faster
    if !(bound_real > (&constant + e) / &log_b
        && &bound_real * &log_b - &offset - e * &logarithm > &constant * f.max(logarithm.clone(), one))
    {
        return Err(arithmetic_error("the Baker bound was not established".to_string()));
    }
    Ok(bound)
}

/// A bound `Y1`, every solution of [`pair_baker_bound`] having `Y < Y1`.
///
/// * `c = d`: `|log b/log a - X/Y| = |Lambda|/(Y log a) <= 2 R (kappa Y)**e/(d
///   b**Y Y log a)`; either `X/Y` is a convergent `p_k/q_k` with `q_k <= Y < Y0`
///   (Legendre), and `1/((a_(k + 1) + 2) q_k**2) < |log b/log a - p_k/q_k|`, or
///   the distance is at least `1/(2 Y**2)`; in both cases `b**Y <= 2 (A + 2) R
///   kappa**e Y**(e + 1)/(d log a)`, `A` the largest partial quotient met before
///   the denominators pass `Y0`;
/// * `(c/d)**k = a**i b**j`: `k Lambda = X' log a - Y' log b` with `X' = k X + i`,
///   `Y' = k Y - j`, the same with `Y' <= (k + |j|) Y`;
/// * otherwise the lemma of Baker and Davenport in the form of Dujella and Pethő:
///   `|X theta - Y + mu| <= 2 R (kappa Y)**e/(d b**Y log b)` with `theta = log
///   a/log b`, `mu = log(c/d)/log b`, and a convergent `p/q` of `theta` with `eps =
///   ||q mu|| - M ||q theta|| > 0` (`M >= kappa Y0 >= X`) gives `b**Y <= 2 R
///   (kappa Y)**e q/(d eps log b)` (`_pair_reduced_bound`).
fn pair_reduced_bound(
    f: &Floats,
    c: &Int,
    a: &Int,
    d: &Int,
    b: &Int,
    growth: &PairGrowth,
    bound: &Int,
) -> PolyResult<Int> {
    let PairGrowth { r, e, kappa } = growth;
    let scale: Real = f.small(2) * r * real_power(kappa, e);
    let relation: Option<(Int, Int)> = if c == d {
        Some((Int::ONE, Int::ZERO))
    } else {
        dependence(a, b, c, d).map(|(k, _, j)| (k, j))
    };
    if let Some((k, j)) = relation {
        let quotients: Vec<Int> = stable_partial_quotients(a, b, &(&k * bound + abs(&j) + Int::ONE))?;
        let top: Int = largest_after_first(&quotients)?;
        let factor: Int = &k * (top + Int::from(2u8)) * (&k + abs(&j));
        let offset: Real = (f.int(&factor) * &scale / (f.int(d) * f.int(a).lnp())).lnp();
        let first: i64 = first_beyond(f, &f.int(b).lnp(), &(e + f.one()), &offset)?;
        return Ok(std::cmp::max(abs(&j) + Int::ONE, Int::from(first)));
    }
    let largest_x: Int = ceil_int(&(kappa * f.int(bound))) + Int::ONE;
    let digits: usize = 2 * decimal_length(&largest_x) + 260;
    let g: Floats = Floats::digits(digits);
    let log_b: Real = g.int(b).lnp();
    let theta: Real = g.int(a).lnp() / &log_b;
    let mu: Real = (g.int(c) / g.int(d)).lnp() / &log_b;
    let tolerance: Real = g.one() / g.int(&Int::from(10u8).pow(30));
    let largest_x_real: Real = g.int(&largest_x);
    let six_x: Int = Int::from(6u8) * &largest_x;
    let distance = |x: &Real| -> Real { abs_real(x - g.int(&x.round().to_int().value())) };
    let mut rest: Real = theta.clone();
    let (mut q_previous, mut q): (Int, Int) = (Int::ONE, Int::ZERO);
    let mut tried: usize = 0;
    while tried < CONVERGENTS {
        crate::timeout::check()?;
        let term: Int = floor_int(&rest);
        let next: Int = &term * &q + &q_previous;
        q_previous = q;
        q = next;
        let fraction: Real = rest - g.int(&term);
        if fraction == Real::ZERO {
            break;
        }
        rest = g.one() / fraction;
        if q <= six_x {
            continue;
        }
        tried += 1;
        if decimal_length(&q) + 40 > digits / 2 {
            break;
        }
        let q_real: Real = g.int(&q);
        let eps: Real = distance(&(&q_real * &mu)) - &largest_x_real * distance(&(&q_real * &theta));
        if eps > tolerance {
            let offset: Real = (&scale * &q_real / (g.int(d) * eps * &log_b)).lnp();
            return Ok(Int::from(first_beyond(&g, &log_b, e, &offset)?));
        }
    }
    Err(arithmetic_error(format!(
        "the reduction with the convergents of log {}/log {} fails for {}/{}",
        a, b, c, d
    )))
}

/// `(X1, Y1)`: every solution of `c a**z (a**u - 1) = d b**y (b**v - 1)` with `z, y
/// >= 0` and `u, v >= 1` has `X = z + u < X1` and `Y = y + v < Y1`.
///
/// It is `c a**X - d b**Y = K` with `K = c a**z - d b**y`, not zero (otherwise
/// `a**u = b**v`), and `|K| <= R N**e` for `N = max(X, Y)` ([`pair_growth`]: the
/// valuations make `z` and `y` logarithmic in `v` and `u`). When `d b**Y < 2 |K|`,
/// both `c a**X < 3 R N**e` and `d b**Y < 2 R N**e`, which bounds `N`; otherwise `X
/// <= kappa Y` and Baker's method ([`pair_baker_bound`], [`pair_reduced_bound`])
/// (`_pair_bounds`).
fn pair_bounds(c: &Int, a: &Int, d: &Int, b: &Int) -> PolyResult<(i64, i64)> {
    let f: Floats = Floats::digits(50);
    let (log_a, log_b) = (f.int(a).lnp(), f.int(b).lnp());
    let (growth_a, e_a) = pair_growth(&f, c, d, a, b)?;
    let (growth_b, e_b) = pair_growth(&f, d, c, b, a)?;
    let ratio: Real = abs_real((f.int(c) / f.int(d)).lnp());
    let growth = PairGrowth {
        r: growth_a + growth_b,
        e: f.max(e_a, e_b),
        kappa: f.max(f.one(), (&log_b + ratio + f.one()) / &log_a),
    };
    let PairGrowth { r, e, kappa } = &growth;
    let small: i64 = std::cmp::max(
        first_beyond(&f, &log_a, e, &(f.small(3) * r / f.int(c)).lnp())?,
        first_beyond(&f, &log_b, e, &(f.small(2) * r / f.int(d)).lnp())?,
    );
    let bound: Int = pair_baker_bound(&f, c, a, d, b, &growth)?;
    let reduced: Int = pair_reduced_bound(&f, c, a, d, b, &growth, &bound)?.min(bound);
    let largest_x: i64 = small_int(&ceil_int(&(kappa * f.int(&reduced))))? + 1;
    Ok((small.max(largest_x), small.max(small_int(&reduced)?)))
}

/// All the integers `z, y` and `u, v >= 1` with `c a**z (a**u - 1) = d b**y (b**v -
/// 1)`, for coprime integers `a, b >= 2` and `c, d >= 1`: the solutions of `c (a**x
/// - a**z) = d (b**w - b**y)` with `x = z + u > z` and `w = y + v > y`, those which
/// no cancellation of the two pairs gives (`2**x + 3**y = 2**z + 3**w`).
///
/// The proof (carried out here):
///
/// 1. at a prime `p` of `a`, `p` divides neither `a**u - 1` nor `b`, so `v_p(c) + z
///    v_p(a) = v_p(d) + v_p(b**v - 1)`, and by the lifting of the exponent `v_p(b**v
///    - 1) <= lambda_p + v_p(v)`: `z` is at least a constant and at most a constant
///    plus `log_p(v)/v_p(a)`; the same for `y` at the primes of `b`. The least values
///    are moved to 0 (the coefficients multiplied by powers of `a` and `b`);
/// 2. `c a**X - d b**Y = K` with `X = z + u`, `Y = y + v` and `K = c a**z - d b**y`
///    nonzero and at most polynomial in `max(X, Y)`; then `X log a - Y log b +
///    log(c/d)` is exponentially small in `Y`, the theorem of Baker and Wüstholz
///    bounds `Y`, and continued fractions (or the lemma of Baker and Davenport)
///    reduce the bound to a few dozen ([`pair_bounds`]);
/// 3. below the bound `z` is read off `v` and `y` off `u` (the valuations of step 1
///    are equalities) and every pair `(u, v)` is tried exactly.
///
/// `2**z (2**u - 1) = 3**y (3**v - 1)` has the solutions `(1, 1, 0, 1)`, `(1, 2, 1,
/// 1)`, `(3, 1, 0, 2)`, `(3, 2, 1, 2)` and `(4, 4, 1, 4)`; the last is `16*15 =
/// 3*80`: `2**8 + 3 = 2**4 + 3**5` (`cancelling_pair_solutions`).
pub fn cancelling_pair_solutions(c: &Int, a: &Int, d: &Int, b: &Int) -> PolyResult<BTreeSet<PairSolution>> {
    let two: Int = int(2);
    if *a < two || *b < two || !gcd(a, b).is_one() {
        return Err(value_error("the bases must be coprime and at least 2".to_string()));
    }
    if *c < Int::ONE || *d < Int::ONE {
        return Err(value_error("the coefficients must be positive".to_string()));
    }
    // the least exponents: v_p(a) z >= v_p(d) - v_p(c) at every prime of a
    let least = |c: &Int, d: &Int, a: &Int| -> i64 {
        factorint(a, None)
            .iter()
            .map(|(p, k)| -(valuation(c, p) - valuation(d, p)).div_euclid(*k as i64))
            .max()
            .unwrap_or(0)
    };
    let (z_low, y_low) = (least(c, d, a), least(d, c, b));
    let mut c1: Int = c * int_pow(a, z_low.max(0))? * int_pow(b, (-y_low).max(0))?;
    let mut d1: Int = d * int_pow(b, y_low.max(0))? * int_pow(a, (-z_low).max(0))?;
    let common: Int = gcd(&c1, &d1);
    c1 = div_floor(&c1, &common);
    d1 = div_floor(&d1, &common);
    let (x_bound, y_bound) = pair_bounds(&c1, a, &d1, b).map_err(arithmetic_as_not_implemented)?;
    // z from v and y from u by the valuations, z, y >= 0 after the shift
    let mut by_v: Vec<(i64, i64)> = Vec::new();
    for v in 1..=y_bound {
        crate::timeout::check()?;
        if let Some(z) = valuation_exponent(&c1, &d1, a, &(int_pow(b, v)? - Int::ONE)).filter(|z| *z >= 0) {
            by_v.push((v, z));
        }
    }
    let mut by_u: Vec<(i64, i64, Int)> = Vec::new();
    for u in 1..=x_bound {
        crate::timeout::check()?;
        if let Some(y) = valuation_exponent(&d1, &c1, b, &(int_pow(a, u)? - Int::ONE)).filter(|y| *y >= 0) {
            by_u.push((u, y, &d1 * int_pow(b, y)?));
        }
    }
    let mut solutions: BTreeSet<PairSolution> = BTreeSet::new();
    for (v, z) in &by_v {
        crate::timeout::check()?;
        let (left, right): (Int, Int) = (&c1 * int_pow(a, *z)?, int_pow(b, *v)? - Int::ONE);
        for (u, y, scale) in &by_u {
            if &left * (int_pow(a, *u)? - Int::ONE) == scale * &right {
                solutions.insert((z + z_low, *u, y + y_low, *v));
            }
        }
    }
    Ok(solutions)
}

/// A piece `(start, step, nonnegative)` of an interval ([`interval_pieces`]).
type Piece = (i64, i64, bool);

/// The integers of an interval as `(start, step, nonnegative)`: single values
/// (`step = 0`), a half-line `start + step*t` with `t >= 0`, or the line `t`
/// (`nonnegative` false) (`_interval_pieces`).
fn interval_pieces((low, high): Bounds) -> PolyResult<Vec<Piece>> {
    Ok(match (low, high) {
        (Some(low), Some(high)) => {
            if high.saturating_sub(low) > PAIR_POINTS {
                return Err(not_implemented(
                    "a family of two cancelling pairs in a wide bounded range",
                ));
            }
            // empty when low > high
            (low..=high).map(|v| (v, 0, true)).collect()
        }
        (Some(low), None) => vec![(low, 1, true)],
        (None, Some(high)) => vec![(high, -1, true)],
        (None, None) => vec![(0, 1, false)],
    })
}

/// `_meet`.
fn meet(first: &Bounds, second: &Bounds) -> Bounds {
    (
        first.0.into_iter().chain(second.0).max(),
        first.1.into_iter().chain(second.1).min(),
    )
}

/// The solutions of `c1 a**x + c2 a**z + c3 b**y + c4 b**w = 0` (four unknowns, one
/// in each term) when each pair can cancel, `-c2/c1` a power of `a` and `-c4/c3` one
/// of `b`: after shifting `z` and `w` it is `C (a**P - a**Q) = D (b**S - b**R)`, `C,
/// D > 0`. The pairs cancel on the family `P = Q`, `R = S`; every other solution has
/// `P > Q` and `S > R` or `P < Q` and `S < R`, given by
/// [`cancelling_pair_solutions`]. `None` for other shapes (the sieve cannot bound
/// the exponents of these: the family has them all large); `NotImplementedError` for
/// bases with a common prime (`_cancelling_pairs`).
fn cancelling_pairs(
    items: &[RationalPowerTerm],
    bounds: &[Bounds],
) -> PolyResult<Option<(BTreeSet<Exponents>, Vec<ExponentFamily>)>> {
    let d: usize = bounds.len();
    if items.len() != 4 || d != 4 {
        return Ok(None);
    }
    // each term: one unknown m_k = sigma_k n_k + tau_k with an integer base
    let mut unknown: Vec<usize> = Vec::new();
    let mut bases: Vec<Int> = Vec::new();
    let mut sigma: Vec<i64> = vec![1; d];
    for (_, term_bases) in items {
        let used: Vec<usize> = (0..d).filter(|k| term_bases[*k] != Rat::ONE).collect();
        let [k] = used.as_slice() else {
            return Ok(None);
        };
        let mut value: Rat = term_bases[*k].clone();
        if value < Rat::ONE {
            value = recip(&value);
            sigma[*k] = -1;
        }
        if !rat_is_integer(&value) {
            return Ok(None);
        }
        unknown.push(*k);
        bases.push(numer(&value));
    }
    let a: Int = bases[0].clone();
    let (first, second): (Vec<usize>, Vec<usize>) = (0..4).partition(|i| bases[*i] == a);
    let ([p_term, q_term], [r_term, s_term]) = (first.as_slice(), second.as_slice()) else {
        return Ok(None);
    };
    let b: Int = bases[*r_term].clone();
    if unknown.iter().collect::<BTreeSet<_>>().len() != d || bases[*s_term] != b {
        return Ok(None);
    }
    let mut tau: Vec<i64> = vec![0; d];
    let mut coefficients: Vec<Rat> = Vec::new();
    for (i, j, base) in [(*p_term, *q_term, &a), (*r_term, *s_term, &b)] {
        let ratio: Rat = -&items[j].0 / &items[i].0;
        if ratio <= Rat::ZERO {
            return Ok(None);
        }
        let shift: Option<i64> = if rat_is_integer(&ratio) {
            exponent_of(&numer(&ratio), base).map(|e| e as i64)
        } else if numer(&ratio).is_one() {
            exponent_of(&denom(&ratio), base).map(|e| -(e as i64))
        } else {
            None
        };
        let Some(shift) = shift else {
            return Ok(None);
        };
        // c_j base**m_j = -c_i base**(m_j + shift)
        tau[unknown[j]] = shift;
        coefficients.push(items[i].0.clone());
    }
    if !gcd(&a, &b).is_one() {
        return Err(not_implemented(
            "two cancelling pairs of powers of bases with a common prime",
        ));
    }
    let scale: Int = lcm(&denom(&coefficients[0]), &denom(&coefficients[1]));
    let scaled = |v: &Rat| -> Int { numer(v) * div_floor(&scale, &denom(v)) };
    let (mut big_c, mut big_d): (Int, Int) = (scaled(&coefficients[0]), scaled(&coefficients[1]));
    let (mut p, mut q): (usize, usize) = (unknown[*p_term], unknown[*q_term]);
    let (mut r, mut s): (usize, usize) = (unknown[*r_term], unknown[*s_term]);
    if is_negative(&big_c) {
        big_c = -big_c;
        (p, q) = (q, p);
    }
    if is_negative(&big_d) {
        big_d = -big_d;
        (r, s) = (s, r);
    }
    let common: Int = gcd(&big_c, &big_d);
    big_c = div_floor(&big_c, &common);
    big_d = div_floor(&big_d, &common);
    // the ranges of the m_k
    let ranges: Vec<Bounds> = bounds
        .iter()
        .enumerate()
        .map(|(k, (low, high))| {
            if sigma[k] == 1 {
                (low.map(|v| v + tau[k]), high.map(|v| v + tau[k]))
            } else {
                (high.map(|v| tau[k] - v), low.map(|v| tau[k] - v))
            }
        })
        .collect();
    let original = |m: &[i64]| -> Exponents { (0..d).map(|k| sigma[k] * (m[k] - tau[k])).collect() };
    let inside = |m: &[i64]| -> bool {
        m.iter()
            .zip(&ranges)
            .all(|(v, (low, high))| low.map_or(true, |low| *v >= low) && high.map_or(true, |high| *v <= high))
    };
    let mut points: BTreeSet<Exponents> = BTreeSet::new();
    for (z, u, y, v) in cancelling_pair_solutions(&big_c, &a, &big_d, &b)? {
        for (p_value, q_value, r_value, s_value) in [(z + u, z, y, y + v), (z, z + u, y + v, y)] {
            let mut m: Exponents = vec![0; d];
            (m[p], m[q], m[r], m[s]) = (p_value, q_value, r_value, s_value);
            if inside(&m) {
                points.insert(original(&m));
            }
        }
    }
    // the family P = Q = s, R = S = t
    let mut families: Vec<ExponentFamily> = Vec::new();
    let s_pieces: Vec<Piece> = interval_pieces(meet(&ranges[p], &ranges[q]))?;
    let t_pieces: Vec<Piece> = interval_pieces(meet(&ranges[r], &ranges[s]))?;
    if (s_pieces.len() * t_pieces.len()) as i64 > PAIR_POINTS {
        return Err(not_implemented(
            "a family of two cancelling pairs in a wide bounded range",
        ));
    }
    let rays: bool = s_pieces
        .iter()
        .chain(&t_pieces)
        .any(|(_, step, nonnegative)| *step != 0 && *nonnegative);
    let split = |pieces: Vec<Piece>| -> Vec<Piece> {
        if rays && pieces == [(0, 1, false)] {
            vec![(0, 1, true), (-1, -1, true)]
        } else {
            pieces
        }
    };
    let (s_pieces, t_pieces) = (split(s_pieces), split(t_pieces));
    for (s0, s_step, s_flag) in &s_pieces {
        for (t0, t_step, t_flag) in &t_pieces {
            let mut m0: Exponents = vec![0; d];
            (m0[p], m0[q], m0[r], m0[s]) = (*s0, *s0, *t0, *t0);
            let offset: Exponents = original(&m0);
            let mut directions: Vec<Exponents> = Vec::new();
            let mut all_nonnegative: bool = true;
            for (step, flag, pair) in [(*s_step, *s_flag, [p, q]), (*t_step, *t_flag, [r, s])] {
                if step != 0 {
                    directions.push(
                        (0..d)
                            .map(|k| if pair.contains(&k) { sigma[k] * step } else { 0 })
                            .collect(),
                    );
                    all_nonnegative = all_nonnegative && flag;
                }
            }
            if directions.is_empty() {
                points.insert(offset);
                continue;
            }
            // the parameters in the order of the unknowns
            directions.sort_by_key(|direction| direction.iter().position(|v| *v != 0));
            families.push((offset, directions, all_nonnegative));
        }
    }
    Ok(Some((points, families)))
}

// ---------------------------------------------------------------------------
// Ramanujan–Nagell equations X**2 + D = K*c**n

/// The largest search for the fundamental solutions of a Pell equation by
/// Nagell's bounds (beyond it they are those of the LMM algorithm)
/// (`_PELL_SEARCH`).
const PELL_SEARCH: i64 = 200_000;

/// The least `(T, V)`, `T, V > 0`, with `T**2 - R V**2 = 1` (`R > 0` not a
/// square): the first convergent of the continued fraction of `sqrt(R)` of norm
/// 1 (`_fundamental_unit`).
fn fundamental_unit(r: &Int) -> PolyResult<(Int, Int)> {
    let a0: Int = isqrt(r);
    let (mut m, mut d, mut a): (Int, Int, Int) = (Int::ZERO, Int::ONE, a0.clone());
    let (mut p_previous, mut p): (Int, Int) = (Int::ONE, a0.clone());
    let (mut q_previous, mut q): (Int, Int) = (Int::ZERO, Int::ONE);
    while !(&p * &p - r * &q * &q).is_one() {
        crate::timeout::check()?;
        m = &d * &a - &m;
        d = div_floor(&(r - &m * &m), &d);
        a = div_floor(&(&a0 + &m), &d);
        let next_p: Int = &a * &p + &p_previous;
        p_previous = std::mem::replace(&mut p, next_p);
        let next_q: Int = &a * &q + &q_previous;
        q_previous = std::mem::replace(&mut q, next_q);
    }
    Ok((p, q))
}

/// Solutions `(x, y)`, `x, y >= 0`, of `x**2 - R y**2 = N` (`N != 0`) among
/// which, up to the signs of `x` and `y`, is one of every class (the solutions
/// of a class are the products with the powers of the fundamental unit). By
/// Nagell's theorem every class has one with `y**2 <= V**2 |N|/(2 (T + 1))` for
/// `N > 0` and `y**2 <= V**2 |N|/(2 (T - 1))` for `N < 0`, `T + V sqrt(R)` the
/// fundamental unit; when that is too many values of `y` the fundamental
/// solutions are those of the LMM algorithm
/// ([`crate::solvers::diophantine::diop_DN_int`]) (`_pell_representatives`).
fn pell_representatives(r: &Int, n: &Int, unit: &(Int, Int)) -> PolyResult<Vec<(Int, Int)>> {
    let (t, v) = unit;
    let two: Int = Int::from(2u8);
    let shifted: Int = if is_negative(n) { t - Int::ONE } else { t + Int::ONE };
    let limit: Int = isqrt(&div_floor(&(v * v * abs(n)), &(&two * shifted))) + Int::ONE;
    if limit > Int::from(PELL_SEARCH) {
        let found: Vec<(Int, Int)> = crate::solvers::diophantine::diop_DN_int(r, n)?;
        return Ok(found.iter().map(|(x, y)| (abs(x), abs(y))).collect());
    }
    let mut found: Vec<(Int, Int)> = Vec::new();
    let mut y: Int = Int::ZERO;
    while y <= limit {
        let square: Int = n + r * &y * &y;
        if !is_negative(&square) {
            let x: Int = isqrt(&square);
            if &x * &x == square {
                found.push((x, y.clone()));
            }
        }
        y += Int::ONE;
    }
    Ok(found)
}

/// The absolute logarithmic height of `P + Q sqrt(R)` (`R` not a square, `root`
/// its square root at the working precision) (`_quadratic_height`).
fn quadratic_height(f: &Floats, p: &Rat, q: &Rat, r: &Int, root: &Real) -> Real {
    if q.is_zero() {
        return f.ln_int(&std::cmp::max(abs(&numer(p)), denom(p)));
    }
    let trace: Rat = p + p;
    let norm: Rat = p * p - rat_from_int(r) * q * q;
    let leading: Int = lcm(&denom(&trace), &denom(&norm));
    let (p_value, q_value): (Real, Real) = (f.rational(p), f.rational(q));
    let value: Real = &p_value + &q_value * root;
    let conjugate: Real = &p_value - &q_value * root;
    let measure: Real = f.int(&leading) * f.max(f.one(), abs_real(value)) * f.max(f.one(), abs_real(conjugate));
    measure.ln() / f.small(2)
}

fn sqrt_int(f: &Floats, n: &Int) -> Real {
    dashu_base::SquareRoot::sqrt(&f.int(n))
}

/// `T + V sqrt(R)` at the working precision.
fn unit_value(f: &Floats, unit: &(Int, Int), root: &Real) -> Real {
    f.int(&unit.0) + f.int(&unit.1) * root
}

/// A bound on the `k >= 0` for which the coefficient `U_k` of `sqrt(R)` in
/// `gamma*eps**k` is a power `c**m` (`gamma = a + b sqrt(R) > 0` of norm `N !=
/// 0`, `eps = T + V sqrt(R)`).
///
/// `U_k = (gamma eps**k - gammabar eps**-k)/(2 sqrt(R))`, so `Lambda =
/// log(gamma/(2 sqrt(R))) + k log(eps) - m log(c) = log(1 + delta)` with
/// `|delta| <= |gammabar| eps**-k/(2 sqrt(R))`, not zero. The theorem of Baker
/// and Wüstholz for three logarithms in the real quadratic field bounds `k`; the
/// lemma of Baker and Davenport in the form of Dujella and Pethő, with the
/// convergents of `log(eps)/log(c)`, reduces the bound (`_pell_power_bound`).
fn pell_power_bound(gamma: &(Int, Int), unit: &(Int, Int), r: &Int, c: &Int) -> PolyResult<Int> {
    let (a, b) = gamma;
    let two_r: Int = Int::from(2u8) * r;
    // alpha = gamma/(2 sqrt(R)) = b/2 + a/(2 R) sqrt(R)
    let alpha: Quadratic = (
        rat_from_parts(b.clone(), Int::from(2u8)),
        rat_from_parts(a.clone(), two_r),
    );
    if (a * a - r * b * b).is_zero() {
        return Err(value_error("gamma must have a nonzero norm".to_string()));
    }
    let f: Floats = Floats::digits(60);
    let half: Real = f.one() / f.small(2);
    let root: Real = sqrt_int(&f, r);
    let g: Real = f.int(a) + f.int(b) * &root;
    let gbar: Real = f.int(a) - f.int(b) * &root;
    let log_eps: Real = unit_value(&f, unit, &root).ln();
    let log_c: Real = f.ln_int(c);
    let offset: Real = (abs_real(gbar.clone()) / &root).ln();
    // beyond k1 the estimate |Lambda| <= 2 |delta| holds
    let first: Int = std::cmp::max(Int::ZERO, ceil_int(&(&offset / &log_eps)) + Int::ONE);
    let h_alpha: Real = quadratic_height(&f, &alpha.0, &alpha.1, r, &root);
    let two_root: Real = &root * f.small(2);
    let log_alpha: Real = (&g / &two_root).ln();
    let heights: [Real; 3] = [
        f.max(f.max(h_alpha, abs_real(log_alpha) * &half), half.clone()),
        f.max(&log_eps * &half, half.clone()),
        f.max(log_c.clone(), half.clone()),
    ];
    let constant: Real = f.int(&(Int::from(18 * 24 * 81) * Int::from(64u8).pow(5)))
        * f.small(12).ln()
        * &heights[0]
        * &heights[1]
        * &heights[2];
    let size: Real = ((abs_real(g) + abs_real(gbar)) / &two_root).ln();
    let kappa: Real = f.max(f.one(), (&log_eps + f.max(f.small(0), size)) / &log_c);
    let mut k: Real = f.int(&Int::from(10u8).pow(40));
    for _ in 0..300 {
        k = (&constant * f.max((&kappa * &k).ln(), f.one()) + &offset) / &log_eps;
    }
    let bound: Int = ceil_int(&(k * f.rational(&rat(1001, 1000)))) + Int::from(2u8);
    let bound_real: Real = f.int(&bound);
    if !(&bound_real * &log_eps - &offset > &constant * f.max((&kappa * &bound_real).ln(), f.one())
        && log_eps > &constant / &bound_real)
    {
        return Err(arithmetic_error("the Baker bound was not established".to_string()));
    }
    if let Some(relation) = multiplicative_relation(&alpha, r, c, unit)? {
        return Ok(std::cmp::max(
            two_logarithms_bound(a, b, unit, r, c, &bound, &relation)?,
            first,
        ));
    }
    let mut reduced: Int = bound;
    for _ in 0..4 {
        let smaller: Int = dujella_petho(a, b, unit, r, c, &reduced)?;
        if smaller >= reduced {
            break;
        }
        reduced = smaller;
    }
    Ok(std::cmp::max(reduced, first))
}

/// An element `P + Q sqrt(R)` of a real quadratic field.
type Quadratic = (Rat, Rat);

/// `_quadratic_product`.
fn quadratic_product(x: &Quadratic, y: &Quadratic, r: &Rat) -> Quadratic {
    (&x.0 * &y.0 + r * &x.1 * &y.1, &x.0 * &y.1 + &x.1 * &y.0)
}

/// `_quadratic_power`.
fn quadratic_power(x: &Quadratic, n: i64, r: &Rat) -> PolyResult<Quadratic> {
    let base: Quadratic = if n < 0 {
        // the inverse of P + Q sqrt(R) is its conjugate over its norm
        let norm: Rat = &x.0 * &x.0 - r * &x.1 * &x.1;
        (&x.0 / &norm, -&x.1 / &norm)
    } else {
        x.clone()
    };
    let mut result: Quadratic = (Rat::ONE, Rat::ZERO);
    for _ in 0..n.unsigned_abs() {
        crate::timeout::check()?;
        result = quadratic_product(&result, &base, r);
    }
    Ok(result)
}

/// The largest exponent tried in a multiplicative relation
/// (`_RELATION_EXPONENT`).
const RELATION_EXPONENT: i64 = 64;

/// `(p, i, j)` with `p > 0` and `alpha**p = +-eps**i * c**j` exactly, for `alpha
/// = P + Q sqrt(R)` and `eps = T + V sqrt(R)`; `None` when there is none. Taking
/// norms, `N(alpha)**p = c**(2 j)` fixes `j/p`; then `alpha**p/c**j` must be a
/// unit, a power of `eps` up to sign (for `p` or `2 p`, as `eps` may be the
/// square of the fundamental unit) (`_multiplicative_relation`).
fn multiplicative_relation(
    alpha: &Quadratic,
    r: &Int,
    c: &Int,
    unit: &(Int, Int),
) -> PolyResult<Option<(i64, i64, i64)>> {
    let radicand: Rat = rat_from_int(r);
    let norm: Rat = rat_abs(&(&alpha.0 * &alpha.0 - &radicand * &alpha.1 * &alpha.1));
    let primes: BTreeSet<Int> = factorint(c, None).into_keys().collect();
    for value in [numer(&norm), denom(&norm)] {
        if primes_of(&[value]).iter().any(|p| !primes.contains(p)) {
            return Ok(None);
        }
    }
    let mut exponent: Option<Rat> = None;
    for prime in &primes {
        let ratio: Rat = rat(rational_valuation(&norm, prime), 2 * valuation(c, prime));
        if exponent.as_ref().is_some_and(|e| *e != ratio) {
            return Ok(None);
        }
        exponent = Some(ratio);
    }
    let Some(exponent) = exponent else {
        return Ok(None);
    };
    let eps: Quadratic = (rat_from_int(&unit.0), rat_from_int(&unit.1));
    let f: Floats = Floats::digits(40);
    let root: Real = sqrt_int(&f, r);
    let log_eps: Real = unit_value(&f, unit, &root).ln();
    let (top, bottom): (i64, i64) = (small_int(&numer(&exponent))?, small_int(&denom(&exponent))?);
    for factor in [1, 2] {
        let p: i64 = factor * bottom;
        if p > RELATION_EXPONENT {
            return Ok(None);
        }
        let j: i64 = factor * top;
        let scale: Rat = rat_power(&rat_from_int(c), j);
        let power: Quadratic = quadratic_power(alpha, p, &radicand)?;
        let beta: Quadratic = (power.0 / &scale, power.1 / &scale);
        let size: Real = abs_real(f.rational(&beta.0) + f.rational(&beta.1) * &root);
        if size == Real::ZERO {
            return Ok(None);
        }
        let i: i64 = small_int(&nearest_int(&(size.ln() / &log_eps)))?;
        let power: Quadratic = quadratic_power(&eps, i, &radicand)?;
        if beta == power || beta == (-&power.0, -&power.1) {
            return Ok(Some((p, i, j)));
        }
    }
    Ok(None)
}

/// The nearest integer (`mpmath.nint`).
fn nearest_int(x: &Real) -> Int {
    x.round().to_int().value()
}

/// The partial quotients `a_0, ..., a_N` of `log(eps)/log(c)`, `q_N` the first
/// denominator above `limit`, the same at twice the precision
/// (`_ratio_quotients`).
fn ratio_quotients(r: &Int, unit: &(Int, Int), c: &Int, limit: &Int) -> PolyResult<Vec<Int>> {
    let digits: usize = 3 * decimal_length(limit) + 60;
    let mut results: Vec<Vec<Int>> = Vec::new();
    for working in [digits, 2 * digits] {
        let f: Floats = Floats::digits(working);
        let mut theta: Real = unit_value(&f, unit, &sqrt_int(&f, r)).ln() / f.ln_int(c);
        let mut quotients: Vec<Int> = Vec::new();
        let (mut q_previous, mut q): (Int, Int) = (Int::ONE, Int::ZERO);
        while q <= *limit {
            let term: Int = floor_int(&theta);
            quotients.push(term.clone());
            let next: Int = &term * &q + &q_previous;
            q_previous = std::mem::replace(&mut q, next);
            let fraction: Real = theta - f.int(&term);
            if fraction == Real::ZERO {
                return Err(arithmetic_error("the continued fraction ended".to_string()));
            }
            theta = f.one() / fraction;
        }
        results.push(quotients);
    }
    if results[0] != results[1] {
        return Err(arithmetic_error(format!(
            "the partial quotients of log(eps)/log({}) are not settled",
            c
        )));
    }
    Ok(results.swap_remove(0))
}

/// The bound of [`pell_power_bound`] when `alpha**p = +-eps**i c**j`: `p Lambda =
/// K log(eps) - M log(c)` with `K = p k + i`, `M = p m - j`, so `|theta - M/K| <=
/// p |gammabar| eps**-k/(sqrt(R) K log(c))`. Either the right-hand side is at
/// least `1/(2 K**2)`, or `M/K` is a convergent of `theta = log(eps)/log(c)` with
/// denominator at most `K` and then `1/((A + 2) K**2)` is below it, `A` the
/// largest partial quotient before the denominators pass `p bound + |i|`
/// (`_two_logarithms_bound`).
fn two_logarithms_bound(
    a: &Int,
    b: &Int,
    unit: &(Int, Int),
    r: &Int,
    c: &Int,
    bound: &Int,
    relation: &(i64, i64, i64),
) -> PolyResult<Int> {
    let (p, i, _) = relation;
    let shift: Int = Int::from(i.unsigned_abs());
    let largest: Int = Int::from(*p) * bound + &shift;
    let quotients: Vec<Int> = ratio_quotients(r, unit, c, &largest)?;
    let top: Int = quotients[1..].iter().max().cloned().unwrap_or(Int::ONE);
    let f: Floats = Floats::digits(50);
    let root: Real = sqrt_int(&f, r);
    let eps: Real = unit_value(&f, unit, &root);
    let weight: Real = f.small(*p) * abs_real(f.int(a) - f.int(b) * &root) / (&root * f.ln_int(c));
    // eps**k < weight*(top + 2)*K with K <= largest
    let product: Real = &weight * f.int(&((top + Int::from(2u8)) * &largest));
    let convergent: Int = ceil_int(&(product.ln() / eps.ln())) + Int::ONE;
    // eps**k <= 2 weight K: false from some k on, and for every larger k
    // once false at k >= 1 (eps >= 2 grows faster than p*k + |i| + 1)
    let twice: Real = &weight * f.small(2);
    let mut k: Int = Int::ONE;
    let mut power: Real = eps.clone();
    while power <= &twice * f.int(&(Int::from(*p) * &k + &shift + Int::ONE)) {
        k += Int::ONE;
        power *= &eps;
    }
    Ok(std::cmp::max(std::cmp::max(convergent, k), shift + Int::ONE))
}

/// The bound on `k` of [`pell_power_bound`] reduced from `bound` by a convergent
/// `p/q` of `theta = log(eps)/log(c)` with `q > 6 bound` and `eps0 = ||q mu|| -
/// bound ||q theta|| > 0`, `mu = log(gamma/(2 sqrt(R)))/log(c)`: no solution of
/// `|k theta - m + mu| < A eps**-k` has `log(A q/eps0)/log(eps) <= k <= bound`.
/// The same bound at twice the precision is required (`_dujella_petho`).
fn dujella_petho(a: &Int, b: &Int, unit: &(Int, Int), r: &Int, c: &Int, bound: &Int) -> PolyResult<Int> {
    let length: usize = decimal_length(bound);
    let first: Int = dujella_petho_at(a, b, unit, r, c, bound, 2 * length + 80)?;
    let second: Int = dujella_petho_at(a, b, unit, r, c, bound, 4 * length + 160)?;
    if first != second {
        return Err(arithmetic_error(format!(
            "the reduction is not settled at {} digits",
            4 * length + 160
        )));
    }
    Ok(first)
}

/// `_dujella_petho_at`.
fn dujella_petho_at(
    a: &Int,
    b: &Int,
    unit: &(Int, Int),
    r: &Int,
    c: &Int,
    bound: &Int,
    digits: usize,
) -> PolyResult<Int> {
    let f: Floats = Floats::digits(digits);
    let root: Real = sqrt_int(&f, r);
    let g: Real = f.int(a) + f.int(b) * &root;
    let gbar: Real = f.int(a) - f.int(b) * &root;
    let log_eps: Real = unit_value(&f, unit, &root).ln();
    let log_c: Real = f.ln_int(c);
    let theta: Real = &log_eps / &log_c;
    let mu: Real = (g / (&root * f.small(2))).ln() / &log_c;
    let weight: Real = abs_real(gbar) / (&root * &log_c);
    let tolerance: Real = f.one() / f.int(&Int::from(10u8).pow(25));
    let bound_real: Real = f.int(bound);
    let six_bounds: Int = Int::from(6u8) * bound;
    let mut rest: Real = theta.clone();
    let (mut q_previous, mut q): (Int, Int) = (Int::ONE, Int::ZERO);
    let mut tried: usize = 0;
    while tried < CONVERGENTS {
        let term: Int = floor_int(&rest);
        let next: Int = &term * &q + &q_previous;
        q_previous = std::mem::replace(&mut q, next);
        let fraction: Real = rest - f.int(&term);
        if fraction == Real::ZERO {
            break;
        }
        rest = f.one() / fraction;
        if q <= six_bounds {
            continue;
        }
        tried += 1;
        if decimal_length(&q) + 30 > digits / 2 {
            break;
        }
        let q_real: Real = f.int(&q);
        let (q_mu, q_theta): (Real, Real) = (&q_real * &mu, &q_real * &theta);
        let from_mu: Real = abs_real(&q_mu - f.int(&nearest_int(&q_mu)));
        let from_theta: Real = abs_real(&q_theta - f.int(&nearest_int(&q_theta)));
        let eps0: Real = from_mu - &bound_real * from_theta;
        if eps0 > tolerance {
            let reduced: Int = floor_int(&((&weight * &q_real / eps0).ln() / &log_eps)) + Int::ONE;
            return Ok(std::cmp::max(Int::ZERO, reduced));
        }
    }
    Err(arithmetic_error(format!(
        "the reduction with the convergents of log(eps)/log({}) fails",
        c
    )))
}

/// Whether `a + b sqrt(R) > 0`, for `(a, b)` not both zero.
fn is_positive_quadratic(a: &Int, b: &Int, r: &Int) -> bool {
    if b.is_zero() {
        return *a > Int::ZERO;
    }
    if a.is_zero() {
        return *b > Int::ZERO;
    }
    let (left, right): (Int, Int) = (a * a, r * b * b);
    match (*a > Int::ZERO, *b > Int::ZERO) {
        (true, true) => true,
        (true, false) => left > right,
        (false, true) => right > left,
        (false, false) => false,
    }
}

/// All the `(X, m)`, `X >= 0`, `m >= 0`, with `X**2 - R c**(2 m) = N`, for `R > 0`
/// not a square and `N != 0`: the coefficient of `sqrt(R)` along each class of
/// solutions of `X**2 - R U**2 = N` (a binary recurrence) is a power of `c` for
/// finitely many terms, all below [`pell_power_bound`] (`_pell_powers`).
fn pell_powers(r: &Int, n: &Int, c: &Int) -> PolyResult<BTreeSet<(Int, u64)>> {
    let unit: (Int, Int) = fundamental_unit(r)?;
    let (t, v) = &unit;
    let mut starts: BTreeSet<(Int, Int)> = BTreeSet::new();
    for (x, y) in pell_representatives(r, n, &unit)? {
        for sx in [x.clone(), -x.clone()] {
            for sy in [y.clone(), -y.clone()] {
                starts.insert((sx.clone(), sy));
            }
        }
    }
    let mut found: BTreeSet<(Int, u64)> = BTreeSet::new();
    for (a, b) in starts {
        // gamma < 0: U_k is eventually negative and stays so
        let limit: Option<Int> = if is_positive_quadratic(&a, &b, r) {
            Some(pell_power_bound(&(a.clone(), b.clone()), &unit, r, c)?)
        } else {
            None
        };
        let (mut a, mut b): (Int, Int) = (a, b);
        let mut k: Int = Int::ZERO;
        loop {
            crate::timeout::check()?;
            if b > Int::ZERO {
                if let Some(m) = exponent_of(&b, c) {
                    found.insert((abs(&a), m));
                }
            }
            let ends: bool = match &limit {
                Some(limit) => k >= *limit,
                None => is_negative(&b),
            };
            if ends {
                break;
            }
            (a, b) = (&a * t + r * &b * v, &a * v + &b * t);
            k += Int::ONE;
        }
    }
    Ok(found)
}

/// All the pairs of integers `X >= 0`, `n >= 0` with `X**2 + D = K*c**n`, for
/// integers `D != 0`, `K != 0` and `c >= 2`, sorted.
///
/// The list is complete. With `n = 2 m + s`, `s` in `{0, 1}`, the equation is
/// `X**2 - R U**2 = -D` with `R = K c**s` and `U = c**m`: when `R` is a square,
/// `(sqrt(R) U - X)(sqrt(R) U + X) = D` leaves finitely many cases; otherwise the
/// solutions of the Pell equation are finitely many classes of binary recurrences
/// (Nagell's bounds for their fundamental solutions), and a term of one of them
/// is a power of `c` only below a bound given by the theorem of Baker and
/// Wüstholz for three logarithms (`U_k = c**m` makes `log(gamma/(2 sqrt(R))) + k
/// log(eps) - m log(c)` exponentially small), reduced by the lemma of Baker and
/// Davenport (Dujella and Pethő); the terms below the bound are computed exactly.
/// For `K < 0`, `|K| c**n <= -D` (`ramanujan_nagell`).
pub fn ramanujan_nagell(d: &Int, k: &Int, c: &Int) -> PolyResult<Vec<(Int, u64)>> {
    if *c < Int::from(2u8) {
        return Err(value_error("the base must be at least 2".to_string()));
    }
    if d.is_zero() || k.is_zero() {
        return Err(value_error("D and K must not be zero".to_string()));
    }
    let mut found: BTreeSet<(Int, u64)> = BTreeSet::new();
    if is_negative(k) {
        let opposite: Int = -d.clone();
        let (mut n, mut power): (u64, Int) = (0, -k.clone());
        while power <= opposite {
            let square: Int = &opposite - &power;
            let x: Int = isqrt(&square);
            if &x * &x == square {
                found.insert((x, n));
            }
            n += 1;
            power *= c;
        }
        return Ok(found.into_iter().collect());
    }
    let two: Int = Int::from(2u8);
    for s in [0u64, 1] {
        let r: Int = if s == 0 { k.clone() } else { k * c };
        let root: Int = isqrt(&r);
        if &root * &root == r {
            for f in divisors(&abs(d))? {
                for low in [f.clone(), -f.clone()] {
                    let high: Int = div_floor(d, &low);
                    if low > high {
                        continue;
                    }
                    let (u, remainder) = div_mod_floor(&(&low + &high), &(&two * &root));
                    if !remainder.is_zero() {
                        continue;
                    }
                    if let Some(m) = exponent_of(&u, c) {
                        found.insert((div_floor(&(&high - &low), &two), 2 * m + s));
                    }
                }
            }
            continue;
        }
        for (x, m) in pell_powers(&r, &-d.clone(), c)? {
            found.insert((x, 2 * m + s));
        }
    }
    Ok(found.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(a: i64, b: i64, c: i64, r: i64, s: i64) -> Vec<(u64, u64)> {
        pillai(&int(a), &int(b), &int(c), &int(r), &int(s)).unwrap()
    }

    #[test]
    fn settled_quotients() {
        // the partial quotients settled by doubling the digits are those at many digits
        let limit: Int = Int::from(1_000_000u32);
        assert_eq!(
            stable_partial_quotients(&Int::from(2u8), &Int::from(3u8), &limit).unwrap(),
            partial_quotients(&Int::from(2u8), &Int::from(3u8), &limit, 400).unwrap()
        );
    }

    #[test]
    fn docstring_examples() {
        assert_eq!(p(3, 2, 1, 1, 1), vec![(1, 1), (2, 3)]);
        assert_eq!(p(2, 3, 13, 1, 1), vec![(4, 1), (8, 5)]);
        assert_eq!(p(2, 5, 3, 1, 1), vec![(2, 0), (3, 1), (7, 3)]);
        assert_eq!(p(5, 7, 1, 1, 1), vec![]);
        assert_eq!(p(2, 3, -1, 1, 1), vec![(1, 1), (3, 2)]);
        assert_eq!(p(4, 2, 12, 1, 1), vec![(2, 2)]);
        assert_eq!(p(10, 3, 73, 1, 1), vec![(2, 3)]);
        assert_eq!(p(5, 2, -3, 1, 2), vec![(0, 1), (1, 2), (3, 6)]);
        assert_eq!(p(5, 11, 4, 5, 1), vec![(0, 0), (2, 2)]);
        let one: Vec<Rat> = vec![rat(1, 1)];
        let terms: Vec<ExponentialTerm> = vec![
            (one.clone(), rat(2, 1)),
            (vec![rat(-1, 1), rat(0, 1), rat(0, 1)], rat(1, 1)),
        ];
        assert_eq!(exponential_polynomial_roots(&terms).unwrap(), vec![2, 4]);
        let terms: Vec<ExponentialTerm> = vec![
            (one.clone(), rat(3, 1)),
            (one.clone(), rat(4, 1)),
            (vec![rat(-1, 1)], rat(5, 1)),
        ];
        assert_eq!(exponential_polynomial_roots(&terms).unwrap(), vec![2]);
        let terms: Vec<ExponentialTerm> = vec![
            (one.clone(), rat(2, 1)),
            (one.clone(), rat(1, 2)),
            (vec![rat(-5, 2)], rat(1, 1)),
        ];
        assert_eq!(exponential_polynomial_roots(&terms).unwrap(), vec![-1, 1]);
    }

    /// The docstring of `cancelling_pair_solutions`, and the lifting of the
    /// exponent: `v_2(3**2 - 1) - 1 = 2`, `v_3(2**2 - 1) = 1`, `v_11(3**5 - 1) = 2`.
    #[test]
    fn two_cancelling_pairs() {
        let found = cancelling_pair_solutions(&int(1), &int(2), &int(1), &int(3)).unwrap();
        let expected = [(1, 1, 0, 1), (1, 2, 1, 1), (3, 1, 0, 2), (3, 2, 1, 2), (4, 4, 1, 4)];
        assert_eq!(found, BTreeSet::from(expected));
        assert!(cancelling_pair_solutions(&int(1), &int(2), &int(1), &int(6)).is_err());
        assert_eq!(lifting_excess(&int(2), &int(3)).unwrap(), 2);
        assert_eq!(lifting_excess(&int(3), &int(2)).unwrap(), 1);
        assert_eq!(lifting_excess(&int(11), &int(3)).unwrap(), 2);
    }
}
