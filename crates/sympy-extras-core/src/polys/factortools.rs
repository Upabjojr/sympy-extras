//! Port of `sympy_extras/polys/factortools.py` (the part over `ZZ` and
//! `QQ`): factorisation of dense univariate polynomials, Zassenhaus'
//! algorithm and van Hoeij's recombination.
//!
//! For a primitive square-free `f` in `ZZ[x]` with leading coefficient `l`:
//! a prime `p` not dividing `l` such that `f` stays square-free modulo `p`
//! is chosen (among the first few such primes, the one giving the fewest
//! modular factors), `f` is factored over `GF(p)`, the factorisation `f = l
//! f_1 ... f_r (mod p)` is lifted to a modulus `m = p**(2**j)` above twice
//! the Mignotte bound by quadratic Hensel lifting (pairs of factors, the
//! list split in halves recursively), and the true factors are found by
//! trial division of the primitive parts of `l prod_{i in S} f_i mod m`
//! (symmetric residues) for the subsets `S` of increasing size up to half
//! the remaining factors; from ten modular factors on, by van Hoeij's lattice
//! reduction instead (the knapsack of the logarithmic derivatives of the
//! modular factors, fed gradually: see [`dup_zz_van_hoeij`]). Over
//! `QQ` the denominators are cleared first. The square-free decomposition
//! comes first.
//!
//! Over a number field `QQ(alpha)` ([`AlgebraicField`]) Trager's algorithm:
//! a shift `x -> x - s alpha` making the norm square-free, the norm factored
//! over `QQ`, and each of its factors giving a factor by a gcd over the
//! field.
//!
//! References
//! ==========
//!
//! 1. J. von zur Gathen, J. Gerhard, *Modern Computer Algebra*, 3rd ed.,
//!    Cambridge University Press, 2013, Chapter 15 (Algorithms 15.10,
//!    15.17, 15.19; the Mignotte bound, Corollary 6.33).
//! 2. H. Zassenhaus, *On Hensel factorization I*, Journal of Number Theory
//!    1 (1969), 291-311.
//! 3. K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
//!    Algebra*, Kluwer, 1992, Chapter 8.
//! 4. M. van Hoeij, *Factoring polynomials and the knapsack problem*,
//!    Journal of Number Theory 95 (2002), 167-189; W. Hart, M. van Hoeij,
//!    A. Novocin, *Practical polynomial factoring in polynomial time*,
//!    ISSAC 2011, 163-170 (see [`dup_zz_van_hoeij`]).

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{arithmetic_error, value_error, PolyResult};
use crate::numbers::*;

use super::densearith::{dup_add, dup_div, dup_max_norm, dup_mul, dup_mul_ground, dup_sub};
use super::densebasic::{dup_LC, dup_convert, dup_degree};
use super::densetools::{
    dup_clear_denoms, dup_decompose_content, dup_diff, dup_monic, dup_primitive, dup_shift, dup_trunc,
};
use super::domains::algebraicfield::{AlgebraicElement, AlgebraicField};
use super::domains::{Domain, FiniteField, IntegerRing, RationalField, QQ, ZZ};
use super::euclidtools::{dup_gcd, dup_gcdex};
use super::galoistools::{gf_ddf, gf_factor_sqf};
use super::lattice::{default_delta, lll_reduction};
use super::sqfreetools::{dup_sqf_list, dup_sqf_p, Factor};

/// How many good primes are tried, keeping the one with the fewest factors.
const PRIMES_TRIED: usize = 5;
/// From this number of modular factors on, the factors are recombined by
/// lattice reduction (van Hoeij) rather than by the subset search.
const KNAPSACK_THRESHOLD: usize = 10;
/// How many times the lifting is squared before van Hoeij's recombination
/// gives up for the subset search.
const KNAPSACK_LIFTS: usize = 4;
/// The fewest bits of a coefficient fed to the knapsack lattice at a time
/// (`r` bits for `r` modular factors when that is more).
const KNAPSACK_MIN_BITS: usize = 16;

fn trunc(f: &[Int], m: &Int) -> Vec<Int> {
    dup_trunc(f, m, &ZZ).expect("a nonzero modulus")
}

/// The division of the Hensel steps, by a monic polynomial, which is exact.
fn div_monic(f: &[Int], g: &[Int]) -> (Vec<Int>, Vec<Int>) {
    dup_div(f, g, &ZZ).expect("a division by a monic polynomial")
}

fn to_field(f: &[Int], field: &FiniteField) -> Vec<u64> {
    dup_convert(f, &ZZ, field).expect("integers have images modulo p")
}

fn from_field(f: &[u64], field: &FiniteField) -> Vec<Int> {
    dup_convert(f, field, &ZZ).expect("residues are integers")
}

/// The sort key of the Python code, `(len(g), g)`.
fn by_degree_then_coefficients(a: &Vec<Int>, b: &Vec<Int>) -> std::cmp::Ordering {
    (a.len(), a).cmp(&(b.len(), b))
}

/// `(isqrt(n + 1) + 1) 2**n ||f||_inf |lc(f)|`, a bound on the absolute
/// values of the coefficients of `lc(f) g` for every factor `g` of `f`
/// (Mignotte).
pub fn dup_zz_mignotte_bound(f: &[Int], k: &IntegerRing) -> Int {
    let n: usize = f.len() - 1;
    let root: Int = isqrt(&Int::from(n + 1)) + Int::ONE;
    root * Int::from(2u8).pow(n) * dup_max_norm(f, k) * abs(&f[0])
}

/// The first 60 primes, the ones tried in turn.
fn primes() -> Vec<u64> {
    let mut found: Vec<u64> = Vec::new();
    let mut candidate: u64 = 2;
    while found.len() < 60 {
        if found.iter().all(|q| candidate % q != 0) {
            found.push(candidate);
        }
        candidate += 1;
    }
    found
}

/// One quadratic Hensel step: from `f = g h`, `s g + t h = 1` modulo `m`
/// (`h` monic, `deg s < deg h`, `deg t < deg g`) to the same congruences
/// modulo `m**2`.
pub fn dup_zz_hensel_step(
    m: &Int,
    f: &[Int],
    g: &[Int],
    h: &[Int],
    s: &[Int],
    t: &[Int],
) -> (Vec<Int>, Vec<Int>, Vec<Int>, Vec<Int>) {
    let k: &IntegerRing = &ZZ;
    let big_m: Int = m * m;
    let e: Vec<Int> = trunc(&dup_sub(f, &dup_mul(g, h, k), k), &big_m);
    let (q, r) = div_trunc(&dup_mul(s, &e, k), h, &big_m);
    let g1: Vec<Int> = trunc(
        &dup_add(&dup_add(g, &dup_mul(t, &e, k), k), &dup_mul(&q, g, k), k),
        &big_m,
    );
    let h1: Vec<Int> = trunc(&dup_add(h, &r, k), &big_m);
    let b: Vec<Int> = trunc(
        &dup_sub(&dup_add(&dup_mul(s, &g1, k), &dup_mul(t, &h1, k), k), &[Int::ONE], k),
        &big_m,
    );
    let (c, d) = div_trunc(&dup_mul(s, &b, k), &h1, &big_m);
    let s1: Vec<Int> = trunc(&dup_sub(s, &d, k), &big_m);
    let t1: Vec<Int> = trunc(
        &dup_sub(&dup_sub(t, &dup_mul(t, &b, k), k), &dup_mul(&c, &g1, k), k),
        &big_m,
    );
    (g1, h1, s1, t1)
}

/// The quotient and the remainder of `f` by `h` over `ZZ` reduced modulo `m`
/// (symmetric residues); reduced along the way when `h` is monic.
pub fn div_trunc(f: &[Int], h: &[Int], m: &Int) -> (Vec<Int>, Vec<Int>) {
    let (q, r) = if h.first().is_some_and(|c| c.is_one()) {
        dup_div_monic_mod(f, h, m)
    } else {
        div_monic(f, h)
    };
    (trunc(&q, m), trunc(&r, m))
}

/// `f = g h` modulo `p` lifted to modulus `m = p**(2**j) >= target`; `h`
/// monic. Returns `(g, h, m)`.
fn lift_pair(f: &[Int], g: &[Int], h: &[Int], p: u64, target: &Int) -> PolyResult<(Vec<Int>, Vec<Int>, Int)> {
    let field: FiniteField = FiniteField::new(p)?;
    let gp: Vec<u64> = to_field(g, &field);
    let hp: Vec<u64> = to_field(h, &field);
    let (sp, tp, one) = dup_gcdex(&gp, &hp, &field)?;
    if dup_degree(&one) != 0 {
        return Err(value_error("the modular factors are not coprime".to_string()));
    }
    let pi: Int = Int::from(p);
    let mut s: Vec<Int> = trunc(&from_field(&sp, &field), &pi);
    let mut t: Vec<Int> = trunc(&from_field(&tp, &field), &pi);
    let (mut g, mut h): (Vec<Int>, Vec<Int>) = (trunc(g, &pi), trunc(h, &pi));
    let mut m: Int = pi;
    while &m < target {
        (g, h, s, t) = dup_zz_hensel_step(&m, f, &g, &h, &s, &t);
        m = &m * &m;
    }
    Ok((g, h, m))
}

/// The factorisation `f = lc(f) f_1 ... f_r` modulo `p` (monic `f_i`)
/// lifted to a modulus `m = p**(2**j) >= target`: the lifted monic factors
/// and `m` (multifactor lifting by halves).
pub fn dup_zz_hensel_lift(p: u64, f: &[Int], factors: &[Vec<Int>], target: &Int) -> PolyResult<(Vec<Vec<Int>>, Int)> {
    let r: usize = factors.len();
    let lc: &Int = &f[0];
    let pi: Int = Int::from(p);
    if r == 1 {
        // f = lc f_1: the factor is f made monic modulo m
        let mut m: Int = pi;
        while &m < target {
            m = &m * &m;
        }
        let inverse: Int = mod_inverse(lc, &m)
            .ok_or_else(|| value_error("base is not invertible for the given modulus".to_string()))?;
        return Ok((vec![trunc(&dup_mul_ground(f, &inverse, &ZZ), &m)], m));
    }
    let half: usize = r / 2;
    let field: FiniteField = FiniteField::new(p)?;
    let lc_p: u64 = field.from_integer(lc);
    let mut g: Vec<u64> = if lc_p != 0 { vec![lc_p] } else { Vec::new() };
    for factor in &factors[..half] {
        g = dup_mul(&g, &to_field(factor, &field), &field);
    }
    let mut h: Vec<u64> = vec![1];
    for factor in &factors[half..] {
        h = dup_mul(&h, &to_field(factor, &field), &field);
    }
    let (g_lifted, h_lifted, m) = lift_pair(f, &from_field(&g, &field), &from_field(&h, &field), p, target)?;
    let (mut left, _) = dup_zz_hensel_lift(p, &g_lifted, &factors[..half], target)?;
    let (right, _) = dup_zz_hensel_lift(p, &h_lifted, &factors[half..], target)?;
    left.extend(right);
    Ok((left, m))
}

/// A prime not dividing the leading coefficient modulo which `f` stays
/// square-free, with the modular factors; the one with the fewest factors
/// among the first few (counted from the distinct-degree factorisation, a
/// tenth of the whole modular factorisation, which is computed for the
/// chosen prime only).
pub fn good_prime(f: &[Int]) -> PolyResult<(u64, Vec<Vec<Int>>)> {
    let lc: &Int = &f[0];
    // the best prime with its number of factors
    let mut best: Option<(u64, usize)> = None;
    let mut tried: usize = 0;
    for p in primes() {
        if mod_floor(lc, &Int::from(p)).is_zero() {
            continue;
        }
        let field: FiniteField = FiniteField::new(p)?;
        let fp: Vec<u64> = to_field(f, &field);
        if dup_degree(&fp) != dup_degree(f) {
            continue;
        }
        if dup_degree(&dup_gcd(&fp, &dup_diff(&fp, 1, &field), &field)) > 0 {
            continue;
        }
        let count: usize = gf_ddf(&dup_monic(&fp, &field)?, &field)
            .iter()
            .map(|(g, d)| (g.len() - 1) / d)
            .sum();
        let fewest: usize = match best {
            Some((_, fewest)) if count >= fewest => fewest,
            _ => {
                best = Some((p, count));
                count
            }
        };
        tried += 1;
        if tried >= PRIMES_TRIED || fewest == 1 {
            break;
        }
    }
    let Some((p, _)) = best else {
        return Err(value_error(format!("no suitable prime found for {:?}", f)));
    };
    let field: FiniteField = FiniteField::new(p)?;
    let (_, factors) = gf_factor_sqf(&to_field(f, &field), &field);
    Ok((p, factors.iter().map(|g| from_field(g, &field)).collect()))
}

/// The `n`-th cyclotomic polynomial: `x**n - 1` divided by the cyclotomic
/// polynomials of the proper divisors of `n` (`Value` for `n < 1`).
pub fn dup_zz_cyclotomic_poly(n: i64) -> PolyResult<Vec<Int>> {
    match usize::try_from(n) {
        Ok(index) if index >= 1 => Ok(cyclotomic_poly(index)),
        _ => Err(value_error(format!(
            "the index of a cyclotomic polynomial must be positive, got {}",
            n
        ))),
    }
}

/// [`dup_zz_cyclotomic_poly`] for a positive index.
fn cyclotomic_poly(n: usize) -> Vec<Int> {
    let mut result: Vec<Int> = vec![Int::ZERO; n + 1];
    result[0] = Int::ONE;
    result[n] = -Int::ONE;
    for d in 1..n {
        if n % d == 0 {
            result = div_monic(&result, &cyclotomic_poly(d)).0;
        }
    }
    result
}

/// The irreducible factors of `x**n - 1` (the cyclotomic polynomials of the
/// divisors of `n`) and of `x**n + 1` (those of the divisors of `2 n` which
/// do not divide `n`); `None` when `f` has another shape.
pub fn dup_zz_cyclotomic_factor(f: &[Int]) -> Option<Vec<Vec<Int>>> {
    let n: isize = dup_degree(f);
    if n < 1 {
        return None;
    }
    let n: usize = n as usize;
    let last: &Int = &f[n];
    if !f[0].is_one() || f[1..n].iter().any(|c| !c.is_zero()) || !abs(last).is_one() {
        return None;
    }
    let divisors: Vec<usize> = if is_negative(last) {
        (1..n + 1).filter(|d| n % d == 0).collect()
    } else {
        (1..2 * n + 1).filter(|d| (2 * n) % d == 0 && n % d != 0).collect()
    };
    let mut factors: Vec<Vec<Int>> = divisors.into_iter().map(cyclotomic_poly).collect();
    factors.sort_by(by_degree_then_coefficients);
    Some(factors)
}

/// The subsets of `0..n` of size `size` in lexicographic order (Python's
/// `itertools.combinations(range(n), size)`).
fn combinations(n: usize, size: usize) -> Vec<Vec<usize>> {
    let mut result: Vec<Vec<usize>> = Vec::new();
    if size > n {
        return result;
    }
    let mut indices: Vec<usize> = (0..size).collect();
    loop {
        result.push(indices.clone());
        // the rightmost index which can still move
        let movable: Option<usize> = (0..size).rev().find(|&j| indices[j] != j + n - size);
        let i: usize = match movable {
            Some(i) => i,
            None => return result,
        };
        indices[i] += 1;
        for j in i + 1..size {
            indices[j] = indices[j - 1] + 1;
        }
    }
}

/// The irreducible factors (primitive, positive leading coefficient) of a
/// primitive square-free `f` with positive leading coefficient, sorted.
pub fn dup_zz_zassenhaus(f: &[Int]) -> PolyResult<Vec<Vec<Int>>> {
    if dup_degree(f) <= 1 {
        return Ok(vec![f.to_vec()]);
    }
    if let Some(cyclotomic) = dup_zz_cyclotomic_factor(f) {
        return Ok(cyclotomic);
    }
    let (p, modular) = good_prime(f)?;
    if modular.len() == 1 {
        return Ok(vec![f.to_vec()]);
    }
    if modular.len() >= KNAPSACK_THRESHOLD {
        return knapsack_recombination(f, p, &modular);
    }
    let bound: Int = dup_zz_mignotte_bound(f, &ZZ);
    let target: Int = Int::from(2u8) * bound + Int::ONE;
    let (lifted, m) = dup_zz_hensel_lift(p, f, &modular, &target)?;
    Ok(subset_recombination(f, lifted, &m))
}

/// The irreducible factors of `f` from its monic factors modulo `m` (above
/// twice the Mignotte bound): trial division by the products over the
/// subsets of increasing size.
fn subset_recombination(f: &[Int], lifted: Vec<Vec<Int>>, m: &Int) -> Vec<Vec<Int>> {
    let mut remaining: Vec<Vec<Int>> = lifted;
    let mut factors: Vec<Vec<Int>> = Vec::new();
    let mut current: Vec<Int> = f.to_vec();
    let mut size: usize = 1;
    while 2 * size <= remaining.len() {
        let mut found: bool = false;
        for subset in combinations(remaining.len(), size) {
            let chosen: Vec<Vec<Int>> = subset.iter().map(|&i| remaining[i].clone()).collect();
            let candidate: Vec<Int> = candidate_factor(&current, &chosen, m);
            let quotient: Option<Vec<Int>> = if divides_leading(&current, &candidate) {
                zz_trial_division(&current, &candidate)
            } else {
                None
            };
            if let Some(quotient) = quotient {
                factors.push(candidate);
                current = quotient;
                remaining = remaining
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| !subset.contains(i))
                    .map(|(_, g)| g)
                    .collect();
                found = true;
                break;
            }
        }
        if !found {
            size += 1;
        }
    }
    if dup_degree(&current) > 0 {
        factors.push(current);
    }
    factors.sort_by(by_degree_then_coefficients);
    factors
}

/// The primitive part, with positive leading coefficient, of `lc(f)` times
/// the product of the monic factors modulo `m` (symmetric residues): the
/// factor of `f` they lift, if they lift one.
fn candidate_factor(f: &[Int], modular: &[Vec<Int>], m: &Int) -> Vec<Int> {
    let mut candidate: Vec<Int> = vec![mod_floor(&dup_LC(f, &ZZ), m)];
    for g in modular {
        candidate = trunc(&dup_mul(&candidate, g, &ZZ), m);
    }
    let (_, mut candidate) = dup_primitive(&candidate, &ZZ);
    if is_negative(&dup_LC(&candidate, &ZZ)) {
        candidate = candidate.iter().map(|c| -c).collect();
    }
    candidate
}

// ---------------------------------------------------------------------------
// van Hoeij's recombination

/// The quotient and the remainder of `f` by the monic `g` modulo `m`,
/// coefficients in `0..m` (not stripped): those of the exact division over
/// `ZZ` reduced modulo `m`, since dividing by a monic polynomial only
/// multiplies and subtracts. Each coefficient is reduced before it is used,
/// so that the numbers stay below `|f| + deg(g) m |g|` (the exact quotient
/// over `ZZ` grows like `|g|**deg(f)`).
fn dup_div_monic_mod(f: &[Int], g: &[Int], m: &Int) -> (Vec<Int>, Vec<Int>) {
    if f.len() < g.len() {
        return (Vec::new(), f.iter().map(|c| mod_floor(c, m)).collect());
    }
    let steps: usize = f.len() - g.len() + 1;
    let mut remainder: Vec<Int> = f.to_vec();
    let mut quotient: Vec<Int> = Vec::with_capacity(steps);
    for i in 0..steps {
        let c: Int = mod_floor(&remainder[i], m);
        if !c.is_zero() {
            for (value, b) in remainder[i + 1..].iter_mut().zip(&g[1..]) {
                *value -= &c * b;
            }
        }
        quotient.push(c);
    }
    let rest: Vec<Int> = remainder[steps..].iter().map(|c| mod_floor(c, m)).collect();
    (quotient, rest)
}

/// `ceil(2**e a)` for `a >= 0`.
fn shift_up(a: &Int, e: i64) -> Int {
    let k: usize = e.unsigned_abs() as usize;
    if e >= 0 {
        a << k
    } else {
        (a + (Int::ONE << k) - Int::ONE) >> k
    }
}

/// Bounds `B_j` on the coefficient of `x**j` (`j = 0, ..., n - 1`) of
/// `f g'/g`, for every factor `g` of `f` in `ZZ[x]` (in fact over `CC`).
///
/// `f g'/g` is the sum over the roots `alpha` of `g` of `f/(x - alpha)`,
/// whose coefficient of `x**j` is `sum_{i > j} a_i alpha**(i - j - 1)` and,
/// as `f(alpha) = 0`, also `-sum_{i <= j} a_i alpha**(i - j - 1)`. For any
/// `r > 0` the first sum is at most `top_j(r) = sum_{i > j} |a_i| r**(i - j -
/// 1)` when `|alpha| <= r` and the second at most `bottom_j(r) = sum_{i <= j}
/// |a_i| r**(i - j - 1)` when `|alpha| >= r`, hence `B_j = n min_r
/// max(top_j(r), bottom_j(r))` (the bound of Hart, van Hoeij and Novocin, see
/// [`dup_zz_van_hoeij`]). The radii tried are powers of two near the moduli of
/// the roots read from the Newton polygon (any radius gives a valid bound; the
/// good ones a small one); `top` and `bottom` are computed by Horner-like
/// recurrences, rounded up.
pub fn cld_bounds(f: &[Int]) -> Vec<Int> {
    let n: usize = f.len() - 1;
    let a: Vec<Int> = f.iter().rev().map(abs).collect();
    // the upper hull of the points (i, log|a_i|): its slopes are minus the
    // logarithms of the moduli of the roots
    let mut hull: Vec<(i64, i64)> = Vec::new();
    for (i, c) in a.iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let point: (i64, i64) = (i as i64, bits(c) as i64);
        while hull.len() >= 2 {
            let ((i1, l1), (i2, l2)) = (hull[hull.len() - 2], hull[hull.len() - 1]);
            // drop the middle point when it lies below the chord
            if (l2 - l1) * (point.0 - i1) <= (point.1 - l1) * (i2 - i1) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(point);
    }
    let mut exponents: BTreeSet<i64> = BTreeSet::from([0]);
    for pair in hull.windows(2) {
        let ((i1, l1), (i2, l2)) = (pair[0], pair[1]);
        // the floor of the quotient, the divisor being positive
        let centre: i64 = -(l2 - l1).div_euclid(i2 - i1);
        exponents.extend(centre - 3..centre + 4);
    }
    let mut best: Vec<Int> = vec![Int::ZERO; n];
    for &e in &exponents {
        let mut top: Vec<Int> = vec![Int::ZERO; n];
        let mut t: Int = a[n].clone();
        for j in (0..n).rev() {
            if j < n - 1 {
                // top_j = a_{j+1} + r top_{j+1}
                t = &a[j + 1] + shift_up(&t, e);
            }
            top[j] = t.clone();
        }
        let mut b: Int = Int::ZERO;
        for j in 0..n {
            // bottom_j = (a_j + bottom_{j-1})/r, rounded up
            b = shift_up(&(&a[j] + &b), -e);
            let value: &Int = if top[j] >= b { &top[j] } else { &b };
            if best[j].is_zero() || *value < best[j] {
                best[j] = value.clone();
            }
        }
    }
    best.iter().map(|v| Int::from(n) * v).collect()
}

/// For each monic factor `g` of `f` modulo `m`, the coefficients of `(f quo
/// g) g'` modulo `m` (symmetric residues), that of `x**j` at index `j`:
/// additive over products of the factors, and for the modular image of a
/// factor `G` of `f` in `ZZ[x]` equal to `f G'/G` (an integer polynomial)
/// modulo `m`.
pub fn logarithmic_derivatives(f: &[Int], lifted: &[Vec<Int>], m: &Int) -> Vec<Vec<Int>> {
    let n: usize = f.len() - 1;
    let half: Int = m >> 1usize;
    let mut data: Vec<Vec<Int>> = Vec::with_capacity(lifted.len());
    for g in lifted {
        let (quotient, _) = dup_div_monic_mod(f, g, m);
        let derivative: Vec<Int> = dup_diff(g, 1, &ZZ);
        let mut product: Vec<Int> = if derivative.is_empty() {
            Vec::new()
        } else {
            vec![Int::ZERO; quotient.len() + derivative.len() - 1]
        };
        for (i, c) in quotient.iter().enumerate() {
            if !c.is_zero() {
                for (value, d) in product[i..].iter_mut().zip(&derivative) {
                    *value += c * d;
                }
            }
        }
        let mut row: Vec<Int> = vec![Int::ZERO; n];
        for (value, c) in row.iter_mut().zip(product.iter().rev()) {
            let c: Int = mod_floor(c, m);
            *value = if c > half { c - m } else { c };
        }
        data.push(row);
    }
    data
}

/// The partition of the modular factors which the rows of a lattice basis
/// describe, or `None`: the indices grouped by equal columns, when there are
/// no more groups than rows. Every row is then a combination of the 0-1
/// indicator vectors of the groups, and for independent rows these span the
/// same rational space as the rows (equivalently: the reduced echelon form of
/// the rows consists of these indicator vectors); with more groups than rows
/// that cannot be.
pub fn column_partition(basis: &[Vec<Int>]) -> Option<Vec<Vec<usize>>> {
    let mut groups: BTreeMap<Vec<&Int>, Vec<usize>> = BTreeMap::new();
    for i in 0..basis[0].len() {
        groups
            .entry(basis.iter().map(|row| &row[i]).collect())
            .or_default()
            .push(i);
    }
    if groups.len() > basis.len() {
        return None;
    }
    let mut partition: Vec<Vec<usize>> = groups.into_values().collect();
    partition.sort();
    Some(partition)
}

/// The nearest integers `y_i` to `2**bits c_i/m`.
fn scaled_column(column: &[Int], m: &Int, bits: usize) -> Vec<Int> {
    let twice: Int = m << 1usize;
    column
        .iter()
        .map(|c| div_floor(&((c << (bits + 1)) + m), &twice))
        .collect()
}

/// `z + sum w_i c_i`.
fn add_products(z: Int, w: &[Int], c: &[Int]) -> Int {
    let mut total: Int = z;
    for (a, b) in w.iter().zip(c) {
        if !a.is_zero() {
            total += a * b;
        }
    }
    total
}

/// The first reduction of van Hoeij's lattice with `bits` bits of a
/// coefficient of the logarithmic derivatives.
///
/// `basis` spans a lattice `L` of `ZZ**r` containing the 0-1 vectors `v` of
/// the irreducible factors; `column` holds the residues `c_i` modulo `m` of
/// one coefficient, with `2**bits B <= m` for its bound `B`. With `y_i` the
/// nearest integer to `2**bits c_i/m`, the vector `(v, v.y - k 2**bits)` lies,
/// for some integer `k`, in the lattice `Lambda` spanned by the rows `(w, w.y
/// mod 2**bits)` (`w` in the basis) and `(0, 2**bits)`, and has the squared
/// length at most `r + (1 + r/2)**2` (`v.y` differs from `2**bits/m` times the
/// true coefficient of the factor by at most `r/2`, and that is at most `1` in
/// absolute value). After an LLL reduction, the basis vectors up to the last
/// Gram–Schmidt vector within that bound span every such vector: they are
/// returned (rows of length `r + 1`; their projections span the new `L`).
fn knapsack_start(basis: &[Vec<Int>], column: &[Int], m: &Int, bits: usize) -> PolyResult<Vec<Vec<Int>>> {
    let r: usize = basis[0].len();
    let modulus: Int = Int::ONE << bits;
    let half: Int = &modulus >> 1usize;
    let y: Vec<Int> = scaled_column(column, m, bits);
    let mut rows: Vec<Vec<Int>> = Vec::with_capacity(basis.len() + 1);
    for w in basis {
        let mut z: Int = mod_floor(&add_products(Int::ZERO, w, &y), &modulus);
        if z > half {
            z -= &modulus;
        }
        let mut row: Vec<Int> = w.clone();
        row.push(z);
        rows.push(row);
    }
    let mut last: Vec<Int> = vec![Int::ZERO; r];
    last.push(modulus);
    rows.push(last);
    Ok(lll_reduction(&rows, &default_delta())?.short_part(&knapsack_bound(r)))
}

/// The reduction of [`knapsack_start`] continued with `more > bits` bits of
/// the same coefficient (gradual feeding).
///
/// With `y'` the column at `more` bits and `delta = y' - 2**s y`, `s = more -
/// bits`, the map `(w, z) -> (w, 2**s z + w.delta)` is an isomorphism from the
/// lattice of `bits` bits onto that of `more` bits (it maps `(0, 2**bits)` to
/// `(0, 2**more)` and `z = w.y mod 2**bits` to `w.y' mod 2**more`), which maps
/// the short vector of a factor to that of the factor: the images of the rows
/// `lattice` returned by the previous reduction span the vectors of the
/// factors. Their last coordinates are only `s` bits longer than those the
/// reduction made small, so that the new reduction only has the new bits to
/// absorb, and the lattice keeps its rank but for the vectors now too long.
fn knapsack_refine(
    lattice: &[Vec<Int>],
    column: &[Int],
    m: &Int,
    bits: usize,
    more: usize,
) -> PolyResult<Vec<Vec<Int>>> {
    let r: usize = lattice[0].len() - 1;
    let s: usize = more - bits;
    let y: Vec<Int> = scaled_column(column, m, bits);
    let delta: Vec<Int> = y
        .iter()
        .zip(&scaled_column(column, m, more))
        .map(|(a, b)| b - (a << s))
        .collect();
    let rows: Vec<Vec<Int>> = lattice
        .iter()
        .map(|row| {
            let mut image: Vec<Int> = row[..r].to_vec();
            image.push(add_products(&row[r] << s, &row[..r], &delta));
            image
        })
        .collect();
    Ok(lll_reduction(&rows, &default_delta())?.short_part(&knapsack_bound(r)))
}

/// `r + (1 + r/2)**2`: the squared length of the vectors of the factors in
/// the lattices of [`knapsack_start`].
fn knapsack_bound(r: usize) -> Rat {
    rat_from_parts(Int::from(4 * r + (r + 2) * (r + 2)), Int::from(4u8))
}

/// The irreducible factors of `f` when the lattice `L` spanned by the nonzero
/// rows `basis` proves them, `None` otherwise.
///
/// `L` contains the 0-1 vectors of the irreducible factors. One row: they are
/// all multiples of it, so there is one, `f`. Otherwise, when the columns fall
/// into groups ([`column_partition`]), every row is constant on each group, so
/// is every vector of `L`: the 0-1 vector of an irreducible factor is a union
/// of groups. When each group gives a factor of `f` by trial division (its
/// modular factors are those of a rational factor, the lifting being above
/// twice the Mignotte bound), each group is in turn a union of the sets of the
/// irreducible factors, so the groups are exactly these sets: the factors are
/// proved irreducible, whether the rows are independent or not. The groups
/// which failed are remembered in `failed`.
fn knapsack_factors(
    f: &[Int],
    lifted: &[Vec<Int>],
    m: &Int,
    basis: &[Vec<Int>],
    failed: &mut BTreeSet<Vec<usize>>,
) -> PolyResult<Option<Vec<Vec<Int>>>> {
    if basis.len() == 1 {
        return Ok(Some(vec![f.to_vec()]));
    }
    if basis.is_empty() {
        return Err(arithmetic_error(
            "the knapsack lattice lost the vector of f".to_string(),
        ));
    }
    let Some(partition) = column_partition(basis) else {
        return Ok(None);
    };
    let mut factors: Vec<Vec<Int>> = Vec::new();
    for subset in partition {
        if failed.contains(&subset) {
            return Ok(None);
        }
        let chosen: Vec<Vec<Int>> = subset.iter().map(|&i| lifted[i].clone()).collect();
        let candidate: Vec<Int> = candidate_factor(f, &chosen, m);
        if !divides_leading(f, &candidate) || zz_trial_division(f, &candidate).is_none() {
            failed.insert(subset);
            return Ok(None);
        }
        factors.push(candidate);
    }
    factors.sort_by(by_degree_then_coefficients);
    Ok(Some(factors))
}

/// The number of bits of a machine integer (Python's `int.bit_length`).
fn bit_length(n: usize) -> usize {
    (usize::BITS - n.leading_zeros()) as usize
}

/// The irreducible factors of the primitive square-free `f` from its monic
/// irreducible factors modulo `p`, by van Hoeij's algorithm with the
/// logarithmic derivatives and gradual feeding (see [`dup_zz_van_hoeij`]).
pub fn knapsack_recombination(f: &[Int], p: u64, modular: &[Vec<Int>]) -> PolyResult<Vec<Vec<Int>>> {
    let r: usize = modular.len();
    let bounds: Vec<Int> = cld_bounds(f);
    let target: Int = Int::from(2u8) * dup_zz_mignotte_bound(f, &ZZ) + Int::ONE;
    let (mut lifted, mut m) = dup_zz_hensel_lift(p, f, modular, &target)?;
    let mut basis: Vec<Vec<Int>> = (0..r)
        .map(|i| (0..r).map(|j| if i == j { Int::ONE } else { Int::ZERO }).collect())
        .collect();
    let mut failed: BTreeSet<Vec<usize>> = BTreeSet::new();
    let step: usize = r.max(KNAPSACK_MIN_BITS);
    for lifts in 0..KNAPSACK_LIFTS + 1 {
        if lifts > 0 {
            (lifted, m) = dup_zz_hensel_lift(p, f, modular, &(&m * &m))?;
        }
        let data: Vec<Vec<Int>> = logarithmic_derivatives(f, &lifted, &m);
        // the bits of each coefficient above its bound, 2**k B_j <= m, those
        // with none left out: the pairs (k, j), the largest k first
        let mut order: Vec<(usize, usize)> = bounds
            .iter()
            .enumerate()
            .map(|(j, bound)| ((bits(&div_floor(&m, bound)) as usize).saturating_sub(1), j))
            .filter(|(known, _)| *known > 0)
            .collect();
        order.sort_by_key(|&(known, j)| (std::cmp::Reverse(known), j));
        // first each coefficient while it pays (see column_exhausted), then
        // every bit of every coefficient
        for thorough in [false, true] {
            for &(known, j) in &order {
                let column: Vec<Int> = data.iter().map(|row| row[j].clone()).collect();
                let mut fed: usize = step.min(known);
                let mut rank: usize = basis.len();
                let mut lattice: Vec<Vec<Int>> = knapsack_start(&basis, &column, &m, fed)?;
                let mut progressed: bool = false;
                let projections: Vec<Vec<Int>> = loop {
                    let projections: Vec<Vec<Int>> = lattice
                        .iter()
                        .filter(|row| row[..r].iter().any(|v| !v.is_zero()))
                        .map(|row| row[..r].to_vec())
                        .collect();
                    if let Some(factors) = knapsack_factors(f, &lifted, &m, &projections, &mut failed)? {
                        return Ok(factors);
                    }
                    if lattice.len() < rank {
                        progressed = true;
                    } else if !thorough && column_exhausted(progressed, fed, lattice.len(), r, step) {
                        break projections;
                    }
                    if fed == known {
                        break projections;
                    }
                    let more: usize = known.min(fed + step);
                    rank = lattice.len();
                    lattice = knapsack_refine(&lattice, &column, &m, fed, more)?;
                    fed = more;
                };
                // the next coefficient starts from a basis of the projections
                basis = lll_reduction(&projections, &default_delta())?.basis;
            }
        }
    }
    Ok(subset_recombination(f, lifted, &m))
}

/// Whether to leave a coefficient after `bits` of it have not lowered the
/// rank `rank` of the lattice (a heuristic: the factors found are proved
/// whatever data are fed). After a reduction which lowered the rank, the next
/// one which does not shows that the coefficient is spent (the logarithmic
/// derivatives of the conjugate modular factors are often related: of an even
/// `f`, for instance, that of `g(-x)` is `+-` that of `g(x)` coefficient by
/// coefficient; the leading coefficient, `lc(f) deg g`, says nothing at all).
/// Before, the coefficient is given the bits which a random one would need to
/// remove a vector: the determinant of the lattice, `2**bits` times that of
/// `L`, must pass the bound `(r/2)**(rank + 1)` on the product of the
/// Gram–Schmidt lengths, so about `(rank + 1) log2(r)` bits, plus one step.
fn column_exhausted(progressed: bool, bits: usize, rank: usize, r: usize, step: usize) -> bool {
    progressed || bits >= (rank + 1) * (bit_length(r) + 1) + step
}

/// The irreducible factors (primitive, positive leading coefficient, sorted)
/// of a primitive square-free `f` with positive leading coefficient, by van
/// Hoeij's knapsack algorithm.
///
/// Zassenhaus' subset search takes `2**(r - 1)` trials for an irreducible `f`
/// with `r` modular factors (the Swinnerton-Dyer polynomials). Van Hoeij
/// replaces the search by a lattice reduction.
///
/// Let `f = l g_1 ... g_r (mod m)`, `m = p**a`, `g_i` monic, and let the
/// *logarithmic derivative* of `g_i` be `D_i = (f quo g_i) g_i' mod m`, a
/// polynomial of degree `n - 1` (Belabas, van Hoeij, Klüners, Steel). For a
/// factor `G` in `ZZ[x]` of `f` with `G = lc(G) prod g_i**v_i`, `v` a 0-1
/// vector, `sum v_i D_i = f G'/G (mod m)`, and `f G'/G` is an integer
/// polynomial whose coefficient of `x**j` is at most `B_j` in absolute value
/// ([`cld_bounds`]): unlike the power sums of the roots, these bounds do not
/// grow with the leading coefficient, and the coefficients at both ends have
/// the smallest ones. So with `y_i` the nearest integer to `2**k D_ij/m` and
/// `2**k B_j <= m`, `|sum v_i y_i - c 2**k| <= 1 + r/2` for some integer `c`,
/// and `(v, sum v_i y_i - c 2**k)` is a short vector of the lattice spanned by
/// the rows `(w, w.y)`, `w` in a basis of a lattice `L` of `ZZ**r` which
/// contains the 0-1 vectors of the irreducible factors, and `(0, 2**k)`.
///
/// After an LLL reduction, every vector of that length lies in the span of
/// the first `t` basis vectors, `t` the last index with a Gram–Schmidt vector
/// within the bound (exact Gram determinants: this is a proof, not an
/// estimate). Their projections span the next `L`. When `L` has rank one, `f`
/// is irreducible; when the columns of its basis fall into no more classes of
/// equal columns than it has rows, the classes are a partition of the modular
/// factors whose products are checked by trial division, which proves the
/// factorisation ([`knapsack_factors`]). The bits of a coefficient are fed
/// gradually (Hart, van Hoeij, Novocin): `k` grows by `max(r, 16)` bits at a
/// time and the reduced vectors are mapped to the new lattice
/// ([`knapsack_refine`]). The coefficients are taken in the order of their
/// known bits, each left when it stops paying ([`column_exhausted`]); then
/// every bit of every coefficient is used, then the lifting is squared (and,
/// should four liftings not do, the subset search finishes). Which data are
/// fed and when only bears on the speed: the factors found are proved.
///
/// The lifting goes up to twice the Mignotte bound as for the subset search,
/// which the trial divisions need.
///
/// References: M. van Hoeij, *Factoring polynomials and the knapsack
/// problem*, J. Number Theory 95 (2002), 167-189; K. Belabas, M. van Hoeij,
/// J. Klüners, A. Steel, *Factoring polynomials over global fields*, J. Théor.
/// Nombres Bordeaux 21 (2009), 15-39 (the logarithmic derivatives); W. Hart,
/// M. van Hoeij, A. Novocin, *Practical polynomial factoring in polynomial
/// time*, ISSAC 2011, 163-170 (the bounds, the coefficients at both ends,
/// gradual feeding); M. van Hoeij, A. Novocin, *Gradual sub-lattice reduction
/// and a new complexity for factoring polynomials*, Algorithmica 63 (2012),
/// 616-633.
pub fn dup_zz_van_hoeij(f: &[Int]) -> PolyResult<Vec<Vec<Int>>> {
    if dup_degree(f) <= 1 {
        return Ok(vec![f.to_vec()]);
    }
    let (p, modular) = good_prime(f)?;
    if modular.len() == 1 {
        return Ok(vec![f.to_vec()]);
    }
    knapsack_recombination(f, p, &modular)
}

/// The quotient `f/g` over `ZZ` when `g` divides `f` exactly, `None`
/// otherwise (the division stops at the first coefficient which is not
/// divisible).
fn zz_trial_division(f: &[Int], g: &[Int]) -> Option<Vec<Int>> {
    if f.len() < g.len() {
        return None;
    }
    let (df, dg) = (f.len() - 1, g.len() - 1);
    let lc: &Int = &g[0];
    let mut remainder: Vec<Int> = f.to_vec();
    let mut quotient: Vec<Int> = vec![Int::ZERO; df - dg + 1];
    for i in 0..df - dg + 1 {
        let (q, r) = div_rem_trunc(&remainder[i], lc);
        if !r.is_zero() {
            return None;
        }
        if !q.is_zero() {
            for j in 1..dg + 1 {
                let product: Int = &q * &g[j];
                remainder[i + j] -= product;
            }
        }
        quotient[i] = q;
    }
    if remainder[df - dg + 1..].iter().any(|c| !c.is_zero()) {
        return None;
    }
    Some(quotient)
}

/// Whether a trial division of `f` by `g` can succeed: the degrees and the
/// leading and trailing coefficients allow it.
fn divides_leading(f: &[Int], g: &[Int]) -> bool {
    if g.is_empty() || g.len() > f.len() {
        return false;
    }
    if !div_rem_trunc(&f[0], &g[0]).1.is_zero() {
        return false;
    }
    let (tf, tg) = (&f[f.len() - 1], &g[g.len() - 1]);
    if !tg.is_zero() && !div_rem_trunc(tf, tg).1.is_zero() {
        return false;
    }
    true
}

/// The content (with the sign) and the irreducible factors of a
/// square-free `f`.
pub fn dup_zz_factor_sqf(f: &[Int], k: &IntegerRing) -> PolyResult<(Int, Vec<Vec<Int>>)> {
    let (content, part) = dup_decompose_content(f, k);
    if dup_degree(&part) <= 0 {
        return Ok((content, Vec::new()));
    }
    Ok((content, dup_zz_zassenhaus(&part)?))
}

/// The content (with the sign of the leading coefficient) and the
/// irreducible factors with their multiplicities, primitive with positive
/// leading coefficients, sorted by degree then lexicographically.
pub fn dup_zz_factor(f: &[Int], k: &IntegerRing) -> PolyResult<(Int, Vec<Factor<Int>>)> {
    if f.is_empty() {
        return Ok((Int::ZERO, Vec::new()));
    }
    let (mut content, sqf) = dup_sqf_list(f, k);
    let mut factors: Vec<Factor<Int>> = Vec::new();
    for (g, multiplicity) in &sqf {
        // a power of x comes out of the trailing zeros
        let mut g: Vec<Int> = g.clone();
        let mut zeros: usize = 0;
        while g.last().is_some_and(|c| c.is_zero()) {
            g.pop();
            zeros += 1;
        }
        if zeros > 0 {
            factors.push((vec![Int::ONE, Int::ZERO], multiplicity * zeros));
        }
        let (unit, irreducibles) = dup_zz_factor_sqf(&g, k)?;
        if is_negative(&unit) {
            content = -content;
        }
        for h in irreducibles {
            factors.push((h, *multiplicity));
        }
    }
    factors.sort_by(|a, b| (a.0.len(), &a.0, a.1).cmp(&(b.0.len(), &b.0, b.1)));
    Ok((content, factors))
}

/// The constant and the irreducible factors (primitive with integer
/// coefficients, positive leading coefficients) with their multiplicities.
pub fn dup_qq_factor(f: &[Rat], k: &RationalField) -> PolyResult<(Rat, Vec<Factor<Rat>>)> {
    if f.is_empty() {
        return Ok((Rat::ZERO, Vec::new()));
    }
    let (common, cleared) = dup_clear_denoms(f, k);
    let integers: Vec<Int> = cleared.iter().map(numer).collect();
    let (content, factors) = dup_zz_factor(&integers, &ZZ)?;
    let rational: Vec<Factor<Rat>> = factors
        .into_iter()
        .map(|(g, m)| (g.iter().map(rat_from_int).collect(), m))
        .collect();
    Ok((rat_from_parts(content, common), rational))
}

/// Whether `f` is irreducible over `ZZ` (a primitive polynomial of positive
/// degree with one factor of multiplicity one).
pub fn dup_zz_irreducible_p(f: &[Int], k: &IntegerRing) -> PolyResult<bool> {
    if dup_degree(f) <= 0 {
        return Ok(false);
    }
    let (content, factors) = dup_zz_factor(f, k)?;
    Ok(abs(&content).is_one() && factors.len() == 1 && factors[0].1 == 1)
}

// -- number fields: Trager's algorithm

/// The norm `N(f)` of a polynomial over `QQ(alpha)`: the resultant in
/// `alpha` of the minimal polynomial and `f`, a polynomial in `x` with
/// rational coefficients (the product of the conjugates of `f`),
/// interpolated from the norms of its values at integers
/// ([`super::numberfields::norms::dup_norm`]).
pub fn dup_ext_norm(f: &[AlgebraicElement], k: &AlgebraicField) -> Vec<Rat> {
    super::numberfields::norms::dup_norm(f, k)
}

/// `(s, g, N)` with `g = f(x - s alpha)` and `N = N(g)` square-free (the
/// shifts `s = 0, 1, -1, 2, ...` are tried in turn; finitely many fail for
/// a square-free `f`).
pub fn dup_ext_sqf_norm(f: &[AlgebraicElement], k: &AlgebraicField) -> (i64, Vec<AlgebraicElement>, Vec<Rat>) {
    let mut s: i64 = 0;
    loop {
        let shift: AlgebraicElement = k.mul(&k.from_int(-s), &k.alpha());
        let g: Vec<AlgebraicElement> = if s != 0 { dup_shift(f, &shift, k) } else { f.to_vec() };
        let norm: Vec<Rat> = dup_ext_norm(&g, k);
        if qq_sqf_p(&norm) {
            return (s, g, norm);
        }
        s = if s > 0 { -s } else { 1 - s };
    }
}

/// Whether `f` over `QQ` is square-free, through the integers: the gcd of `F`
/// and `F'`, `F` the polynomial with the denominators cleared, has the degree
/// of the rational gcd, and the modular gcd over `ZZ` avoids the growth of the
/// rational Euclidean remainders (the norms of degree 144 of the residues of a
/// curve).
pub fn qq_sqf_p(f: &[Rat]) -> bool {
    if f.is_empty() {
        return false;
    }
    let (_, cleared) = dup_clear_denoms(f, &QQ);
    let integers: Vec<Int> = cleared.iter().map(numer).collect();
    dup_sqf_p(&integers, &ZZ)
}

/// The leading coefficient and the monic irreducible factors over
/// `QQ(alpha)` with their multiplicities, sorted by degree and
/// multiplicity.
#[allow(clippy::type_complexity)]
pub fn dup_ext_factor(
    f: &[AlgebraicElement],
    k: &AlgebraicField,
) -> PolyResult<(AlgebraicElement, Vec<Factor<AlgebraicElement>>)> {
    if f.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let lc: AlgebraicElement = dup_LC(f, k);
    let monic: Vec<AlgebraicElement> = dup_monic(f, k)?;
    let (_, sqf) = dup_sqf_list(&monic, k);
    let mut factors: Vec<Factor<AlgebraicElement>> = Vec::new();
    for (g, multiplicity) in sqf {
        if dup_degree(&g) == 1 {
            factors.push((g, multiplicity));
            continue;
        }
        let (s, shifted, norm) = dup_ext_sqf_norm(&g, k);
        let (_, norm_factors) = dup_qq_factor(&norm, &QQ)?;
        let back: AlgebraicElement = k.mul(&k.from_int(s), &k.alpha());
        for (h, _) in norm_factors {
            let over_field: Vec<AlgebraicElement> = h.iter().map(|c| k.from_rational(c)).collect();
            let factor: Vec<AlgebraicElement> = dup_gcd(&shifted, &over_field, k);
            if dup_degree(&factor) > 0 {
                let unshifted: Vec<AlgebraicElement> = if s != 0 { dup_shift(&factor, &back, k) } else { factor };
                factors.push((unshifted, multiplicity));
            }
        }
    }
    factors.sort_by_key(|(g, m)| (g.len(), *m));
    Ok((lc, factors))
}

#[cfg(test)]
mod tests {
    use super::super::densebasic::testing::{q, zz};
    use super::*;
    use crate::polys::domains::QQ;

    #[test]
    fn doctests() {
        assert_eq!(
            dup_zz_factor(&zz(&[2, 0, -8]), &ZZ).unwrap(),
            (int(2), vec![(zz(&[1, -2]), 1), (zz(&[1, 2]), 1)])
        );
        assert_eq!(
            dup_zz_factor(&zz(&[1, 0, 0, 0, 1]), &ZZ).unwrap(),
            (int(1), vec![(zz(&[1, 0, 0, 0, 1]), 1)])
        );
        assert_eq!(
            dup_zz_factor(&zz(&[-1, 0, 2, 0, -1]), &ZZ).unwrap(),
            (int(-1), vec![(zz(&[1, -1]), 2), (zz(&[1, 1]), 2)])
        );
        let (c, factors) = dup_qq_factor(&[q(1, 2), q(0, 1), q(-2, 1)], &QQ).unwrap();
        assert_eq!(c, q(1, 2));
        assert_eq!(factors, vec![(vec![q(1, 1), q(-2, 1)], 1), (vec![q(1, 1), q(2, 1)], 1)]);
    }

    #[test]
    fn combinations_follow_itertools() {
        assert_eq!(
            combinations(4, 2),
            vec![vec![0, 1], vec![0, 2], vec![0, 3], vec![1, 2], vec![1, 3], vec![2, 3]]
        );
        assert_eq!(combinations(3, 3), vec![vec![0, 1, 2]]);
        assert_eq!(combinations(2, 3), Vec::<Vec<usize>>::new());
        assert_eq!(combinations(3, 1), vec![vec![0], vec![1], vec![2]]);
    }

    #[test]
    fn swinnerton_dyer_like_product() {
        // (x**4 - 10 x**2 + 1) (x**2 - 3) (2 x + 5): many modular factors
        let f: Vec<Int> = dup_mul(
            &dup_mul(&zz(&[1, 0, -10, 0, 1]), &zz(&[1, 0, -3]), &ZZ),
            &zz(&[2, 5]),
            &ZZ,
        );
        let (c, factors) = dup_zz_factor(&f, &ZZ).unwrap();
        assert_eq!(c, int(1));
        assert_eq!(
            factors,
            vec![(zz(&[2, 5]), 1), (zz(&[1, 0, -3]), 1), (zz(&[1, 0, -10, 0, 1]), 1)]
        );
    }

    #[test]
    fn van_hoeij_by_logarithmic_derivatives() {
        // the Swinnerton-Dyer polynomial of sqrt(2), sqrt(3), sqrt(5): irreducible, 4 modular factors at
        // least; its product with a shifted copy
        let sd: Vec<Int> = zz(&[1, 0, -40, 0, 352, 0, -960, 0, 576]);
        assert_eq!(dup_zz_van_hoeij(&sd).unwrap(), vec![sd.clone()]);
        let shifted: Vec<Int> = dup_shift(&sd, &int(1), &ZZ);
        let product: Vec<Int> = dup_mul(&sd, &shifted, &ZZ);
        let mut expected: Vec<Vec<Int>> = vec![sd, shifted];
        expected.sort_by(by_degree_then_coefficients);
        assert_eq!(dup_zz_van_hoeij(&product).unwrap(), expected);
    }

    #[test]
    fn logarithmic_derivatives_are_bounded() {
        // f = (x - 3)(2 x + 5)(x**2 + 1): f g'/g within the bounds for g = 2 x + 5
        let g: Vec<Int> = zz(&[2, 5]);
        let rest: Vec<Int> = dup_mul(&zz(&[1, -3]), &zz(&[1, 0, 1]), &ZZ);
        let f: Vec<Int> = dup_mul(&g, &rest, &ZZ);
        let bounds: Vec<Int> = cld_bounds(&f);
        for (bound, c) in bounds.iter().zip(rest.iter().rev()) {
            assert!(abs(&(Int::from(2u8) * c)) <= *bound);
        }
        assert_eq!(shift_up(&int(5), -1), int(3));
        assert_eq!(shift_up(&int(5), 1), int(10));
        assert_eq!(
            column_partition(&[zz(&[1, 2, 1]), zz(&[0, 3, 0])]),
            Some(vec![vec![0, 2], vec![1]])
        );
        assert_eq!(column_partition(&[zz(&[1, 2, 3]), zz(&[0, 3, 0])]), None);
        // the division modulo m is the exact one reduced
        let (q, r) = dup_div_monic_mod(&zz(&[2, 0, -8]), &zz(&[1, 3]), &int(7));
        assert_eq!((q, r), (zz(&[2, 1]), zz(&[3])));
    }
}
