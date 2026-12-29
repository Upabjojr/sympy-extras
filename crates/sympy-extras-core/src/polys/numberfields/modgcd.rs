//! Port of `sympy_extras/polys/numberfields/modgcd.py`: the greatest common
//! divisor of univariate polynomials over a number field (and over the
//! integers) by modular arithmetic.
//!
//! Let `K = QQ(alpha)`, `m` the minimal polynomial of `alpha`, and `f`, `g`
//! in `K[x]`. For a prime `p` which divides neither the denominators of `m`
//! nor its discriminant, `ZZ_(p)[alpha]` is the integral closure of
//! `ZZ_(p)` in `K` and its residue ring `GF(p)[t]/(m)` is a product of
//! finite fields (`m` squarefree modulo `p`). The monic gcd of the images
//! of `f` and `g` is computed there by the Euclidean algorithm, which fails
//! when a leading coefficient is a zero divisor (the prime is then
//! skipped); the images for several primes are combined by the Chinese
//! remainder theorem and the rational coordinates of the coefficients
//! recovered by rational reconstruction (Encarnacion; Langemyr and
//! McCallum).
//!
//! **Why the answer is right.** When the coordinates of `f` and `g` are
//! `p`-integral and their leading coefficients are units modulo `p` (the
//! first step of the Euclidean algorithm inverts them), `f/lc(f)` is monic
//! over the ring `ZZ_(p)[alpha]`, which is integrally closed; the monic gcd
//! `h` of `f` and `g` over `K` divides it, so that its coefficients are
//! integral there too and its image divides the gcd `h_p` found modulo `p`:
//! `deg h <= deg h_p`. A gcd of degree zero modulo such a prime therefore
//! proves `h = 1`; otherwise a reconstructed monic candidate of degree `deg
//! h_p` which divides `f` and `g` exactly (checked by division over `K`)
//! divides `h` and has at least its degree, hence is `h`. Nothing unproved
//! is returned: when the primes run out the Euclidean algorithm over `K`
//! decides.
//!
//! The residues are machine words here (the primes are below `2**61`, a sum
//! of products is reduced before it leaves 128 bits).
//!
//! References
//! ==========
//!
//! 1. M. J. Encarnacion, *Computing GCDs of polynomials over algebraic
//!    number fields*, J. Symbolic Comput. 20 (1995), 299-313.
//! 2. L. Langemyr, S. McCallum, *The computation of polynomial greatest
//!    common divisors over an algebraic number field*, J. Symbolic Comput.
//!    8 (1989), 429-448.
//! 3. P. S. Wang, *A p-adic algorithm for univariate partial fractions*,
//!    SYMSAC 1981 (rational reconstruction).

use std::cell::RefCell;
use std::collections::HashMap;

use dashu_base::UnsignedAbs;

use crate::error::PolyResult;
use crate::ntheory::generate::prevprime;
use crate::numbers::*;
use crate::polys::domains::{AlgebraicElement, AlgebraicField, Domain, ZZ};
use crate::polys::euclidtools::{dup_discriminant, dup_euclid};

/// An element of `GF(p)[t]/(m)`: its coordinates, lowest degree first, of
/// the length of the degree of the field.
type Residue = Vec<u64>;

/// The number of primes tried before the Euclidean algorithm over the
/// field takes over.
pub const PRIME_LIMIT: usize = 40;

/// The number of primes tried over the integers before the subresultants
/// take over.
pub const ZZ_PRIME_LIMIT: usize = 400;

/// Of a minimal polynomial: its integral form (lowest degree first), its
/// leading coefficient and its discriminant.
type FieldData = (Vec<Int>, Int, Int);

thread_local! {
    /// The primes used, the largest below `2**61` first (`_PRIMES`).
    static PRIMES: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    /// The data of the fields met, by the minimal polynomial (`_FIELD_DATA`).
    static FIELD_DATA: RefCell<HashMap<Vec<Rat>, FieldData>> = RefCell::new(HashMap::new());
}

/// The `i`-th prime below `2**61` (`_prime`).
fn prime(i: usize) -> u64 {
    PRIMES.with(|primes| {
        let mut primes = primes.borrow_mut();
        while primes.len() <= i {
            let above: u64 = primes.last().copied().unwrap_or(1u64 << 61);
            let below: Int = prevprime(&Int::from(above)).expect("a prime below 2**61");
            primes.push(u64::try_from(&below).expect("a word"));
        }
        primes[i]
    })
}

fn field_data(k: &AlgebraicField) -> FieldData {
    if let Some(found) = FIELD_DATA.with(|data| data.borrow().get(&k.minpoly).cloned()) {
        return found;
    }
    let (mut integral, _) = k.cleared(&k.minpoly);
    let discriminant: Int = if integral.len() > 2 {
        dup_discriminant(&integral, &ZZ)
    } else {
        Int::ONE
    };
    let leading: Int = integral[0].clone();
    integral.reverse();
    let found: FieldData = (integral, leading, discriminant);
    FIELD_DATA.with(|data| data.borrow_mut().insert(k.minpoly.clone(), found.clone()));
    found
}

// ---------------------------------------------------------------------
// words modulo p < 2**61

/// `c` modulo `p`, in `0..p`.
fn residue(c: &Int, p: u64) -> u64 {
    let r: u64 = c.clone().unsigned_abs() % p;
    if r != 0 && is_negative(c) {
        p - r
    } else {
        r
    }
}

fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

fn sub_mod(a: u64, b: u64, p: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        a + p - b
    }
}

/// The inverse of `a`, `0 < a < p`, modulo the prime `p`.
fn inverse_mod(a: u64, p: u64) -> u64 {
    let (mut r0, mut r1): (i64, i64) = (p as i64, a as i64);
    let (mut s0, mut s1): (i64, i64) = (0, 1);
    while r1 != 0 {
        let q: i64 = r0 / r1;
        (r0, r1) = (r1, r0 - q * r1);
        (s0, s1) = (s1, s0 - q * s1);
    }
    s0.rem_euclid(p as i64) as u64
}

/// `total + a b`, congruent modulo `p` and below `2**127` (for a `total`
/// below `2**127` and words below `2**61`).
fn accumulated(total: u128, a: u64, b: u64, p: u64) -> u128 {
    let sum: u128 = total + u128::from(a) * u128::from(b);
    if sum >> 127 != 0 {
        sum % u128::from(p)
    } else {
        sum
    }
}

/// The ring `GF(p)[t]/(m)` (`_Residues`).
struct Residues {
    p: u64,
    k: usize,
    /// The monic reduction of `m`, lowest degree first, without its leading
    /// one.
    m: Vec<u64>,
}

impl Residues {
    fn new(integral: &[Int], p: u64) -> Residues {
        let k: usize = integral.len() - 1;
        let inverse: u64 = inverse_mod(residue(&integral[k], p), p);
        Residues {
            p,
            k,
            m: integral[..k]
                .iter()
                .map(|c| mul_mod(residue(c, p), inverse, p))
                .collect(),
        }
    }

    fn mul(&self, a: &[u64], b: &[u64]) -> Residue {
        let (p, k) = (self.p, self.k);
        if k == 1 {
            return vec![mul_mod(a[0], b[0], p)];
        }
        let mut product: Vec<u128> = vec![0; 2 * k - 1];
        for (i, u) in a.iter().enumerate() {
            if *u != 0 {
                for (j, v) in b.iter().enumerate() {
                    product[i + j] = accumulated(product[i + j], *u, *v, p);
                }
            }
        }
        for i in (k..2 * k - 1).rev() {
            let c: u64 = (product[i] % u128::from(p)) as u64;
            if c != 0 {
                // minus c m
                for (j, v) in self.m.iter().enumerate() {
                    product[i - k + j] = accumulated(product[i - k + j], p - c, *v, p);
                }
            }
        }
        product[..k].iter().map(|c| (c % u128::from(p)) as u64).collect()
    }

    /// The inverse, `None` for a zero divisor.
    fn inverse(&self, a: &[u64]) -> Option<Residue> {
        let (p, k) = (self.p, self.k);
        if k == 1 {
            return if a[0] != 0 {
                Some(vec![inverse_mod(a[0], p)])
            } else {
                None
            };
        }
        // the extended Euclidean algorithm on m and a over GF(p), polynomials
        // lowest degree first
        let mut r0: Vec<u64> = self.m.clone();
        r0.push(1);
        let mut r1: Vec<u64> = trimmed(a.to_vec());
        let mut s0: Vec<u64> = Vec::new();
        let mut s1: Vec<u64> = vec![1];
        while r1.len() > 1 {
            let inverse: u64 = inverse_mod(r1[r1.len() - 1], p);
            while r0.len() >= r1.len() {
                let c: u64 = mul_mod(r0[r0.len() - 1], inverse, p);
                let shift: usize = r0.len() - r1.len();
                if c != 0 {
                    for (j, v) in r1.iter().enumerate() {
                        r0[shift + j] = sub_mod(r0[shift + j], mul_mod(c, *v, p), p);
                    }
                    s0 = sub_shifted(&s0, &s1, c, shift, p);
                }
                r0 = trimmed(r0);
                if r0.is_empty() {
                    return None;
                }
            }
            std::mem::swap(&mut r0, &mut r1);
            std::mem::swap(&mut s0, &mut s1);
        }
        if r1.is_empty() {
            return None;
        }
        let inverse: u64 = inverse_mod(r1[0], p);
        let mut result: Residue = s1.iter().map(|c| mul_mod(*c, inverse, p)).collect();
        result.resize(k, 0);
        Some(result)
    }
}

fn trimmed(mut a: Vec<u64>) -> Vec<u64> {
    while a.last() == Some(&0) {
        a.pop();
    }
    a
}

/// `a - c t**shift b` over `GF(p)`, lowest degree first (`_sub_shifted`).
fn sub_shifted(a: &[u64], b: &[u64], c: u64, shift: usize, p: u64) -> Vec<u64> {
    let mut result: Vec<u64> = a.to_vec();
    result.resize(a.len().max(b.len() + shift), 0);
    for (j, v) in b.iter().enumerate() {
        result[shift + j] = sub_mod(result[shift + j], mul_mod(c, *v, p), p);
    }
    trimmed(result)
}

fn is_zero(a: &[u64]) -> bool {
    a.iter().all(|c| *c == 0)
}

fn monic(f: &[Residue], r: &Residues) -> Option<Vec<Residue>> {
    let inverse: Residue = r.inverse(&f[0])?;
    Some(f.iter().map(|c| r.mul(c, &inverse)).collect())
}

/// `f` modulo the monic `g` (highest degree first) (`_remainder`).
fn remainder(f: &[Residue], g: &[Residue], r: &Residues) -> Vec<Residue> {
    let mut rest: Vec<Residue> = f.to_vec();
    let steps: usize = (rest.len() + 1).saturating_sub(g.len());
    for i in 0..steps {
        let c: Residue = rest[i].clone();
        if is_zero(&c) {
            continue;
        }
        for (j, d) in g.iter().enumerate().skip(1) {
            let product: Residue = r.mul(&c, d);
            for (u, v) in rest[i + j].iter_mut().zip(&product) {
                *u = sub_mod(*u, *v, r.p);
            }
        }
    }
    rest.into_iter().skip(steps).skip_while(|c| is_zero(c)).collect()
}

/// The monic gcd over `GF(p)[t]/(m)` by the Euclidean algorithm, `None`
/// when a leading coefficient is a zero divisor (`_gcd_modulo`).
fn gcd_modulo(f: &[Residue], g: &[Residue], r: &Residues) -> Option<Vec<Residue>> {
    let mut a: Vec<Residue> = monic(f, r)?;
    let mut b: Vec<Residue> = monic(g, r)?;
    loop {
        crate::timeout::check_infallible();
        let rest: Vec<Residue> = remainder(&a, &b, r);
        a = b;
        if rest.is_empty() {
            return Some(a);
        }
        b = monic(&rest, r)?;
    }
}

/// The coefficients (cleared coordinates, highest degree first) modulo `p`,
/// `None` when a denominator vanishes (`_reduce`).
fn reduce(f: &[(Vec<Int>, Int)], k: usize, p: u64) -> Option<Vec<Residue>> {
    let mut result: Vec<Residue> = Vec::with_capacity(f.len());
    for (numerators, denominator) in f {
        let d: u64 = residue(denominator, p);
        if d == 0 {
            return None;
        }
        let inverse: u64 = inverse_mod(d, p);
        let mut image: Residue = numerators
            .iter()
            .rev()
            .map(|c| mul_mod(residue(c, p), inverse, p))
            .collect();
        image.resize(k, 0);
        result.push(image);
    }
    Some(result)
}

/// The fraction `n/d = a` modulo `m` with `|n|, d <= bound` (Wang), `None`
/// when there is none (`_reconstruct`).
fn reconstruct(a: &Int, m: &Int, bound: &Int) -> Option<Rat> {
    let (mut r0, mut r1): (Int, Int) = (m.clone(), mod_floor(a, m));
    let (mut t0, mut t1): (Int, Int) = (Int::ZERO, Int::ONE);
    while r1 > *bound {
        let q: Int = &r0 / &r1;
        let r2: Int = &r0 - &q * &r1;
        r0 = std::mem::replace(&mut r1, r2);
        let t2: Int = &t0 - &q * &t1;
        t0 = std::mem::replace(&mut t1, t2);
    }
    if t1.is_zero() || abs(&t1) > *bound {
        return None;
    }
    let size: Int = abs(&t1);
    let fraction: Rat = rat_from_parts(r1, t1);
    let d: Int = denom(&fraction);
    if d != size || !((numer(&fraction) - a * &d) % m).is_zero() {
        return None;
    }
    Some(fraction)
}

/// The images `a` modulo `modulus` lifted to `modulus p` by the residues
/// `b` modulo `p`: the Chinese remainder theorem, `x = a mod M`, `x = b mod
/// p`.
fn lifted(images: &[Int], modulus: &Int, flat: &[u64], p: u64) -> Vec<Int> {
    let inverse: u64 = inverse_mod(residue(modulus, p), p);
    images
        .iter()
        .zip(flat)
        .map(|(a, b)| a + modulus * Int::from(mul_mod(sub_mod(*b, residue(a, p), p), inverse, p)))
        .collect()
}

/// The monic gcd of two dense polynomials over the number field `k` (the
/// same as the Euclidean algorithm's).
pub fn dup_algebraic_gcd(
    f: &[AlgebraicElement],
    g: &[AlgebraicElement],
    k: &AlgebraicField,
) -> PolyResult<Vec<AlgebraicElement>> {
    if f.len() <= 1 || g.len() <= 1 || f == g {
        return dup_euclid(f, g, k);
    }
    let size: usize = k.degree;
    let (integral, leading, discriminant) = field_data(k);
    let cleared_f: Vec<(Vec<Int>, Int)> = f.iter().map(|c| k.cleared(c)).collect();
    let cleared_g: Vec<(Vec<Int>, Int)> = g.iter().map(|c| k.cleared(c)).collect();
    let mut degree: Option<usize> = None;
    let mut images: Vec<Int> = Vec::new(); // the coordinates of the coefficients, by CRT
    let mut modulus: Int = Int::ONE;
    let mut previous: Option<Vec<AlgebraicElement>> = None;
    for i in 0..PRIME_LIMIT {
        crate::timeout::check_infallible();
        let p: u64 = prime(i);
        if residue(&leading, p) == 0 || residue(&discriminant, p) == 0 {
            continue;
        }
        let (Some(f_p), Some(g_p)) = (reduce(&cleared_f, size, p), reduce(&cleared_g, size, p)) else {
            continue;
        };
        if is_zero(&f_p[0]) || is_zero(&g_p[0]) {
            continue;
        }
        let ring: Residues = Residues::new(&integral, p);
        let Some(h) = gcd_modulo(&f_p, &g_p, &ring) else {
            continue;
        };
        let found: usize = h.len() - 1;
        if found == 0 {
            // deg gcd <= deg h_p = 0
            return Ok(vec![k.one()]);
        }
        let flat: Vec<u64> = h.into_iter().flatten().collect();
        match degree {
            Some(d) if found > d => continue,
            Some(d) if found == d => {
                images = lifted(&images, &modulus, &flat, p);
                modulus *= Int::from(p);
            }
            _ => {
                degree = Some(found);
                images = flat.into_iter().map(Int::from).collect();
                modulus = Int::from(p);
                previous = None;
            }
        }
        let bound: Int = isqrt(&(&modulus / Int::from(2u8)));
        let coordinates: Option<Vec<Rat>> = images.iter().map(|c| reconstruct(c, &modulus, &bound)).collect();
        let Some(coordinates) = coordinates else {
            previous = None;
            continue;
        };
        let candidate: Vec<AlgebraicElement> = coordinates
            .chunks(size)
            .map(|c| c.iter().rev().skip_while(|v| v.is_zero()).cloned().collect())
            .collect();
        if previous.as_ref() == Some(&candidate) && divides(&candidate, f, k) && divides(&candidate, g, k) {
            return Ok(candidate);
        }
        previous = Some(candidate);
    }
    dup_euclid(f, g, k)
}

/// Whether the monic `h` divides `f` over `k` (`_divides`).
fn divides(h: &[AlgebraicElement], f: &[AlgebraicElement], k: &AlgebraicField) -> bool {
    if f.len() < h.len() {
        return false;
    }
    let mut rest: Vec<AlgebraicElement> = f.to_vec();
    let steps: usize = rest.len() - h.len() + 1;
    for i in 0..steps {
        crate::timeout::check_infallible();
        let c: AlgebraicElement = rest[i].clone();
        if c.is_empty() {
            continue;
        }
        for (j, d) in h.iter().enumerate().skip(1) {
            if !d.is_empty() {
                rest[i + j] = k.sub(&rest[i + j], &k.mul(&c, d));
            }
        }
    }
    rest[steps..].iter().all(|c| c.is_empty())
}

// ---------------------------------------------------------------------
// The integers: Brown's modular algorithm

/// The monic gcd over `GF(p)` of two nonzero polynomials (highest degree
/// first, reduced, without leading zeros) (`_gcd_mod`).
fn gcd_mod(f: &[u64], g: &[u64], p: u64) -> Vec<u64> {
    let (mut a, mut b): (Vec<u64>, Vec<u64>) = (f.to_vec(), g.to_vec());
    while !b.is_empty() {
        crate::timeout::check_infallible();
        let inverse: u64 = inverse_mod(b[0], p);
        let mut rest: Vec<u64> = a;
        let steps: usize = (rest.len() + 1).saturating_sub(b.len());
        for i in 0..steps {
            let c: u64 = mul_mod(rest[i], inverse, p);
            if c != 0 {
                for (j, v) in b.iter().enumerate().skip(1) {
                    rest[i + j] = sub_mod(rest[i + j], mul_mod(c, *v, p), p);
                }
            }
        }
        let rest: Vec<u64> = rest.into_iter().skip(steps).skip_while(|c| *c == 0).collect();
        a = std::mem::replace(&mut b, rest);
    }
    let inverse: u64 = inverse_mod(a[0], p);
    a.iter().map(|c| mul_mod(*c, inverse, p)).collect()
}

/// `f` modulo `p` without its leading zeros (`p` divides at most one of the
/// leading coefficients of the primitive polynomials) (`_stripped_mod`).
fn stripped_mod(f: &[Int], p: u64) -> Vec<u64> {
    f.iter().map(|v| residue(v, p)).skip_while(|v| *v == 0).collect()
}

fn content(f: &[Int]) -> Int {
    let mut c: Int = Int::ZERO;
    for v in f {
        c = gcd(&c, v);
        if c.is_one() {
            break;
        }
    }
    c
}

/// `f/h` over the integers when `h` divides `f`, else `None`
/// (`_exact_quotient`).
fn exact_quotient(f: &[Int], h: &[Int]) -> Option<Vec<Int>> {
    if f.len() < h.len() {
        return None;
    }
    let mut rest: Vec<Int> = f.to_vec();
    let steps: usize = rest.len() - h.len() + 1;
    let mut quotient: Vec<Int> = Vec::with_capacity(steps);
    for i in 0..steps {
        let (q, r) = div_rem_trunc(&rest[i], &h[0]);
        if !r.is_zero() {
            return None;
        }
        if !q.is_zero() {
            for (j, v) in h.iter().enumerate().skip(1) {
                rest[i + j] -= &q * v;
            }
        }
        quotient.push(q);
    }
    if rest[steps..].iter().all(|c| c.is_zero()) {
        Some(quotient)
    } else {
        None
    }
}

/// The gcd of two nonzero polynomials over the integers in the form of
/// [`crate::polys::euclidtools::dup_gcd`] (the gcd of the contents times
/// the primitive gcd with a positive leading coefficient) by Brown's
/// modular algorithm: the monic gcds modulo primes not dividing `gamma =
/// gcd(lc(f), lc(g))`, scaled to the leading coefficient `gamma`, combined
/// by the Chinese remainder theorem; a gcd of degree zero modulo such a
/// prime proves that the primitive gcd is one, and a stable candidate is
/// accepted when it divides both (its degree is at least that of the gcd,
/// whose image modulo the prime divides the modular gcd). `None` when the
/// primes run out (the caller then uses the subresultants).
pub fn dup_zz_modular_gcd(f: &[Int], g: &[Int]) -> Option<Vec<Int>> {
    let (cf, cg): (Int, Int) = (content(f), content(g));
    let c: Int = gcd(&cf, &cg);
    let f: Vec<Int> = f.iter().map(|v| v / &cf).collect();
    let g: Vec<Int> = g.iter().map(|v| v / &cg).collect();
    if f.len() == 1 || g.len() == 1 {
        return Some(vec![c]);
    }
    let gamma: Int = gcd(&f[0], &g[0]);
    let mut degree: usize = f.len().min(g.len()) - 1;
    let mut images: Vec<Int> = Vec::new();
    let mut modulus: Int = Int::ONE;
    let mut previous: Option<Vec<Int>> = None;
    for i in 0..ZZ_PRIME_LIMIT {
        crate::timeout::check_infallible();
        let p: u64 = prime(i);
        let scale: u64 = residue(&gamma, p);
        if scale == 0 {
            continue;
        }
        let h: Vec<u64> = gcd_mod(&stripped_mod(&f, p), &stripped_mod(&g, p), p);
        if h.len() == 1 {
            return Some(vec![c]);
        }
        if h.len() - 1 > degree {
            continue;
        }
        let h: Vec<u64> = h.iter().map(|v| mul_mod(*v, scale, p)).collect();
        if h.len() - 1 < degree || images.is_empty() {
            degree = h.len() - 1;
            images = h.into_iter().map(Int::from).collect();
            modulus = Int::from(p);
            previous = None;
        } else {
            images = lifted(&images, &modulus, &h, p);
            modulus *= Int::from(p);
        }
        let half: Int = &modulus / Int::from(2u8);
        let mut candidate: Vec<Int> = images
            .iter()
            .map(|v| if *v > half { v - &modulus } else { v.clone() })
            .collect();
        let mut unit: Int = content(&candidate);
        if is_negative(&candidate[0]) {
            unit = -unit;
        }
        for v in candidate.iter_mut() {
            *v = &*v / &unit;
        }
        if previous.as_ref() == Some(&candidate)
            && exact_quotient(&f, &candidate).is_some()
            && exact_quotient(&g, &candidate).is_some()
        {
            return Some(candidate.iter().map(|v| &c * v).collect());
        }
        previous = Some(candidate);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::basic::Basic;
    use crate::polys::densearith::dup_mul;
    use crate::polys::euclidtools::dup_subresultant_gcd;

    fn zz(f: &[i64]) -> Vec<Int> {
        f.iter().map(|c| Int::from(*c)).collect()
    }

    #[test]
    fn doctests() {
        // 6 (x**2 - 1), 4 (x - 1)**2
        assert_eq!(
            dup_zz_modular_gcd(&zz(&[6, 0, -6]), &zz(&[4, -8, 4])),
            Some(zz(&[2, -2]))
        );
        let k = AlgebraicField::new(vec![rat(1, 1), rat(0, 1), rat(-2, 1)], Basic::one()).unwrap();
        let r: AlgebraicElement = k.alpha(); // sqrt(2)
        let f = vec![k.from_int(3), k.mul(&k.from_int(-3), &r)];
        let g = vec![k.one(), k.zero(), k.from_int(-2)]; // x**2 - 2
        assert_eq!(
            dup_algebraic_gcd(&f, &g, &k).unwrap(),
            vec![vec![rat(1, 1)], vec![rat(-1, 1), rat(0, 1)]]
        );
    }

    #[test]
    fn words() {
        let p: u64 = prime(0);
        assert_eq!(p, (1 << 61) - 1);
        for a in [1u64, 2, 12345, p / 3, p - 1] {
            assert_eq!(mul_mod(a, inverse_mod(a, p), p), 1);
        }
        assert_eq!(residue(&int(-5), 7), 2);
        assert_eq!(residue(&int(-7), 7), 0);
        let mut total: u128 = 0;
        let mut expected: u64 = 0;
        for _ in 0..100 {
            total = accumulated(total, p - 1, p - 2, p);
            expected = (expected + mul_mod(p - 1, p - 2, p)) % p;
        }
        assert_eq!((total % u128::from(p)) as u64, expected);
    }

    #[test]
    fn the_modular_gcds_agree_with_the_generic_ones() {
        let k = AlgebraicField::new(
            vec![rat(1, 1), rat(0, 1), rat(0, 1), rat(-1, 1), rat(1, 3)],
            Basic::one(),
        )
        .unwrap();
        let element = |s: i64| -> AlgebraicElement {
            k.from_cleared(
                &zz(&[s % 7 - 3, (s * s) % 11 - 5, (3 * s) % 5, s % 13 - 6]),
                &int(1 + s % 4),
            )
        };
        let polynomial = |s: i64, n: i64| -> Vec<AlgebraicElement> {
            let mut f: Vec<AlgebraicElement> = vec![vec![rat(1 + s % 3, 2)]];
            f.extend((0..n).map(|i| element(17 * s + 5 * i + 1)));
            f
        };
        for s in 0..12 {
            let h = polynomial(s + 50, s % 3);
            let f = dup_mul(&polynomial(s, 3), &h, &k);
            let g = dup_mul(&polynomial(s + 20, 4), &h, &k);
            assert_eq!(dup_algebraic_gcd(&f, &g, &k).unwrap(), dup_euclid(&f, &g, &k).unwrap());
            let int_poly = |s: i64, n: i64| -> Vec<Int> {
                (0..=n)
                    .map(|i| int(6 + (s * 7919 + i * i * 104_729) % 10_007))
                    .collect()
            };
            let h = int_poly(s, s % 4);
            let f = dup_mul(&int_poly(s + 1, 5), &h, &ZZ);
            let g = dup_mul(&int_poly(s + 2, 4), &h, &ZZ);
            assert_eq!(dup_zz_modular_gcd(&f, &g), Some(dup_subresultant_gcd(&f, &g, &ZZ)));
        }
    }
}
