//! Port of `sympy_extras/ntheory/residue_ntheory.py`: square roots modulo an
//! integer.
//!
//! `sqrt_mod_all(a, n)` lists every `x` in `[0, |n|)` with `x**2 = a`
//! modulo `n`: the roots modulo each prime power of `n`, combined by the
//! Chinese remainder theorem. Modulo an odd prime the root is found by the
//! Tonelli–Shanks algorithm; it is lifted to the powers of the prime by
//! Hensel's lemma, one digit at a time. A root `r` with `2*r` invertible
//! modulo `p` has one lift; the others (`p = 2`, or `p` dividing `r`)
//! have either `p` lifts or none, as the derivative of `x**2 - a`
//! vanishes there, so that every lift of a root which is a root modulo the
//! next power is one.
//!
//! `sqrt_mod(a, n)` is the least of them, or `None`.
//!
//! References
//! ==========
//!
//! 1. H. Cohen, *A Course in Computational Algebraic Number Theory*,
//!    Springer, 1993, Algorithm 1.5.1 (Tonelli–Shanks).
//! 2. R. Crandall, C. Pomerance, *Prime Numbers: A Computational
//!    Perspective*, 2nd ed., Springer, 2005, Section 2.3.2 (Hensel
//!    lifting).

use std::collections::BTreeSet;

use crate::error::{value_error, PolyResult};
use crate::numbers::*;

use super::factor_::factorint;
use super::primetest::{jacobi_symbol, powmod};

/// `pow(a, -1, m)` for a unit `a` modulo `m` (0 modulo 1).
pub(crate) fn inverse_mod(a: &Int, m: &Int) -> Int {
    if m.is_one() {
        return Int::ZERO;
    }
    mod_floor(&mod_inverse(&mod_floor(a, m), m).expect("a unit"), m)
}

/// A square root of `a` modulo the prime `p`, or `None` (`_sqrt_mod_prime`).
fn sqrt_mod_prime(a: &Int, p: &Int) -> PolyResult<Option<Int>> {
    let two: Int = Int::from(2u8);
    let a: Int = mod_floor(a, p);
    if a.is_zero() || *p == two {
        return Ok(Some(a));
    }
    if jacobi_symbol(&a, p)? != 1 {
        return Ok(None);
    }
    if mod_floor(p, &Int::from(4u8)) == Int::from(3u8) {
        return Ok(Some(powmod(&a, &div_floor(&(p + Int::ONE), &Int::from(4u8)), p)));
    }
    let mut q: Int = p - Int::ONE;
    let mut s: usize = 0;
    while !bit(&q, 0) {
        q = div_floor(&q, &two);
        s += 1;
    }
    let mut z: Int = two.clone();
    while jacobi_symbol(&z, p)? != -1 {
        z += Int::ONE;
    }
    let mut m: usize = s;
    let mut c: Int = powmod(&z, &q, p);
    let mut t: Int = powmod(&a, &q, p);
    let mut r: Int = powmod(&a, &div_floor(&(&q + Int::ONE), &two), p);
    while !t.is_one() {
        let mut i: usize = 0;
        let mut t2: Int = t.clone();
        while !t2.is_one() {
            t2 = mod_floor(&(&t2 * &t2), p);
            i += 1;
        }
        let b: Int = powmod(&c, &(Int::ONE << (m - i - 1)), p);
        m = i;
        c = mod_floor(&(&b * &b), p);
        t = mod_floor(&(&t * &c), p);
        r = mod_floor(&(&r * &b), p);
    }
    Ok(Some(r))
}

/// Every square root of `a` modulo `p**e`, `p` prime
/// (`_sqrt_mod_prime_power`).
fn sqrt_mod_prime_power(a: &Int, p: &Int, e: u64) -> PolyResult<Vec<Int>> {
    let r0: Int = match sqrt_mod_prime(a, p)? {
        Some(r) => r,
        None => return Ok(Vec::new()),
    };
    let two: Int = Int::from(2u8);
    let mut roots: BTreeSet<Int> = [mod_floor(&-&r0, p), r0].into_iter().collect();
    let mut pk: Int = p.clone();
    for _ in 1..e {
        let mut lifted: BTreeSet<Int> = BTreeSet::new();
        let pk1: Int = &pk * p;
        for r in &roots {
            crate::timeout::check()?;
            if *p != two && !mod_floor(r, p).is_zero() {
                // simple root: the unique lift r + t*p**k
                let t: Int = mod_floor(&(div_floor(&(a - r * r), &pk) * inverse_mod(&(&two * r), p)), p);
                lifted.insert(r + t * &pk);
            } else if mod_floor(&(r * r - a), &pk1).is_zero() {
                // the derivative vanishes modulo p: every lift or none
                let mut t: Int = Int::ZERO;
                while t < *p {
                    lifted.insert(r + &t * &pk);
                    t += Int::ONE;
                }
            }
        }
        roots = lifted;
        pk = pk1;
        if roots.is_empty() {
            return Ok(Vec::new());
        }
    }
    Ok(roots.into_iter().collect())
}

/// Every `x` in `[0, |n|)` with `x**2 = a` modulo `n`, sorted; `n` must not
/// be 0 (`Value`).
pub fn sqrt_mod_all(a: &Int, n: &Int) -> PolyResult<Vec<Int>> {
    let n: Int = abs(n);
    if n.is_zero() {
        return Err(value_error("the modulus must not be 0".to_string()));
    }
    let mut roots: Vec<Int> = vec![Int::ZERO];
    let mut modulus: Int = Int::ONE;
    for (p, e) in factorint(&n, None) {
        let pe: Int = p.pow(e as usize);
        let local: Vec<Int> = sqrt_mod_prime_power(&mod_floor(a, &pe), &p, e)?;
        if local.is_empty() {
            return Ok(Vec::new());
        }
        let inverse: Int = inverse_mod(&modulus, &pe);
        let mut next: Vec<Int> = Vec::with_capacity(roots.len() * local.len());
        for r in &roots {
            for s in &local {
                next.push(r + &modulus * mod_floor(&((s - r) * &inverse), &pe));
            }
        }
        roots = next;
        modulus *= pe;
    }
    roots.sort();
    Ok(roots)
}

/// The least `x >= 0` with `x**2 = a` modulo `n`, or `None`.
pub fn sqrt_mod(a: &Int, n: &Int) -> PolyResult<Option<Int>> {
    Ok(sqrt_mod_all(a, n)?.into_iter().next())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(a: i64, n: i64) -> Vec<Int> {
        sqrt_mod_all(&int(a), &int(n)).unwrap()
    }

    #[test]
    fn doctests() {
        assert_eq!(all(4, 15), [2, 7, 8, 13].map(int).to_vec());
        assert_eq!(all(0, 27), [0, 9, 18].map(int).to_vec());
        assert_eq!(all(17, 32), [7, 9, 23, 25].map(int).to_vec());
        assert_eq!(all(1, 8), [1, 3, 5, 7].map(int).to_vec());
        assert_eq!(all(-1, 5), [2, 3].map(int).to_vec());
        assert!(all(2, 3).is_empty());
        assert_eq!(sqrt_mod(&int(11), &int(43)).unwrap(), Some(int(21)));
        assert_eq!(sqrt_mod(&int(5), &int(7)).unwrap(), None);
        assert_eq!(sqrt_mod(&int(-1), &int(13)).unwrap(), Some(int(5)));
        assert!(sqrt_mod_all(&int(1), &int(0)).is_err());
    }

    #[test]
    fn against_the_definition() {
        for n in 1..130 {
            for a in 0..n {
                let expected: Vec<Int> = (0..n).filter(|x| (x * x - a) % n == 0).map(int).collect();
                assert_eq!(all(a, n), expected, "{} mod {}", a, n);
            }
        }
    }
}
