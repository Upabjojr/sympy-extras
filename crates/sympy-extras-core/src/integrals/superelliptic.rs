//! Port of `sympy_extras/integrals/superelliptic.py`: a proved bound on the
//! torsion of the Jacobian of a superelliptic curve `y**n = P(x)` over a
//! number field, by its reductions modulo primes: the torsion test of
//! Trager's algorithm on the curves of [`crate::integrals::trager`] with a
//! root of index `n`.
//!
//! Let `C` be the smooth projective curve of `y**n = P(x)`, `P` squarefree
//! of degree `d` with rational coefficients, of genus `((n - 1)(d - 1) + 1 -
//! gcd(n, d))/2` (Riemann–Hurwitz for the cyclic cover `(x, y) -> x` of the
//! line), and `K` a number field. For a prime `p` which does not divide `n`,
//! the coefficients of `P` integral at `p` and `P mod p` squarefree of degree
//! `d`, `C` and its Jacobian `J` have good reduction at every prime of `K`
//! above `p` (a tamely ramified cyclic cover of the line whose branch locus
//! does not collide modulo `p` extends to a smooth cover).
//!
//! **Reduction.** For a prime of good reduction with residue field `F_q`, the
//! reduction `J(K) -> J(F_q)` is injective on the torsion of order prime to
//! `p` (Katz, appendix; Silverman, VII.3.1 for elliptic curves). So a point
//! of finite order `m` has `m = p**v m'` with `m'` a divisor of `#J(F_q)`.
//! With two primes or more, `m` divides `M = gcd_i(p_i**e_i #J(F_{q_i}))`,
//! `e_i` the least valuation at `p_i` of the other orders, and a divisor
//! class `D` is torsion if and only if `M D` is principal (Trager's thesis,
//! chapter 6).
//!
//! **The order of `J(F_q)`.** The number `N_i` of points of `C` over the
//! field of `p**i` elements is that of the affine curve, `#{y : y**n = c} =
//! gcd(n, p**i - 1)` for a nonzero `c` which is a power of that exponent and
//! 0 otherwise, plus the places above infinity, one for each root `w` of
//! `w**gcd(n, d) = lc(P)` in the field. By the Weil conjectures for curves
//! the zeta function of `C` is `L(T)/((1 - T)(1 - pT))` with `L(T) =
//! prod(1 - alpha_j T)`; the power sums `i = 1, ..., g` give the first `g`
//! coefficients of `L` by Newton's identities, the functional equation the
//! others, and `#J(F_{p**f}) = prod(1 - alpha_j**f)` (Weil; Stichtenoth,
//! chapter 5). The residue degree `f` of a prime of `K` above `p` is the
//! smallest degree of an irreducible factor modulo `p` of the minimal
//! polynomial of an integral primitive element of `K` (Dedekind–Kummer, for
//! `p` not dividing its discriminant).
//!
//! The points over the field of `p**i` elements are counted in the logarithms
//! of a primitive element (the products are sums of exponents, the sums go
//! through Zech's logarithms), which limits the count to fields of
//! [`FIELD_SIZE_LIMIT`] elements.

// References: N. M. Katz, Galois properties of torsion points on abelian varieties, Inventiones Math. 62 (1981), 481-502
// (appendix); J. H. Silverman, The Arithmetic of Elliptic Curves, 2nd ed., 2009, Proposition VII.3.1; A. Weil, Sur les
// courbes algébriques et les variétés qui s'en déduisent, 1948; H. Stichtenoth, Algebraic Function Fields and Codes, 2nd
// ed., 2009, chapter 5; B. M. Trager, Integration of algebraic functions, PhD thesis, MIT, 1984, chapter 6.

use std::cell::RefCell;
use std::rc::Rc;

use crate::error::{value_error, PolyResult};
use crate::ntheory::factor_::{divisors, factorint};
use crate::ntheory::generate::nextprime;
use crate::numbers::{denom, div_floor, gcd, lcm, mod_floor, mod_inverse, numer, Int, Rat};
use crate::polys::densearith::{dup_rem, dup_sub};
use crate::polys::densebasic::{dup_degree, dup_strip};
use crate::polys::domains::FiniteField;
use crate::polys::euclidtools::dup_gcd;
use crate::polys::galoistools::{gf_frobenius_map, gf_frobenius_monomial_base, gf_irreducible_p, gf_pow_mod};

/// The largest field of `p**i` elements whose points are counted (the
/// logarithm tables have this many entries).
pub const FIELD_SIZE_LIMIT: u64 = 200000;

/// The bound `M` above which further primes are taken to lower it.
const SMALL_BOUND: i64 = 12;

/// The most primes used for one bound.
const MAX_PRIMES: usize = 6;

/// The most primes scanned for good reduction and small residue degrees.
const SCANNED_PRIMES: usize = 400;

/// The log fields kept (`lru_cache(maxsize=64)`).
const FIELDS_KEPT: usize = 64;

fn gcd_u64(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd_u64(b, a % b)
    }
}

/// `n` modulo `p`, in `0..p`.
pub(crate) fn int_modulo(n: &Int, p: u64) -> u64 {
    u64::try_from(&mod_floor(n, &Int::from(p))).expect("a residue below the modulus")
}

/// The next prime after `p`, a machine integer.
pub(crate) fn nextprime_u64(p: u64) -> PolyResult<u64> {
    u64::try_from(&nextprime(&Int::from(p))).map_err(|_| value_error("a prime beyond the machine integers".to_string()))
}

/// Whether `p**i <= FIELD_SIZE_LIMIT`.
pub(crate) fn within_field_limit(p: u64, i: u64) -> bool {
    let mut size: u64 = 1;
    for _ in 0..i {
        size = size.saturating_mul(p);
        if size > FIELD_SIZE_LIMIT {
            return false;
        }
    }
    true
}

/// The genus of the smooth projective curve `y**n = P(x)` with `P`
/// squarefree of degree `d >= 1` (`genus`).
pub fn genus(n: u64, d: u64) -> u64 {
    ((n - 1) * (d - 1) + 1 - gcd_u64(n, d)) / 2
}

/// `P` modulo `p` (highest degree first), or `None` when a denominator is
/// divisible by `p` (`_reduced`).
fn reduced(big_p: &[Rat], p: u64) -> Option<Vec<u64>> {
    let modulus: Int = Int::from(p);
    let mut result: Vec<u64> = Vec::new();
    for c in big_p {
        let inverse: Int = mod_inverse(&denom(c), &modulus)?;
        result.push(int_modulo(&(numer(c) * inverse), p));
    }
    Some(result)
}

/// The derivative of a dense polynomial over the prime field.
fn derivative(f: &[u64], k: &FiniteField) -> Vec<u64> {
    let p: u64 = k.p();
    let n: usize = f.len();
    let rep: Vec<u64> = f[..n.saturating_sub(1)]
        .iter()
        .enumerate()
        .map(|(i, c)| ((*c as u128 * ((n - 1 - i) as u128)) % p as u128) as u64)
        .collect();
    dup_strip(&rep, k)
}

/// `P` modulo the prime `p` when the curve `y**n = P` has good reduction at
/// `p` (`p` does not divide `n` nor a denominator, `P mod p` keeps its degree
/// and is squarefree), `None` otherwise (`good_reduction`).
pub fn good_reduction(big_p: &[Rat], n: u64, p: u64) -> PolyResult<Option<Vec<u64>>> {
    if n % p == 0 {
        return Ok(None);
    }
    let Some(found) = reduced(big_p, p) else {
        return Ok(None);
    };
    if found[0] == 0 {
        return Ok(None);
    }
    let k: FiniteField = FiniteField::new(p)?;
    if dup_degree(&found) >= 1 && dup_degree(&dup_gcd(&found, &derivative(&found, &k), &k)) > 0 {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The field of `p**i` elements in the logarithms of a primitive element `t`
/// (an element `t**k` is `k`, zero is `-1`): the element with the
/// coordinates `c_j` in the powers of `t` (`t` a root of the primitive
/// polynomial `modulus`) is coded by `sum(c_j p**j)`, `log` maps a code to
/// its logarithm and `zech[k]` is the logarithm of `1 + t**k` (`_LogField`).
struct LogField {
    p: u64,
    size: i64,
    log: Vec<i64>,
    zech: Vec<i64>,
}

impl LogField {
    fn new(p: u64, i: usize) -> PolyResult<LogField> {
        let size: usize = (p as usize).pow(i as u32);
        let order: usize = size - 1;
        let modulus: Vec<u64> = primitive_polynomial(p, i)?;
        let mut log: Vec<i64> = vec![-1; size];
        // t**k as coordinates, low degree first, multiplied by t each step
        let mut coordinates: Vec<u64> = vec![0; i];
        coordinates[0] = 1;
        let mut powers: Vec<u64> = Vec::with_capacity(order);
        for k in 0..order {
            if k % 4096 == 0 {
                crate::timeout::check()?;
            }
            let code: u64 = coordinates.iter().rev().fold(0, |code, c| code * p + c);
            powers.push(code);
            log[code as usize] = k as i64;
            // times t, reduced by the monic modulus (low degree first: m_0 + ... + t**i)
            let top: u64 = coordinates[i - 1];
            coordinates.rotate_right(1);
            coordinates[0] = 0;
            if top != 0 {
                for (c, m) in coordinates.iter_mut().zip(&modulus) {
                    *c = (*c + (p - top) * m) % p;
                }
            }
        }
        let zech: Vec<i64> = powers
            .iter()
            .map(|code| {
                // 1 + t**k: the constant coordinate (the lowest digit) plus one
                let low: u64 = code % p;
                log[(code - low + (low + 1) % p) as usize]
            })
            .collect();
        Ok(LogField {
            p,
            size: size as i64,
            log,
            zech,
        })
    }

    fn add(&self, a: i64, b: i64) -> i64 {
        if a < 0 {
            return b;
        }
        if b < 0 {
            return a;
        }
        let order: i64 = self.size - 1;
        let z: i64 = self.zech[(b - a).rem_euclid(order) as usize];
        if z < 0 {
            return -1;
        }
        (a + z) % order
    }

    fn mul(&self, a: i64, b: i64) -> i64 {
        if a < 0 || b < 0 {
            return -1;
        }
        (a + b) % (self.size - 1)
    }

    /// The logarithm of the element `c` of the prime field.
    fn from_residue(&self, c: u64) -> i64 {
        self.log[(c % self.p) as usize]
    }
}

/// A monic polynomial of degree `i` over the prime field whose root is a
/// primitive element of the field of `p**i` elements: the coefficients below
/// the leading one, low degree first (for `i = 1`, `[-g]` with `g` a
/// primitive root) (`_primitive_polynomial`).
fn primitive_polynomial(p: u64, i: usize) -> PolyResult<Vec<u64>> {
    let k: FiniteField = FiniteField::new(p)?;
    let size: u64 = p.pow(i as u32);
    let order: Int = Int::from(size - 1);
    let exponents: Vec<Int> = factorint(&order, None)
        .into_keys()
        .filter(|q| *q > Int::ONE)
        .map(|q| &order / &q)
        .collect();
    for code in 1..size {
        crate::timeout::check()?;
        // the candidates t**i + c_(i-1) t**(i-1) + ... + c_0, c_0 != 0
        let low: Vec<u64> = (0..i).map(|j| (code / p.pow(j as u32)) % p).collect();
        if low[0] == 0 {
            continue;
        }
        let mut f: Vec<u64> = vec![1];
        f.extend(low.iter().rev());
        if !gf_irreducible_p(&f, &k) {
            continue;
        }
        let t: Vec<u64> = dup_rem(&[1, 0], &f, &k)?;
        if exponents.iter().all(|e| gf_pow_mod(&t, e, &f, &k) != [1]) {
            return Ok(low);
        }
    }
    // (one always exists)
    Err(value_error("no primitive polynomial".to_string()))
}

type KeptField = ((u64, usize), Rc<LogField>);

thread_local! {
    /// The fields used last, the latest at the end.
    static FIELDS: RefCell<Vec<KeptField>> = const { RefCell::new(Vec::new()) };
}

/// The field of `p**i` elements, kept (`_log_field`).
fn log_field(p: u64, i: usize) -> PolyResult<Rc<LogField>> {
    let known: Option<Rc<LogField>> = FIELDS.with(|kept| {
        let mut kept = kept.borrow_mut();
        let position: usize = kept.iter().position(|(key, _)| *key == (p, i))?;
        let entry: KeptField = kept.remove(position);
        let field: Rc<LogField> = entry.1.clone();
        kept.push(entry);
        Some(field)
    });
    if let Some(field) = known {
        return Ok(field);
    }
    let field: Rc<LogField> = Rc::new(LogField::new(p, i)?);
    FIELDS.with(|kept| {
        let mut kept = kept.borrow_mut();
        if kept.len() >= FIELDS_KEPT {
            kept.remove(0);
        }
        kept.push(((p, i), field.clone()));
    });
    Ok(field)
}

/// The numbers of points of the smooth projective curve `y**n = P` over the
/// fields of `p**i` elements, `i = 1, ..., count`, for a prime `p` of good
/// reduction ([`good_reduction`]); `Value` otherwise or when a field is
/// larger than [`FIELD_SIZE_LIMIT`] (`point_counts`).
pub fn point_counts(big_p: &[Rat], n: u64, p: u64, count: usize) -> PolyResult<Vec<i64>> {
    let Some(found) = good_reduction(big_p, n, p)? else {
        return Err(value_error(format!("the curve has bad reduction at {}", p)));
    };
    let d: u64 = found.len() as u64 - 1;
    let g_infinity: u64 = gcd_u64(n, d);
    let mut counts: Vec<i64> = Vec::new();
    for i in 1..=count {
        if !within_field_limit(p, i as u64) {
            return Err(value_error(format!("the field of {}**{} elements is too large", p, i)));
        }
        let field: Rc<LogField> = log_field(p, i)?;
        let order: i64 = field.size - 1;
        let h: i64 = gcd_u64(n, order as u64) as i64;
        let coefficients: Vec<i64> = found.iter().map(|c| field.from_residue(*c)).collect();
        let points = |value: i64| -> i64 {
            if value < 0 {
                1
            } else if value % h == 0 {
                h
            } else {
                0
            }
        };
        // x = 0
        let mut total: i64 = points(coefficients[coefficients.len() - 1]);
        for k in 0..order {
            if k % 4096 == 0 {
                crate::timeout::check()?;
            }
            let mut value: i64 = coefficients[0];
            for c in &coefficients[1..] {
                value = field.add(field.mul(value, k), *c);
            }
            total += points(value);
        }
        let h_infinity: i64 = gcd_u64(g_infinity, order as u64) as i64;
        if coefficients[0] % h_infinity == 0 {
            total += h_infinity;
        }
        counts.push(total);
    }
    Ok(counts)
}

/// `(-1)**k * c`.
fn alternating(k: usize, c: Int) -> Int {
    if k % 2 == 0 {
        c
    } else {
        -c
    }
}

/// The coefficients `c_0, ..., c_(2g)` of the numerator `L(T)` of the zeta
/// function of the curve `y**n = P` over the field of `p` elements (a prime
/// of good reduction), from the numbers of points over the fields of `p**i`
/// elements, `i <= g`, by Newton's identities and the functional equation;
/// `Value` when the counts are not those of a curve of genus `g` (they always
/// are at a prime of good reduction) (`l_polynomial`).
pub fn l_polynomial(big_p: &[Rat], n: u64, p: u64) -> PolyResult<Vec<Int>> {
    let d: u64 = big_p.len() as u64 - 1;
    let g: usize = genus(n, d) as usize;
    let counts: Vec<i64> = point_counts(big_p, n, p, g)?;
    let prime: Int = Int::from(p);
    // power sums of the reciprocal roots: s_i = p**i + 1 - N_i
    let s: Vec<Int> = counts
        .iter()
        .enumerate()
        .map(|(i, count)| prime.pow(i + 1) + Int::ONE - Int::from(*count))
        .collect();
    let mut e: Vec<Int> = vec![Int::ONE];
    for k in 1..=g {
        let mut total: Int = Int::ZERO;
        for i in 1..=k {
            total += alternating(i - 1, &e[k - i] * &s[i - 1]);
        }
        let divisor: Int = Int::from(k);
        if !mod_floor(&total, &divisor).is_zero() {
            return Err(value_error(format!(
                "the counts are not those of a curve of genus {}",
                g
            )));
        }
        e.push(div_floor(&total, &divisor));
    }
    let mut c: Vec<Int> = e.into_iter().enumerate().map(|(k, v)| alternating(k, v)).collect();
    for k in (0..g).rev() {
        c.push(prime.pow(g - k) * &c[k]);
    }
    Ok(c)
}

/// The order of the Jacobian over the field of `p**f` elements, `prod(1 -
/// alpha**f)` over the reciprocal roots `alpha` of `L`, by their power sums
/// (`jacobian_order`, whose argument `p` is not used).
pub fn jacobian_order(big_l: &[Int], f: usize) -> Int {
    let two_g: usize = big_l.len() - 1;
    if two_g == 0 {
        return Int::ONE;
    }
    // the elementary symmetric functions of the alpha: e_k = (-1)**k c_k
    let e: Vec<Int> = big_l
        .iter()
        .enumerate()
        .map(|(k, c)| alternating(k, c.clone()))
        .collect();
    // power sums s_1, ..., s_(2g f) by Newton's identities
    let mut s: Vec<Int> = vec![Int::ZERO];
    for k in 1..=two_g * f {
        let mut total: Int = Int::ZERO;
        for i in 1..=(k - 1).min(two_g) {
            total += alternating(i - 1, &e[i] * &s[k - i]);
        }
        if k <= two_g {
            total += alternating(k - 1, Int::from(k) * &e[k]);
        }
        s.push(total);
    }
    // the elementary symmetric functions of the alpha**f from their power sums
    let mut big_e: Vec<Int> = vec![Int::ONE];
    for k in 1..=two_g {
        let mut total: Int = Int::ZERO;
        for i in 1..=k {
            total += alternating(i - 1, &big_e[k - i] * &s[i * f]);
        }
        big_e.push(div_floor(&total, &Int::from(k)));
    }
    let mut order: Int = Int::ZERO;
    for (k, v) in big_e.into_iter().enumerate() {
        order += alternating(k, v);
    }
    order
}

/// The minimal polynomial (monic, integral) of `c*theta` for `theta` a root
/// of the irreducible `minpoly` and `c` the least common multiple of the
/// denominators of the monic `minpoly`, and `c`
/// (`integral_minimal_polynomial`).
pub fn integral_minimal_polynomial(minpoly: &[Rat]) -> PolyResult<(Vec<Int>, Int)> {
    let monic: Vec<Rat> = minpoly.iter().map(|a| a / &minpoly[0]).collect();
    let c: Int = monic.iter().fold(Int::ONE, |c, a| lcm(&c, &denom(a)));
    let mut result: Vec<Int> = Vec::new();
    for (i, a) in monic.iter().enumerate() {
        let value: Rat = a * Rat::from(c.pow(i));
        if !denom(&value).is_one() {
            // (c clears every denominator)
            return Err(value_error("not integral".to_string()));
        }
        result.push(numer(&value));
    }
    Ok((result, c))
}

/// The smallest residue degree of a prime above `p` of the number field of a
/// root of the irreducible `minpoly` (one for the rationals, `minpoly` `None`
/// or linear), or `None` when `p` divides the discriminant of its integral
/// primitive element (Dedekind–Kummer does not apply) (`residue_degree`).
pub fn residue_degree(minpoly: Option<&[Rat]>, p: u64) -> PolyResult<Option<usize>> {
    let Some(minpoly) = minpoly.filter(|m| m.len() > 2) else {
        return Ok(Some(1));
    };
    let m: Vec<u64> = integral_minimal_polynomial(minpoly)?
        .0
        .iter()
        .map(|c| int_modulo(c, p))
        .collect();
    let k: FiniteField = FiniteField::new(p)?;
    if dup_degree(&dup_gcd(&m, &derivative(&m, &k), &k)) > 0 {
        return Ok(None);
    }
    let base: Vec<Vec<u64>> = gf_frobenius_monomial_base(&m, &k);
    let x: Vec<u64> = dup_rem(&[1, 0], &m, &k)?;
    let mut h: Vec<u64> = x.clone();
    for f in 1..m.len() {
        h = gf_frobenius_map(&h, &m, &base, &k);
        if dup_degree(&dup_gcd(&m, &dup_sub(&h, &x, &k), &k)) > 0 {
            return Ok(Some(f));
        }
    }
    // (an irreducible factor has degree at most deg m)
    Ok(None)
}

/// A multiple `M` of the order of every point of finite order of the
/// Jacobian of `y**n = P` (rational coefficients, squarefree) over the number
/// field of a root of `minpoly` (the rationals when `None`), from the orders
/// of the Jacobians of its reductions at two primes or more (see the module
/// documentation); `None` when no bound is found within the limits (the
/// points over the fields of [`FIELD_SIZE_LIMIT`] elements at most)
/// (`torsion_bound`).
pub fn torsion_bound(big_p: &[Rat], n: u64, minpoly: Option<&[Rat]>) -> PolyResult<Option<Int>> {
    let d: u64 = big_p.len() as u64 - 1;
    let g: u64 = genus(n, d);
    if g == 0 {
        return Ok(Some(Int::ONE));
    }
    let small: Int = Int::from(SMALL_BOUND);
    // the good primes of residue degree one first (the orders of the
    // Jacobians over the prime fields have fewer common factors than over
    // their extensions), then the others by their residue degrees
    let mut primes: Vec<(u64, Int)> = Vec::new();
    let mut others: Vec<(usize, u64)> = Vec::new();
    let mut bound: Option<Int> = None;
    let mut p: u64 = 2;
    for _ in 0..SCANNED_PRIMES {
        crate::timeout::check()?;
        p = nextprime_u64(p)?;
        if !within_field_limit(p, g) {
            break;
        }
        if good_reduction(big_p, n, p)?.is_none() {
            continue;
        }
        let Some(f) = residue_degree(minpoly, p)? else {
            continue;
        };
        if f > 1 {
            others.push((f, p));
            continue;
        }
        bound = with_prime(&mut primes, big_p, n, p, f)?;
        if let Some(m) = &bound {
            if *m <= small || primes.len() >= MAX_PRIMES {
                return Ok(bound);
            }
        }
    }
    others.sort();
    for (f, p) in others {
        if primes.len() >= MAX_PRIMES || bound.as_ref().is_some_and(|m| *m <= small) {
            break;
        }
        bound = with_prime(&mut primes, big_p, n, p, f)?;
    }
    Ok(bound)
}

/// The bound with the order of the Jacobian over the field of `p**f` elements
/// added to `primes` (`None` with fewer than two primes) (`_with_prime`).
fn with_prime(primes: &mut Vec<(u64, Int)>, big_p: &[Rat], n: u64, p: u64, f: usize) -> PolyResult<Option<Int>> {
    match l_polynomial(big_p, n, p) {
        Ok(big_l) => primes.push((p, jacobian_order(&big_l, f))),
        // (the counts at a good prime are those of the curve)
        Err(crate::error::PolyError::Value(_)) => {}
        Err(e) => return Err(e),
    }
    Ok(if primes.len() >= 2 {
        Some(combined_bound(primes))
    } else {
        None
    })
}

/// The exponent of `p` in `m` (`_valuation`).
fn valuation(m: &Int, p: &Int) -> usize {
    let mut m: Int = m.clone();
    let mut v: usize = 0;
    while mod_floor(&m, p).is_zero() {
        m = div_floor(&m, p);
        v += 1;
    }
    v
}

/// `gcd_i(p_i**e_i * N_i)` with `e_i` the least valuation at `p_i` of the
/// other `N_j` (`_combined_bound`).
fn combined_bound(primes: &[(u64, Int)]) -> Int {
    let mut bound: Int = Int::ZERO;
    for (i, (p, order)) in primes.iter().enumerate() {
        let p: Int = Int::from(*p);
        let e: usize = primes
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, (_, other))| valuation(other, &p))
            .min()
            .unwrap_or(0);
        bound = gcd(&bound, &(p.pow(e) * order));
    }
    bound
}

/// The possible orders of a torsion point under `bound` (its divisors, in
/// increasing order) (`torsion_orders`).
pub fn torsion_orders(bound: &Int) -> PolyResult<Vec<Int>> {
    divisors(bound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn rationals(c: &[i64]) -> Vec<Rat> {
        c.iter().map(|c| rat(*c, 1)).collect()
    }

    fn ints(c: &[i64]) -> Vec<Int> {
        c.iter().map(|c| Int::from(*c)).collect()
    }

    /// The doctests of the Python module.
    #[test]
    fn points_and_jacobians() {
        assert_eq!(
            [
                genus(2, 3),
                genus(2, 6),
                genus(3, 3),
                genus(3, 4),
                genus(4, 4),
                genus(5, 1)
            ],
            [1, 2, 1, 3, 3, 0]
        );
        let cubic = rationals(&[1, 0, 0, 1]);
        assert_eq!(point_counts(&cubic, 3, 7, 2).unwrap(), [9, 63]);
        assert_eq!(point_counts(&cubic, 2, 5, 2).unwrap(), [6, 36]);
        let l = l_polynomial(&cubic, 3, 7).unwrap();
        assert_eq!(l, ints(&[1, 1, 7]));
        assert_eq!(jacobian_order(&l, 1), Int::from(9));
        assert_eq!(jacobian_order(&l, 2), Int::from(63));
        assert_eq!(
            l_polynomial(&rationals(&[1, 0, 0, 0, 0, 1]), 2, 7).unwrap(),
            ints(&[1, 0, 0, 0, 49])
        );
    }

    #[test]
    fn reductions_and_residue_degrees() {
        let p = rationals(&[1, 0, 1, 1]);
        assert_eq!(good_reduction(&p, 3, 5).unwrap(), Some(vec![1, 0, 1, 1]));
        assert_eq!(good_reduction(&p, 3, 31).unwrap(), None);
        assert_eq!(good_reduction(&p, 3, 3).unwrap(), None);
        let cyclotomic = rationals(&[1, 1, 1]);
        let degrees: Vec<Option<usize>> = [3, 5, 7, 11, 13]
            .iter()
            .map(|p| residue_degree(Some(&cyclotomic), *p).unwrap())
            .collect();
        assert_eq!(degrees, [None, Some(2), Some(1), Some(2), Some(1)]);
        assert_eq!(
            integral_minimal_polynomial(&[rat(1, 1), rat(1, 2), rat(1, 3)]).unwrap(),
            (ints(&[1, 3, 12]), Int::from(6))
        );
    }

    /// The torsion of 36a1 (Z/6) and of the Fermat cubic (Z/3 over the
    /// rationals, (Z/3)**2 over the third roots of unity).
    #[test]
    fn torsion_bounds_of_known_curves() {
        let cubic = rationals(&[1, 0, 0, 1]);
        assert_eq!(torsion_bound(&cubic, 2, None).unwrap(), Some(Int::from(6)));
        assert_eq!(torsion_bound(&cubic, 3, None).unwrap(), Some(Int::from(3)));
        let bound = torsion_bound(&cubic, 3, Some(&rationals(&[1, 1, 1]))).unwrap().unwrap();
        assert!(mod_floor(&bound, &Int::from(9)).is_zero());
        assert_eq!(torsion_bound(&rationals(&[1, 1]), 5, None).unwrap(), Some(Int::ONE));
        assert_eq!(torsion_orders(&Int::from(12)).unwrap(), ints(&[1, 2, 3, 4, 6, 12]));
    }
}
