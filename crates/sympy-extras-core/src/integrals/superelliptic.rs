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
//!
//! **The characters.** For `p = 1 (mod n)` the cover `y**n = P` is Galois over
//! the field of `p` elements with the group of the `n`-th roots of unity, and
//! `L(T)` is the product over the characters `chi != 1` of the multiplicative
//! group of order dividing `n` of polynomials `L_chi(T)` of degree `D_chi = d -
//! 1 - [chi**d = 1]` (Weil; Schmidt, chapter II; Wan): with `S_i(chi)` the sum
//! of `chi(N(P(x)))` over the `x` of the field of `p**i` elements (`N` the norm
//! to the prime field) the power sums of the reciprocal roots of `L_chi` are
//! `-S_i(chi) - [chi**d = 1] chi(lc P)**i`. (The affine points over the field
//! of `p**i` elements number `p**i + sum S_i(chi)`, those at infinity the sum
//! of the `chi(lc P)**i` over `chi**gcd(n, d) = 1`.) The reciprocal roots of
//! `L_(chi bar)` are the complex conjugates `p/alpha` of those of `L_chi`, so
//! that the coefficients satisfy `c_(D - k)(chi bar) c_D(chi) = p**(D - k)
//! c_k(chi)`: the counts over the fields of `p**i` elements for `i <=
//! ceil(D/2)` (Newton's identities give `c_0, ..., c_ceil(D/2)`) determine
//! `c_D(chi)`, then every coefficient ([`character_l_polynomial`]). For `n = 4`
//! and `deg P = 4` (genus three) the points over the prime field suffice, where
//! the plain count needs the field of `p**3` elements; the primes of residue
//! degree one of a field containing the `n`-th roots of unity are all `1 (mod
//! n)`, so the orders of the Jacobians over the residue fields are known for
//! many more of them. The coefficients, in `ZZ[zeta_n]`, are computed modulo a
//! prime `l = 1 (mod n)` larger than twice the Weil bound on the coefficients
//! of `L` (a ring homomorphism; a division by an element whose image is zero is
//! avoided), and `L` is checked to have integer coefficients within that bound
//! which satisfy the functional equation.

// References: N. M. Katz, Galois properties of torsion points on abelian varieties, Inventiones Math. 62 (1981), 481-502
// (appendix); J. H. Silverman, The Arithmetic of Elliptic Curves, 2nd ed., 2009, Proposition VII.3.1; A. Weil, Sur les
// courbes algébriques et les variétés qui s'en déduisent, 1948; H. Stichtenoth, Algebraic Function Fields and Codes, 2nd
// ed., 2009, chapter 5; B. M. Trager, Integration of algebraic functions, PhD thesis, MIT, 1984, chapter 6; W. M. Schmidt, Equations over
// Finite Fields: An Elementary Approach, 2nd ed., 2004, chapter II (the L-functions of multiplicative character sums,
// their degrees); D. Wan, Lectures on zeta functions over finite fields, 2007, lecture 2 (the L-function of chi(f(x))
// and its trivial factor when the order of chi divides deg f); K. Khuri-Makdisi, Linear algebra algorithms for divisors
// on an algebraic curve, Math. Comp. 73 (2004), 333-357.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::error::{value_error, PolyResult};
use crate::ntheory::factor_::{divisors, factorint};
use crate::ntheory::generate::nextprime;
use crate::ntheory::primetest::{isprime, powmod};
use crate::numbers::{abs, denom, div_floor, gcd, isqrt, lcm, mod_floor, mod_inverse, numer, Int, Rat};
use crate::polys::densearith::{dup_rem, dup_sub};
use crate::polys::densebasic::{dup_degree, dup_strip};
use crate::polys::domains::FiniteField;
use crate::polys::euclidtools::dup_gcd;
use crate::polys::factortools::dup_zz_cyclotomic_poly;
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
///
/// For `p = 1 (mod n)`, when it needs smaller fields, the polynomial is that
/// of [`character_l_polynomial`] (the same polynomial: the counts give it
/// whenever they are possible).
pub fn l_polynomial(big_p: &[Rat], n: u64, p: u64) -> PolyResult<Vec<Int>> {
    let d: u64 = big_p.len() as u64 - 1;
    if p % n == 1 && n > 2 && character_depth(n, d) < genus(n, d) {
        if let Some(found) = character_l_polynomial(big_p, n, p)? {
            return Ok(found);
        }
    }
    l_polynomial_by_counts(big_p, n, p)
}

/// [`l_polynomial`] from the numbers of points over the fields of `p**i`
/// elements, `i <= g` (`_l_polynomial_by_counts`).
pub fn l_polynomial_by_counts(big_p: &[Rat], n: u64, p: u64) -> PolyResult<Vec<Int>> {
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

/// The degrees `D_j = d - 1 - [n | j*d]` of the factors `L_chi` of the
/// L-polynomial for the characters `chi_j`, `j = 1, ..., n - 1` (`chi_j**d`
/// trivial when `n` divides `j*d`) (`_character_degrees`).
fn character_degrees(n: u64, d: u64) -> Vec<usize> {
    (1..n).map(|j| (d - 1 - u64::from((j * d) % n == 0)) as usize).collect()
}

/// The degree `i` of the largest field of `p**i` elements whose points
/// [`character_l_polynomial`] counts first: the largest `ceil(D_j/2)`
/// (`_character_depth`).
fn character_depth(n: u64, d: u64) -> u64 {
    character_degrees(n, d)
        .into_iter()
        .map(|degree| (degree as u64).div_ceil(2))
        .max()
        .unwrap_or(0)
}

/// The degree `i` of the largest field of `p**i` elements whose points are
/// counted for the L-polynomial of `y**n = P` (`deg P = d`) at `p`: the genus,
/// or fewer by the characters when `p = 1 (mod n)`
/// ([`character_l_polynomial`]) (`counted_degree`).
pub fn counted_degree(n: u64, d: u64, p: u64) -> u64 {
    let g: u64 = genus(n, d);
    if p % n == 1 && n > 2 {
        g.min(character_depth(n, d))
    } else {
        g
    }
}

/// Whether the L-polynomial of `y**n = P` at the prime `p` is found within
/// [`FIELD_SIZE_LIMIT`] ([`counted_degree`]) (`is_countable`).
pub fn is_countable(big_p: &[Rat], n: u64, p: u64) -> bool {
    within_field_limit(p, counted_degree(n, big_p.len() as u64 - 1, p))
}

/// `H[c]`: the number of `x` in the field with `P(x)` nonzero of logarithm `c`
/// modulo `n` (`P` reduced, highest degree first) (`_log_histogram`).
fn log_histogram(reduced: &[u64], n: u64, field: &LogField) -> PolyResult<Vec<u64>> {
    let coefficients: Vec<i64> = reduced.iter().map(|c| field.from_residue(*c)).collect();
    let mut histogram: Vec<u64> = vec![0; n as usize];
    let mut count = |value: i64| {
        if value >= 0 {
            histogram[(value % n as i64) as usize] += 1;
        }
    };
    // x = 0
    count(coefficients[coefficients.len() - 1]);
    for k in 0..field.size - 1 {
        if k % 4096 == 0 {
            crate::timeout::check()?;
        }
        let mut value: i64 = coefficients[0];
        for c in &coefficients[1..] {
            value = field.add(field.mul(value, k), *c);
        }
        count(value);
    }
    Ok(histogram)
}

/// The logarithm, in the prime field `base`, of the norm to the prime field of
/// the primitive element of `field`: `t**((q - 1)/(p - 1))`, an element of the
/// prime field (whose codes are its integers) (`_norm_exponent`).
fn norm_exponent(field: &LogField, base: &LogField) -> PolyResult<u64> {
    let target: i64 = (field.size - 1) / (base.size - 1);
    (1..base.size as usize)
        .find(|c| field.log[*c] == target)
        .map(|c| base.log[c] as u64)
        // (the norm is in the prime field)
        .ok_or_else(|| value_error("no norm".to_string()))
}

/// A prime `l = 1 (mod n)` above `bound` and a root `w` of the `n`-th
/// cyclotomic polynomial modulo `l` (the image of a primitive `n`-th root of
/// unity under a ring homomorphism from `ZZ[zeta_n]` to the integers modulo
/// `l`; checked on the polynomial itself, so that the map is one even if `l`
/// were only a probable prime) (`_auxiliary_prime`).
fn auxiliary_prime(n: u64, bound: &Int) -> PolyResult<(Int, Int)> {
    let cyclotomic: Vec<Int> = dup_zz_cyclotomic_poly(n as i64)?;
    let n_: Int = Int::from(n);
    let mut t: Int = div_floor(bound, &n_) + Int::ONE;
    loop {
        crate::timeout::check()?;
        let ell: Int = &n_ * &t + Int::ONE;
        t += Int::ONE;
        if !isprime(&ell) {
            continue;
        }
        let exponent: Int = div_floor(&(&ell - Int::ONE), &n_);
        for a in 2..200u64 {
            let w: Int = powmod(&Int::from(a), &exponent, &ell);
            let value: Int = cyclotomic
                .iter()
                .fold(Int::ZERO, |value, c| mod_floor(&(value * &w + c), &ell));
            if value.is_zero() {
                return Ok((ell, w));
            }
        }
    }
}

/// The inverse of `a` modulo `ell`, or `None` when `a` is not a unit there
/// (`_inverse_modulo`).
fn inverse_modulo(a: &Int, ell: &Int) -> Option<Int> {
    let a: Int = mod_floor(a, ell);
    if a.is_zero() || !gcd(&a, ell).is_one() {
        return None;
    }
    mod_inverse(&a, ell).map(|inverse| mod_floor(&inverse, ell))
}

/// `c_0, ..., c_count` of `prod(1 - alpha*T)` modulo `ell` from the power sums
/// `sums[i - 1]` of the `alpha` (`k*c_k = -sum(s_i*c_(k - i))`); `None` when
/// `k` is not a unit (`_newton_coefficients`).
fn newton_coefficients(sums: &[Int], count: usize, ell: &Int) -> Option<Vec<Int>> {
    let mut c: Vec<Int> = vec![Int::ONE];
    for k in 1..=count {
        let mut total: Int = Int::ZERO;
        for i in 1..=k {
            total += &sums[i - 1] * &c[k - i];
        }
        // (l is larger than the degrees)
        let inverse: Int = inverse_modulo(&Int::from(k), ell)?;
        c.push(mod_floor(&(-total * inverse), ell));
    }
    Some(c)
}

/// The coefficients `c_0, ..., c_(D_j)` of every `L_chi_j` modulo `ell` from
/// those up to `h` (`direct[j - 1]`), by `c_(D - k)(chi bar)*c_D(chi) == p**(D
/// - k)*c_k(chi)` (`chi bar = chi_(n - j)`); `None` when `c_D` is not
/// determined (every `c_(D - k)(chi bar)` with `D - h <= k <= h` vanishes
/// modulo `ell`); `Value` when the known coefficients contradict the relation
/// (`_completed`).
fn completed(
    direct: &[Vec<Int>],
    degrees: &[usize],
    h: usize,
    p: u64,
    n: u64,
    ell: &Int,
) -> PolyResult<Option<Vec<Vec<Int>>>> {
    let prime: Int = Int::from(p);
    let count: usize = n as usize;
    let mut complete: Vec<Vec<Int>> = Vec::new();
    for j in 1..count {
        let degree: usize = degrees[j - 1];
        let (own, conjugate) = (&direct[j - 1], &direct[count - j - 1]);
        let known: usize = h.min(degree);
        let first: usize = degree.saturating_sub(h);
        let mut top: Option<Int> = None;
        for k in first..=known {
            if let Some(inverse) = inverse_modulo(&conjugate[degree - k], ell) {
                top = Some(mod_floor(&(prime.pow(degree - k) * &own[k] * inverse), ell));
                break;
            }
        }
        let Some(top) = top else {
            return Ok(None);
        };
        for k in first..=known {
            let defect: Int = &own[k] * prime.pow(degree - k) - &conjugate[degree - k] * &top;
            if !mod_floor(&defect, ell).is_zero() {
                return Err(value_error(
                    "the character sums contradict the functional equation".to_string(),
                ));
            }
        }
        let mut coefficients: Vec<Int> = own[..=known].to_vec();
        for k in known + 1..=degree {
            // (l is larger than p)
            let Some(inverse) = inverse_modulo(&prime.pow(degree - k), ell) else {
                return Ok(None);
            };
            coefficients.push(mod_floor(&(&conjugate[degree - k] * &top * inverse), ell));
        }
        complete.push(coefficients);
    }
    Ok(Some(complete))
}

/// The binomial coefficients `comb(m, k)` for `k = 0, ..., m`.
fn binomials(m: usize) -> Vec<Int> {
    let mut row: Vec<Int> = vec![Int::ONE];
    for k in 0..m {
        let next: Int = &row[k] * Int::from(m - k) / Int::from(k + 1);
        row.push(next);
    }
    row
}

/// The L-polynomial of `y**n = P` at a prime `p = 1 (mod n)` of good reduction
/// ([`l_polynomial`]), as the product of the polynomials `L_chi` of the
/// characters of order dividing `n` (see the module documentation), from the
/// points over the fields of `p**i` elements with `i` up to [`counted_degree`]
/// (more when a coefficient needed vanishes); `None` when a larger field than
/// [`FIELD_SIZE_LIMIT`] would be needed. `Value` when `p` is not `1` modulo `n`
/// or the reduction is bad (`character_l_polynomial`).
pub fn character_l_polynomial(big_p: &[Rat], n: u64, p: u64) -> PolyResult<Option<Vec<Int>>> {
    if p % n != 1 {
        return Err(value_error(format!("{} is not 1 modulo {}", p, n)));
    }
    let Some(reduced) = good_reduction(big_p, n, p)? else {
        return Err(value_error(format!("the curve has bad reduction at {}", p)));
    };
    let d: u64 = reduced.len() as u64 - 1;
    let g: usize = genus(n, d) as usize;
    if g == 0 {
        return Ok(Some(vec![Int::ONE]));
    }
    let prime: Int = Int::from(p);
    let degrees: Vec<usize> = character_degrees(n, d);
    // the coefficients of L are bounded by binomial(2g, k)*p**(k/2) < 4**g*p**g
    let four: Int = Int::from(4);
    let (ell, w) = auxiliary_prime(n, &(four.pow(g + 1) * prime.pow(g)))?;
    let mut powers: Vec<Int> = vec![Int::ONE];
    for i in 1..n as usize {
        powers.push(mod_floor(&(&powers[i - 1] * &w), &ell));
    }
    let base: Rc<LogField> = log_field(p, 1)?;
    let lc: u64 = base.from_residue(reduced[0]) as u64;
    // sums[j - 1][r - 1]: the power sums of the reciprocal roots of L_chi_j
    let mut sums: Vec<Vec<Int>> = vec![Vec::new(); n as usize - 1];
    let mut h: usize = character_depth(n, d) as usize;
    let mut counted: usize = 0;
    let complete: Vec<Vec<Int>> = loop {
        while counted < h {
            counted += 1;
            if !within_field_limit(p, counted as u64) {
                return Ok(None);
            }
            let field: Rc<LogField> = log_field(p, counted)?;
            let histogram: Vec<u64> = log_histogram(&reduced, n, &field)?;
            let e: u64 = norm_exponent(&field, &base)? % n;
            for j in 1..n {
                let mut total: Int = Int::ZERO;
                for (c, times) in histogram.iter().enumerate() {
                    if *times != 0 {
                        total += Int::from(*times) * &powers[(j * e % n * c as u64 % n) as usize];
                    }
                }
                if (j * d) % n == 0 {
                    // the places at infinity, rational where chi(lc) == 1
                    total += &powers[(j * (counted as u64 % n) % n * (lc % n) % n) as usize];
                }
                sums[j as usize - 1].push(mod_floor(&-total, &ell));
            }
        }
        let mut direct: Vec<Vec<Int>> = Vec::new();
        for (sums_j, degree) in sums.iter().zip(&degrees) {
            let Some(found) = newton_coefficients(sums_j, h.min(*degree), &ell) else {
                return Ok(None);
            };
            direct.push(found);
        }
        if let Some(complete) = completed(&direct, &degrees, h, p, n, &ell)? {
            break complete;
        }
        h += 1;
    };
    let mut product: Vec<Int> = vec![Int::ONE];
    for coefficients in &complete {
        let mut result: Vec<Int> = vec![Int::ZERO; product.len() + coefficients.len() - 1];
        for (i, a) in product.iter().enumerate() {
            for (k, b) in coefficients.iter().enumerate() {
                result[i + k] = mod_floor(&(&result[i + k] + a * b), &ell);
            }
        }
        product = result;
    }
    let half: Int = div_floor(&ell, &Int::from(2));
    let big_l: Vec<Int> = product
        .into_iter()
        .map(|c| if c <= half { c } else { c - &ell })
        .collect();
    if big_l.len() != 2 * g + 1 || !big_l[0].is_one() {
        return Err(value_error(format!(
            "the characters do not give a polynomial of degree {}",
            2 * g
        )));
    }
    for (k, comb) in binomials(2 * g).iter().enumerate() {
        if abs(&big_l[k]) > comb * isqrt(&prime.pow(k)) + comb
            || (k <= g && big_l[2 * g - k] != prime.pow(g - k) * &big_l[k])
        {
            return Err(value_error("the characters do not give the L-polynomial".to_string()));
        }
    }
    Ok(Some(big_l))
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
    // the primes 1 modulo n need smaller fields (the characters)
    let smallest: u64 = if n > 2 { g.min(character_depth(n, d)) } else { g };
    for _ in 0..SCANNED_PRIMES {
        crate::timeout::check()?;
        p = nextprime_u64(p)?;
        if !within_field_limit(p, smallest) {
            break;
        }
        if !is_countable(big_p, n, p) || good_reduction(big_p, n, p)?.is_none() {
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
        // a field beyond the limit (a coefficient of a character vanished)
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

// ---------------------------------------------------------------------------
// The divisor classes modulo p

/// `a*b` modulo `p`.
fn times(a: u64, b: u64, p: u64) -> u64 {
    (a as u128 * b as u128 % p as u128) as u64
}

/// `a**e` modulo `p`.
fn power(a: u64, e: u64, p: u64) -> u64 {
    let (mut result, mut a, mut e): (u64, u64, u64) = (1 % p, a % p, e);
    while e != 0 {
        if e & 1 == 1 {
            result = times(result, a, p);
        }
        a = times(a, a, p);
        e >>= 1;
    }
    result
}

/// `v - c*row` modulo `p`, in place.
fn eliminate(v: &mut [u64], c: u64, row: &[u64], p: u64) {
    let c: u64 = p - c;
    for (a, b) in v.iter_mut().zip(row) {
        if *b != 0 {
            *a = (*a + times(c, *b, p)) % p;
        }
    }
}

/// The products entry by entry modulo `p`.
fn pointwise(u: &[u64], v: &[u64], p: u64) -> Vec<u64> {
    u.iter().zip(v).map(|(a, b)| times(*a, *b, p)).collect()
}

/// `v` reduced by the `rows` (each one at its pivot, zero at the earlier
/// pivots) and normalised, with its pivot; `None` when it vanishes.
fn reduced_vector(vector: &[u64], rows: &[Vec<u64>], pivots: &[usize], p: u64) -> Option<(Vec<u64>, usize)> {
    let mut v: Vec<u64> = vector.iter().map(|c| c % p).collect();
    for (row, column) in rows.iter().zip(pivots) {
        let c: u64 = v[*column];
        if c != 0 {
            eliminate(&mut v, c, row, p);
        }
    }
    let column: usize = v.iter().position(|c| *c != 0)?;
    // the inverse by Fermat's little theorem
    let inverse: u64 = power(v[column], p - 2, p);
    for c in v.iter_mut() {
        *c = times(*c, inverse, p);
    }
    Some((v, column))
}

/// A basis of the span of `vectors` modulo `p`: each one reduced by the rows
/// kept before it (each normalised at its pivot, zero at the earlier pivots),
/// kept when it is not zero (`_semi_echelon`).
fn semi_echelon(vectors: &[Vec<u64>], p: u64) -> Vec<Vec<u64>> {
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    for vector in vectors {
        if let Some((v, column)) = reduced_vector(vector, &rows, &pivots, p) {
            rows.push(v);
            pivots.push(column);
        }
    }
    rows
}

/// A basis of the vectors `v` with `row . v == 0` modulo `p` for every row
/// (`columns` entries) (`_nullspace_modulo`).
fn nullspace_modulo(rows: &[Vec<u64>], columns: usize, p: u64) -> Vec<Vec<u64>> {
    let mut matrix: Vec<Vec<u64>> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    for row in rows {
        let Some((v, column)) = reduced_vector(row, &matrix, &pivots, p) else {
            continue;
        };
        // keep the matrix reduced: the new pivot column cleared above
        for kept in matrix.iter_mut() {
            let c: u64 = kept[column];
            if c != 0 {
                eliminate(kept, c, &v, p);
            }
        }
        matrix.push(v);
        pivots.push(column);
        if matrix.len() == columns {
            return Vec::new();
        }
    }
    let pivot_set: BTreeSet<usize> = pivots.iter().copied().collect();
    let mut basis: Vec<Vec<u64>> = Vec::new();
    for free in (0..columns).filter(|free| !pivot_set.contains(free)) {
        let mut vector: Vec<u64> = vec![0; columns];
        vector[free] = 1;
        for (kept, column) in matrix.iter().zip(&pivots) {
            vector[*column] = (p - kept[free]) % p;
        }
        basis.push(vector);
    }
    basis
}

/// A divisor class of the curve modulo `p` ([`ModularJacobian`]): the values
/// at the points of the curve of a basis of `H^0(2*D_0 - A)` for an effective
/// `A` of the degree of `D_0` with `A - D_0` in the class (`DivisorClass`).
pub type DivisorClass = Vec<Vec<u64>>;

/// The group of the divisor classes of degree zero of the smooth projective
/// curve `y**n = P` over the field of `p` elements (`P` squarefree modulo `p`,
/// of degree `d`; a prime of good reduction), by the linear algebra of
/// Khuri-Makdisi (`ModularJacobian`).
///
/// `D_0 = c_0*I`, `I` the sum of the `gcd(n, d)` places at infinity (where `x`
/// has a pole of order `e = n/gcd(n, d)` and `y` one of order `d/gcd(n, d)`),
/// of degree `d_0 = c_0*gcd(n, d) >= 2*g + 1`; the functions with poles at
/// infinity only are the polynomials in `x`, `y` (the affine curve is smooth),
/// so that `V_k = H^0(k*D_0)` is spanned by the monomials `x**a*y**i` (`i < n`)
/// with `e*a + i*d/gcd(n, d) <= k*c_0`, of dimension `k*d_0 + 1 - g`. A
/// function is represented by its values at more than `5*d_0` affine points of
/// the curve over the prime field, which determine every function of `V_5` (one
/// which vanishes there has more zeros than poles). A class `x` is the subspace
/// `W_A = H^0(2*D_0 - A)` of `V_2` for an effective `A` of degree `d_0` with `A
/// ~ D_0 + x` ([`DivisorClass`]); every space below has degree at least `2*g +
/// 1`, so it has no base points and the products of the spaces are onto
/// (Mumford, Castelnuovo), on which the following identities rest:
///
/// - for `s` in `W_A`, `div(s) = A + A' - 2*D_0` with `A'` effective and `W_A'
///   = {v in V_2 : v*W_A in s*V_2}`: `A' ~ D_0 - x` ([`Self::negative`]);
/// - with `W_A'` the negative of `x` and `b` in `W_B`, `div(b) = B + B_1 -
///   2*D_0`, `H^0(3*D_0 - A') = W_A'*V_1` and `Y = H^0(3*D_0 - A' - B_1) = {h
///   in V_3 : h*W_B in b*H^0(3*D_0 - A')}`; for `h` in `Y`, `div(h) = A' + B_1
///   + E - 3*D_0` with `E ~ D_0 + x + y` and `W_E = {v in V_2 : v*Y in h*V_2}`
///   ([`Self::add`]);
/// - `x` is zero when `H^0(D_0 - A) = {v in V_1 : v*W_A' in a*V_1}` (`a` the
///   element of `W_A` of the negative `W_A'`) is not zero ([`Self::is_zero`]).
pub struct ModularJacobian {
    pub p: u64,
    pub n: u64,
    pub genus: usize,
    /// The order `e` of the pole of `x` at the places at infinity.
    pub e: u64,
    /// The order of the pole of `y` there.
    pub f: u64,
    pub c0: u64,
    pub degree: usize,
    pub points: Vec<(u64, u64)>,
    spaces: RefCell<BTreeMap<u64, Rc<Vec<Vec<u64>>>>>,
}

impl ModularJacobian {
    /// `Value` when the curve has fewer points over the prime field than
    /// needed (`more` more than `5*d_0`, for the poles of the functions of
    /// [`Self::from_space`]), the abscissae `excluded` left out, or bad
    /// reduction.
    pub fn new(big_p: &[Int], n: u64, p: u64, more: usize, excluded: &BTreeSet<u64>) -> PolyResult<ModularJacobian> {
        let rational: Vec<Rat> = big_p.iter().map(|c| Rat::from(c.clone())).collect();
        let Some(reduced) = good_reduction(&rational, n, p)? else {
            return Err(value_error(format!("bad reduction at {}", p)));
        };
        let d: u64 = reduced.len() as u64 - 1;
        let g: u64 = genus(n, d);
        let at_infinity: u64 = gcd_u64(n, d);
        // ceil((2*g + 1)/at_infinity)
        let c0: u64 = (2 * g + at_infinity) / at_infinity;
        let degree: usize = (c0 * at_infinity) as usize;
        let mut roots: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for y in 0..p {
            roots.entry(power(y, n, p)).or_default().push(y);
        }
        let needed: usize = 5 * degree + 1 + more;
        let mut points: Vec<(u64, u64)> = Vec::new();
        for x0 in (0..p).filter(|x0| !excluded.contains(x0)) {
            let value: u64 = reduced.iter().fold(0, |value, c| (times(value, x0, p) + c) % p);
            if let Some(found) = roots.get(&value) {
                points.extend(found.iter().map(|y0| (x0, *y0)));
            }
            if points.len() >= needed {
                break;
            }
        }
        if points.len() < needed {
            return Err(value_error(format!("too few points over GF({})", p)));
        }
        points.truncate(needed);
        Ok(ModularJacobian {
            p,
            n,
            genus: g as usize,
            e: n / at_infinity,
            f: d / at_infinity,
            c0,
            degree,
            points,
            spaces: RefCell::new(BTreeMap::new()),
        })
    }

    /// The exponents `(a, i)` of the monomials `x**a*y**i` spanning `V_k =
    /// H^0(k*D_0)` (`monomials`).
    pub fn monomials(&self, k: u64) -> Vec<(u64, u64)> {
        let bound: u64 = k * self.c0;
        let mut result: Vec<(u64, u64)> = Vec::new();
        for i in (0..self.n).filter(|i| self.f * i <= bound) {
            result.extend((0..=(bound - self.f * i) / self.e).map(|a| (a, i)));
        }
        result
    }

    /// The values at the points of `sum(U_i*y**i)`, `coefficients[i]` the
    /// coefficients of the polynomial `U_i` (highest degree first) (`values`).
    pub fn values(&self, coefficients: &[Vec<u64>]) -> Vec<u64> {
        let p: u64 = self.p;
        self.points
            .iter()
            .map(|(x0, y0)| {
                let mut total: u64 = 0;
                let mut y_power: u64 = 1;
                for u in coefficients {
                    let value: u64 = u.iter().fold(0, |value, c| (times(value, *x0, p) + c) % p);
                    total = (total + times(value, y_power, p)) % p;
                    y_power = times(y_power, *y0, p);
                }
                total
            })
            .collect()
    }

    /// The values at the points of the monomials spanning `V_k` (`space`).
    pub fn space(&self, k: u64) -> PolyResult<Rc<Vec<Vec<u64>>>> {
        if let Some(found) = self.spaces.borrow().get(&k) {
            return Ok(found.clone());
        }
        let p: u64 = self.p;
        let found: Vec<Vec<u64>> = self
            .monomials(k)
            .into_iter()
            .map(|(a, i)| {
                self.points
                    .iter()
                    .map(|(x0, y0)| times(power(*x0, a, p), power(*y0, i, p), p))
                    .collect()
            })
            .collect();
        // (Riemann-Roch)
        let found: Rc<Vec<Vec<u64>>> = Rc::new(self.checked(found, k as usize * self.degree + 1 - self.genus)?);
        self.spaces.borrow_mut().insert(k, found.clone());
        Ok(found)
    }

    /// The values of a basis of `{v in span(target) : v*w in s*span(base) for
    /// every w in W}`: the conditions of one `w` after the other on the space
    /// left, until it has the `expected` dimension (the space sought is in it,
    /// so it is that space) (`_colon`).
    fn colon(
        &self,
        big_w: &[Vec<u64>],
        s: &[u64],
        base: &[Vec<u64>],
        target: &[Vec<u64>],
        expected: usize,
    ) -> PolyResult<Vec<Vec<u64>>> {
        let p: u64 = self.p;
        let size: usize = self.points.len();
        let product: Vec<Vec<u64>> = base.iter().map(|t| pointwise(s, t, p)).collect();
        let annihilator: Vec<Vec<u64>> = nullspace_modulo(&product, size, p);
        let mut space: Vec<Vec<u64>> = target.to_vec();
        for w in big_w {
            crate::timeout::check()?;
            if space.len() <= expected {
                break;
            }
            let equations: Vec<Vec<u64>> = annihilator
                .iter()
                .map(|alpha| {
                    let weights: Vec<u64> = pointwise(alpha, w, p);
                    space
                        .iter()
                        .map(|v| {
                            weights
                                .iter()
                                .zip(v)
                                .fold(0, |total, (a, b)| (total + times(*a, *b, p)) % p)
                        })
                        .collect()
                })
                .collect();
            let kernel: Vec<Vec<u64>> = nullspace_modulo(&equations, space.len(), p);
            space = kernel
                .iter()
                .map(|vector| {
                    let mut combination: Vec<u64> = vec![0; size];
                    for (c, v) in vector.iter().zip(&space).filter(|(c, _)| **c != 0) {
                        for (total, b) in combination.iter_mut().zip(v) {
                            *total = (*total + times(*c, *b, p)) % p;
                        }
                    }
                    combination
                })
                .collect();
        }
        Ok(space)
    }

    /// `W` when it has the dimension it must have (the spaces have no base
    /// points) (`_checked`).
    fn checked(&self, w: Vec<Vec<u64>>, dimension: usize) -> PolyResult<Vec<Vec<u64>>> {
        if w.len() != dimension {
            return Err(value_error(format!(
                "a space of dimension {} instead of {}",
                w.len(),
                dimension
            )));
        }
        Ok(w)
    }

    /// The dimension of the spaces of the classes, `d_0 + 1 - g`.
    fn dimension(&self) -> usize {
        self.degree + 1 - self.genus
    }

    /// The class zero: `A = D_0`, `W_A = V_1` (`zero`).
    pub fn zero(&self) -> PolyResult<DivisorClass> {
        Ok(self.space(1)?.to_vec())
    }

    /// The class of `-E` from the values `U` of a basis of `H^0(D_0 - E)` for a
    /// divisor `E` of degree zero (functions which may have poles at finite
    /// points, away from the points): for `f` in it, `A = div(f) + D_0 - E` is
    /// effective with `A ~ D_0 - E`, and `W_A = {v in V_2 : v*H^0(D_0 - E) in
    /// f*V_2}` (`from_space`).
    pub fn from_space(&self, u: &[Vec<u64>]) -> PolyResult<DivisorClass> {
        let second: Rc<Vec<Vec<u64>>> = self.space(2)?;
        self.checked(
            self.colon(u, &u[0], &second, &second, self.dimension())?,
            self.dimension(),
        )
    }

    /// The class `-x` (with the element `A[0]` of `W_A`) (`negative`).
    pub fn negative(&self, a: &[Vec<u64>]) -> PolyResult<DivisorClass> {
        self.from_space(a)
    }

    /// The class `x + y` (`add`).
    pub fn add(&self, a: &[Vec<u64>], b: &[Vec<u64>]) -> PolyResult<DivisorClass> {
        let p: u64 = self.p;
        let negative: DivisorClass = self.negative(a)?;
        let first: Rc<Vec<Vec<u64>>> = self.space(1)?;
        let mut products: Vec<Vec<u64>> = Vec::new();
        for w in &negative {
            products.extend(first.iter().map(|m| pointwise(w, m, p)));
        }
        let h3: Vec<Vec<u64>> = self.checked(semi_echelon(&products, p), 2 * self.degree + 1 - self.genus)?;
        let third: Rc<Vec<Vec<u64>>> = self.space(3)?;
        let y: Vec<Vec<u64>> = self.checked(self.colon(b, &b[0], &h3, &third, self.dimension())?, self.dimension())?;
        self.from_space(&y)
    }

    /// Whether `x` is zero: `H^0(D_0 - A)` is not (`is_zero`).
    pub fn is_zero(&self, a: &[Vec<u64>]) -> PolyResult<bool> {
        let negative: DivisorClass = self.negative(a)?;
        let first: Rc<Vec<Vec<u64>>> = self.space(1)?;
        Ok(!self.colon(&negative, &a[0], &first, &first, 0)?.is_empty())
    }

    /// The class `m*x` (`m >= 0`), by doublings and additions (`multiple`).
    pub fn multiple(&self, a: &[Vec<u64>], m: &Int) -> PolyResult<DivisorClass> {
        let mut result: Option<DivisorClass> = None;
        let mut addend: DivisorClass = a.to_vec();
        let two: Int = Int::from(2);
        let mut m: Int = m.clone();
        while !m.is_zero() {
            if !mod_floor(&m, &two).is_zero() {
                result = Some(match result {
                    None => addend.clone(),
                    Some(sum) => self.add(&sum, &addend)?,
                });
            }
            m = div_floor(&m, &two);
            if !m.is_zero() {
                addend = self.add(&addend, &addend)?;
            }
        }
        match result {
            Some(result) => Ok(result),
            None => self.zero(),
        }
    }

    /// The order of `x` when it divides `multiple`, otherwise zero: for each
    /// prime `q` with `q**v` dividing `multiple` exactly, `(multiple/q**v)*x`
    /// multiplied by `q` until it vanishes (`order`).
    pub fn order(&self, a: &[Vec<u64>], multiple: &Int) -> PolyResult<Int> {
        if multiple.is_one() {
            return Ok(if self.is_zero(a)? { Int::ONE } else { Int::ZERO });
        }
        let mut order: Int = Int::ONE;
        for (q, v) in factorint(multiple, None) {
            let mut y: DivisorClass = self.multiple(a, &div_floor(multiple, &q.pow(v as usize)))?;
            let mut j: u64 = 0;
            while !self.is_zero(&y)? {
                if j == v {
                    return Ok(Int::ZERO);
                }
                y = self.multiple(&y, &q)?;
                j += 1;
            }
            order *= q.pow(j as usize);
        }
        Ok(order)
    }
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

    /// The doctests of the characters: the polynomials of the characters are
    /// those of the counts.
    #[test]
    fn l_polynomials_by_characters() {
        assert_eq!(
            [
                counted_degree(4, 4, 7),
                counted_degree(4, 4, 149),
                counted_degree(5, 4, 11)
            ],
            [3, 1, 2]
        );
        let quartic = rationals(&[1, 0, 0, 0, 1]);
        assert!(!is_countable(&quartic, 4, 59));
        assert!(is_countable(&quartic, 4, 149));
        for (p, n, prime) in [
            (quartic.clone(), 4, 13),
            (rationals(&[2, 0, 1, 0, 3]), 4, 5),
            (rationals(&[3, 1, 0, 1]), 3, 7),
            (rationals(&[1, 0, 2, 1, 1]), 3, 7),
        ] {
            assert_eq!(
                character_l_polynomial(&p, n, prime).unwrap(),
                Some(l_polynomial_by_counts(&p, n, prime).unwrap())
            );
        }
        let l = character_l_polynomial(&quartic, 4, 149).unwrap().unwrap();
        assert_eq!(l.len(), 7);
        assert_eq!(l[6], Int::from(149).pow(3));
    }

    /// The point `(a, b) - infinity`-like classes of `y**2 = x**3 + 1` over the
    /// field of 53 elements: `(2, 3)` has order six.
    #[test]
    fn divisor_classes_of_an_elliptic_curve() {
        let p: Vec<Int> = ints(&[1, 0, 0, 1]);
        let jacobian = ModularJacobian::new(&p, 2, 53, 1, &BTreeSet::from([2])).unwrap();
        assert_eq!((jacobian.genus, jacobian.degree), (1, 3));
        let zero = jacobian.zero().unwrap();
        assert!(jacobian.is_zero(&zero).unwrap());
        assert!(jacobian.is_zero(&jacobian.add(&zero, &zero).unwrap()).unwrap());
        // E = Q - O with Q = (2, 3): H^0(3*O - Q + O) is spanned by x - 2, y - 3 and x*(x - 2)
        let prime: u64 = 53;
        let space: Vec<Vec<u64>> = vec![
            jacobian.values(&[vec![1, prime - 2]]),
            jacobian.values(&[vec![prime - 3], vec![1]]),
            jacobian.values(&[vec![1, prime - 2, 0]]),
        ];
        let class = jacobian.from_space(&space).unwrap();
        assert_eq!(jacobian.order(&class, &Int::from(54)).unwrap(), Int::from(6));
        assert_eq!(jacobian.order(&class, &Int::from(4)).unwrap(), Int::ZERO);
        assert!(jacobian
            .is_zero(&jacobian.multiple(&class, &Int::from(6)).unwrap())
            .unwrap());
    }
}
