//! Port of `sympy_extras/polys/sqfreetools.py`: square-free decomposition
//! of dense univariate polynomials.
//!
//! Over a domain of characteristic zero, Yun's algorithm: with `g = gcd(f,
//! f')`, `w = f/g` and `y = f'/g`, the factor of multiplicity `i` is
//! `gcd(w, y - w')` at step `i`, with `w` and `y` replaced by their
//! quotients. In characteristic `p` the derivative may vanish (`f` is then
//! a polynomial `g(x**p)`), so the factors of multiplicities divisible by
//! `p` are found recursively, from the `p`-th root when the coefficients
//! have one, and otherwise (`x**3 + y` over `GF(3)(y)`, square-free
//! although its derivative vanishes) from the decomposition of `g`. The
//! product of the result is `f`: over a ring the units go into the content.
//!
//! References
//! ==========
//!
//! 1. D. Y. Y. Yun, *On square-free decomposition algorithms*, SYMSAC '76,
//!    26-35.
//! 2. K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
//!    Algebra*, Kluwer, 1992, Section 8.2.

use std::collections::BTreeMap;

use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

use super::densearith::{dup_exquo, dup_mul, dup_mul_ground, dup_sub};
use super::densebasic::{dup_degree, dup_strip};
use super::densetools::{dup_decompose_content, dup_diff, dup_monic_field, dup_primitive};
use super::domains::Domain;
use super::euclidtools::{canonical, dup_gcd};

/// A polynomial with its multiplicity in a factorisation.
pub type Factor<T> = (Vec<T>, usize);

/// The exact quotient of two polynomials known to divide.
fn exquo<K: Domain>(f: &[K::Elem], g: &[K::Elem], k: &K) -> Vec<K::Elem> {
    dup_exquo(f, g, k).expect("an exact division of the square-free decomposition")
}

/// The content (with the sign of the leading coefficient in an ordered
/// domain, the leading coefficient over a field) and the primitive, or
/// monic, part.
pub fn dup_sqf_norm_content<K: Domain>(f: &[K::Elem], k: &K) -> (K::Elem, Vec<K::Elem>) {
    if f.is_empty() {
        return (k.zero(), Vec::new());
    }
    if k.is_field() {
        return (f[0].clone(), dup_monic_field(f, k));
    }
    dup_decompose_content(f, k)
}

/// The content and the square-free factors with their multiplicities, in
/// increasing order of multiplicity: `f = content * prod g_i**i`, each
/// `g_i` primitive (monic over a field) and square-free, pairwise coprime.
///
/// Python's `NotImplementedError` (a domain of positive characteristic whose
/// `p`-th powers are not known) is a panic here;
/// [`try_dup_sqf_list`] returns it.
pub fn dup_sqf_list<K: Domain>(f: &[K::Elem], k: &K) -> (K::Elem, Vec<Factor<K::Elem>>) {
    try_dup_sqf_list(f, k).unwrap_or_else(|error| refused(&error))
}

/// The panic which stands for a `NotImplementedError` of the domain in the
/// functions without a result type.
fn refused(error: &PolyError) -> ! {
    panic!("square-free decomposition: {}", error)
}

/// [`dup_sqf_list`] with the errors of the domain.
pub fn try_dup_sqf_list<K: Domain>(f: &[K::Elem], k: &K) -> PolyResult<(K::Elem, Vec<Factor<K::Elem>>)> {
    let (content, part) = dup_sqf_norm_content(f, k);
    if dup_degree(&part) <= 0 {
        return Ok((content, Vec::new()));
    }
    let characteristic: Int = k.characteristic();
    let factors: Vec<Factor<K::Elem>> = if characteristic.is_zero() {
        yun(&part, k)
    } else {
        // a characteristic beyond the machine words is above every degree:
        // the p-th roots are then never taken
        let p: usize = usize::try_from(&characteristic).unwrap_or(usize::MAX);
        sqf_list_positive_characteristic(&part, k, p)?
    };
    if k.is_field() {
        return Ok((content, factors));
    }
    // the factors are canonical, so that a unit of the primitive part (-1 or
    // I in ZZ_I, a rational number in QQ[y]) goes into the content
    let factors: Vec<Factor<K::Elem>> = factors.into_iter().map(|(g, i)| (canonical(&g, k), i)).collect();
    let mut leading: K::Elem = k.one();
    for (g, i) in &factors {
        leading = k.mul(&leading, &k.pow(&g[0], *i as u64));
    }
    let unit: K::Elem = k.exquo(&part[0], &leading)?;
    Ok((k.mul(&content, &unit), factors))
}

fn yun<K: Domain>(f: &[K::Elem], k: &K) -> Vec<Factor<K::Elem>> {
    let derivative: Vec<K::Elem> = dup_diff(f, 1, k);
    let g: Vec<K::Elem> = dup_gcd(f, &derivative, k);
    if dup_degree(&g) <= 0 {
        return vec![(f.to_vec(), 1)];
    }
    let mut w: Vec<K::Elem> = exquo(f, &g, k);
    let mut y: Vec<K::Elem> = exquo(&derivative, &g, k);
    let mut factors: Vec<Factor<K::Elem>> = Vec::new();
    let mut i: usize = 1;
    while dup_degree(&w) > 0 {
        let z: Vec<K::Elem> = dup_sub(&y, &dup_diff(&w, 1, k), k);
        let h: Vec<K::Elem> = dup_gcd(&w, &z, k);
        if dup_degree(&h) > 0 {
            w = exquo(&w, &h, k);
            y = exquo(&z, &h, k);
            factors.push((h, i));
        } else {
            y = z;
        }
        i += 1;
    }
    factors
}

/// Whether `f` (primitive, or monic over a field) is a unit times a `p`-th
/// power.
fn has_pth_root<K: Domain>(f: &[K::Elem], p: usize, k: &K) -> PolyResult<bool> {
    let n: usize = f.len() - 1;
    if f.iter().enumerate().any(|(i, c)| !k.is_zero(c) && (n - i) % p != 0) {
        return Ok(false);
    }
    for c in f {
        if k.derivations(c)?.iter().any(|d| !k.is_zero(d)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `g` with `g(x)**p = f(x)`: the coefficients of the powers of `x**p`
/// replaced by their `p`-th roots.
fn pth_root<K: Domain>(f: &[K::Elem], p: usize, k: &K) -> PolyResult<Vec<K::Elem>> {
    f.iter().step_by(p).map(|c| k.pth_root(c)).collect()
}

/// The product of the irreducible factors of the square-free `f`
/// (primitive, or monic over a field) whose coefficients are `p`-th powers
/// up to a common factor: a factor `q` divides `D(f)`, `D` a derivation of
/// the coefficients, exactly when it divides `D(q)`, of lower degree in the
/// variables of the coefficients: when `D(q) = 0`.
fn pth_power_part<K: Domain>(f: &[K::Elem], k: &K) -> PolyResult<Vec<K::Elem>> {
    let mut result: Vec<K::Elem> = f.to_vec();
    let columns: Vec<Vec<K::Elem>> = f.iter().map(|c| k.derivations(c)).collect::<PolyResult<_>>()?;
    for j in 0..k.derivations(&k.one())?.len() {
        let derived: Vec<K::Elem> = columns.iter().map(|column| column[j].clone()).collect();
        let image: Vec<K::Elem> = dup_strip(&derived, k);
        if !image.is_empty() {
            result = dup_gcd(&result, &image, k);
        }
    }
    Ok(result)
}

/// The factors found so far, by multiplicity (the inner function `record`).
fn record<K: Domain>(found: &mut BTreeMap<usize, Vec<K::Elem>>, h: Vec<K::Elem>, i: usize, k: &K) {
    if dup_degree(&h) > 0 {
        let product: Vec<K::Elem> = match found.get(&i) {
            Some(known) => dup_mul(known, &h, k),
            None => h,
        };
        found.insert(i, product);
    }
}

/// The square-free decomposition in the characteristic `p`, of a primitive
/// `f` (monic over a field). An irreducible factor `h` with `h' = 0` exists
/// when `K` is not perfect (`x**3 + y` over `GF(3)(y)`): it is found through
/// `f = g(x**p)`, where a factor `q` of `g` gives an irreducible `q(x**p)`,
/// or a `p`-th power when the coefficients of `q` are `p`-th powers.
fn sqf_list_positive_characteristic<K: Domain>(f: &[K::Elem], k: &K, p: usize) -> PolyResult<Vec<Factor<K::Elem>>> {
    let f: Vec<K::Elem> = canonical(f, k);
    if dup_degree(&f) <= 0 {
        return Ok(Vec::new());
    }
    let derivative: Vec<K::Elem> = dup_diff(&f, 1, k);
    let mut found: BTreeMap<usize, Vec<K::Elem>> = BTreeMap::new();
    let mut g: Vec<K::Elem>;
    if derivative.is_empty() {
        g = f;
    } else {
        g = dup_gcd(&f, &derivative, k);
        let mut w: Vec<K::Elem> = exquo(&f, &g, k);
        // w is the product of the separable factors with multiplicity prime
        // to p, each once
        let mut i: usize = 1;
        while dup_degree(&w) > 0 {
            let g_w: Vec<K::Elem> = dup_gcd(&g, &w, k);
            record(&mut found, exquo(&w, &g_w, k), i, k);
            g = exquo(&g, &g_w, k);
            w = g_w;
            i += 1;
        }
        g = canonical(&g, k);
    }
    if dup_degree(&g) > 0 {
        // what remains is a polynomial in x**p
        if has_pth_root(&g, p, k)? {
            for (h, j) in sqf_list_positive_characteristic(&pth_root(&g, p, k)?, k, p)? {
                record(&mut found, h, j * p, k);
            }
        } else {
            let deflated: Vec<K::Elem> = g.iter().step_by(p).cloned().collect();
            for (h, j) in sqf_list_positive_characteristic(&deflated, k, p)? {
                let powers: Vec<K::Elem> = canonical(&pth_power_part(&h, k)?, k);
                record(&mut found, inflate(&exquo(&h, &powers, k), p, k), j, k);
                if dup_degree(&powers) > 0 {
                    let root: Vec<K::Elem> = pth_root(&inflate(&powers, p, k), p, k)?;
                    record(&mut found, canonical(&root, k), j * p, k);
                }
            }
        }
    }
    Ok(found.into_iter().map(|(i, h)| (canonical(&h, k), i)).collect())
}

/// `f(x**p)`.
fn inflate<K: Domain>(f: &[K::Elem], p: usize, k: &K) -> Vec<K::Elem> {
    let mut result: Vec<K::Elem> = Vec::new();
    for (i, c) in f.iter().enumerate() {
        if i > 0 {
            result.extend((1..p).map(|_| k.zero()));
        }
        result.push(c.clone());
    }
    result
}

/// The product of the square-free factors (primitive over a ring, monic
/// over a field).
pub fn dup_sqf_part<K: Domain>(f: &[K::Elem], k: &K) -> Vec<K::Elem> {
    try_dup_sqf_part(f, k).unwrap_or_else(|error| refused(&error))
}

/// [`dup_sqf_part`] with the errors of the domain.
pub fn try_dup_sqf_part<K: Domain>(f: &[K::Elem], k: &K) -> PolyResult<Vec<K::Elem>> {
    if f.is_empty() {
        return Ok(Vec::new());
    }
    let (_, factors) = try_dup_sqf_list(f, k)?;
    let mut result: Vec<K::Elem> = vec![k.one()];
    for (g, _) in &factors {
        result = dup_mul(&result, g, k);
    }
    if k.is_field() {
        return Ok(dup_monic_field(&result, k));
    }
    let (_, part) = dup_primitive(&result, k);
    Ok(if !k.is_ordered() || !k.is_negative(&part[0]) {
        part
    } else {
        dup_mul_ground(&part, &k.neg(&k.one()), k)
    })
}

/// Whether `f` is square-free (the zero polynomial is not).
pub fn dup_sqf_p<K: Domain>(f: &[K::Elem], k: &K) -> bool {
    try_dup_sqf_p(f, k).unwrap_or_else(|error| refused(&error))
}

/// [`dup_sqf_p`] with the errors of the domain.
pub fn try_dup_sqf_p<K: Domain>(f: &[K::Elem], k: &K) -> PolyResult<bool> {
    if f.is_empty() {
        return Ok(false);
    }
    if dup_degree(f) <= 0 {
        return Ok(true);
    }
    if dup_degree(&dup_gcd(f, &dup_diff(f, 1, k), k)) <= 0 {
        return Ok(true);
    }
    if k.characteristic().is_zero() || k.derivations(&k.one())?.is_empty() {
        return Ok(false);
    }
    // over a field which is not perfect f' vanishes for the irreducible
    // x**p - y too
    Ok(try_dup_sqf_list(f, k)?.1.iter().all(|(_, i)| *i == 1))
}

#[cfg(test)]
mod tests {
    use super::super::densebasic::testing::zz;
    use super::*;
    #[allow(unused_imports)]
    use crate::numbers::*;
    use crate::polys::domains::{
        FractionField, GaloisField, GaussianInteger, GaussianIntegerRing, PolynomialRing, QuotientField,
        SparseFractionField, SparsePolynomialRing, GF, ZZ,
    };

    #[test]
    fn doctests() {
        assert_eq!(
            dup_sqf_list(&zz(&[1, -4, 6, -4, 1]), &ZZ),
            (Int::from(1), vec![(zz(&[1, -1]), 4)])
        );
        assert_eq!(
            dup_sqf_list(&zz(&[2, 0, -4, 0, 2]), &ZZ),
            (Int::from(2), vec![(zz(&[1, 0, -1]), 2)])
        );
        assert_eq!(dup_sqf_part(&zz(&[1, -4, 6, -4, 1]), &ZZ), zz(&[1, -1]));
        assert!(dup_sqf_p(&zz(&[1, 0, -1]), &ZZ));
        assert!(!dup_sqf_p(&zz(&[1, 0, 0]), &ZZ));
        assert_eq!(
            dup_sqf_list(&[1, 0, 0, 0, 0, 0, 1], &GF(3).unwrap()),
            (1, vec![(vec![1, 0, 1], 3)])
        );
    }

    /// `content * prod g**i`.
    fn product<K: Domain>(content: &K::Elem, factors: &[Factor<K::Elem>], k: &K) -> Vec<K::Elem> {
        let mut result: Vec<K::Elem> = vec![content.clone()];
        for (g, i) in factors {
            for _ in 0..*i {
                result = dup_mul(&result, g, k);
            }
        }
        result
    }

    #[test]
    fn units_go_into_the_content() {
        // -(x + 1)**2 over ZZ_I gave (1, [(x + 1, 2)])
        let gaussian = |n: i64| GaussianIntegerRing.from_int(n);
        for unit in [gaussian(1), gaussian(-1), GaussianInteger::new(int(0), int(1))] {
            let f = dup_mul(
                std::slice::from_ref(&unit),
                &[gaussian(1), gaussian(2), gaussian(1)],
                &GaussianIntegerRing,
            );
            let (content, factors) = dup_sqf_list(&f, &GaussianIntegerRing);
            assert_eq!(content, unit);
            assert_eq!(factors, vec![(vec![gaussian(1), gaussian(1)], 2)]);
        }
    }

    #[test]
    fn imperfect_domains() {
        // x**3 + y was (x + y)**3 over GF(3)[y] and GF(3)(y)
        let ring = PolynomialRing::new(GF(3).unwrap(), "y");
        let f: Vec<Vec<u64>> = vec![vec![1], vec![], vec![], vec![1, 0]];
        assert_eq!(dup_sqf_list(&f, &ring), (vec![1], vec![(f.clone(), 1)]));
        assert_eq!(dup_sqf_part(&f, &ring), f);
        assert!(dup_sqf_p(&f, &ring));
        let field = FractionField::new(ring.clone());
        let big_f: Vec<_> = f
            .iter()
            .map(|c| field.new_element(c.clone(), vec![1]).unwrap())
            .collect();
        assert_eq!(dup_sqf_list(&big_f, &field), (field.one(), vec![(big_f.clone(), 1)]));
        let cube = product(&field.one(), &[(big_f.clone(), 3)], &field);
        assert_eq!(dup_sqf_list(&cube, &field), (field.one(), vec![(big_f, 3)]));
        // inseparable and separable factors together
        let line: Vec<Vec<u64>> = vec![vec![1], vec![1, 0]];
        let expected = vec![(vec![vec![1], vec![1]], 1), (f, 2), (line, 3)];
        let h = product(&vec![1], &expected, &ring);
        assert_eq!(dup_sqf_list(&h, &ring), (vec![1], expected));
        assert!(!dup_sqf_p(&h, &ring));
    }

    #[test]
    fn nested_and_quotient_domains() {
        // the square root of the generator of GF(4) is its square
        let k4 = PolynomialRing::new(GaloisField::new(2, 2, None).unwrap(), "y");
        let h = vec![vec![vec![1]], vec![], vec![vec![1], vec![], vec![1, 0]]];
        let (content, factors) = dup_sqf_list(&h, &k4);
        assert_eq!(factors.iter().map(|(_, i)| *i).collect::<Vec<_>>(), vec![2]);
        assert_eq!(product(&content, &factors, &k4), h);
        // x**3 + a = (x + a**3)**3 over GF(3)[t]/(t**2 + 1)
        let q = QuotientField::new(GF(3).unwrap(), vec![1, 0, 1]).unwrap();
        let f = vec![vec![1], vec![], vec![], vec![1, 0]];
        let (content, factors) = dup_sqf_list(&f, &q);
        assert_eq!(factors.iter().map(|(_, i)| *i).collect::<Vec<_>>(), vec![3]);
        assert_eq!(product(&content, &factors, &q), f);
        // over GF(2)(y, z)
        let s = SparsePolynomialRing::new(GF(2).unwrap(), vec!["y".to_string(), "z".to_string()]);
        let field = SparseFractionField::new(s);
        let ratio = field.exquo(&field.gens()[0], &field.gens()[1]).unwrap();
        let f = vec![field.one(), field.zero(), ratio.clone()];
        assert_eq!(dup_sqf_list(&f, &field), (field.one(), vec![(f.clone(), 1)]));
        let line = vec![field.one(), ratio];
        let square = dup_mul(&line, &line, &field);
        assert_eq!(dup_sqf_list(&square, &field), (field.one(), vec![(line, 2)]));
    }
}
