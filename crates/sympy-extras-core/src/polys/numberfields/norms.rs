//! Port of `sympy_extras/polys/numberfields/norms.py`: the norm of a
//! univariate polynomial over a number field by evaluation and
//! interpolation.
//!
//! Let `K = QQ(alpha)` of degree `k`, `m` the monic minimal polynomial of
//! `alpha` with the roots `alpha_1, ..., alpha_k`, and `f = sum_i
//! f_i(alpha) x**i` in `K[x]` of degree `n`. Its norm
//!
//! `N(f) = Res_alpha(m, f) = prod_j f^(j)(x)`,
//!
//! `f^(j)` the conjugate of `f` with `alpha_j` for `alpha`, has rational
//! coefficients and degree `k n` (its leading coefficient is the norm of
//! the leading coefficient of `f`). Its value at a rational `a` is the norm
//! of the element `f(a)` of `K`, the product of its conjugates (`m` monic:
//! the resultant does not depend on the degree of `f(a)` in `alpha`), so
//! that `N(f)` is the polynomial interpolating these norms at `k n + 1`
//! points: Newton's divided differences over the rationals, exactly. It
//! replaces the resultant of two polynomials in `alpha` over `QQ[x]` by `k
//! n + 1` resultants over `QQ` (Collins's evaluation method for resultants,
//! the points being rational instead of residues modulo primes).
//!
//! References
//! ==========
//!
//! 1. G. E. Collins, *The calculation of multivariate polynomial
//!    resultants*, J. ACM 18 (1971), 515-532 (evaluation and
//!    interpolation).

use crate::numbers::*;
use crate::polys::domains::{AlgebraicElement, AlgebraicField, Domain};

/// `0, 1, -1, 2, -2, ...`: the first `count` of them (`_points`).
fn points(count: usize) -> Vec<i64> {
    (0..count as i64)
        .map(|j| if j % 2 == 1 { (j + 1) / 2 } else { -(j / 2) })
        .collect()
}

/// `f(a)` by Horner's rule (`_value`).
fn value(f: &[AlgebraicElement], a: i64, k: &AlgebraicField) -> AlgebraicElement {
    let scalar: AlgebraicElement = k.from_int(a);
    let mut total: AlgebraicElement = Vec::new();
    for c in f {
        total = if total.is_empty() {
            c.clone()
        } else {
            k.add(&k.mul(&total, &scalar), c)
        };
    }
    total
}

/// The norm of `f` (a dense polynomial over `k`, highest degree first) as a
/// dense polynomial over the rationals, by the norms of its values at
/// `deg(N) + 1` integers and Newton's interpolation.
pub fn dup_norm(f: &[AlgebraicElement], k: &AlgebraicField) -> Vec<Rat> {
    if f.is_empty() {
        return Vec::new();
    }
    let degree: usize = k.degree * (f.len() - 1);
    let points: Vec<i64> = points(degree + 1);
    let mut values: Vec<Rat> = Vec::with_capacity(degree + 1);
    for a in &points {
        crate::timeout::check_infallible();
        values.push(k.norm(&value(f, *a, k)));
    }
    // Newton's divided differences: values[j] becomes f[a_0, ..., a_j]
    for level in 1..=degree {
        crate::timeout::check_infallible();
        for j in (level..=degree).rev() {
            let difference: Rat = &values[j] - &values[j - 1];
            values[j] = difference / Rat::from(points[j] - points[j - level]);
        }
    }
    // the Newton form to the monomials, from the innermost term
    let mut result: Vec<Rat> = vec![values[degree].clone()];
    for j in (0..degree).rev() {
        // result * (x - a_j) + values[j]
        let a: Rat = Rat::from(points[j]);
        let mut shifted: Vec<Rat> = result.clone();
        shifted.push(Rat::ZERO);
        for i in 1..shifted.len() {
            shifted[i] -= &a * &result[i - 1];
        }
        let last: usize = shifted.len() - 1;
        shifted[last] += &values[j];
        result = shifted;
    }
    let zeros: usize = result.iter().take_while(|c| c.is_zero()).count();
    result.drain(..zeros);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::basic::Basic;

    #[test]
    fn doctests() {
        let k = AlgebraicField::new(vec![rat(1, 1), rat(0, 1), rat(-2, 1)], Basic::one()).unwrap();
        // (x + sqrt(2)) (x - sqrt(2))
        assert_eq!(
            dup_norm(&[k.one(), k.alpha()], &k),
            vec![rat(1, 1), rat(0, 1), rat(-2, 1)]
        );
        assert_eq!(dup_norm(&[k.alpha()], &k), vec![rat(-2, 1)]);
        assert!(dup_norm(&[], &k).is_empty());
        assert_eq!(points(5), vec![0, 1, -1, 2, -2]);
    }
}
