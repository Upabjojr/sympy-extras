//! Port of `sympy_extras/integrals/risch/primitive_fractions.py`.
//!
//! Rational functions of a primitive monomial over an algebraic function field: the
//! integrands of [`super::algebraic_primitive`] with a logarithm, an arc-tangent or an
//! inverse trigonometric or hyperbolic function in a denominator with constant
//! coefficients (`sqrt(x**3 + 1)/log(x)`, `1/(sqrt(x**4 + 1)*(atan(x)**2 + 1))`).
//!
//! Let `E` be the field of the radicals of the integrand (an algebraic function field over
//! `\mathbb{Q}`, regular), `\theta_1, \ldots, \theta_n` the functions of `Tower` (primitive
//! monomials over `E`, algebraically independent, `D\theta_j = \eta_j \in E`) and `K =
//! E(\theta_j, j \ne k)`. The integrand is `f = N/V` with `N \in E[\theta_1, \ldots,
//! \theta_n]` and `V \in \mathbb{Q}[\theta_k]`, a polynomial with rational coefficients in
//! one of the functions, `\theta = \theta_k` (the others in the numerator only). This is
//! Bronstein's algorithm for a primitive monomial `\theta` over `K` \[Bronstein\] (chapter
//! 5), in which the polynomials with constant coefficients are the easy case: a squarefree
//! `W \in \mathbb{Q}[\theta]` is normal (`DW = \eta W'(\theta)` and `\gcd(W, W') = 1` over
//! `\mathbb{Q}`), the Bezout identities are over `\mathbb{Q}`, and every division is by `W`
//! or by `\eta`.
//!
//! 1. *Polynomial part and partial fractions* over the squarefree factorisation `V = c
//!    \prod_i V_i^i` in `\mathbb{Q}[\theta]`: `N/V = P + \sum_i A_i/V_i^i`, linear in the
//!    coefficients of `N`.
//! 2. *Hermite reduction* \[Bronstein\] (section 5.3), for `A/W^m`, `m \ge 2`: with `sW +
//!    tW' = 1` over `\mathbb{Q}`, `T' = A t \bmod W`, `T = T'/\eta` and `S = (A - T' W')/W`
//!    (an exact division: `A - T'W' \equiv A (1 - tW') \equiv 0`), `A = SW + T\,DW` and
//!    `A/W^m = D\left(\frac{-T}{(m - 1)W^{m - 1}}\right) + \frac{S + DT/(m - 1)}{W^{m - 1}}`.
//! 3. *Residue criterion* \[Bronstein\] (theorem 5.6.1, the primitive case of
//!    \[Rothstein\], \[Trager76\]): the simple part `h = R/W` (`W` squarefree, `\deg R < \deg
//!    W`) has the residues `R(c)/(\eta W'(c))` at the roots `c` of `W`; if one of them is not
//!    a constant, `h + p` has no elementary integral for any `p \in K[\theta]`, and neither
//!    has `f`. They are all constants exactly when `R/\eta` has constant coefficients
//!    (Lagrange's interpolation through the roots, `\deg R < \deg W`), which the coordinates
//!    of the coefficients of `R` and of `\eta` in a basis of `E` over `\mathbb{Q}(x)` decide
//!    (linear algebra over `\mathbb{Q}`). Then `h = \eta C(\theta)/W(\theta)` with `C \in
//!    \mathbb{Q}[\theta]` and `\int h = \int C(u)/W(u)\,du` at `u = \theta`: logarithms and
//!    arc-tangents of polynomials in `\theta` (`rationaltools.ratint`).
//! 4. *The polynomial part* `P \in E[\theta_1, \ldots, \theta_n]` goes to the polynomial
//!    reduction of [`super::algebraic_primitive`]: `\int f` is elementary exactly when `\int
//!    P` is.
//!
//! The derivative of `sqrt(x**3 + 1)/log(x)` is integrated back, `sqrt(x**3 + 1)/log(x)`
//! itself has no elementary integral.
//!
//! What is not done: denominators with coefficients which are not rational numbers (`1/(x +
//! log(x))` over an algebraic base: the gcds in `E[\theta]` and the normal and special
//! parts), and two functions in denominators (refused by [`super::algebraic_primitive`]).
//!
//! # References
//!
//! - \[Bronstein\] M. Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd
//!   edition, Springer, 2005: section 5.3 (Hermite reduction), section 5.6 (the residue
//!   criterion, theorem 5.6.1), section 5.8 (the primitive case); the base field is any
//!   differential field of characteristic zero, here an algebraic function field.
//! - \[Rothstein\] M. Rothstein, *Aspects of symbolic integration and simplification of
//!   exponential and primitive functions*, PhD thesis, University of Wisconsin, 1976.
//! - \[Trager76\] B. M. Trager, *Algebraic factoring and rational function integration*,
//!   SYMSAC 1976.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeMap;

use super::algebraic_primitive::{
    coordinates, dense_theta as theta, equations, irrational_constants, product, refused, scaled, shifted, solve,
    split, sum, Coordinates, Dense, Exponents, Polynomial, Tower,
};
use super::risch::{add, int, mul, pw, ratint_pair, small_rational, xrep};
use crate::core::basic::Basic;
use crate::error::PolyResult;
use crate::numbers::Rat;
use crate::polys::densearith::{dup_mul, dup_quo};
use crate::polys::densetools::dup_diff;
use crate::polys::domains::rationalfield::QQ;
use crate::polys::euclidtools::dup_gcdex;
use crate::polys::sqfreetools::try_dup_sqf_list;

type R = PolyResult<Basic>;

/// `_strip`.
fn strip(p: &[Rat]) -> Dense {
    p.iter().skip_while(|c| c.is_zero()).cloned().collect()
}

fn number(q: Rat) -> Basic {
    Basic::from_rational(q)
}

/// `_times`.
fn times(p: &Polynomial, q: &[Rat], k: usize, n: usize) -> PolyResult<Polynomial> {
    product(p, &theta(q, k, n))
}

/// `(q, r)` with `p == q*w(theta_k) + r` and `r` of degree below that of `w` in `theta_k`:
/// the long division, coefficient by coefficient (the coefficients of `p` in `theta_k` are
/// polynomials in the other functions) (`_divmod`).
fn div_rem(p: &Polynomial, w: &[Rat], k: usize) -> PolyResult<(Polynomial, Polynomial)> {
    let mut parts: BTreeMap<i64, Polynomial> = split(p, k);
    let degree: i64 = w.len() as i64 - 1;
    let inverse: Rat = Rat::ONE / &w[0];
    let mut quotient: Polynomial = Polynomial::new();
    while let Some(top) = parts.keys().next_back().copied().filter(|top| *top >= degree) {
        crate::timeout::check()?;
        let c: Polynomial = parts.remove(&top).unwrap_or_default();
        let factor: Polynomial = scaled(&c, &number(inverse.clone()))?;
        quotient = sum(&quotient, &shifted(&factor, k, top - degree))?;
        for (i, a) in w.iter().enumerate().skip(1) {
            if a.is_zero() {
                continue;
            }
            let e: i64 = top - i as i64;
            let old: Polynomial = parts.remove(&e).unwrap_or_default();
            let merged: Polynomial = sum(&old, &scaled(&factor, &number(-a.clone()))?)?;
            if !merged.is_empty() {
                parts.insert(e, merged);
            }
        }
    }
    let mut remainder: Polynomial = Polynomial::new();
    for (e, c) in &parts {
        remainder = sum(&remainder, &shifted(c, k, *e))?;
    }
    Ok((quotient, remainder))
}

/// `Dp`: the derivatives of the coefficients and `D theta_j == eta_j` (`_derivative`).
fn derivative(p: &Polynomial, tower: &Tower) -> PolyResult<Polynomial> {
    let mut result: Polynomial = Polynomial::new();
    for (m, c) in p {
        let dc: Basic = crate::core::function::diff(c, &[(tower.x.clone(), 1)])?;
        if dc != Basic::zero() {
            result = sum(&result, &Polynomial::from([(m.clone(), dc)]))?;
        }
        for (j, e) in m.iter().enumerate() {
            if *e != 0 {
                let mut lowered: Exponents = m.clone();
                lowered[j] -= 1;
                let image: Basic = mul(&[int(*e), c.clone(), tower.etas[j].clone()])?;
                result = sum(&result, &Polynomial::from([(lowered, image)]))?;
            }
        }
    }
    Ok(result)
}

/// `w**i`.
fn dense_power(w: &[Rat], i: usize) -> Dense {
    let mut power: Dense = vec![Rat::ONE];
    for _ in 0..i {
        power = dup_mul(&power, w, &QQ);
    }
    power
}

/// `p/prod(w**i)` (the `w` coprime, `p` of a lower degree in `theta_k`) as `sum(A/w**i)`: by
/// the Bezout identities `s*U + t*W == 1` of `W == w**i` and `U` the product of the others
/// (`_partial_fractions`).
fn partial_fractions(
    p: &Polynomial,
    factors: &[(Dense, usize)],
    k: usize,
    n: usize,
) -> PolyResult<Vec<(Polynomial, Dense, usize)>> {
    let mut pieces: Vec<(Polynomial, Dense, usize)> = Vec::new();
    let mut rest: Polynomial = p.clone();
    let mut others: Dense = vec![Rat::ONE];
    for (w, i) in factors {
        others = dup_mul(&others, &dense_power(w, *i), &QQ);
    }
    for (index, (w, i)) in factors.iter().enumerate() {
        if index == factors.len() - 1 {
            pieces.push((rest, w.clone(), *i));
            break;
        }
        let whole: Dense = dense_power(w, *i);
        let u: Dense = dup_quo(&others, &whole, &QQ)?;
        // rest/(U*W) == rest*t/W + rest*s/U with s*U + t*W == 1
        let (s, t, h) = dup_gcdex(&u, &whole, &QQ)?;
        if h != [Rat::ONE] {
            return Err(refused("the factors of the denominator are not coprime".to_string()));
        }
        let a: Polynomial = div_rem(&times(&rest, &s, k, n)?, &whole, k)?.1;
        let b: Polynomial = div_rem(&times(&rest, &t, k, n)?, &u, k)?.1;
        pieces.push((a, w.clone(), *i));
        rest = b;
        others = u;
    }
    Ok(pieces)
}

/// The rational `q` with `c == q*eta`, or `None` when there is none (`c` and `eta` in `E`,
/// whose constants are the rationals) (`_constant_multiple`).
fn constant_multiple(c: &Basic, eta: &Basic, tower: &Tower) -> PolyResult<Option<Rat>> {
    if *c == Basic::zero() {
        return Ok(Some(Rat::ZERO));
    }
    if !irrational_constants(c).is_empty() || !irrational_constants(eta).is_empty() {
        // (a residue sqrt(2) would be a constant which the linear algebra
        // over the rationals misses)
        return Err(refused(format!(
            "irrational constants in the residue {}/{}",
            c, eta
        )));
    }
    let found: Vec<Coordinates> = coordinates(&[c.clone(), eta.clone()], &tower.x)?;
    let (rows, rhs) = equations(&found[0], &found[1..])?;
    Ok(solve(&rows, &rhs, 1).0.map(|solution| solution[0].clone()))
}

/// `q(node)` for a polynomial over the rationals.
fn dense_at(q: &[Rat], node: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in q.iter().enumerate() {
        if !c.is_zero() {
            let power: Basic = pw(node, &int((q.len() - 1 - i) as i64))?;
            terms.push(mul(&[number(c.clone()), power])?);
        }
    }
    add(&terms)
}

/// The coefficients of `C` with `r == eta*C(theta_k)`, `None` when they are not all
/// constants.
fn constant_residues(r: &Polynomial, w: &[Rat], k: usize, n: usize, tower: &Tower) -> PolyResult<Option<Dense>> {
    let size: usize = w.len() - 1;
    let mut coefficients: Dense = vec![Rat::ZERO; size];
    let ground: Exponents = vec![0; n];
    for (e, c) in split(r, k) {
        let Some(value) = c.get(&ground).filter(|_| c.len() == 1) else {
            // a coefficient with the other functions: not a constant
            return Ok(None);
        };
        let Some(q) = constant_multiple(value, &tower.etas[k], tower)? else {
            return Ok(None);
        };
        coefficients[size - 1 - e as usize] = q;
    }
    Ok(Some(coefficients))
}

/// `(A, h)` with `numerator/denominator(theta_k) == A' + h`, `A` elementary and `h` zero or
/// proved to have no elementary integral (see the module documentation), with the user's
/// functions; refused when it is not decided (`integrate_fraction`).
pub(super) fn integrate_fraction(
    tower: &Tower,
    k: usize,
    numerator: &Polynomial,
    denominator: &[Rat],
) -> PolyResult<(Basic, Basic)> {
    let n: usize = tower.nodes.len();
    let eta: &Basic = &tower.etas[k];
    let node: &Basic = &tower.nodes[k];
    let denominator: Dense = strip(denominator);
    let (mut polynomial, proper) = div_rem(numerator, &denominator, k)?;
    let (content, factors) = try_dup_sqf_list(&denominator, &QQ)?;
    if factors.is_empty() {
        return Err(refused("a constant denominator".to_string()));
    }
    let proper: Polynomial = scaled(&proper, &number(Rat::ONE / &content))?;
    let mut hermite: Vec<Basic> = Vec::new();
    let mut simple: Vec<(Polynomial, Dense)> = Vec::new();
    let pieces: Vec<(Polynomial, Dense, usize)> = if proper.is_empty() {
        Vec::new()
    } else {
        partial_fractions(&proper, &factors, k, n)?
    };
    for (mut a, w, multiplicity) in pieces {
        let dw: Dense = dup_diff(&w, 1, &QQ);
        let (_, t, h) = dup_gcdex(&w, &dw, &QQ)?;
        if h != [Rat::ONE] {
            return Err(refused(format!(
                "a factor {} of the denominator is not squarefree",
                dense_at(&w, node)?
            )));
        }
        let big_w: Basic = dense_at(&w, node)?;
        for m in (2..=multiplicity as i64).rev() {
            crate::timeout::check()?;
            let tp: Polynomial = div_rem(&times(&a, &t, k, n)?, &w, k)?.1;
            let left: Polynomial = sum(&a, &scaled(&times(&tp, &dw, k, n)?, &int(-1))?)?;
            let (s, zero) = div_rem(&left, &w, k)?;
            if !zero.is_empty() {
                return Err(refused("the Hermite reduction left a remainder".to_string()));
            }
            let big_t: Polynomial = scaled(&tp, &pw(eta, &int(-1))?)?;
            hermite.push(mul(&[
                small_rational(-1, m - 1),
                tower.expr(&big_t)?,
                pw(&big_w, &int(1 - m))?,
            ])?);
            a = sum(&s, &scaled(&derivative(&big_t, tower)?, &small_rational(1, m - 1))?)?;
        }
        let (q, r) = div_rem(&a, &w, k)?;
        polynomial = sum(&polynomial, &q)?;
        if !r.is_empty() {
            simple.push((r, w));
        }
    }
    let mut logarithmic: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    let u: Basic = crate::core::symbol::Dummy::new("u", &[]).0;
    for (r, w) in &simple {
        let Some(coefficients) = constant_residues(r, w, k, n, tower)? else {
            // a residue R(c)/(eta*W'(c)) is not a constant [Bronstein, 5.6.1]
            rest.push(mul(&[tower.expr(r)?, pw(&dense_at(w, node)?, &int(-1))?])?);
            continue;
        };
        let integral: Basic = ratint_pair(&dense_at(&coefficients, &u)?, &dense_at(w, &u)?, &u)?;
        logarithmic.push(xrep(&integral, &[(u.clone(), node.clone())])?);
    }
    let (q_poly, h_poly) = if polynomial.is_empty() {
        (Polynomial::new(), Polynomial::new())
    } else {
        tower.integrate(n, &polynomial, &[])?
    };
    let mut answer: Vec<Basic> = hermite;
    answer.extend(logarithmic);
    answer.push(tower.expr(&q_poly)?);
    rest.push(tower.expr(&h_poly)?);
    Ok((add(&answer)?, add(&rest)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn q(v: &[i64]) -> Dense {
        v.iter().map(|n| rat(*n, 1)).collect()
    }

    #[test]
    fn divisions_and_partial_fractions() {
        // theta**3 + 2 == (theta - 1)*(theta**2 + theta + 1) + 3
        let p: Polynomial = theta(&q(&[1, 0, 0, 2]), 0, 1);
        let (quotient, remainder) = div_rem(&p, &q(&[1, -1]), 0).unwrap();
        assert_eq!(quotient, theta(&q(&[1, 1, 1]), 0, 1));
        assert_eq!(remainder, theta(&q(&[3]), 0, 1));
        // 1/(theta*(theta + 1)**2) == 1/theta - (theta + 2)/(theta + 1)**2
        let factors: Vec<(Dense, usize)> = vec![(q(&[1, 0]), 1), (q(&[1, 1]), 2)];
        let pieces = partial_fractions(&theta(&q(&[1]), 0, 1), &factors, 0, 1).unwrap();
        assert_eq!(pieces[0].0, theta(&q(&[1]), 0, 1));
        assert_eq!(pieces[1].0, theta(&q(&[-1, -2]), 0, 1));
        assert_eq!(strip(&q(&[0, 0, 2, 0])), q(&[2, 0]));
    }
}
