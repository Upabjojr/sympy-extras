//! Port of `sympy_extras/polys/partfrac.py`: [`apart`], the partial
//! fraction decomposition of a univariate rational function by
//! undetermined coefficients over the factors of the denominator.
//! Coefficients which are algebraic numbers (`I`, `sqrt(2)`), and the option
//! `extension` of [`apart_ext`], take the decomposition over the number
//! field they generate (`numberfieldpolys::ext_apart`).
//!
//! With `full` the denominator is not factored: Bronstein's full partial
//! fraction decomposition ([`full_decomposition`], M. Bronstein, B. Salvy,
//! ISSAC '93) writes the terms of each square-free factor of the denominator
//! as sums over its roots (`RootSum`), over `QQ`, the rational functions of
//! the parameters or a number field.
//!
//! With parameters and algebraic numbers together `K` is `QQ(a, b,
//! ...)(theta)`, `theta` a primitive element of the algebraic numbers, written
//! as the quotient of the polynomials in `theta` over the rational functions
//! by its minimal polynomial over `QQ` (which stays irreducible over them);
//! its elements are fraction-free, polynomials in the parameters over one
//! common denominator, and its inverses, and the inverses modulo the factors
//! of the denominator, are found by Bareiss's fraction-free elimination
//! (E. H. Bareiss, Sylvester's identity and multistep integer-preserving
//! Gaussian elimination, Mathematics of Computation 22 (1968), 565-578)
//! ([`TowerField`]). The denominator is first factored over the number field
//! in `x` and the parameters together, so that there is one sum for each
//! irreducible factor and the common factors of the fraction are cancelled by
//! exact divisions (the gcds of the Euclidean algorithm swell over the
//! rational functions).
//!
//! The decomposition without `full` over that field (when the linear system of
//! the undetermined numerators is not solved, or the algebraic numbers are in
//! the numerator only) takes the numerator of each power of an irreducible
//! factor by its inverse modulo that power.
//!
//! One transcendental number or function in the coefficients (`pi`, `E`,
//! `log(2)`, `exp(a)` with its powers `exp(2*a)`) is, with `full`, a parameter
//! of its own (it is transcendental over the rational functions of the
//! others). So are several of them, when they are algebraically independent by
//! Schanuel's conjecture (`settings.assume_schanuel`, on by default): `pi`, `E`
//! and one logarithm of a number, and one exponential of the parameters (two
//! logarithms of numbers are refused). Radicals of a parameter (`sqrt(a)`,
//! `a**(1/3)`, `a**(3/2)`) are powers of a new parameter `t` with `t**n = a`, `n`
//! the least common multiple of their indices, written back with the principal
//! root `a**(1/n)`: the decomposition is an identity in `t`, so it holds at
//! every value of `a` where it is defined.
//!
//! The decomposition is generic in the parameters; [`apart_cases`] gives the
//! isolated values where it is undefined cases of their own.
//!
//! Not ported yet (in the Python either): with `full`, two logarithms of
//! numbers, a radical of a parameter inside another function
//! (`exp(sqrt(a))`), the full decomposition in several variables or in a
//! variable which is no symbol; noncommutative factors.

// PORTED FROM SYMPY: sympy/polys/partfrac.py (apart, apart_undetermined_coeffs,
// apart_full_decomposition, apart_list_full_decomposition,
// assemble_partfrac_list) (SymPy 1.14), through sympy_extras; BSD 3-clause license, see
// sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type, clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::core::add::add;
use crate::core::basic::{Basic, Function, Head};
use crate::core::function::expand_default;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::error::{polys_error, value_error, PolyError, PolyResult, PolysErrorKind};
use crate::integrals::trager;
use crate::numbers::*;

use super::densearith::{dup_add, dup_div, dup_mul, dup_pow, dup_quo, dup_rem, dup_sub};
use super::densebasic::{dup_degree, dup_strip};
use super::densetools::{dup_diff, dup_monic};
use super::domains::{Domain, IntegerRing, RationalField, SparsePolynomialRing, QQ, ZZ};
use super::euclidtools::{dup_gcd, dup_invert};
use super::rings::{Monomial, PolyElement, Terms};
use super::sqfreetools::dup_sqf_list;

use super::polytools::{cancel, common_gens, extension_option, factor, Extension, Poly};

fn is_zero(e: &Basic) -> bool {
    e.is_number_class() && e.as_rational().is_some_and(|v| v.is_zero())
}

fn cancelled(e: &Basic) -> PolyResult<Basic> {
    cancel(e, &[])
}

/// The unique solution of a square linear system with rational function
/// entries (Gauss-Jordan elimination, every entry cancelled).
fn solve_linear(matrix: &[Vec<Basic>], rhs: &[Basic]) -> PolyResult<Vec<Basic>> {
    let n: usize = rhs.len();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for (row, r) in matrix.iter().zip(rhs) {
        let mut entries: Vec<Basic> = Vec::new();
        for v in row {
            entries.push(cancelled(v)?);
        }
        entries.push(cancelled(r)?);
        rows.push(entries);
    }
    for col in 0..n {
        let Some(pivot) = (col..n).find(|&i| !is_zero(&rows[i][col])) else {
            return Err(value_error(
                "singular system in the partial fraction decomposition".to_string(),
            ));
        };
        rows.swap(col, pivot);
        let inverse: Basic = pow(&rows[col][col], &Basic::negative_one())?;
        let mut scaled: Vec<Basic> = Vec::new();
        for v in &rows[col] {
            scaled.push(cancelled(&mul(&[v.clone(), inverse.clone()])?)?);
        }
        rows[col] = scaled;
        for i in 0..n {
            if i != col && !is_zero(&rows[i][col]) {
                let factor_i: Basic = rows[i][col].clone();
                let mut reduced: Vec<Basic> = Vec::new();
                for (v, w) in rows[i].iter().zip(&rows[col]) {
                    let term: Basic = mul(&[Basic::negative_one(), factor_i.clone(), w.clone()])?;
                    reduced.push(cancelled(&add(&[v.clone(), term])?)?);
                }
                rows[i] = reduced;
            }
        }
    }
    Ok(rows.into_iter().map(|row| row[n].clone()).collect())
}

/// `P/Q` as a sum of `h/f**i` over the factors `f` of `Q`
/// (`apart_undetermined_coeffs`).
fn undetermined_coefficients(p: &Poly, q: &Poly) -> PolyResult<Basic> {
    let x: Basic = q.gens[0].clone();
    let (_, factors) = q.factor_list()?;
    let mut blocks: Vec<(usize, Poly, Poly, usize)> = Vec::new();
    for (f, k) in factors {
        let n: usize = f.degree(0)?.max(0) as usize;
        let mut current: Poly = q.clone();
        for i in 1..=k {
            current = current.exquo(&f)?;
            blocks.push((n, current.clone(), f.clone(), i));
        }
    }
    let size: usize = blocks.iter().map(|b| b.0).sum();
    let mut columns: Vec<Vec<Basic>> = Vec::new();
    for (n, current, _, _) in &blocks {
        for j in 0..*n {
            let monomial: Poly = Poly::new(&pow(&x, &Basic::int((n - 1 - j) as i64))?, std::slice::from_ref(&x))?;
            let shifted: Poly = current.mul(&monomial)?;
            let mut column: Vec<Basic> = Vec::new();
            for k in 0..size {
                column.push(shifted.nth(&[k as u32])?);
            }
            columns.push(column);
        }
    }
    let matrix: Vec<Vec<Basic>> = (0..size)
        .map(|r| columns.iter().map(|c| c[r].clone()).collect())
        .collect();
    let mut rhs: Vec<Basic> = Vec::new();
    for k in 0..size {
        rhs.push(p.nth(&[k as u32])?);
    }
    let solution: Vec<Basic> = solve_linear(&matrix, &rhs)?;
    let mut result: Basic = Basic::zero();
    let mut position: usize = 0;
    for (n, _, f, i) in &blocks {
        let mut terms: Vec<Basic> = Vec::new();
        for j in 0..*n {
            terms.push(mul(&[
                solution[position + j].clone(),
                pow(&x, &Basic::int((n - 1 - j) as i64))?,
            ])?);
        }
        let h: Basic = add(&terms)?;
        position += n;
        let power: Basic = pow(&f.as_expr()?, &Basic::int(*i as i64))?;
        result = add(&[result, mul(&[h, pow(&power, &Basic::negative_one())?])?])?;
    }
    Ok(result)
}

/// The coefficients of a univariate polynomial over `QQ`, highest degree
/// first; `None` for others (`_dense_qq`).
fn dense_qq(p: &Poly) -> PolyResult<Option<Vec<Rat>>> {
    let mut found: Vec<Rat> = Vec::new();
    for c in p.all_coeffs()? {
        match c.as_rational() {
            Some(q) => found.push(q.clone()),
            None => return Ok(None),
        }
    }
    Ok(Some(dup_strip(&found, &QQ)))
}

/// The expression of an element of the field of the coefficients.
pub type ToExpr<'a, E> = &'a dyn Fn(&E) -> PolyResult<Basic>;
/// The expression of the term of a coefficient, a root and a multiplicity.
pub type Summand<'a> = &'a dyn Fn(&Basic, &Basic, usize) -> PolyResult<Basic>;

/// The inverse of a polynomial modulo another one.
pub type InvertModulo<'a, E> = &'a dyn Fn(&[E], &[E]) -> PolyResult<Vec<E>>;
/// A polynomial and its multiplicity.
type Factor<E> = (Vec<E>, usize);

/// The polynomial with the coefficients `f` at `x` (`_expr_of`).
pub(crate) fn expr_of<K: Domain>(f: &[K::Elem], x: &Basic, k: &K, to_expr: ToExpr<K::Elem>) -> PolyResult<Basic> {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in f.iter().enumerate() {
        if !k.is_zero(c) {
            let power: Basic = pow(x, &Basic::int((f.len() - 1 - i) as i64))?;
            terms.push(mul(&[to_expr(c)?, power])?);
        }
    }
    add(&terms)
}

/// The `n`-th Taylor coefficient `f**(n)(x)/n!` modulo `d` (`_taylor`).
fn taylor<K: Domain>(f: &[K::Elem], n: usize, d: &[K::Elem], k: &K) -> PolyResult<Vec<K::Elem>> {
    let mut derivative: Vec<K::Elem> = dup_diff(f, n, k);
    for i in 2..=n {
        let scale: K::Elem = k.from_int(i as i64);
        derivative = derivative.iter().map(|c| k.quo(c, &scale)).collect::<PolyResult<_>>()?;
    }
    dup_rem(&derivative, d, k)
}

/// Bronstein's full partial fraction decomposition of `P/Q` (`deg P < deg
/// Q`, over the field `K`, whose elements `to_expr` writes as expressions);
/// with `summand`, the sum over the roots `a` of `summand(c, a, k)` for each
/// term `c/(x - a)**k` instead of the terms: for each square-free factor
/// `d**n` of `Q` and `j = 0, ..., n - 1` the sum over the roots `a` of `d` of
/// `c_j(a)/(x - a)**(n - j)`, `c_j` the `j`-th Taylor coefficient of
/// `P/(R*u**n)` at `a` (`Q = R*d**n`, `u = d/(x - a)`, whose Taylor
/// coefficients are those of `d` shifted by one), computed in `K[x]/(d)`:
/// `d` is square-free and coprime to `R`, so that `R*u**n` is invertible at
/// every root. The terms whose coefficient vanishes at a root drop out (`d`
/// divided by its gcd with `c_j`, as in SymPy). `factors`, when given, are
/// pairwise coprime monic square-free factors `d` of `Q` with their
/// multiplicities `n`, used instead of the square-free decomposition of `Q`;
/// with `irreducible` they are irreducible (one sum for each): no term drops
/// out at some roots only, and the terms of a linear `d` are written with its
/// root here (`RootSum` writes them so over `QQ` and the number fields, but
/// simplifies the roots of other fields). `invert(f, d)`, when given, is the
/// inverse of `f` modulo `d` (instead of the extended Euclidean algorithm over
/// `K`) (`full_decomposition`).
pub fn full_decomposition<K: Domain>(
    p: &[K::Elem],
    q: &[K::Elem],
    x: &Basic,
    k: &K,
    to_expr: ToExpr<K::Elem>,
    summand: Option<Summand>,
    factors: Option<Vec<Factor<K::Elem>>>,
    irreducible: bool,
    invert: Option<InvertModulo<K::Elem>>,
) -> PolyResult<Basic> {
    // PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_list_full_decomposition, assemble_partfrac_list
    let factors: Vec<Factor<K::Elem>> = match factors {
        Some(given) => given,
        None => dup_sqf_list(&dup_monic(q, k)?, k).1,
    };
    let mut result: Basic = Basic::zero();
    for (d, n) in &factors {
        let n: usize = *n;
        if dup_degree(d) < 1 {
            continue;
        }
        crate::timeout::check()?;
        let rest: Vec<K::Elem> = dup_quo(q, &dup_pow(d, n, k), k)?;
        // the series of u = d/(x - a) and of the denominator R*u**n at a, to order n, modulo d
        let u: Vec<Vec<K::Elem>> = (0..n).map(|i| taylor(d, i + 1, d, k)).collect::<PolyResult<_>>()?;
        let mut power: Vec<Vec<K::Elem>> = vec![Vec::new(); n];
        power[0] = vec![k.one()];
        for _ in 0..n {
            power = series_product(&power, &u, d, k)?;
        }
        let rest_series: Vec<Vec<K::Elem>> = (0..n).map(|i| taylor(&rest, i, d, k)).collect::<PolyResult<_>>()?;
        let s: Vec<Vec<K::Elem>> = series_product(&rest_series, &power, d, k)?;
        let inverse: Vec<K::Elem> = match invert {
            Some(invert) => invert(&s[0], d)?,
            None => dup_invert(&s[0], d, k)?,
        };
        let mut coefficients: Vec<Vec<K::Elem>> = Vec::new();
        for j in 0..n {
            let mut c: Vec<K::Elem> = taylor(p, j, d, k)?;
            for i in 1..=j {
                c = dup_sub(&c, &dup_mul(&s[i], &coefficients[j - i], k), k);
            }
            coefficients.push(dup_rem(&dup_mul(&c, &inverse, k), d, k)?);
        }
        for (j, c) in coefficients.iter().enumerate() {
            if c.is_empty() {
                continue;
            }
            let roots: Vec<K::Elem> = if irreducible {
                d.clone()
            } else {
                dup_monic(&dup_quo(d, &dup_gcd(c, d, k), k)?, k)?
            };
            if dup_degree(&roots) < 1 {
                continue;
            }
            let b: Vec<K::Elem> = if irreducible { c.clone() } else { dup_rem(c, &roots, k)? };
            if summand.is_none() && irreducible && dup_degree(&roots) == 1 {
                // the term of the single root, written with it
                let r: Basic = to_expr(&k.neg(&roots[1]))?;
                let difference: Basic = add(&[x.clone(), mul(&[Basic::negative_one(), r])?])?;
                let power: Basic = pow(&difference, &Basic::int(-((n - j) as i64)))?;
                result = add(&[result, mul(&[to_expr(&b[0])?, power])?])?;
                continue;
            }
            let a: Basic = crate::core::symbol::Dummy::new("a", &[]).0;
            let coefficient: Basic = expr_of(&b, &a, k, to_expr)?;
            let body: Basic = match summand {
                Some(term) => term(&coefficient, &a, n - j)?,
                None => {
                    let difference: Basic = add(&[x.clone(), mul(&[Basic::negative_one(), a.clone()])?])?;
                    mul(&[coefficient, pow(&difference, &Basic::int(-((n - j) as i64)))?])?
                }
            };
            let sum: Basic = super::rootoftools::root_sum(
                &expr_of(&roots, &a, k, to_expr)?,
                Some((&a, &body)),
                Some(&a),
                false,
                false,
            )?;
            result = add(&[result, sum])?;
        }
    }
    Ok(result)
}

/// The product of two truncated series with coefficients in `K[x]/(d)`, to
/// the length of `f` (`_series_product`).
fn series_product<K: Domain>(
    f: &[Vec<K::Elem>],
    g: &[Vec<K::Elem>],
    d: &[K::Elem],
    k: &K,
) -> PolyResult<Vec<Vec<K::Elem>>> {
    let mut found: Vec<Vec<K::Elem>> = Vec::new();
    for m in 0..f.len() {
        let mut total: Vec<K::Elem> = Vec::new();
        for i in 0..=m {
            if m - i < g.len() {
                total = dup_add(&total, &dup_mul(&f[i], &g[m - i], k), k);
            }
        }
        found.push(dup_rem(&total, d, k)?);
    }
    Ok(found)
}

/// The full decomposition of `P/Q` over the field `K` (`QQ(a, b, ...)`, a
/// number field or a number field with parameters), its elements written back
/// by `to_expr` (generic in the parameters, as SymPy): the fraction reduced,
/// its polynomial part split off. `irreducible`, when given, are the
/// irreducible factors of `Q` over `K`: one sum for each (the terms of the
/// linear ones written with their roots), instead of one for each square-free
/// factor. `invert`: the inverses modulo the factors ([`full_decomposition`])
/// (`_full_over`).
fn full_over<K: Domain>(
    k: &K,
    p: &[K::Elem],
    q: &[K::Elem],
    x: &Basic,
    to_expr: ToExpr<K::Elem>,
    irreducible: Option<&[Vec<K::Elem>]>,
    invert: Option<InvertModulo<K::Elem>>,
) -> PolyResult<Basic> {
    if q.is_empty() {
        return Err(PolyError::ZeroDivision("division by zero".to_string()));
    }
    // the common factors cancelled by exact divisions by the monic factors (the gcd of the Euclidean algorithm has
    // coefficients which swell over a field of rational functions)
    let found: Option<Vec<Factor<K::Elem>>> = match irreducible {
        Some(irreducible) => multiplicities(q, irreducible, k)?,
        None => None,
    };
    let (p, q, factors) = match found {
        Some(factors) => {
            let (p, q, factors) = without_common_factors(p, q, &factors, k)?;
            (p, q, Some(factors))
        }
        None => {
            let h: Vec<K::Elem> = dup_gcd(p, q, k);
            (dup_quo(p, &h, k)?, dup_quo(q, &h, k)?, None)
        }
    };
    let (polynomial, p) = dup_div(&p, &q, k)?;
    let p: Vec<K::Elem> = p.iter().map(|c| k.quo(c, &q[0])).collect::<PolyResult<_>>()?;
    let q: Vec<K::Elem> = dup_monic(&q, k)?;
    let whole: Basic = expr_of(&polynomial, x, k, to_expr)?;
    if p.is_empty() {
        return Ok(whole);
    }
    let proper: Basic = if dup_degree(&q) <= 1 {
        mul(&[
            expr_of(&p, x, k, to_expr)?,
            pow(&expr_of(&q, x, k, to_expr)?, &Basic::negative_one())?,
        ])?
    } else {
        let one_for_each: bool = factors.is_some();
        full_decomposition(&p, &q, x, k, to_expr, None, factors, one_for_each, invert)?
    };
    add(&[whole, proper])
}

/// The monic `irreducible` factors which divide `Q`, with their
/// multiplicities; `None` when their product is not `Q` up to a constant (the
/// square-free decomposition is taken then) (`_multiplicities`).
fn multiplicities<K: Domain>(
    q: &[K::Elem],
    irreducible: &[Vec<K::Elem>],
    k: &K,
) -> PolyResult<Option<Vec<Factor<K::Elem>>>> {
    let mut found: Vec<Factor<K::Elem>> = Vec::new();
    let mut rest: Vec<K::Elem> = q.to_vec();
    for g in irreducible {
        if dup_degree(g) < 1 {
            continue;
        }
        let d: Vec<K::Elem> = dup_monic(g, k)?;
        let mut n: usize = 0;
        while dup_degree(&rest) >= dup_degree(&d) {
            let (quotient, r) = dup_div(&rest, &d, k)?;
            if !r.is_empty() {
                break;
            }
            rest = quotient;
            n += 1;
        }
        if n > 0 {
            found.push((d, n));
        }
    }
    Ok(if dup_degree(&rest) == 0 { Some(found) } else { None })
}

/// `P/Q` with the common factors cancelled by exact divisions by the monic
/// `factors` of `Q` (with their multiplicities), and the factors left (the gcd
/// of the Euclidean algorithm has coefficients which swell over a field of
/// rational functions) (`_cancelled`).
#[allow(clippy::type_complexity)]
fn without_common_factors<K: Domain>(
    p: &[K::Elem],
    q: &[K::Elem],
    factors: &[Factor<K::Elem>],
    k: &K,
) -> PolyResult<(Vec<K::Elem>, Vec<K::Elem>, Vec<Factor<K::Elem>>)> {
    let (mut p, mut q): (Vec<K::Elem>, Vec<K::Elem>) = (p.to_vec(), q.to_vec());
    let mut kept: Vec<Factor<K::Elem>> = Vec::new();
    for (d, n) in factors {
        let mut count: usize = 0;
        while count < *n {
            let (quotient, r) = dup_div(&p, d, k)?;
            if !r.is_empty() {
                break;
            }
            p = quotient;
            count += 1;
        }
        q = dup_quo(&q, &dup_pow(d, count, k), k)?;
        if count < *n {
            kept.push((d.clone(), n - count));
        }
    }
    Ok((p, q, kept))
}

// ---------------------------------------------------------------------------
// parameters and algebraic numbers together

/// The polynomials in the parameters with integer coefficients
/// (`IntegerPolynomialRing`).
type IntegerPolynomials = SparsePolynomialRing<IntegerRing>;
type IntegerPolynomial = PolyElement<IntegerRing>;
type RationalPolynomials = SparsePolynomialRing<RationalField>;
type RationalPolynomial = PolyElement<RationalField>;

/// An element `(n_0 + n_1*theta + ... + n_(k-1)*theta**(k-1))/d` of
/// [`TowerField`]: the numerators `n_i` (highest power first) and the
/// denominator `d` polynomials in the parameters with integer coefficients,
/// with no common factor and `d` of positive leading coefficient; zero has no
/// numerators (`_TowerElement`).
#[derive(Debug, Clone, PartialEq)]
pub struct TowerElement {
    numer: Vec<IntegerPolynomial>,
    denom: IntegerPolynomial,
}

/// The terms of an element, by which its inverse is kept.
type TowerKey = (Vec<Terms<Int>>, Terms<Int>);

/// The field `QQ(a, b, ...)(theta)` of the coefficients with parameters and
/// algebraic numbers together, as `QQ(a, b, ...)[t]/(m(t))` for the minimal
/// polynomial `m` over `QQ` of a primitive element `theta` of the algebraic
/// numbers, an algebraic integer (`m` stays irreducible over the rational
/// functions, `QQ` being algebraically closed in them). The elements are
/// fraction-free: a polynomial in `theta` with coefficients in `ZZ[a, b, ...]`
/// over one common denominator ([`TowerElement`]), so that a product costs one
/// cancellation and not one for each coefficient; an inverse is the solution
/// of the linear system of the multiplication by the element, by Bareiss's
/// fraction-free elimination (the Euclidean algorithm over the rational
/// functions, and the rational functions over the number field, whose gcds
/// are computed over the number field, took minutes on small inputs)
/// (`_TowerField`).
#[derive(Debug, Clone)]
pub struct TowerField {
    ring: IntegerPolynomials,
    /// `m`, monic with integer coefficients, highest degree first
    modulus: Vec<Int>,
    degree: usize,
    /// the inverses computed (the Euclidean algorithm inverts a leading
    /// coefficient twice: to divide, and to make the remainder monic)
    inverses: Rc<RefCell<BTreeMap<TowerKey, TowerElement>>>,
}

impl PartialEq for TowerField {
    fn eq(&self, other: &Self) -> bool {
        self.ring == other.ring && self.modulus == other.modulus
    }
}

impl TowerField {
    pub fn new(ring: IntegerPolynomials, modulus: Vec<Int>) -> TowerField {
        let degree: usize = modulus.len() - 1;
        TowerField {
            ring,
            modulus,
            degree,
            inverses: Rc::default(),
        }
    }

    /// The element `numer/denom` (`numer` of any degree in `theta`, highest
    /// first), reduced modulo `m`, the common factors cancelled (`new`).
    pub fn element(&self, numer: Vec<IntegerPolynomial>, denom: IntegerPolynomial) -> PolyResult<TowerElement> {
        let r: &IntegerPolynomials = &self.ring;
        let mut numer: Vec<IntegerPolynomial> = self.reduce(numer);
        if numer.is_empty() {
            return Ok(self.zero());
        }
        if denom.is_zero() {
            return Err(self.division_by_zero());
        }
        let mut denom: IntegerPolynomial = denom;
        let mut g: IntegerPolynomial = denom.clone();
        for c in &numer {
            if r.is_one(&g) {
                break;
            }
            g = r.gcd(&g, c);
        }
        if !r.is_one(&g) {
            denom = r.exquo(&denom, &g)?;
            numer = numer.iter().map(|c| r.exquo(c, &g)).collect::<PolyResult<_>>()?;
        }
        if is_negative(&denom.LC()) {
            denom = denom.neg();
            numer = numer.iter().map(|c| c.neg()).collect();
        }
        Ok(TowerElement { numer, denom })
    }

    /// The remainder modulo the monic `m` (highest degree first, the leading
    /// zeros dropped) (`_reduce`).
    fn reduce(&self, numer: Vec<IntegerPolynomial>) -> Vec<IntegerPolynomial> {
        let mut rows: Vec<IntegerPolynomial> = numer;
        let n: usize = self.degree;
        let extra: usize = rows.len().saturating_sub(n);
        for start in 0..extra {
            let c: IntegerPolynomial = rows[start].clone();
            if c.is_zero() {
                continue;
            }
            for i in 1..=n {
                if !self.modulus[i].is_zero() {
                    rows[start + i] = rows[start + i].sub(&c.mul_ground(&self.modulus[i]));
                }
            }
        }
        rows.into_iter().skip(extra).skip_while(|c| c.is_zero()).collect()
    }

    /// (`from_ring`)
    pub fn from_ring(&self, c: IntegerPolynomial) -> TowerElement {
        self.element(vec![c], self.ring.one()).expect("the denominator is 1")
    }

    fn division_by_zero(&self) -> PolyError {
        PolyError::ZeroDivision(format!("division by zero in {}", self.name()))
    }

    /// The inverse of an element with more than one numerator: the
    /// coefficients `u` of the inverse of the numerator solve `M u = e_0` for
    /// the matrix `M` of the multiplication by it (the powers `theta**j` of the
    /// basis in its columns), `u = y/det M` with `y` found by Bareiss's
    /// elimination and the fraction-free back substitution (Cramer's rule: `y`
    /// is a polynomial) (`_invert`).
    fn inverse_by_elimination(&self, a: &TowerElement) -> PolyResult<TowerElement> {
        let r: &IntegerPolynomials = &self.ring;
        let n: usize = self.degree;
        // the content of the numerator apart (its n-th power would be a factor of every minor)
        let mut content: IntegerPolynomial = a.numer[0].clone();
        for c in &a.numer[1..] {
            if r.is_one(&content) {
                break;
            }
            content = r.gcd(&content, c);
        }
        if !r.is_one(&content) {
            let primitive = TowerElement {
                numer: a
                    .numer
                    .iter()
                    .map(|c| r.exquo(c, &content))
                    .collect::<PolyResult<_>>()?,
                denom: r.one(),
            };
            let inverse: TowerElement = self.invert(&primitive)?;
            return Ok(self.mul(&inverse, &self.element(vec![a.denom.clone()], content)?));
        }
        // the columns: theta**j times the numerator, lowest degree first
        let mut column: Vec<IntegerPolynomial> = a.numer.clone();
        let mut columns: Vec<Vec<IntegerPolynomial>> = Vec::with_capacity(n);
        for j in 0..n {
            if j > 0 {
                column.push(r.zero());
                column = self.reduce(column);
            }
            let mut padded: Vec<IntegerPolynomial> = column.iter().rev().cloned().collect();
            padded.resize(n, r.zero());
            columns.push(padded);
        }
        let rows: Vec<Vec<IntegerPolynomial>> = (0..n)
            .map(|i| {
                let mut row: Vec<IntegerPolynomial> = columns.iter().map(|c| c[i].clone()).collect();
                row.push(if i == 0 { r.one() } else { r.zero() });
                row
            })
            .collect();
        let Some((y, det)) = bareiss(rows, r)? else {
            return Err(PolyError::ZeroDivision(format!("{:?} is not invertible", a)));
        };
        self.element(y.iter().rev().map(|c| c.mul(&a.denom)).collect(), det)
    }

    /// The inverse of `f` modulo the monic `d` (coprime to it): the solution
    /// `v` of `M v = e_0` for the matrix `M` of the multiplication by `f` in
    /// `K[x]/(d)`, its rows cleared of their denominators and its entries
    /// lifted to polynomials in the parameters and `t` (not reduced modulo
    /// `m`), by Bareiss's elimination there: `v = y/det` holds at `t = theta`,
    /// where `det` is the norm of `f`, not zero. One inversion in the field (of
    /// `det`) instead of the Euclidean algorithm over it, whose coefficients
    /// swell (`invert_mod`).
    pub fn invert_mod(&self, f: &[TowerElement], d: &[TowerElement]) -> PolyResult<Vec<TowerElement>> {
        let r: &IntegerPolynomials = &self.ring;
        let n: usize = d.len().saturating_sub(1);
        if n < 1 {
            return Ok(Vec::new());
        }
        // the columns: x**j*f modulo d, lowest degree first
        let mut column: Vec<TowerElement> = dup_rem(f, d, self)?;
        let mut columns: Vec<Vec<TowerElement>> = Vec::with_capacity(n);
        for j in 0..n {
            if j > 0 {
                column.push(self.zero());
                column = dup_rem(&dup_strip(&column, self), d, self)?;
            }
            let mut padded: Vec<TowerElement> = column.iter().rev().cloned().collect();
            padded.resize(n, self.zero());
            columns.push(padded);
        }
        let mut names: Vec<String> = r.names.clone();
        let mut name: String = "_t".to_string();
        while names.contains(&name) {
            name.push('_');
        }
        names.push(name);
        let lift: IntegerPolynomials = SparsePolynomialRing::sympy(ZZ, names);
        let mut rows: Vec<Vec<IntegerPolynomial>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut scale: IntegerPolynomial = r.one();
            for c in columns.iter().map(|c| &c[i]) {
                if !c.numer.is_empty() {
                    scale = scale.mul(&r.exquo(&c.denom, &r.gcd(&scale, &c.denom))?);
                }
            }
            let mut row: Vec<IntegerPolynomial> = columns
                .iter()
                .map(|c| self.lifted(&c[i], &scale, &lift))
                .collect::<PolyResult<_>>()?;
            row.push(if i == 0 {
                self.lifted(&self.one(), &scale, &lift)?
            } else {
                lift.zero()
            });
            rows.push(row);
        }
        let Some((y, det)) = bareiss(rows, &lift)? else {
            return Err(PolyError::ZeroDivision(format!(
                "{:?} is not invertible modulo {:?}",
                f, d
            )));
        };
        let inverse: TowerElement = self.invert(&self.lowered(&det)?)?;
        let found: Vec<TowerElement> = y
            .iter()
            .rev()
            .map(|c| Ok(self.mul(&self.lowered(c)?, &inverse)))
            .collect::<PolyResult<_>>()?;
        Ok(dup_strip(&found, self))
    }

    /// `v*scale` (`scale` a multiple of the denominator of `v`) as a
    /// polynomial in the parameters and `t` (`_lifted`).
    fn lifted(
        &self,
        v: &TowerElement,
        scale: &IntegerPolynomial,
        lift: &IntegerPolynomials,
    ) -> PolyResult<IntegerPolynomial> {
        if v.numer.is_empty() {
            return Ok(lift.zero());
        }
        let q: IntegerPolynomial = self.ring.exquo(scale, &v.denom)?;
        let k: usize = v.numer.len() - 1;
        let mut terms: Terms<Int> = Terms::new();
        for (i, c) in v.numer.iter().enumerate() {
            for (monomial, coefficient) in c.mul(&q).terms {
                let mut extended: Monomial = monomial;
                extended.push((k - i) as u32);
                terms.insert(extended, coefficient);
            }
        }
        Ok(lift.ring.from_dict(terms))
    }

    /// A polynomial in the parameters and `t` at `t = theta` (`_lowered`).
    fn lowered(&self, p: &IntegerPolynomial) -> PolyResult<TowerElement> {
        let r: &IntegerPolynomials = &self.ring;
        self.element(
            by_last_exponent(&p.terms)
                .into_iter()
                .map(|t| r.ring.from_dict(t))
                .collect(),
            r.one(),
        )
    }
}

/// The coefficients of the powers of the last variable, highest power first
/// (one, zero, for the zero polynomial).
fn by_last_exponent<C: Clone>(terms: &Terms<C>) -> Vec<Terms<C>> {
    let last = |m: &Monomial| -> usize { m.last().map_or(0, |k| *k as usize) };
    let degree: usize = terms.keys().map(last).max().unwrap_or(0);
    let mut parts: Vec<Terms<C>> = vec![Terms::new(); degree + 1];
    for (monomial, c) in terms {
        parts[degree - last(monomial)].insert(monomial[..monomial.len() - 1].to_vec(), c.clone());
    }
    parts
}

impl Domain for TowerField {
    type Elem = TowerElement;

    fn name(&self) -> String {
        format!("{}[t]/(m)", self.ring.name())
    }

    fn is_field(&self) -> bool {
        true
    }

    fn is_ordered(&self) -> bool {
        false
    }

    fn characteristic(&self) -> Int {
        Int::ZERO
    }

    fn zero(&self) -> TowerElement {
        TowerElement {
            numer: Vec::new(),
            denom: self.ring.one(),
        }
    }

    fn one(&self) -> TowerElement {
        TowerElement {
            numer: vec![self.ring.one()],
            denom: self.ring.one(),
        }
    }

    fn is_zero(&self, a: &TowerElement) -> bool {
        a.numer.is_empty()
    }

    fn is_one(&self, a: &TowerElement) -> bool {
        a.numer.len() == 1 && self.ring.is_one(&a.numer[0]) && self.ring.is_one(&a.denom)
    }

    fn is_negative(&self, _a: &TowerElement) -> bool {
        false
    }

    fn add(&self, a: &TowerElement, b: &TowerElement) -> TowerElement {
        if a.numer.is_empty() {
            return b.clone();
        }
        if b.numer.is_empty() {
            return a.clone();
        }
        let r: &IntegerPolynomials = &self.ring;
        let sum = || -> PolyResult<TowerElement> {
            if a.denom == b.denom {
                return self.element(dup_add(&a.numer, &b.numer, r), a.denom.clone());
            }
            let g: IntegerPolynomial = r.gcd(&a.denom, &b.denom);
            let (ca, cb) = (r.exquo(&b.denom, &g)?, r.exquo(&a.denom, &g)?);
            let scaled = |v: &[IntegerPolynomial], c: &IntegerPolynomial| -> Vec<IntegerPolynomial> {
                v.iter().map(|n| n.mul(c)).collect()
            };
            let numer: Vec<IntegerPolynomial> = dup_add(&scaled(&a.numer, &ca), &scaled(&b.numer, &cb), r);
            self.element(numer, a.denom.mul(&ca))
        };
        sum().expect("the denominators are not zero and the gcds divide them")
    }

    fn sub(&self, a: &TowerElement, b: &TowerElement) -> TowerElement {
        self.add(a, &self.neg(b))
    }

    fn neg(&self, a: &TowerElement) -> TowerElement {
        TowerElement {
            numer: a.numer.iter().map(|c| c.neg()).collect(),
            denom: a.denom.clone(),
        }
    }

    fn mul(&self, a: &TowerElement, b: &TowerElement) -> TowerElement {
        if a.numer.is_empty() || b.numer.is_empty() {
            return self.zero();
        }
        self.element(dup_mul(&a.numer, &b.numer, &self.ring), a.denom.mul(&b.denom))
            .expect("the denominators are not zero")
    }

    fn exquo(&self, a: &TowerElement, b: &TowerElement) -> PolyResult<TowerElement> {
        Ok(self.mul(a, &self.invert(b)?))
    }

    fn quo(&self, a: &TowerElement, b: &TowerElement) -> PolyResult<TowerElement> {
        self.exquo(a, b)
    }

    fn rem(&self, _a: &TowerElement, b: &TowerElement) -> PolyResult<TowerElement> {
        if b.numer.is_empty() {
            return Err(self.division_by_zero());
        }
        Ok(self.zero())
    }

    /// By the fraction-free elimination (`invert`), each inverse once.
    fn invert(&self, a: &TowerElement) -> PolyResult<TowerElement> {
        if a.numer.is_empty() {
            return Err(self.division_by_zero());
        }
        if a.numer.len() == 1 {
            return self.element(vec![a.denom.clone()], a.numer[0].clone());
        }
        let key: TowerKey = (a.numer.iter().map(|c| c.terms.clone()).collect(), a.denom.terms.clone());
        if let Some(found) = self.inverses.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found: TowerElement = self.inverse_by_elimination(a)?;
        self.inverses.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn gcd(&self, a: &TowerElement, b: &TowerElement) -> TowerElement {
        if a.numer.is_empty() && b.numer.is_empty() {
            self.zero()
        } else {
            self.one()
        }
    }

    fn gcdex(&self, _a: &TowerElement, _b: &TowerElement) -> PolyResult<(TowerElement, TowerElement, TowerElement)> {
        panic!("gcdex is not implemented for {}", self.name())
    }

    fn size(&self, a: &TowerElement) -> u64 {
        a.numer.iter().map(|c| self.ring.size(c)).sum::<u64>() + self.ring.size(&a.denom)
    }

    fn from_int(&self, n: i64) -> TowerElement {
        self.from_ring(self.ring.from_int(n))
    }

    fn from_integer(&self, n: &Int) -> TowerElement {
        self.from_ring(self.ring.from_integer(n))
    }
}

/// The solution `y/det` of the square linear system of the augmented `rows`
/// over the polynomials `r` by Bareiss's fraction-free elimination and the
/// fraction-free back substitution (`y` is a polynomial by Cramer's rule,
/// `det` the determinant up to its sign); `None` when the matrix is singular
/// (`_bareiss`).
fn bareiss(
    mut rows: Vec<Vec<IntegerPolynomial>>,
    r: &IntegerPolynomials,
) -> PolyResult<Option<(Vec<IntegerPolynomial>, IntegerPolynomial)>> {
    let n: usize = rows.len();
    let mut previous: IntegerPolynomial = r.one();
    for k in 0..n {
        let Some(pivot) = (k..n).find(|&i| !rows[i][k].is_zero()) else {
            return Ok(None);
        };
        rows.swap(k, pivot);
        let (head, tail) = rows.split_at_mut(k + 1);
        let top: &[IntegerPolynomial] = &head[k];
        for row in tail {
            crate::timeout::check()?;
            for j in k + 1..=n {
                row[j] = r.exquo(&row[j].mul(&top[k]).sub(&row[k].mul(&top[j])), &previous)?;
            }
            row[k] = r.zero();
        }
        previous = top[k].clone();
    }
    let det: IntegerPolynomial = rows[n - 1][n - 1].clone();
    let mut y: Vec<IntegerPolynomial> = vec![r.zero(); n];
    for i in (0..n).rev() {
        crate::timeout::check()?;
        let mut total: IntegerPolynomial = rows[i][n].mul(&det);
        for j in i + 1..n {
            total = total.sub(&rows[i][j].mul(&y[j]));
        }
        y[i] = r.exquo(&total, &rows[i][i])?;
    }
    Ok(Some((y, det)))
}

/// The field of the coefficients with parameters and algebraic numbers
/// together ([`TowerField`]) with the conversions of expressions: the
/// algebraic numbers through their forms in a primitive element `theta`
/// ([`trager::NumberField`]), scaled by an integer `c` so that `c*theta` is an
/// algebraic integer, the generator of the field. `NotImplemented` when two
/// parameters have one name (`_Tower`).
struct Tower {
    /// the algebraic numbers as polynomials in `theta`
    forms: Vec<(Basic, Basic)>,
    ring: IntegerPolynomials,
    with_theta: RationalPolynomials,
    /// `c`: the minimal polynomial of `c*theta` has integer coefficients
    scale: Int,
    domain: TowerField,
    restore: HashMap<Basic, Basic>,
    /// the powers `(c*theta)**k` (`k` below the degree) as combinations of the
    /// products of the algebraic numbers: `(monomial, [its coefficient in
    /// (c*theta)**0, (c*theta)**1, ...])`
    basis: Vec<(Basic, Vec<Rat>)>,
}

impl Tower {
    fn new(parameters: &[Basic], numbers: &[Basic]) -> PolyResult<Tower> {
        let field: trager::NumberField = trager::NumberField::new(numbers, trager::MAX_FIELD_DEGREE)?;
        let names: Vec<String> = parameters.iter().map(trager::name_of).collect();
        let theta: String = trager::name_of(&field.theta);
        if (1..names.len()).any(|i| names[..i].contains(&names[i])) || names.contains(&theta) {
            return Err(PolyError::NotImplemented(format!(
                "parameters with one name: [{}]",
                names.join(", ")
            )));
        }
        let ring: IntegerPolynomials = SparsePolynomialRing::sympy(ZZ, names.clone());
        let mut extended: Vec<String> = names;
        extended.push(theta);
        let minpoly: &[Rat] = &field.field.minpoly;
        let n: usize = minpoly.len() - 1;
        let scale: Int = lcm_of(minpoly.iter().map(denom));
        let mut modulus: Vec<Int> = Vec::with_capacity(n + 1);
        let mut power: Int = Int::ONE;
        for c in minpoly {
            modulus.push(numer(&(c * rat_from_int(&power))));
            power *= &scale;
        }
        let restore: HashMap<Basic, Basic> = parameters
            .iter()
            .map(|p| (crate::core::symbol::Symbol::new(&trager::name_of(p), &[]).0, p.clone()))
            .filter(|(plain, p)| plain != p)
            .collect();
        let generator: Basic = mul(&[Basic::integer(scale.clone()), field.theta_expr.clone()])?;
        Ok(Tower {
            forms: field.forms,
            domain: TowerField::new(ring.clone(), modulus),
            ring,
            with_theta: SparsePolynomialRing::sympy(QQ, extended),
            scale,
            restore,
            basis: power_basis(&generator, n)?,
        })
    }

    /// A polynomial in the parameters and `theta` as an element: `theta**k` is
    /// `(c*theta)**k/c**k` (`_split`).
    fn split(&self, p: &RationalPolynomial) -> PolyResult<TowerElement> {
        let parts: Vec<Terms<Rat>> = by_last_exponent(&p.terms);
        let degree: usize = parts.len() - 1;
        // (the multiplier of the coefficients of theta**k: common/c**k, highest power first)
        let mut multiplier: Int = lcm_of(p.terms.values().map(denom));
        let mut vector: Vec<IntegerPolynomial> = Vec::with_capacity(degree + 1);
        for part in parts {
            let factor: Rat = rat_from_int(&multiplier);
            let terms: Terms<Int> = part.into_iter().map(|(m, c)| (m, numer(&(c * &factor)))).collect();
            vector.push(self.ring.ring.from_dict(terms));
            multiplier *= &self.scale;
        }
        // (one multiplication too many after the constant coefficient)
        let common: Int = multiplier / &self.scale;
        self.domain.element(vector, self.ring.from_integer(&common))
    }

    /// A coefficient (a rational function of the parameters and the algebraic
    /// numbers) as an element; `Value` when it is none (`element`).
    fn element(&self, e: &Basic) -> PolyResult<TowerElement> {
        let (numer, denom) = crate::core::expr::as_numer_denom(&trager::replaced(e, &self.forms)?)?;
        let top: TowerElement = self.split(&self.with_theta.from_expr(&expand_default(&numer)?)?)?;
        let bottom: TowerElement = self.split(&self.with_theta.from_expr(&expand_default(&denom)?)?)?;
        Ok(self.domain.mul(&top, &self.domain.invert(&bottom)?))
    }

    /// An element as an expression: a polynomial in the algebraic numbers and
    /// the parameters over a denominator, a polynomial in the parameters, both
    /// with integer coefficients (`to_expr`).
    fn to_expr(&self, v: &TowerElement) -> PolyResult<Basic> {
        if v.numer.is_empty() {
            return Ok(Basic::zero());
        }
        let rationals: RationalPolynomials = SparsePolynomialRing::sympy(QQ, self.ring.names.clone());
        let scaled = |c: &IntegerPolynomial, k: &Rat| -> RationalPolynomial {
            let terms: Terms<Rat> = c.terms.iter().map(|(m, v)| (m.clone(), rat_from_int(v) * k)).collect();
            rationals.ring.from_dict(terms)
        };
        let d: usize = v.numer.len() - 1;
        let mut numerators: Vec<RationalPolynomial> = Vec::new();
        for (_, coordinates) in &self.basis {
            let mut p: RationalPolynomial = rationals.zero();
            for (i, c) in v.numer.iter().enumerate() {
                if !coordinates[d - i].is_zero() {
                    p = p.add(&scaled(c, &coordinates[d - i]));
                }
            }
            numerators.push(p);
        }
        // integer coefficients: the denominators of the rational numbers cleared, their common content divided out
        let mut numbers: Vec<Rat> = numerators.iter().flat_map(|p| p.terms.values().cloned()).collect();
        numbers.extend(v.denom.terms.values().map(rat_from_int));
        let scale: Rat = rat_from_parts(lcm_of(numbers.iter().map(denom)), gcd_of(numbers.iter().map(numer)));
        let mut top: Vec<Basic> = Vec::new();
        for (p, (monomial, _)) in numerators.iter().zip(&self.basis) {
            if !p.is_zero() {
                top.push(mul(&[rationals.to_expr(&p.mul_ground(&scale))?, monomial.clone()])?);
            }
        }
        let bottom: Basic = rationals.to_expr(&scaled(&v.denom, &scale))?;
        let e: Basic = mul(&[expand_default(&add(&top)?)?, pow(&bottom, &Basic::negative_one())?])?;
        Ok(if self.restore.is_empty() {
            e
        } else {
            e.xreplace(&self.restore)
        })
    }

    /// A polynomial in `x` over the field (`dense`).
    fn dense(&self, e: &Basic, x: &Basic) -> PolyResult<Vec<TowerElement>> {
        let coefficients: Vec<(i64, Basic)> = trager::powers_of(e, x)?;
        let degree: i64 = trager::power_degree(&coefficients);
        let found: Vec<TowerElement> = (0..=degree)
            .rev()
            .map(|k| self.element(&trager::power_get(&coefficients, k)))
            .collect::<PolyResult<_>>()?;
        Ok(dup_strip(&found, &self.domain))
    }
}

/// The powers `theta**k` for `k < n` expanded, as combinations of the
/// products of the algebraic numbers they are made of (`_power_basis`).
fn power_basis(theta: &Basic, n: usize) -> PolyResult<Vec<(Basic, Vec<Rat>)>> {
    let mut rows: Vec<(Basic, Vec<Rat>)> = Vec::new();
    for k in 0..n {
        let power: Basic = expand_default(&pow(theta, &Basic::int(k as i64))?)?;
        for term in crate::core::expr::terms_of(&power) {
            let (coefficient, monomial) = crate::core::expr::as_coeff_mul(&term);
            let Some(c) = coefficient.as_rational().filter(|_| coefficient.is_rational_class()) else {
                return Err(value_error(format!(
                    "{} is not a rational multiple of a product of algebraic numbers",
                    term
                )));
            };
            let place: usize = match rows.iter().position(|(m, _)| *m == monomial) {
                Some(place) => place,
                None => {
                    rows.push((monomial, vec![Rat::ZERO; n]));
                    rows.len() - 1
                }
            };
            rows[place].1[k] = &rows[place].1[k] + c;
        }
    }
    Ok(rows)
}

fn lcm_of(values: impl Iterator<Item = Int>) -> Int {
    values.fold(Int::ONE, |a, b| lcm(&a, &b))
}

/// The gcd of the values, `1` without any.
fn gcd_of(values: impl Iterator<Item = Int>) -> Int {
    let found: Int = values.fold(Int::ZERO, |a, b| gcd(&a, &b));
    if found.is_zero() {
        Int::ONE
    } else {
        found
    }
}

/// Whether the error is one of Python's `ValueError`, `NotImplementedError`,
/// `CoercionFailed`, `PolynomialError` (and `ArithmeticError` with
/// `arithmetic`), after which the decomposition is given up.
fn declined(error: &PolyError, arithmetic: bool) -> bool {
    match error {
        PolyError::Polys(kind, _) => matches!(
            kind,
            PolysErrorKind::CoercionFailed | PolysErrorKind::PolynomialError | PolysErrorKind::NotWellOriented
        ),
        PolyError::NotImplemented(_) | PolyError::Value(_) => true,
        PolyError::Arithmetic(_) | PolyError::ZeroDivision(_) => arithmetic,
        _ => false,
    }
}

/// The irreducible factors over the tower and as expressions.
type TowerFactors = Vec<(Vec<TowerElement>, Basic)>;

/// The irreducible factors of `denom` in `x` over the number field of
/// `numbers` with the `parameters` (factored in `x` and the parameters
/// together, each factor of the product `denom` apart: the expanded product
/// took minutes), over the tower and as expressions; `None` when the
/// factorisation fails (`_tower_factors`).
fn tower_factors(
    tower: &Tower,
    denom: &Basic,
    x: &Basic,
    parameters: &[Basic],
    numbers: &[Basic],
) -> PolyResult<Option<TowerFactors>> {
    let mut bases: Vec<Basic> = Vec::new();
    for g in crate::core::expr::factors_of(denom) {
        let base: Basic = if g.is_pow() && g.args()[1].is_integer_value() {
            g.args()[0].clone()
        } else {
            g
        };
        if !bases.contains(&base) {
            bases.push(base);
        }
    }
    bases.sort_by_key(|b| b.to_string());
    let mut gens: Vec<Basic> = vec![x.clone()];
    gens.extend(parameters.iter().cloned());
    let factors = || -> PolyResult<TowerFactors> {
        let mut found: TowerFactors = Vec::new();
        for base in bases.iter().filter(|b| b.has(x)) {
            let (_, factors) = super::numberfieldpolys::ext_factor_list_expr(&expand_default(base)?, &gens, numbers)?;
            for (g, _) in factors {
                if g.has(x) {
                    let d: Vec<TowerElement> = tower.dense(&g, x)?;
                    if found.iter().all(|(h, _)| d != *h) {
                        found.push((d, g));
                    }
                }
            }
        }
        Ok(found)
    };
    match factors() {
        Ok(found) => Ok(Some(found)),
        Err(error) if declined(&error, false) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The full decomposition of `numer/denom` whose coefficients have parameters
/// and algebraic numbers together, over `QQ(a, ...)(theta)` ([`Tower`]):
/// Bronstein and Salvy's over that field, one sum for each irreducible factor
/// of the denominator over the number field ([`tower_factors`]; the
/// square-free factors when that fails), generic in the parameters
/// (`_full_tower`).
fn full_tower(numer: &Basic, denom: &Basic, x: &Basic, parameters: &[Basic], numbers: &[Basic]) -> PolyResult<Basic> {
    let tower: Tower = Tower::new(parameters, numbers)?;
    let irreducible: Option<Vec<Vec<TowerElement>>> =
        tower_factors(&tower, denom, x, parameters, numbers)?.map(|found| found.into_iter().map(|(d, _)| d).collect());
    full_over(
        &tower.domain,
        &tower.dense(numer, x)?,
        &tower.dense(denom, x)?,
        x,
        &|v| tower.to_expr(v),
        irreducible.as_deref(),
        Some(&|f, d| tower.domain.invert_mod(f, d)),
    )
}

/// The free symbols of the coefficients, sorted by their printed names.
fn parameters_of(coefficients: &[Basic]) -> Vec<Basic> {
    let mut parameters: Vec<Basic> = Vec::new();
    for c in coefficients {
        for s in trager::symbols(c) {
            if !parameters.contains(&s) {
                parameters.push(s);
            }
        }
    }
    parameters.sort_by_key(|s| s.to_string());
    parameters
}

/// Whether the coefficients without algebraic numbers are rational functions
/// of the parameters.
fn rational_in(coefficients: &[Basic], parameters: &[Basic]) -> bool {
    coefficients.iter().all(|c| {
        !trager::algebraic_atoms(std::slice::from_ref(c)).is_empty() || trager::is_rational_function(c, parameters)
    })
}

/// The decomposition (not full) of `e` whose coefficients have parameters and
/// algebraic numbers together, over `QQ(a, ...)(theta)` ([`Tower`]): for each
/// power `g**n` of an irreducible factor of the denominator
/// ([`tower_factors`]), the numerator `A` of `A/g**n` by the inverse of the
/// rest modulo `g**n` ([`TowerField::invert_mod`]) and its expansion in powers
/// of `g`, terms `c/g**k` with `c` of lower degree than `g`; generic in the
/// parameters. `None` when it does not apply (no parameter or no algebraic
/// number, or the denominator is not factored) (`_tower_apart`).
fn tower_apart(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (numer, denom) = crate::core::expr::as_numer_denom(e)?;
    let mut coefficients: Vec<Basic> = Vec::new();
    for p in [&numer, &denom] {
        match trager::powers_of(p, x) {
            Ok(found) => coefficients.extend(found.into_iter().map(|(_, c)| c)),
            Err(PolyError::Value(_)) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    let parameters: Vec<Basic> = parameters_of(&coefficients);
    let numbers: Vec<Basic> = trager::algebraic_atoms(&coefficients);
    if parameters.is_empty() || numbers.is_empty() || !rational_in(&coefficients, &parameters) {
        return Ok(None);
    }
    match tower_terms(&numer, &denom, x, &parameters, &numbers) {
        Err(error) if declined(&error, true) => Ok(None),
        found => found,
    }
}

/// The sum of [`tower_apart`].
fn tower_terms(
    numer: &Basic,
    denom: &Basic,
    x: &Basic,
    parameters: &[Basic],
    numbers: &[Basic],
) -> PolyResult<Option<Basic>> {
    let tower: Tower = Tower::new(parameters, numbers)?;
    let k: &TowerField = &tower.domain;
    let to_expr = |v: &TowerElement| -> PolyResult<Basic> { tower.to_expr(v) };
    let Some(found) = tower_factors(&tower, denom, x, parameters, numbers)? else {
        return Ok(None);
    };
    let (p, q) = (tower.dense(numer, x)?, tower.dense(denom, x)?);
    let irreducible: Vec<Vec<TowerElement>> = found.iter().map(|(d, _)| d.clone()).collect();
    let Some(factors) = multiplicities(&q, &irreducible, k)? else {
        return Ok(None);
    };
    let (p, q, factors) = without_common_factors(&p, &q, &factors, k)?;
    let (polynomial, p) = dup_div(&p, &q, k)?;
    let p: Vec<TowerElement> = p.iter().map(|c| k.quo(c, &q[0])).collect::<PolyResult<_>>()?;
    let q: Vec<TowerElement> = dup_monic(&q, k)?;
    // the factors as the expressions given (`d = g/c`: `1/d**k = c**k/g**k`)
    let mut named: Vec<(Vec<TowerElement>, &Basic, &TowerElement)> = Vec::new();
    for (d, g) in &found {
        named.push((dup_monic(d, k)?, g, &d[0]));
    }
    let mut result: Basic = expr_of(&polynomial, x, k, &to_expr)?;
    for (d, n) in &factors {
        let (_, g, c) = named
            .iter()
            .rev()
            .find(|(monic, _, _)| monic == d)
            .expect("the factors are among those found");
        let power: Vec<TowerElement> = dup_pow(d, *n, k);
        let others: Vec<TowerElement> = dup_quo(&q, &power, k)?;
        let mut a: Vec<TowerElement> = if dup_degree(&others) > 0 {
            dup_rem(&dup_mul(&p, &k.invert_mod(&others, &power)?, k), &power, k)?
        } else {
            p.clone()
        };
        for j in (1..=*n).rev() {
            let (quotient, r) = dup_div(&a, d, k)?;
            a = quotient;
            if r.is_empty() {
                continue;
            }
            let scale: TowerElement = k.pow(c, j as u64);
            let scaled: Vec<TowerElement> = r.iter().map(|v| k.mul(v, &scale)).collect();
            let numerator: Basic = expr_of(&scaled, x, k, &to_expr)?;
            let term: Basic = mul(&[numerator, pow(g, &Basic::int(-(j as i64)))?])?;
            result = add(&[result, term])?;
        }
    }
    Ok(Some(result))
}

/// The full decomposition of `numer/denom` whose coefficients have parameters
/// or algebraic numbers: over `QQ(a, b, ...)`, the number field of the
/// algebraic numbers, or both together. The transcendental numbers and functions
/// of the parameters (`pi`, `E`, `exp(a)`) and the radicals of a parameter
/// (`sqrt(a)`) are parameters of their own ([`new_parameters`]; not with
/// `transcendental` false, for the decomposition with the new parameters).
/// `NotImplemented` when a coefficient is none of these (`log(2)` and `log(3)`
/// together) (`_full_apart`).
fn full_apart(numer: &Basic, denom: &Basic, x: &Basic, transcendental: bool) -> PolyResult<Basic> {
    let mut powers: Vec<Vec<(i64, Basic)>> = Vec::new();
    for e in [numer, denom] {
        match trager::powers_of(e, x) {
            Ok(found) => powers.push(found),
            Err(PolyError::Value(_)) => {
                return Err(PolyError::NotImplemented(format!("{} is not a polynomial in {}", e, x)))
            }
            Err(error) => return Err(error),
        }
    }
    let coefficients: Vec<Basic> = powers.iter().flatten().map(|(_, c)| c.clone()).collect();
    let parameters: Vec<Basic> = parameters_of(&coefficients);
    if transcendental {
        if let Some(found) = new_parameters(&coefficients)? {
            // new parameters in place of the transcendental numbers and functions and of the radicals of parameters
            // (in the expanded coefficients, in which they were found)
            let replaced = |c: &Basic| -> PolyResult<Basic> {
                trager::replaced(&trager::replaced(c, &found.rule)?, &found.symbols_rule)
            };
            let rebuilt = |p: &[(i64, Basic)]| -> PolyResult<Basic> {
                let terms: Vec<Basic> = p
                    .iter()
                    .map(|(k, c)| mul(&[replaced(c)?, pow(x, &Basic::int(*k))?]))
                    .collect::<PolyResult<_>>()?;
                add(&terms)
            };
            let (top, bottom) = (rebuilt(&powers[0])?, rebuilt(&powers[1])?);
            return restored(&full_apart(&top, &bottom, x, false)?, &found.pairs);
        }
    }
    if !rational_in(&coefficients, &parameters) {
        return Err(PolyError::NotImplemented(format!(
            "the coefficients of {} are not rational functions of the parameters",
            denom
        )));
    }
    let numbers: Vec<Basic> = trager::algebraic_atoms(&coefficients);
    let decomposition = || -> PolyResult<Basic> {
        if numbers.is_empty() {
            let field = trager::parametric(&parameters);
            let (p, q) = (field.from_expr(numer, x)?, field.from_expr(denom, x)?);
            return full_over(&field.domain, &p.rep, &q.rep, x, &|c| field.expr(c), None, None);
        }
        if !parameters.is_empty() {
            return full_tower(numer, denom, x, &parameters, &numbers);
        }
        let field = trager::algebraic(&trager::NumberField::new(&numbers, trager::MAX_FIELD_DEGREE)?);
        let (p, q) = (field.from_expr(numer, x)?, field.from_expr(denom, x)?);
        full_over(&field.domain, &p.rep, &q.rep, x, &|c| field.expr(c), None, None)
    };
    decomposition().map_err(|error| match error {
        PolyError::Arithmetic(_) | PolyError::ZeroDivision(_) | PolyError::Value(_) | PolyError::Polys(..) => {
            PolyError::NotImplemented(format!(
                "the full partial fraction decomposition over the coefficients of {}: {}",
                denom, error
            ))
        }
        other => other,
    })
}

fn is_euler_number(e: &Basic) -> bool {
    matches!(e.head(), Head::Exp1)
}

/// A new parameter, the number or function it stands for and the rule which
/// replaces its powers.
type Substituted = (Basic, Basic, Vec<(Basic, Basic)>);

/// A new parameter `t` for the subexpressions of the coefficients which are
/// not rational functions of the parameters with algebraic coefficients, when
/// they are powers of one transcendental number or function `g`
/// ([`is_transcendental`]: `pi`; `exp(a)` and `exp(2*a)`, `t` and `t**2`):
/// `(t, g, rule)`, the rule replacing them by the powers of `t`; `None`
/// otherwise. `g` is transcendental over the rational functions of the other
/// parameters, so that the decomposition over them and `t` holds at `t = g`
/// (generically in the parameters, as for the others: no polynomial relation
/// of theirs vanishes there) (`_transcendental_parameter`).
fn transcendental_parameter(coefficients: &[Basic]) -> PolyResult<Option<Substituted>> {
    let others: Vec<Basic> = foreign_numbers_and_functions(coefficients)?;
    if others.is_empty() {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("_partfrac_t", &[]).0;
    if others.len() == 1 && is_transcendental(&others[0]) {
        return Ok(Some((t.clone(), others[0].clone(), vec![(others[0].clone(), t)])));
    }
    if !others
        .iter()
        .all(|p| p.is_function(Function::Exp) || is_euler_number(p))
    {
        return Ok(None);
    }
    // exp(q_i*u) is g**(q_i/s) for g = exp(s*u), s the gcd of the rational numbers q_i
    let mut base: Option<Basic> = None;
    let mut quotients: Vec<Rat> = Vec::new();
    for p in &others {
        let (q, m) = if is_euler_number(p) {
            (Basic::one(), Basic::one())
        } else {
            crate::core::expr::as_coeff_mul(&p.args()[0])
        };
        let Some(q) = q.as_rational().filter(|_| q.is_rational_class()).cloned() else {
            return Ok(None);
        };
        if *base.get_or_insert_with(|| m.clone()) != m {
            return Ok(None);
        }
        quotients.push(q);
    }
    let Some(base) = base else {
        return Ok(None);
    };
    let step: Rat = rat_from_parts(gcd_of(quotients.iter().map(numer)), lcm_of(quotients.iter().map(denom)));
    let argument: Basic = mul(&[Basic::from_rational(step.clone()), base])?;
    let g: Basic = crate::functions::elementary::exponential::exp(&argument)?;
    if !is_transcendental(&g) {
        return Ok(None);
    }
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (p, q) in others.iter().zip(&quotients) {
        let k: Rat = q / &step;
        if !rat_is_integer(&k) {
            return Ok(None);
        }
        rule.push((p.clone(), pow(&t, &Basic::from_rational(k))?));
    }
    Ok(Some((t, g, rule)))
}

/// The subexpressions of the coefficients which are neither rational functions
/// of the parameters nor algebraic numbers, each once, sorted by their strings.
fn foreign_numbers_and_functions(coefficients: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut others: Vec<Basic> = Vec::new();
    for c in coefficients {
        for part in foreign_parts(c) {
            if !others.contains(&part)
                && (!part.free_symbols().is_empty() || trager::algebraic_number(&part)?.is_none())
            {
                others.push(part);
            }
        }
    }
    others.sort_by_key(|p| p.to_string());
    Ok(others)
}

/// The value of an exponent `p/q`, `q > 1`, of a power `e`.
fn radical_exponent(e: &Basic) -> Option<Rat> {
    if !e.is_pow() || !e.args()[1].is_rational_class() {
        return None;
    }
    e.args()[1].as_rational().filter(|r| !rat_is_integer(r)).cloned()
}

/// New parameters: each with the expression it stands for, the rule replacing
/// the subexpressions by their powers, and the rule (applied after it)
/// replacing the parameters whose radicals are replaced.
#[derive(Debug, Default)]
struct NewParameters {
    pairs: Vec<(Basic, Basic)>,
    rule: Vec<(Basic, Basic)>,
    symbols_rule: Vec<(Basic, Basic)>,
}

impl NewParameters {
    /// (names of their own: the rings of the decomposition know their
    /// generators by name, and two `Dummy('t')` were one generator, `pi` and `E`
    /// the same number)
    fn fresh(&self) -> Basic {
        crate::core::symbol::Dummy::new(&format!("_partfrac_t{}", self.pairs.len()), &[]).0
    }
}

/// New parameters for the subexpressions of the coefficients which are not
/// rational functions of the parameters with algebraic coefficients; `None` when
/// they are not such. They are:
///
/// * the transcendental numbers and functions of [`transcendental_parameter`],
///   several together under Schanuel's conjecture (`settings.assume_schanuel`):
///   `pi`, the powers of one exponential of a rational number (`E`,
///   `exp(1/2)`), one logarithm of a rational number, and at most one function of
///   the parameters (the powers of one exponential, or one logarithm), which is
///   transcendental over the rational functions of the parameters with complex
///   coefficients; `pi` and `E` are then algebraically independent over the
///   rational functions of the parameters, so that the decomposition over them
///   holds at their values, as for the single ones;
/// * the radicals `a**(p/q)` of a parameter `a` found in no other such
///   subexpression: `t = a**(1/n)`, `n` the least common multiple of the `q`, and
///   `a = t**n` everywhere, the principal roots: the decomposition over `QQ(t)`
///   is an identity of rational functions which holds at `t = a**(1/n)`, whose
///   `n`-th power is `a` for every complex `a` (`_new_parameters`).
fn new_parameters(coefficients: &[Basic]) -> PolyResult<Option<NewParameters>> {
    if let Some((t, g, rule)) = transcendental_parameter(coefficients)? {
        return Ok(Some(NewParameters {
            pairs: vec![(t, g)],
            rule,
            symbols_rule: Vec::new(),
        }));
    }
    let others: Vec<Basic> = foreign_numbers_and_functions(coefficients)?;
    if others.is_empty() {
        return Ok(None);
    }
    let radical_of_symbol = |p: &Basic| -> Option<Rat> { radical_exponent(p).filter(|_| p.args()[0].is_symbol()) };
    let mut radicals: Vec<(Basic, Vec<(Basic, Rat)>)> = Vec::new();
    let mut exponentials: Vec<(Basic, Vec<(Basic, Rat)>)> = Vec::new();
    let mut logarithms: Vec<Basic> = Vec::new();
    let mut pis: Vec<Basic> = Vec::new();
    let insert = |groups: &mut Vec<(Basic, Vec<(Basic, Rat)>)>, key: Basic, member: (Basic, Rat)| match groups
        .iter_mut()
        .find(|(k, _)| *k == key)
    {
        Some((_, members)) => members.push(member),
        None => groups.push((key, vec![member])),
    };
    for p in &others {
        if let Some(exponent) = radical_of_symbol(p) {
            insert(&mut radicals, p.args()[0].clone(), (p.clone(), exponent));
        } else if p.is_function(Function::Exp) || is_euler_number(p) {
            let (q, base) = if is_euler_number(p) {
                (Basic::one(), Basic::one())
            } else {
                crate::core::expr::as_coeff_mul(&p.args()[0])
            };
            let Some(q) = q.as_rational().filter(|_| q.is_rational_class()).cloned() else {
                return Ok(None);
            };
            insert(&mut exponentials, base, (p.clone(), q));
        } else if p.is_function(Function::Log) && is_transcendental(p) {
            logarithms.push(p.clone());
        } else if matches!(p.head(), Head::Pi) {
            pis.push(p.clone());
        } else {
            return Ok(None);
        }
    }
    let bases = || exponentials.iter().map(|(base, _)| base).chain(&logarithms);
    let functions: usize = bases().filter(|g| !g.free_symbols().is_empty()).count();
    let constants: usize = pis.len() + bases().filter(|g| g.free_symbols().is_empty()).count();
    if functions > 1 || logarithms.len() > 1 || (constants > 1 && !crate::settings::settings().assume_schanuel) {
        return Ok(None);
    }
    // the radicals of a parameter found in no other subexpression (exp(a) beside sqrt(a) is refused)
    for p in others.iter().filter(|p| radical_of_symbol(p).is_none()) {
        let inside = p.free_symbols();
        if radicals.iter().any(|(s, _)| inside.contains(s)) {
            return Ok(None);
        }
    }
    let mut found: NewParameters = NewParameters::default();
    radicals.sort_by_key(|(symbol, _)| crate::core::symbol::name_key(symbol));
    for (symbol, members) in &radicals {
        let index: Int = lcm_of(members.iter().map(|(_, r)| denom(r)));
        let t: Basic = found.fresh();
        for (power, r) in members {
            let k: Rat = r * Rat::from(index.clone());
            found.rule.push((power.clone(), pow(&t, &Basic::from_rational(k))?));
        }
        let of_index: Rat = Rat::from(index);
        found
            .symbols_rule
            .push((symbol.clone(), pow(&t, &Basic::from_rational(of_index.clone()))?));
        let root: Basic = pow(symbol, &Basic::from_rational(Rat::ONE / of_index))?;
        found.pairs.push((t, root));
    }
    exponentials.sort_by_key(|(base, _)| base.to_string());
    for (base, members) in &exponentials {
        let step: Rat = rat_from_parts(
            gcd_of(members.iter().map(|(_, q)| numer(q))),
            lcm_of(members.iter().map(|(_, q)| denom(q))),
        );
        let argument: Basic = mul(&[Basic::from_rational(step.clone()), base.clone()])?;
        let g: Basic = crate::functions::elementary::exponential::exp(&argument)?;
        if !is_transcendental(&g) {
            return Ok(None);
        }
        let t: Basic = found.fresh();
        for (p, q) in members {
            let k: Rat = q / &step;
            if !rat_is_integer(&k) {
                return Ok(None);
            }
            found.rule.push((p.clone(), pow(&t, &Basic::from_rational(k))?));
        }
        found.pairs.push((t, g));
    }
    for g in pis.into_iter().chain(logarithms) {
        let t: Basic = found.fresh();
        found.rule.push((g.clone(), t.clone()));
        found.pairs.push((t, g));
    }
    Ok(Some(found))
}

/// `e` with each `g` back in place of its parameter `t` (the `RootSum` nodes
/// rebuilt, not evaluated: their sums over the roots of rational functions
/// would be summed) (`_restored`).
fn restored(e: &Basic, pairs: &[(Basic, Basic)]) -> PolyResult<Basic> {
    use super::rootoftools::{node, parts};
    let back: Vec<(Basic, Basic)> = pairs.to_vec();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for sum in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::RootSum))) {
        let (f, var, body, variable) = parts(&sum);
        let rebuilt: Basic = node(
            &trager::replaced(f, &back)?,
            var,
            &trager::replaced(body, &back)?,
            variable,
        );
        rule.push((sum.clone(), rebuilt));
    }
    rule.extend(back);
    trager::replaced(e, &rule)
}

/// The largest subexpressions of the coefficient `e` which are not built from
/// symbols, rational numbers and algebraic numbers by sums, products and
/// integer powers (`pi`, `exp(a)`, `sqrt(a)`) (`_foreign_parts`).
fn foreign_parts(e: &Basic) -> Vec<Basic> {
    if e.is_symbol() || e.is_rational_class() || matches!(e.head(), Head::ImaginaryUnit) {
        return Vec::new();
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().flat_map(foreign_parts).collect();
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        let integer: bool = exponent.is_integer_value();
        if integer || (exponent.is_rational_class() && base.free_symbols().is_empty()) {
            let inner: Vec<Basic> = foreign_parts(base);
            return if !inner.is_empty() && !integer {
                vec![e.clone()]
            } else {
                inner
            };
        }
    }
    vec![e.clone()]
}

/// Whether `e` is a number or a function of the parameters known to be
/// transcendental over the rational functions of the parameters with algebraic
/// coefficients: `pi`, `E`, `exp(r)` and `log(r)` of a rational number `r` (not
/// 0, not 1 for `log`; Lindemann and Weierstrass), `exp(u)` and `log(u)` of a
/// rational function `u` of the parameters which is not constant
/// (`_transcendental`).
fn is_transcendental(e: &Basic) -> bool {
    if matches!(e.head(), Head::Pi) || is_euler_number(e) {
        return true;
    }
    let exponential: bool = e.is_function(Function::Exp);
    if !exponential && !e.is_function(Function::Log) {
        return false;
    }
    let u: &Basic = &e.args()[0];
    if let Some(r) = u.as_rational().filter(|_| u.is_rational_class()) {
        return !r.is_zero() && (exponential || (!rat_is_negative(r) && !r.is_one()));
    }
    let symbols: Vec<Basic> = trager::symbols(u);
    !symbols.is_empty() && foreign_parts(u).is_empty() && trager::is_rational_function(u, &symbols)
}

/// The decomposition of `e` whose coefficients have parameters and algebraic
/// numbers together (`1/((x**2 + a)*(x - I))`, sympy-extras issue 77): the
/// denominator factored over the number field in all the symbols, and the
/// numerators from a linear system; generic in the parameters. `None` when it
/// does not apply (`_parametric_ext_apart`).
fn parametric_ext_apart(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut parameters: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|s| s.is_symbol() && s != x)
        .collect();
    parameters.sort_by_key(crate::core::symbol::name_key);
    if parameters.is_empty() {
        return Ok(None);
    }
    let system: ParametricSystem = match parametric_system(e, x, &parameters) {
        Ok(Some(system)) => system,
        Ok(None) => return Ok(None),
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed | PolysErrorKind::PolynomialError, _))
        | Err(PolyError::NotImplemented(_) | PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let ParametricSystem {
        lead,
        parts,
        extra,
        places,
        values,
    } = system;
    let mut result: Vec<Basic> = Vec::new();
    for (i, value) in values[..extra].iter().enumerate() {
        result.push(mul(&[value.clone(), pow(x, &Basic::int(i as i64))?])?);
    }
    let mut result: Basic = add(&result)?;
    // (in the order of the first unknown of each numerator)
    let mut numerators: Vec<((usize, usize), Basic)> = Vec::new();
    for (value, (index, power, i)) in values[extra..].iter().zip(&places) {
        let term: Basic = mul(&[value.clone(), pow(x, &Basic::int(*i as i64))?])?;
        match numerators.iter_mut().find(|(key, _)| *key == (*index, *power)) {
            Some((_, numerator)) => *numerator = add(&[numerator.clone(), term])?,
            None => numerators.push(((*index, *power), term)),
        }
    }
    for ((index, power), numerator) in numerators {
        if is_zero(&numerator) {
            continue;
        }
        let term: Basic = mul(&[numerator, pow(&parts[index].0, &Basic::int(-(power as i64)))?])?;
        result = add(&[result, term])?;
    }
    let scale: Basic = pow(&lead, &Basic::negative_one())?;
    if lead == Basic::one() || !result.is_add() {
        return mul(&[scale, result]).map(Some);
    }
    let scaled: Vec<Basic> = result
        .args()
        .iter()
        .map(|t| mul(&[scale.clone(), t.clone()]))
        .collect::<PolyResult<_>>()?;
    add(&scaled).map(Some)
}

/// The solved linear system of [`parametric_ext_apart`]: the factor of the
/// denominator free of the variable, its factors `(g, multiplicity, degree)`,
/// the number of the coefficients of the quotient, the place `(factor, power,
/// exponent)` of every other unknown, and the values of the unknowns.
struct ParametricSystem {
    lead: Basic,
    parts: Vec<(Basic, usize, usize)>,
    extra: usize,
    places: Vec<(usize, usize, usize)>,
    values: Vec<Basic>,
}

fn parametric_system(e: &Basic, x: &Basic, parameters: &[Basic]) -> PolyResult<Option<ParametricSystem>> {
    use crate::core::function::expand_default as expand;
    use crate::integrals::trager::powers_of;
    use crate::matrices::dense::ExprMatrix;
    let int = |n: usize| Basic::int(n as i64);
    let (numer, denom) = crate::core::expr::as_numer_denom(e)?;
    let mut gens: Vec<Basic> = vec![x.clone()];
    gens.extend(parameters.iter().cloned());
    let (mut lead, factors) = super::numberfieldpolys::ext_factor_list_expr(&expand(&denom)?, &gens, &[])?;
    let top: Vec<(i64, Basic)> = powers_of(&expand(&numer)?, x)?;
    let mut parts: Vec<(Basic, usize, usize)> = Vec::new();
    for (g, k) in &factors {
        if g.has(x) {
            let degree: i64 = powers_of(g, x)?.iter().map(|(d, _)| *d).max().unwrap_or(0);
            parts.push((g.clone(), *k, degree as usize));
        } else {
            lead = mul(&[lead, pow(g, &int(*k))?])?;
        }
    }
    let size: usize = parts.iter().map(|(_, k, d)| k * d).sum();
    if size == 0 {
        return Ok(None);
    }
    let whole: Vec<Basic> = parts
        .iter()
        .map(|(g, k, _)| pow(g, &int(*k)))
        .collect::<PolyResult<_>>()?;
    // the unknowns: the quotient, and for each power of a factor a numerator of lower degree
    let highest: usize = top.iter().map(|(d, _)| *d).max().unwrap_or(0) as usize;
    let extra: usize = (highest + 1).saturating_sub(size);
    let mut columns: Vec<Basic> = Vec::new();
    for i in 0..extra {
        columns.push(mul(&[pow(x, &int(i))?, mul(&whole)?])?);
    }
    let mut places: Vec<(usize, usize, usize)> = Vec::new();
    for (index, (g, k, d)) in parts.iter().enumerate() {
        let others: Vec<Basic> = whole
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != index)
            .map(|(_, h)| h.clone())
            .collect();
        let others: Basic = mul(&others)?;
        for power in 1..=*k {
            for i in 0..*d {
                columns.push(mul(&[pow(x, &int(i))?, others.clone(), pow(g, &int(k - power))?])?);
                places.push((index, power, i));
            }
        }
    }
    let entry = |powers: &[(i64, Basic)], i: usize| -> Basic {
        powers
            .iter()
            .find(|(d, _)| *d == i as i64)
            .map_or_else(Basic::zero, |(_, c)| c.clone())
    };
    let entries: Vec<Vec<(i64, Basic)>> = columns
        .iter()
        .map(|c| powers_of(&expand(c)?, x))
        .collect::<PolyResult<_>>()?;
    let rows: usize = size + extra;
    let matrix: Vec<Vec<Basic>> = (0..rows)
        .map(|i| entries.iter().map(|c| entry(c, i)).collect())
        .collect();
    let right: ExprMatrix = ExprMatrix::column((0..rows).map(|i| entry(&top, i)).collect());
    let solved = crate::matrices::linalg::linear_solve(&ExprMatrix::from_rows(&matrix)?, &right)?;
    let Some(solved) = solved.filter(|s| s.is_unique()) else {
        return Ok(None);
    };
    let values: Vec<Basic> = (0..columns.len()).map(|i| solved.particular.at(i, 0).clone()).collect();
    Ok(Some(ParametricSystem {
        lead,
        parts,
        extra,
        places,
        values,
    }))
}

/// `numer/denom` cancelled as polynomials in `gens`; `CoercionFailed` over
/// `EX`: algebraic coefficients (`sqrt(2)`) are taken over their number field.
fn over_domain(numer: &Basic, denom: &Basic, gens: &[Basic]) -> PolyResult<(Basic, Poly, Poly)> {
    let in_ex = |p: &Poly| -> PolyResult<PolyError> {
        Ok(polys_error(
            PolysErrorKind::CoercionFailed,
            format!("the coefficients of {} are in EX", p.to_str()?),
        ))
    };
    let (top, bottom) = (Poly::new(numer, gens)?, Poly::new(denom, gens)?);
    if top.is_ex() || bottom.is_ex() {
        // (before the cancellation over EX, which took minutes)
        return Err(in_ex(&bottom)?);
    }
    let found: (Basic, Poly, Poly) = top.cancel(&bottom)?;
    if found.2.is_ex() {
        return Err(in_ex(&found.2)?);
    }
    Ok(found)
}

/// `term` with the bases of its denominator, polynomials in `x`, made monic
/// and their leading coefficients moved to the numerator: the rational
/// numbers of floats have large denominators, which were left in the floats
/// of the result (`-6.9e15*(x - 1)/(1.8e16*x**2 + 5.4e15)`)
/// (`_monic_denominators`).
fn monic_denominators(term: &Basic, x: &Basic) -> PolyResult<Basic> {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(term)?;
    if !denominator.has(x) {
        return Ok(term.clone());
    }
    let factors: Vec<Basic> = if denominator.is_mul() {
        denominator.args().to_vec()
    } else {
        vec![denominator]
    };
    let mut scale: Basic = Basic::one();
    let mut parts: Vec<Basic> = Vec::new();
    for f in factors {
        let (base, exponent): (Basic, Basic) = if f.is_pow() {
            (f.args()[0].clone(), f.args()[1].clone())
        } else {
            (f.clone(), Basic::one())
        };
        if !base.has(x)
            || !exponent.is_integer_value()
            || !crate::integrals::trager::is_polynomial(&base, std::slice::from_ref(x))
        {
            scale = mul(&[scale, f])?;
            continue;
        }
        let lc: Basic = Poly::new(&base, std::slice::from_ref(x))?.LC()?;
        scale = mul(&[scale, pow(&lc, &exponent)?])?;
        let monic: Basic = crate::core::function::expand_default(&mul(&[base, pow(&lc, &Basic::negative_one())?])?)?;
        parts.push(pow(&pow(&monic, &exponent)?, &Basic::negative_one())?);
    }
    let mut product: Vec<Basic> = vec![mul(&[numerator, pow(&scale, &Basic::negative_one())?])?];
    product.extend(parts);
    mul(&product)
}

/// The decomposition `inner` of `e` with its floats as the rational numbers
/// they store, written back with floats of the largest precision; `None`
/// when `e` has no float.
fn apart_of_floats(
    e: &Basic,
    x: Option<&Basic>,
    inner: &dyn Fn(&Basic) -> PolyResult<Basic>,
) -> PolyResult<Option<Basic>> {
    let digits: Option<i64> = e
        .preorder()
        .iter()
        .filter_map(|atom| atom.float_precision())
        .map(crate::core::float::prec_to_dps)
        .max();
    let Some(digits) = digits else {
        return Ok(None);
    };
    let mut exact: Basic = inner(&crate::core::evalf::floats_as_rationals(e))?;
    if let Some(variable) = x.filter(|x| x.is_symbol()) {
        let terms: Vec<Basic> = if exact.is_add() {
            exact.args().to_vec()
        } else {
            vec![exact]
        };
        let monic: Vec<Basic> = terms
            .iter()
            .map(|term| monic_denominators(term, variable))
            .collect::<PolyResult<_>>()?;
        exact = add(&monic)?;
    }
    crate::core::evalf::evalf(&exact, usize::try_from(digits).unwrap_or(1), &[]).map(Some)
}

/// [`apart`] with `full`: the full decomposition over `QQ`, or
/// [`full_apart`].
fn apart_full(e: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    let not_implemented = |m: String| PolyError::NotImplemented(m);
    let (numer, denom) = crate::core::expr::as_numer_denom(e)?;
    let variable: Basic = match x {
        Some(x) => x.clone(),
        None => {
            // (the generators, for the errors of their search)
            common_gens(&numer, &denom)?;
            let mut symbols: Vec<Basic> = crate::integrals::trager::symbols(e);
            if symbols.len() != 1 {
                return Err(not_implemented(
                    "the full partial fraction decomposition in several variables".to_string(),
                ));
            }
            symbols.remove(0)
        }
    };
    if !variable.is_symbol() {
        return Err(not_implemented(format!(
            "the full partial fraction decomposition in {}",
            variable
        )));
    }
    let gens: &[Basic] = std::slice::from_ref(&variable);
    let cancelled_polys = || -> PolyResult<(Basic, Poly, Poly)> { over_domain(&numer, &denom, gens) };
    let (common, p, q) = match cancelled_polys() {
        Ok(found) => found,
        Err(PolyError::Polys(..)) => return full_apart(&numer, &denom, &variable, true),
        Err(error) => return Err(error),
    };
    let (polynomial, p) = p.div(&q)?;
    let (Some(dense_p), Some(dense_q)) = (dense_qq(&p)?, dense_qq(&q)?) else {
        return full_apart(&numer, &denom, &variable, true);
    };
    let proper: Basic = if dup_degree(&dense_q) <= 1 {
        mul(&[p.as_expr()?, pow(&q.as_expr()?, &Basic::negative_one())?])?
    } else {
        let to_expr = |c: &Rat| -> PolyResult<Basic> { Ok(Basic::from_rational(c.clone())) };
        full_decomposition(&dense_p, &dense_q, &variable, &QQ, &to_expr, None, None, false, None)?
    };
    mul(&[common, add(&[polynomial.as_expr()?, proper])?])
}

/// The decomposition over the number field of `atoms` and of the algebraic
/// coefficients; `None` when there is no algebraic number, a coefficient is
/// not one, or `x` is not given and `e` has several symbols (`_ext_apart`).
fn number_field_apart(e: &Basic, x: Option<&Basic>, atoms: &[Basic]) -> PolyResult<Option<Basic>> {
    let variable: Basic = match x {
        Some(x) => x.clone(),
        None => {
            let symbols: Vec<Basic> = e.free_symbols().into_iter().collect();
            if symbols.len() != 1 {
                return Ok(None);
            }
            symbols[0].clone()
        }
    };
    match super::numberfieldpolys::ext_apart(e, &variable, atoms) {
        Ok(found) => Ok(Some(found)),
        Err(e) if super::numberfieldpolys::outside_number_field(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The generic decomposition `generic` of `e` with a case for each isolated
/// value of the parameters where it is undefined, or where the polynomial of
/// one of its `RootSum` loses its degree (the sum over its roots is defined
/// there and misses the roots gone to infinity: `1/(a*x**2 + I)` is
/// `I*RootSum(_a**2*a + I, ...)/2`, whose sum over the roots of the constant
/// `I` at `a = 0` is 0 and not `-I`); the decomposition at a value with the
/// cases of the parameters left. Elsewhere the generic form is the
/// decomposition: it is an identity of rational functions in the parameters,
/// whose value at a point where its denominators do not vanish is the value of
/// `e` there (`_with_cases`).
fn with_cases(
    e: &Basic,
    generic: Basic,
    x: Option<&Basic>,
    full: bool,
    extension: &Extension,
    gaussian: bool,
) -> PolyResult<Basic> {
    use super::rootoftools::{parts, polynomial_coefficients};
    use crate::special_values::{replaced, with_special_values, Point};
    let Some(variable) = x else {
        return Ok(generic);
    };
    let mut parameters: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|s| s.is_symbol() && s != variable)
        .collect();
    parameters.sort_by_key(crate::core::symbol::name_key);
    if parameters.is_empty() {
        return Ok(generic);
    }
    let at = |point: &Point| -> PolyResult<Option<Basic>> {
        let g: Basic = replaced(e, point)?;
        let undefined: bool = [Basic::nan(), Basic::zoo(), Basic::oo()].iter().any(|v| g.has(v));
        Ok(if undefined { None } else { Some(g) })
    };
    let compute = |point: &Point, _assumptions: &[Basic]| -> PolyResult<Option<Basic>> {
        let Some(g) = at(point)? else {
            return Ok(None);
        };
        match apart_cases(&g, x, full, extension, gaussian) {
            Ok(found) => Ok(Some(found)),
            Err(error) if declined(&error, true) => Ok(None),
            Err(error) => Err(error),
        }
    };
    let degenerate = |branch: &Basic| -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        for sum in branch.atoms(Some(&|n: &Basic| matches!(n.head(), Head::RootSum))) {
            let (f, _, _, t) = parts(&sum);
            let (numerator, _) = crate::core::expr::as_numer_denom(&cancelled(f)?)?;
            if let Some(lead) = polynomial_coefficients(&numerator, t)?.first() {
                if !lead.free_symbols().is_empty() {
                    if radicals_of_parameters(lead).is_empty() {
                        found.push(lead.clone());
                    } else {
                        found.extend(radical_zeros(lead)?);
                    }
                }
            }
        }
        // the zeros of the denominators with radicals of the parameter, those at which a**(1/n) is not real as well
        // (sqrt(a) - I vanishes at a = -1, which special_points does not find)
        for term in crate::core::expr::terms_of(branch) {
            for factor in crate::core::expr::factors_of(&crate::core::expr::as_numer_denom(&term)?.1) {
                if radicals_of_parameters(&factor).is_empty() {
                    continue;
                }
                for zero in radical_zeros(&factor)? {
                    if !found.contains(&zero) {
                        found.push(zero);
                    }
                }
            }
        }
        Ok(found)
    };
    if parameters.len() > 1 && !radicals_of_parameters(&generic).is_empty() {
        // (the zeros of sqrt(a) - b, or of sqrt(a) - I*b at a = -b**2 for b >= 0 only, are not found: the generic
        // form of 1/((x - sqrt(a))*(x - b)) had no case at b = sqrt(a))
        return Err(PolyError::NotImplemented(format!(
            "the cases of the decomposition {} with radicals of parameters beside other parameters",
            generic
        )));
    }
    let defined = |point: &Point| -> bool {
        at(point).map(|g| g.is_some()).unwrap_or_else(|_| {
            crate::timeout::check_infallible();
            false
        })
    };
    with_special_values(
        &generic,
        &parameters,
        &[],
        &compute,
        Some(&defined),
        false,
        None,
        true,
        Some(&degenerate),
        false,
        &[],
    )
}

/// The radicals `b**(p/q)` in `e` whose base `b` has symbols (`sqrt(a)`, `(a +
/// 1)**(1/3)`) (`_radicals_of_parameters`).
fn radicals_of_parameters(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = e
        .atoms(Some(&|n: &Basic| n.is_pow()))
        .into_iter()
        .filter(|p| radical_exponent(p).is_some() && !p.args()[0].free_symbols().is_empty())
        .collect();
    found.sort_by_key(|p| p.to_string());
    found
}

/// For `e` with radicals of its only parameter `a`
/// ([`radicals_of_parameters`]), the polynomials `a - v` of the real values `v`
/// at which `e` vanishes, the roots being principal: with `t_i` for the root of
/// index `n_i` of each base `b_i`, the real roots of the numerator of `e` in the
/// `t_i` with the `t_i` eliminated by the resultants with `t_i**n_i - b_i` (the
/// product of its values at all the roots), those at which `e` itself vanishes;
/// `sqrt(a) - I` vanishes at `a = -1`, which
/// [`crate::special_values::special_points`] does not find (`_radical_zeros`).
fn radical_zeros(e: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::special_values::{special_points, undefined_at, Point};
    let symbols: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    let radicals: Vec<Basic> = radicals_of_parameters(e);
    let [symbol] = symbols.as_slice() else {
        return Ok(Vec::new());
    };
    if radicals.is_empty() {
        return Ok(Vec::new());
    }
    let mut indices: Vec<(Basic, Int)> = Vec::new();
    for p in &radicals {
        let Some(r) = radical_exponent(p) else {
            continue;
        };
        let base: &Basic = &p.args()[0];
        match indices.iter_mut().find(|(b, _)| b == base) {
            Some((_, n)) => *n = lcm(n, &denom(&r)),
            None => indices.push((base.clone(), denom(&r))),
        }
    }
    indices.sort_by_key(|(base, _)| base.to_string());
    let name: String = crate::core::symbol::name_key(symbol);
    // the base, the index and the new symbol of each root
    let roots: Vec<(Basic, Int, Basic)> = indices
        .into_iter()
        .enumerate()
        .map(|(k, (base, n))| {
            let t: Basic = crate::core::symbol::Dummy::new(&format!("_partfrac_root{}_of_{}", k, name), &[]).0;
            (base, n, t)
        })
        .collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for p in &radicals {
        let Some(r) = radical_exponent(p) else {
            continue;
        };
        if let Some((_, n, t)) = roots.iter().find(|(base, _, _)| *base == p.args()[0]) {
            let k: Rat = r * Rat::from(n.clone());
            rule.push((p.clone(), pow(t, &Basic::from_rational(k))?));
        }
    }
    let (numerator, _) = crate::core::expr::as_numer_denom(&cancelled(&trager::replaced(e, &rule)?)?)?;
    let mut generators: Vec<Basic> = vec![symbol.clone()];
    generators.extend(roots.iter().map(|(_, _, t)| t.clone()));
    if !radicals_of_parameters(&numerator).is_empty() || !trager::is_polynomial(&numerator, &generators) {
        return Ok(Vec::new());
    }
    let mut norm: Basic = numerator;
    for (base, n, t) in &roots {
        let power: Basic = pow(t, &Basic::from_rational(Rat::from(n.clone())))?;
        let relation: Basic = crate::core::add::sub(&power, base)?;
        norm = super::polytools::resultant_expr(&norm, &relation, std::slice::from_ref(t))?;
    }
    let inverse = |v: &Basic| -> PolyResult<Basic> { pow(v, &Basic::negative_one()) };
    let mut zeros: Vec<Basic> = Vec::new();
    for point in special_points(&inverse(&norm)?, std::slice::from_ref(symbol), &[], None)? {
        let Some((_, value)) = point.iter().find(|(s, _)| s == symbol).cloned() else {
            continue;
        };
        let at: Point = vec![(symbol.clone(), value.clone())];
        if undefined_at(&inverse(e)?, &at)? {
            zeros.push(crate::core::add::sub(symbol, &value)?);
        }
    }
    Ok(zeros)
}

/// [`apart_ext`] with cases for the isolated real values of the parameters
/// (`apart(..., cases=True)`): the decomposition is the generic one for the
/// values of the parameters (the other symbols) in general position, as
/// SymPy's and Mathematica's: that of `1/((x - a)*(x - 1))` divides by `a -
/// 1`, where two roots of the denominator meet. Here the isolated real values
/// where the generic form is undefined, or where the denominator of a
/// `RootSum` loses its degree, get cases of their own before it, each the
/// decomposition of `e` at the value (with the cases of the parameters left).
/// The values are those of [`crate::special_values::with_special_values`]:
/// real (those of complex parameters, `a = I` for `1/((x - I*a)*(x + 1))`, are
/// not listed), within its budget (docs/conventions.md, "Cases of apart"). With
/// radicals of one parameter (`full`) the real values where a denominator
/// vanishes are found through the norm over the radicals, so that those where
/// the principal root is not real count too (`sqrt(a) = I` at `a = -1`); with
/// radicals of a parameter beside other parameters the cases are
/// `NotImplemented` (the case `b = sqrt(a)` of `1/((x - sqrt(a))*(x - b))` is not
/// a point of the parameters which the special values find).
pub fn apart_cases(
    e: &Basic,
    x: Option<&Basic>,
    full: bool,
    extension: &Extension,
    gaussian: bool,
) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    let generic: Basic = apart_ext(e, x, full, extension, gaussian)?;
    with_cases(e, generic, x, full, extension, gaussian)
}

/// [`apart`] over the number field of the options `extension` and `gaussian`
/// and of the algebraic coefficients (`apart(..., extension=, gaussian=)`).
pub fn apart_ext(e: &Basic, x: Option<&Basic>, full: bool, extension: &Extension, gaussian: bool) -> PolyResult<Basic> {
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    if let Some(found) = apart_of_floats(e, x, &|exact| apart_ext(exact, x, full, extension, gaussian))? {
        return Ok(found);
    }
    let commutative: bool = !crate::core::expr::is_false(e, crate::core::assumptions::Predicate::commutative);
    if !full && commutative {
        if let Some(atoms) = extension_option(extension, gaussian)? {
            if let Some(found) = number_field_apart(e, x, &atoms)? {
                return Ok(found);
            }
        }
    }
    apart(e, x, full)
}

/// The partial fraction decomposition of `e` in `x` (the only generator
/// when `x` is `None`), with `full` Bronstein's full decomposition (sums over
/// the roots of the square-free factors of the denominator); non-commutative
/// and multivariate decompositions are `NotImplemented`.
pub fn apart(e: &Basic, x: Option<&Basic>, full: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    if let Some(found) = apart_of_floats(e, x, &|exact| apart(exact, x, full))? {
        return Ok(found);
    }
    if crate::core::expr::is_false(e, crate::core::assumptions::Predicate::commutative) {
        return Err(PolyError::NotImplemented(
            "apart of noncommutative expressions is not ported yet".to_string(),
        ));
    }
    if full {
        return apart_full(e, x);
    }
    let (numer, denom) = crate::core::expr::as_numer_denom(e)?;
    let gens: Vec<Basic> = match x {
        Some(x) => vec![x.clone()],
        None => common_gens(&numer, &denom)?,
    };
    if x.is_none() && gens.iter().any(crate::core::assumptions::is_number) {
        return number_field_apart(e, x, &[])?.ok_or_else(|| {
            polys_error(
                PolysErrorKind::CoercionFailed,
                "algebraic coefficients with parameters are not ported yet".to_string(),
            )
        });
    }
    if gens.len() > 1 {
        let c: Basic = cancelled(e)?;
        if c != *e {
            return apart(&c, x, full);
        }
        return Err(PolyError::NotImplemented(
            "multivariate partial fraction decomposition".to_string(),
        ));
    }
    let cancelled_polys = || -> PolyResult<(Basic, Poly, Poly)> { over_domain(&numer, &denom, &gens) };
    let (common, p, q) = match cancelled_polys() {
        Ok(found) => found,
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed, m)) => {
            if let Some(found) = number_field_apart(e, x, &[])? {
                return Ok(found);
            }
            let mut found: Option<Basic> = None;
            if gens[0].is_symbol() {
                found = parametric_ext_apart(e, &gens[0])?;
                if found.is_none() {
                    // (the algebraic numbers in the numerator only; the linear system not solved)
                    found = tower_apart(e, &gens[0])?;
                }
            }
            return found.ok_or_else(|| polys_error(PolysErrorKind::CoercionFailed, m));
        }
        Err(error) => return Err(error),
    };
    let (polynomial, p) = p.div(&q)?;
    let partial: Basic = if q.degree(0)? <= 1 {
        mul(&[p.as_expr()?, pow(&q.as_expr()?, &Basic::negative_one())?])?
    } else {
        undetermined_coefficients(&p, &q)?
    };
    let parts: Vec<Basic> = if partial.is_add() {
        partial.args().to_vec()
    } else {
        vec![partial]
    };
    let mut terms: Vec<Basic> = Vec::new();
    for t in parts {
        terms.push(factor(&t, &[], false, true)?);
    }
    mul(&[common, add(&[polynomial.as_expr()?, add(&terms)?])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `QQ(a, b)(theta)` with `theta**3 = 2`: products and the inverses by the
    /// fraction-free elimination (`test_tower_field_arithmetic`).
    #[test]
    fn tower_field_arithmetic() {
        let r: IntegerPolynomials = SparsePolynomialRing::sympy(ZZ, vec!["a".to_string(), "b".to_string()]);
        let k = TowerField::new(r.clone(), vec![int(1), int(0), int(0), int(-2)]);
        let gens: Vec<IntegerPolynomial> = r.ring.gens();
        let (a, b): (&IntegerPolynomial, &IntegerPolynomial) = (&gens[0], &gens[1]);
        // 2*a**2 - b
        let denominator: IntegerPolynomial = a.mul(a).mul_ground(&int(2)).sub(b);
        let u: TowerElement = k
            .element(vec![a.clone(), r.from_int(3), a.add(b)], denominator)
            .unwrap();
        let v: TowerElement = k.element(vec![r.one(), r.zero()], r.one()).unwrap();
        assert_eq!(k.mul(&v, &k.mul(&v, &v)), k.from_int(2));
        let w: TowerElement = k.element(vec![a.mul(a), b.clone()], r.one()).unwrap();
        for e in [u.clone(), k.add(&u, &v), k.mul(&u, &u), w] {
            assert!(k.is_one(&k.mul(&e, &k.invert(&e).unwrap())));
        }
        assert!(k.is_zero(&k.sub(&k.add(&u, &v), &k.add(&v, &u))));
        // modulo x**2 + theta*x + a: f*f**(-1) = 1
        let d: Vec<TowerElement> = vec![k.one(), v.clone(), k.from_ring(a.clone())];
        let f: Vec<TowerElement> = vec![u, k.from_ring(b.clone())];
        let inverse: Vec<TowerElement> = k.invert_mod(&f, &d).unwrap();
        assert_eq!(dup_rem(&dup_mul(&f, &inverse, &k), &d, &k).unwrap(), vec![k.one()]);
    }
}
