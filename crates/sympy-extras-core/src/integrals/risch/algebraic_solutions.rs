//! Port of `sympy_extras/integrals/risch/algebraic_solutions.py`: a proof that a first
//! order differential equation `theta' == F(x, theta)` has no algebraic solution, by the
//! residue theorem on the curve of a hypothetical one: the special polynomials of
//! nonlinear monomials `Dt == F(x, t)` over `QQ(x)` whose `Sirr` is then empty.
//!
//! The special irreducible polynomials of a monomial `t` over `k == QQ(x)` (`p | Dp`,
//! Definition 3.4.2 of Bronstein's book) are those whose roots are algebraic solutions
//! over `k` of `theta' == F(x, theta) == Sum(d_i*theta**i)` (`Dt == F(x, t)`, of degree
//! `delta >= 2`). This module proves, when it can, that there is none, for `d_delta` a
//! nonzero rational number and `d_i` in `QQ[x]`, `d_0 != 0`.
//!
//! Let `theta` be such a solution, of degree `m` over `Qbar(x)`, and `X` the curve of
//! `Qbar(x, theta)`. The differential `eta == d_delta*theta**(delta - 1)*dx` has residues
//! summing to 0 on `X`:
//!
//! * at a place over a finite `x0` where `theta` is finite, `eta` is regular (the `d_i`
//!   are polynomials);
//! * at a pole of `theta` over a finite `x0` (a *movable* singularity), with `v(theta) ==
//!   -k` and the ramification `e`: `v(theta') == -k - e` and `v(d_delta*theta**delta) ==
//!   -k*delta` give `e == k*(delta - 1)`, the leading coefficients `c**(delta - 1) ==
//!   -1/((delta - 1)*d_delta)`, and the residue of `eta` is `e*d_delta*c**(delta - 1) ==
//!   -k < 0`;
//! * at the places over infinity the branches of `theta` are formal Puiseux series
//!   solutions of the equation, `theta == A*x**mu + ...` with `mu` the slope of an edge
//!   of the Newton polygon of `F` at infinity (the points `(i, deg(d_i))`) and `A` a root
//!   of its edge polynomial; `theta'` never enters the leading balance (`d_0 != 0`), and
//!   for a simple root `A` the series is unique, every coefficient following from the
//!   linear term `F_theta*delta_theta` which dominates `delta_theta'`. A place with
//!   ramification `e` and its `e` branches contributes `-e` times the coefficient `rho` of
//!   `x**-1` in `d_delta*theta**(delta - 1)` along them.
//!
//! So `Sum(rho)` over the `m` branches at infinity is `-Sum(k) <= 0`. The branches form a
//! multiset of the formal solutions stable under the conjugations of `Qbar` over `QQ`:
//! grouping the roots `A` by the irreducible factors of the edge polynomials over `QQ`,
//! `Sum(rho)` over such an orbit is a rational number (a trace). When every orbit has a
//! positive trace, no algebraic solution exists, and `Sirr` is empty.
//!
//! This is only a sufficient condition: a trace 0 or negative, a multiple root of an edge
//! polynomial, coefficients which are not polynomials (fixed singularities at finite
//! points) or not rational, all leave the question open (`false`).
//!
//! `Dt == t**3 + x`: the branches at infinity are `theta == A*x**(1/3) - x**(-4/3)/(9*A**4)
//! + ...` with `A**3 == -1`, and `theta**2` has the coefficient `rho == 2/9` of `x**-1` on
//! each (the orbits `A == -1` and `A**2 - A + 1 == 0`): no algebraic solution, no special
//! polynomial. `Dt == t**2 - x**2 + 1` has the solution `x`, and the orbit `A == 1` has the
//! trace 0.
//!
//! References: M. Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd
//! edition, Springer, 2005: Section 3.4 (special polynomials); C. Chevalley,
//! *Introduction to the Theory of Algebraic Functions of One Variable*, AMS, 1951: the
//! residue theorem.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::risch::{in_t, DifferentialExtension};
use super::specials::{is_base_level, tower_key, TowerCache, TowerKey};
use super::tower::TowerPoly;
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, rat, Int, Rat};
use crate::polys::densearith::{dup_add, dup_mul, dup_rem};
use crate::polys::densebasic::dup_strip;
use crate::polys::domains::rationalfield::QQ;
use crate::polys::euclidtools::{dup_gcd, dup_invert};
use crate::polys::factortools::dup_qq_factor;

/// An element of `QQ[A]/(q)`, dense, highest degree first (`Element`).
type Element = Vec<Rat>;
/// A Laurent series in `s`: exponent -> coefficient (`Series`).
type Series = BTreeMap<i64, Element>;

fn rat_int(n: i64) -> Rat {
    Rat::from(Int::from(n))
}

fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value("an integer too large".to_string()))
}

/// The number field `QQ[A]/(q)`, `q` monic irreducible (`_Field`).
struct Field {
    q: Vec<Rat>,
}

impl Field {
    fn reduce(&self, a: &[Rat]) -> PolyResult<Element> {
        Ok(dup_strip(&dup_rem(&dup_strip(a, &QQ), &self.q, &QQ)?, &QQ))
    }

    fn add(&self, a: &[Rat], b: &[Rat]) -> Element {
        dup_add(a, b, &QQ)
    }

    fn mul(&self, a: &[Rat], b: &[Rat]) -> PolyResult<Element> {
        if a.is_empty() || b.is_empty() {
            return Ok(Vec::new());
        }
        self.reduce(&dup_mul(a, b, &QQ))
    }

    fn scale(&self, a: &[Rat], c: &Rat) -> Element {
        if *c == Rat::ZERO {
            return Vec::new();
        }
        a.iter().map(|u| u * c).collect()
    }

    fn inv(&self, a: &[Rat]) -> PolyResult<Element> {
        self.reduce(&dup_invert(a, &self.q, &QQ)?)
    }

    /// `Sum(a(A_j))` over the roots `A_j` of `q` (Newton's identities for the power
    /// sums).
    fn trace(&self, a: &[Rat]) -> Rat {
        let n: usize = self.q.len() - 1;
        // the coefficient of A**(n - j) is q[j]
        let mut sums: Vec<Rat> = vec![rat_int(n as i64)];
        for k in 1..n {
            let mut value: Rat = rat_int(-(k as i64)) * &self.q[k];
            for j in 1..k {
                value = value - &self.q[j] * &sums[k - j];
            }
            sums.push(value);
        }
        let mut total: Rat = Rat::ZERO;
        for (c, s) in a.iter().rev().zip(&sums) {
            total = total + c * s;
        }
        total
    }

    /// `series[k] += value`.
    fn accumulate(&self, series: &mut Series, k: i64, value: &[Rat]) {
        let entry: &mut Element = series.entry(k).or_default();
        *entry = self.add(entry, value);
    }
}

/// The product of two power series (nonnegative exponents) up to the exponent `top`
/// (`_series_mul`).
fn series_mul(field: &Field, a: &Series, b: &Series, top: i64) -> PolyResult<Series> {
    let mut out: Series = Series::new();
    for (i, u) in a {
        for (j, v) in b {
            if i + j > top {
                break;
            }
            field.accumulate(&mut out, i + j, &field.mul(u, v)?);
        }
    }
    out.retain(|_, v| !v.is_empty());
    Ok(out)
}

/// The power series of the list of its coefficients.
fn power_series(c: &[Element]) -> Series {
    (0..)
        .zip(c)
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k, v.clone()))
        .collect()
}

/// `Sum(d_i(x)*theta**i) - theta'` with `theta == s**-P*u`, `u == Sum(c_k*s**k)`, `x ==
/// s**-e`, at the exponents of `s` up to `top`: `d_i(x)*theta**i == s**(-e*deg(d_i) -
/// i*P)*D_i(s)*u**i` with `D_i(s) == Sum(d_ij*s**(e*(deg(d_i) - j)))`, a polynomial, and
/// `u**i` a power series, both with nonnegative exponents (`_residual`).
fn residual(field: &Field, coefficients: &[Vec<Rat>], c: &[Element], p: i64, e: i64, top: i64) -> PolyResult<Series> {
    let u: Series = power_series(c);
    let mut total: Series = Series::new();
    let mut power: Series = Series::from([(0, vec![Rat::ONE])]);
    let reach: i64 = (0..)
        .zip(coefficients)
        .filter(|(_, d)| !d.is_empty())
        .map(|(i, d): (i64, &Vec<Rat>)| top + e * (d.len() as i64 - 1) + i * p)
        .max()
        .unwrap_or(0);
    for (i, d) in (0i64..).zip(coefficients) {
        if i > 0 {
            power = series_mul(field, &power, &u, reach)?;
        }
        if d.is_empty() {
            continue;
        }
        let n: i64 = d.len() as i64 - 1;
        let shift: i64 = -(e * n + i * p);
        if top - shift < 0 {
            continue;
        }
        let polynomial: Series = (0i64..)
            .zip(d)
            .filter(|(_, a)| **a != Rat::ZERO)
            .map(|(j, a)| (e * (n - j), vec![a.clone()]))
            .collect();
        for (k, v) in series_mul(field, &polynomial, &power, top - shift)? {
            field.accumulate(&mut total, k + shift, &v);
        }
    }
    // theta' == -(1/e)*Sum(c_k*(k - P)*s**(k - P + e))
    for (k, v) in &u {
        if *k != p && k - p + e <= top {
            let term: Element = field.scale(v, &rat(k - p, e));
            field.accumulate(&mut total, k - p + e, &term);
        }
    }
    total.retain(|_, v| !v.is_empty());
    Ok(total)
}

/// The coefficient of `x**-1` in `d_delta*theta**(delta - 1)` along the formal solution
/// `theta == A*x**mu + ...` (`A` the generator of the field, a simple root of the edge
/// polynomial; `w` the weight of the edge, `l` the derivative of the edge polynomial at
/// `A`): `theta == s**-P*Sum(c_k*s**k)`, `s == x**(-1/e)`, `mu == P/e`, the `c_k` one after
/// the other from the coefficient `L*c_k` of `s**(k - W*e)` in the residual, the derivative
/// coming in at higher orders only (`_branch_residue`).
fn branch_residue(field: &Field, coefficients: &[Vec<Rat>], mu: &Rat, w: &Rat, l: &[Rat]) -> PolyResult<Element> {
    let delta: i64 = coefficients.len() as i64 - 1;
    let e: i64 = small(&denom(mu))?;
    let p: i64 = small(&numer(mu))?;
    // (W*e is an integer)
    let we: i64 = small(&numer(&(w * rat_int(e))))?;
    let needed: i64 = e + (delta - 1) * p;
    if needed < 0 {
        return Ok(Vec::new());
    }
    let mut c: Vec<Element> = vec![field.reduce(&[Rat::ONE, Rat::ZERO])?];
    let inverse: Element = field.inv(l)?;
    for k in 0..needed {
        crate::timeout::check()?;
        let top: i64 = k + 1 - we;
        let g: Series = residual(field, coefficients, &c, p, e, top)?;
        if let Some(low) = g.keys().next().filter(|low| **low < top) {
            // a RuntimeError in Python
            return Err(PolyError::Arithmetic(format!(
                "algebraic_solutions: the formal solution does not cancel at s**{}",
                low
            )));
        }
        let next: Element = match g.get(&top) {
            Some(value) => field.scale(&field.mul(value, &inverse)?, &-Rat::ONE),
            None => Vec::new(),
        };
        c.push(next);
    }
    // theta**(delta - 1) == s**(-(delta - 1)*P)*(Sum(c_k*s**k))**(delta - 1)
    let body: Series = power_series(&c);
    let mut power: Series = Series::from([(0, vec![Rat::ONE])]);
    for _ in 1..delta {
        power = series_mul(field, &power, &body, needed)?;
    }
    let lead: &Rat = &coefficients[delta as usize][0];
    Ok(power.get(&needed).map_or_else(Vec::new, |v| field.scale(v, lead)))
}

/// An orbit of formal solutions: `(mu, q, trace)` (see [`branch_traces`]).
pub type BranchTrace = (Rat, Vec<Rat>, Rat);

/// The orbits of the formal solutions at infinity of `theta' == Dt(theta)` (module
/// documentation) as `(mu, q, trace)`: the exponent `mu` of the leading term, the
/// irreducible factor `q` of the edge polynomial whose roots are the leading coefficients
/// (dense, monic, highest degree first), and the sum over its roots of the coefficient of
/// `x**-1` in `d_delta*theta**(delta - 1)`. `None` when the method does not apply
/// (coefficients which are not polynomials over `QQ` with a rational leading one, `d_0 ==
/// 0`, a multiple root) (`branch_traces`).
pub fn branch_traces(de: &DifferentialExtension) -> PolyResult<Option<Vec<BranchTrace>>> {
    let d: TowerPoly = in_t(&de.d, de)?;
    let delta: i64 = d.degree(None);
    if delta < 2 || !is_base_level(de) {
        return Ok(None);
    }
    let x: &Basic = &de.T[0];
    // the coefficients of d_i, the constant term first
    let mut coefficients: Vec<Vec<Rat>> = Vec::new();
    for i in 0..=delta {
        let Some(p) = TowerPoly::from_element(&d.nth(i), x)? else {
            return Ok(None);
        };
        let ascending: Option<Vec<Rat>> = p.all_coeffs().iter().rev().map(|a| a.as_fraction()).collect();
        let Some(ascending) = ascending else {
            return Ok(None);
        };
        coefficients.push(if ascending.iter().any(|a| *a != Rat::ZERO) {
            ascending
        } else {
            Vec::new()
        });
    }
    if coefficients[0].is_empty() || coefficients[delta as usize].len() != 1 {
        return Ok(None);
    }
    // the points (i, deg(d_i)) with the leading coefficients
    let points: Vec<(i64, i64, &Rat)> = (0i64..)
        .zip(&coefficients)
        .filter_map(|(i, cs)| cs.last().map(|lc| (i, cs.len() as i64 - 1, lc)))
        .collect();
    // the upper convex hull of the points, from i == 0 to delta
    let mut hull: Vec<(i64, i64)> = Vec::new();
    for (i, degree, _) in &points {
        while hull.len() >= 2 {
            let ((i1, d1), (i2, d2)) = (hull[hull.len() - 2], hull[hull.len() - 1]);
            // remove i2 if it lies on or below the segment from i1 to i
            if (d2 - d1) * (i - i1) <= (degree - d1) * (i2 - i1) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push((*i, *degree));
    }
    let mut result: Vec<BranchTrace> = Vec::new();
    for pair in hull.windows(2) {
        let ((i1, d1), (i2, d2)) = (pair[0], pair[1]);
        let mu: Rat = rat(d1 - d2, i2 - i1);
        let w: Rat = rat_int(d1) + rat_int(i1) * &mu;
        let edge: Vec<(i64, &Rat)> = points
            .iter()
            .filter(|(i, degree, _)| rat_int(*degree) + rat_int(*i) * &mu == w)
            .map(|(i, _, lc)| (*i, *lc))
            .collect();
        let last: i64 = edge.iter().map(|(i, _)| *i).max().unwrap_or(i2);
        // the edge polynomial Sum(lc(d_i)*A**(i - i1)), highest degree first
        let n: usize = (last - i1) as usize;
        let mut polynomial: Vec<Rat> = vec![Rat::ZERO; n + 1];
        for (i, lc) in &edge {
            polynomial[(last - i) as usize] = (*lc).clone();
        }
        let derivative: Vec<Rat> = polynomial[..n]
            .iter()
            .enumerate()
            .map(|(j, c)| c * rat_int((n - j) as i64))
            .collect();
        if dup_gcd(&polynomial, &derivative, &QQ).len() > 1 {
            return Ok(None);
        }
        let (_, factors) = dup_qq_factor(&polynomial, &QQ)?;
        for (f, _) in factors {
            let monic: Vec<Rat> = f.iter().map(|c| c / &f[0]).collect();
            let field: Field = Field { q: monic.clone() };
            // the derivative at A of Sum(lc(d_i)*A**i) over the edge
            let mut l: Element = Vec::new();
            for (i, lc) in edge.iter().filter(|(i, _)| *i > 0) {
                let mut term: Vec<Rat> = vec![Rat::ZERO; *i as usize];
                term[0] = rat_int(*i) * *lc;
                l = field.add(&l, &field.reduce(&term)?);
            }
            let rho: Element = branch_residue(&field, &coefficients, &mu, &w, &l)?;
            let trace: Rat = field.trace(&rho);
            result.push((mu.clone(), monic, trace));
        }
    }
    Ok(Some(result))
}

thread_local! {
    /// The answers of [`no_algebraic_solutions`], by tower (`_CACHE`).
    static ANSWERS: RefCell<TowerCache<bool>> = const { RefCell::new(TowerCache::empty()) };
}

/// Whether `theta' == Dt(theta)` (`DE.t` a nonlinear monomial over `QQ(x)`) is proved to
/// have no solution algebraic over `Qbar(x)`: every orbit of [`branch_traces`] has a
/// positive trace (module documentation). Then `DE.t` has no special polynomial. `false`
/// means that nothing is proved (`no_algebraic_solutions`).
pub fn no_algebraic_solutions(de: &DifferentialExtension) -> PolyResult<bool> {
    let key: TowerKey = tower_key(de);
    if let Some(known) = ANSWERS.with(|c| c.borrow().get(&key)) {
        return Ok(known);
    }
    let answer: bool = branch_traces(de)?
        .is_some_and(|traces| !traces.is_empty() && traces.iter().all(|(_, _, trace)| *trace > Rat::ZERO));
    ANSWERS.with(|c| c.borrow_mut().insert(key, answer));
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tower(dt: &str) -> DifferentialExtension {
        let parse = |e: &str| crate::core::parsing::parse(e, true).unwrap();
        let (x, t) = (parse("x"), parse("t"));
        let derivations: Vec<TowerPoly> = vec![TowerPoly::one(&x), TowerPoly::from_expr(&parse(dt), &t).unwrap()];
        DifferentialExtension::manual(derivations, Vec::new(), Vec::new(), None, None, None)
    }

    // (`integrals/risch/tests/test_round30_K1.py`)
    #[test]
    fn residue_counts() {
        assert_eq!(
            branch_traces(&tower("t**3 + x")).unwrap(),
            Some(vec![
                (rat(1, 3), vec![Rat::ONE, Rat::ONE], rat(2, 9)),
                (rat(1, 3), vec![Rat::ONE, -Rat::ONE, Rat::ONE], rat(4, 9)),
            ])
        );
        for dt in [
            "t**4 + x",
            "t**3 + x**2",
            "t**3 - x**3",
            "t**3 + t - x",
            "2*t**3 + x",
            "t**5 + x**2 + 1",
        ] {
            assert!(no_algebraic_solutions(&tower(dt)).unwrap(), "{}", dt);
        }
        for dt in [
            "t**3 - x**3 + 1",
            "t**3 - 2",
            "t**3 + x*t + 1",
            "t**3 + 1/x",
            "t**2 - x**2 + 1",
        ] {
            assert!(!no_algebraic_solutions(&tower(dt)).unwrap(), "{}", dt);
        }
    }
}
