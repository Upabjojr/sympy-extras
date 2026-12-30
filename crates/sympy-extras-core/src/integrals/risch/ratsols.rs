//! Port of `sympy_extras/integrals/risch/ratsols.py`: rational solutions of
//! linear differential equations over `C(x)`, with parameters in the right
//! hand sides, on the polynomials of the Risch algorithm ([`super::tower`]).
//!
//! Given equations `L_k(y) == Sum(c_i*g_ki)` (`L_k` linear differential
//! operators with coefficients in `C(x)`, `g_ki` in `C(x)`),
//! [`rational_solutions`] returns a basis of the pairs `(c, y)`, `c` in
//! `C**m` and `y` in `C(x)`, which solve all of them. This is the algorithm
//! of Abramov (denominators) and of Abramov, Bronstein and Petkovšek
//! (polynomial solutions), written for the exact field elements of the Risch
//! algorithm:
//!
//! 1. *Denominator.* One of the equations, `L(y) == g` of order `m` with
//!    polynomial coefficients `a_l` and a polynomial right hand side (the
//!    denominators cleared), is used. A pole of `y` is a root `c` of `a_m`:
//!    elsewhere `L(y)` has a pole of order `mu + m` where `y` has one of
//!    order `mu`. At a root `c`, with `s == min(nu_c(a_l) - l)` and the
//!    indicial polynomial `I_c(rho) == Sum(lc_c(a_l)*rho*(rho - 1)*...*(rho -
//!    l + 1))` over the `l` attaining `s` (`lc_c` the leading coefficient of
//!    the expansion at `c`), a pole of order `mu` of `y` makes `L(y)` have
//!    the order `s - mu` unless `I_c(-mu) == 0`; the right hand side has no
//!    pole, so `mu <= max(s, -rho)` over the negative integer roots `rho` of
//!    `I_c`. The roots `c` are taken together, one square-free factor `h` of
//!    `a_m` at a time, split so that every `a_l` has the same order at all
//!    the roots of a factor; the integer roots of `I_c` for all roots `c` of
//!    `h` are those of the resultant `Res_x(h(x), I_x(rho))` (with `lc_c(a_l)
//!    == (a_l/h**o)(c)*h'(c)**o`).
//! 2. *Degree.* With `y == P/Q`, `Q` the denominator bound, `P` satisfies
//!    `Lt(P) == g` with polynomial coefficients `b_j`; for `P` of degree `N`
//!    the term of degree `N + s` of `Lt(P)`, `s == max(deg(b_j) - j)`, is
//!    `I(N)*lc(P)` with `I(d) == Sum(lc(b_j)*d*(d - 1)*...*(d - j + 1))` over
//!    the `j` attaining `s`: `N` is a root of `I` or `N + s` is at most the
//!    degree of the right hand side.
//! 3. *Linear algebra.* The coefficients of `P` and the `c_i` are the
//!    unknowns of a linear system over `C`, every equation contributing the
//!    coefficients of its polynomial identity.
//!
//! Parameters of `C` are generic (as everywhere in the Risch algorithm): an
//! integer root of an indicial polynomial which depends on a parameter is
//! not an integer.
//!
//! References: S. A. Abramov, Rational solutions of linear differential and
//! difference equations with polynomial coefficients, USSR Computational
//! Mathematics and Mathematical Physics 29 (1989); S. A. Abramov, M.
//! Bronstein, M. Petkovšek, On polynomial solutions of linear operator
//! equations, ISSAC 1995.

use super::polymatrix::FieldMatrix;
use super::rde::rational_roots;
use super::risch::frac_in;
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

/// `(ops, rhs)`: the equation `Sum(ops[l]*y^(l)) == Sum(c_i*rhs[i])`
/// (`OperatorEquation`).
pub type OperatorEquation = (Vec<RationalFunction>, Vec<RationalFunction>);

/// A solution `(c, y)` of [`rational_solutions`].
pub type RationalSolution = (Vec<RationalFunction>, RationalFunction);

/// The default of `max_degree` of [`rational_solutions`].
pub const MAX_DEGREE: i64 = 120;

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

/// The order of the operator, `-1` for the zero one (`_order`).
fn order_of(ops: &[RationalFunction]) -> i64 {
    ops.iter().rposition(|a| !a.is_zero()).map_or(-1, |l| l as i64)
}

/// `Sum(ops[l]*y^(l))`, the derivatives in `x` (`apply_operator`).
pub fn apply_operator(ops: &[RationalFunction], y: &RationalFunction, x: &Basic) -> PolyResult<RationalFunction> {
    let mut total: RationalFunction = RationalFunction::zero();
    let mut derivative: RationalFunction = y.clone();
    for (l, a) in ops.iter().enumerate() {
        if l > 0 {
            derivative = derivative.diff(x)?;
        }
        if !a.is_zero() {
            total = total.add(&a.mul(&derivative)?)?;
        }
    }
    Ok(total)
}

/// `_common_denominator`.
fn common_denominator(elements: &[RationalFunction], x: &Basic) -> PolyResult<TowerPoly> {
    let mut den: TowerPoly = TowerPoly::one(x);
    for e in elements {
        if !e.is_zero() {
            den = den.lcm(&frac_in(e, x, true)?.1)?;
        }
    }
    Ok(den)
}

/// The elements times a common denominator, as polynomials in `x`
/// (`_cleared`).
fn cleared(elements: &[RationalFunction], x: &Basic) -> PolyResult<Vec<TowerPoly>> {
    let den: TowerPoly = common_denominator(elements, x)?;
    let mut result: Vec<TowerPoly> = Vec::new();
    for e in elements {
        if e.is_zero() {
            result.push(TowerPoly::zero(x));
            continue;
        }
        let (a, d) = frac_in(e, x, true)?;
        result.push(a.mul(&den.exquo(&d)?)?);
    }
    Ok(result)
}

/// `rho*(rho - 1)*...*(rho - l + 1)` (`_falling`).
fn falling(rho: &RationalFunction, l: usize) -> PolyResult<RationalFunction> {
    let mut value: RationalFunction = RationalFunction::one();
    for j in 0..l {
        value = value.mul(&rho.sub(&rf_int(j as i64))?)?;
    }
    Ok(value)
}

/// The integer roots of the polynomial `p` in `gen` which are roots for
/// every value of the parameters (`_integer_roots`).
fn integer_roots(p: &RationalFunction, gen: &Basic) -> PolyResult<Vec<Int>> {
    let mut roots: Vec<Int> = Vec::new();
    for r in rational_roots(&TowerPoly::from_element_strict(p, gen)?)? {
        if let Some(n) = r.as_int() {
            if !roots.contains(&n) {
                roots.push(n);
            }
        }
    }
    Ok(roots)
}

/// Factors of the square-free `h` (their product is `h` up to a constant)
/// with, for each, the order of every polynomial of `polys` (nonzero) at
/// each of its roots, the same for all of them (`_uniform_split`).
fn uniform_split(h: &TowerPoly, polys: &[TowerPoly]) -> PolyResult<Vec<(TowerPoly, Vec<i64>)>> {
    let mut pieces: Vec<(TowerPoly, Vec<i64>)> = vec![(h.clone(), Vec::new())];
    for f in polys {
        let mut refined: Vec<(TowerPoly, Vec<i64>)> = Vec::new();
        for (g, orders) in &pieces {
            let mut rest: TowerPoly = g.clone();
            let mut rem_f: TowerPoly = f.clone();
            let mut e: i64 = 0;
            while rest.degree(None) > 0 {
                let common: TowerPoly = rest.gcd(&rem_f)?;
                let part: TowerPoly = rest.exquo(&common)?;
                if part.degree(None) > 0 {
                    let mut found: Vec<i64> = orders.clone();
                    found.push(e);
                    refined.push((part.monic()?, found));
                }
                if common.degree(None) <= 0 {
                    break;
                }
                rem_f = rem_f.exquo(&common)?;
                rest = common;
                e += 1;
            }
        }
        pieces = refined;
    }
    Ok(pieces)
}

/// A small integer (the exponents of the denominators).
fn exponent(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value(format!("the integer {} is too large", n)))
}

/// A multiple of the denominator of every rational solution of an equation
/// with the polynomial coefficients `ops` and a polynomial right hand side
/// (step 1 of the module documentation) (`_pole_bound`).
fn pole_bound(ops: &[TowerPoly], x: &Basic) -> PolyResult<TowerPoly> {
    let rho_symbol: Basic = Dummy::new("rho", &[]).0;
    let rho: RationalFunction = RationalFunction::generator(&rho_symbol);
    let mut q: TowerPoly = TowerPoly::one(x);
    let nonzero: Vec<(usize, &TowerPoly)> = ops.iter().enumerate().filter(|(_, a)| !a.is_zero()).collect();
    let nonzero_polys: Vec<TowerPoly> = nonzero.iter().map(|(_, a)| (*a).clone()).collect();
    let Some(leading) = ops.last() else {
        return Ok(q);
    };
    for (f, _) in leading.sqf_list().1 {
        if f.degree(None) <= 0 {
            continue;
        }
        for (h, orders) in uniform_split(&f, &nonzero_polys)? {
            crate::timeout::check()?;
            let shifts: Vec<i64> = orders.iter().zip(&nonzero).map(|(o, (l, _))| o - *l as i64).collect();
            let s: i64 = shifts.iter().copied().min().unwrap_or(0);
            let dh: TowerPoly = h.diff(None)?;
            let mut indicial: TowerPoly = TowerPoly::zero(x);
            for ((o, shift), (l, a)) in orders.iter().zip(&shifts).zip(&nonzero) {
                if *shift != s {
                    continue;
                }
                let u: TowerPoly = a.exquo(&h.pow(*o as usize))?.mul(&dh.pow(*o as usize))?.rem(&h)?;
                indicial = indicial.add(&u.mul_ground(&falling(&rho, *l)?))?;
            }
            let r: RationalFunction = if h.degree(None) == 1 {
                indicial.eval(&h.nth(0).neg().div(&h.nth(1))?)
            } else {
                h.resultant(&indicial.rem(&h)?)?
            };
            let mut e: i64 = s.max(0);
            for root in integer_roots(&r, &rho_symbol)? {
                if root < Int::ZERO {
                    e = e.max(exponent(&-root)?);
                }
            }
            if e != 0 {
                q = q.mul(&h.pow(e as usize))?;
            }
        }
    }
    Ok(q)
}

/// The binomial coefficient (`math.comb`).
fn comb(l: usize, j: usize) -> RationalFunction {
    let mut value: Int = Int::ONE;
    for i in 0..j {
        value = value * Int::from(l - i) / Int::from(i + 1);
    }
    RationalFunction::from_int(&value)
}

/// The coefficients of the operator `P -> L(P/Q)` (`_transformed`).
fn transformed(ops: &[RationalFunction], q: &TowerPoly, x: &Basic) -> PolyResult<Vec<RationalFunction>> {
    let mut derivatives: Vec<RationalFunction> = vec![q.as_element()?.invert()?];
    for k in 0..ops.len() {
        derivatives.push(derivatives[k].diff(x)?);
    }
    let mut result: Vec<RationalFunction> = Vec::new();
    for j in 0..ops.len() {
        let mut total: RationalFunction = RationalFunction::zero();
        for l in j..ops.len() {
            if !ops[l].is_zero() {
                total = total.add(&ops[l].mul(&derivatives[l - j])?.mul(&comb(l, j))?)?;
            }
        }
        result.push(total);
    }
    Ok(result)
}

/// The bound of step 2 of the module documentation (`-1`: only `P == 0`)
/// (`_degree_bound`).
fn degree_bound(ops: &[TowerPoly], rhs: &[TowerPoly]) -> PolyResult<i64> {
    let d_symbol: Basic = Dummy::new("d", &[]).0;
    let d: RationalFunction = RationalFunction::generator(&d_symbol);
    let shifts: Vec<(i64, usize, &TowerPoly)> = ops
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.is_zero())
        .map(|(j, a)| (a.degree(None) - j as i64, j, a))
        .collect();
    let s: i64 = shifts.iter().map(|(shift, _, _)| *shift).max().unwrap_or(0);
    let mut indicial: RationalFunction = RationalFunction::zero();
    for (shift, j, a) in &shifts {
        if *shift == s {
            indicial = indicial.add(&a.LC().mul(&falling(&d, *j)?)?)?;
        }
    }
    let mut bound: i64 = -1;
    for root in integer_roots(&indicial, &d_symbol)? {
        if root >= Int::ZERO {
            bound = bound.max(exponent(&root)?);
        }
    }
    for g in rhs.iter().filter(|g| !g.is_zero()) {
        bound = bound.max(g.degree(None) - s);
    }
    Ok(bound)
}

/// A basis of the solutions `(c, y)`, `c` in `C**m` and `y` in `C(x)`, of the
/// equations `Sum(ops[l]*y^(l)) == Sum(c_i*rhs[i])` (see the module
/// documentation). At least one equation must have a nonzero operator.
/// `NotImplementedError` when the degree bound exceeds `max_degree` (the
/// linear system would be too large) (`rational_solutions`).
pub fn rational_solutions(
    equations: &[OperatorEquation],
    m: usize,
    x: &Basic,
    max_degree: i64,
) -> PolyResult<Vec<RationalSolution>> {
    if equations.iter().any(|(_, rhs)| rhs.len() != m) {
        return Err(PolyError::Value(format!("every equation needs {} right hand sides", m)));
    }
    // (the first of the equations of the highest order, as Python's max)
    let mut main: Option<(&OperatorEquation, i64)> = None;
    for equation in equations {
        let order: i64 = order_of(&equation.0);
        if main.map_or(true, |(_, best)| order > best) {
            main = Some((equation, order));
        }
    }
    let Some(((main_ops, main_rhs), order)) = main.filter(|(_, order)| *order >= 0) else {
        return Err(PolyError::Value(
            "rational_solutions() needs an equation with a nonzero operator".to_string(),
        ));
    };
    let size: usize = order as usize + 1;
    let with_rhs =
        |ops: &[RationalFunction]| -> Vec<RationalFunction> { ops.iter().chain(main_rhs).cloned().collect() };
    let q: TowerPoly = pole_bound(&cleared(&with_rhs(&main_ops[..size]), x)?[..size], x)?;
    let polys: Vec<TowerPoly> = cleared(&with_rhs(&transformed(&main_ops[..size], &q, x)?), x)?;
    let top_degree: i64 = degree_bound(&polys[..size], &polys[size..])?.max(-1);
    if top_degree > max_degree {
        return Err(PolyError::NotImplemented(format!(
            "rational_solutions(): the degree bound {} is too large",
            top_degree
        )));
    }
    let count: usize = (top_degree + 1) as usize;
    let q_element: RationalFunction = q.as_element()?;
    let x_element: RationalFunction = RationalFunction::generator(x);
    let monomials: Vec<RationalFunction> = (0..count)
        .map(|k| x_element.pow(k as i64)?.div(&q_element))
        .collect::<PolyResult<_>>()?;
    let columns: usize = m + count;
    let mut rows: Vec<Vec<RationalFunction>> = Vec::new();
    for (ops, rhs) in equations {
        crate::timeout::check()?;
        let mut images: Vec<RationalFunction> = monomials
            .iter()
            .map(|y| apply_operator(ops, y, x))
            .collect::<PolyResult<_>>()?;
        images.extend(rhs.iter().cloned());
        let polys: Vec<TowerPoly> = cleared(&images, x)?;
        let top: i64 = polys
            .iter()
            .filter(|p| !p.is_zero())
            .map(|p| p.degree(None))
            .max()
            .unwrap_or(-1);
        for e in 0..=top {
            let mut row: Vec<RationalFunction> = (0..m).map(|i| polys[count + i].nth(e).neg()).collect();
            row.extend(polys[..count].iter().map(|p| p.nth(e)));
            if row.iter().any(|c| !c.is_zero()) {
                rows.push(row);
            }
        }
    }
    if rows.is_empty() {
        rows = vec![vec![RationalFunction::zero(); columns]];
    }
    let mut basis: Vec<RationalSolution> = Vec::new();
    for v in FieldMatrix::from_rows(&rows, columns)?.nullspace()? {
        let entries: &[RationalFunction] = v.flat();
        let mut y: RationalFunction = RationalFunction::zero();
        for (monomial, p) in monomials.iter().zip(&entries[m..]) {
            if !p.is_zero() {
                y = y.add(&monomial.mul(p)?)?;
            }
        }
        basis.push((entries[..m].to_vec(), y));
    }
    Ok(basis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn airy_and_euler() {
        let x: Basic = Symbol::new("x", &[]).0;
        let (zero, one) = (RationalFunction::zero(), RationalFunction::one());
        let gx: RationalFunction = RationalFunction::generator(&x);
        // -y'' + x*y == x
        let airy: OperatorEquation = (vec![gx.clone(), zero, one.neg()], vec![gx.clone()]);
        assert_eq!(
            rational_solutions(&[airy], 1, &x, MAX_DEGREE).unwrap(),
            vec![(vec![one.clone()], one)]
        );
        // x**2*y'' + 4*x*y' + 2*y == 0
        let euler: OperatorEquation = (
            vec![rf_int(2), rf_int(4).mul(&gx).unwrap(), gx.mul(&gx).unwrap()],
            Vec::new(),
        );
        let mut found: Vec<String> = rational_solutions(&[euler], 0, &x, MAX_DEGREE)
            .unwrap()
            .iter()
            .map(|(_, y)| y.to_string())
            .collect();
        found.sort();
        assert_eq!(found, ["1/x", "x**(-2)"]);
    }

    #[test]
    fn binomials() {
        assert_eq!(comb(5, 2), rf_int(10));
        assert_eq!(comb(3, 0), rf_int(1));
    }
}
