//! Port of `sympy_extras/solvers/qrecurr.py`: linear recurrences whose
//! coefficients are rational functions of `c^n`,
//!
//! `p_d(c^n) y(n + d) + ... + p_0(c^n) y(n) = f(n, c^n)`,
//!
//! `c` free of `n` (a symbol or a number), the right-hand side polynomial in
//! `n` and rational in `Q = c^n`: a linear `q`-difference equation for `q =
//! c`, as with `y(n) = Y(n, Q)` the shift `n -> n + 1` sends `Q` to `c*Q`. Its
//! solutions which are polynomials in `n` with coefficients rational in `Q`
//! are found here, the `q`-analogue of the rational solutions of Abramov [1]
//! (`q`-difference equations, section 4 there) combined with Karr's degree
//! bound in the Sigma-extension `n` [2]:
//!
//! 1. the coefficients are brought to polynomials `a_i(Q)`; a pole of a
//!    rational solution away from `Q = 0` lies on a `q`-orbit joining a root
//!    of `A(Q) = a_d(c^(-d) Q)` to one of `B(Q) = a_0(Q)`; with the
//!    `q`-dispersion set `H = {h >= 0 : gcd(A(Q), B(c^h Q)) != 1}` (searched up
//!    to [`MAX_DISPERSION`]), the universal denominator is built as in the
//!    shift case, `g = gcd(A(Q), B(c^h Q))` for `h` in `H` from the largest, `U
//!    <- U prod_(i=0..h) g(c^(-i) Q)`, `A <- A/g`, `B <- B/g(c^(-h) Q)`;
//! 2. the powers of `Q` in a solution `P(n, Q)/U(Q)`, `P` a Laurent
//!    polynomial in `Q`, are bounded at `Q = 0` and at infinity by the
//!    indicial equations `sum_i a_(i,v) X^i = 0` of the lowest (highest)
//!    terms, whose roots `X = c^mu` give the possible exponents `mu` (searched
//!    in `|mu| <=` [`MAX_EXPONENT`]), and by the right-hand side;
//! 3. the degree in `n` is at most the degree of the right-hand side plus the
//!    order;
//! 4. the coefficients of `P` solve a linear system over the rational
//!    functions of `c` and the parameters: a particular solution and the basis
//!    of the homogeneous ones.
//!
//! The solutions returned satisfy the equation identically in `n` and `Q`
//! (the linear system is the equation itself); the search bounds of 1 and 2
//! only limit which equations are solved. The coefficients must be free of `n`
//! once `c^n` is `Q` (the pure `q` case): mixed coefficients (polynomial in
//! `n` and `Q` together) are not handled.
//!
//! References
//! ==========
//!
//! 1. S. A. Abramov, *Rational solutions of linear difference and q-difference
//!    equations with polynomial coefficients*, ISSAC 1995, 285-289.
//! 2. M. Karr, *Summation in finite terms*, J. ACM 28 (1981) 305-350.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::basic::Basic;
use crate::core::expr::{as_numer_denom, factors_of, is_integer_class, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::{derivative, expand_default as expand};
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::Dummy;
use crate::error::{value_error, PolyError, PolyResult};
use crate::polys::polytools::{factor, gcd_expr, Poly};

type R = PolyResult<Basic>;

/// Numbers for the names of the dummies (the typed polynomials identify their
/// symbols by name; `_COUNTER`).
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// The largest `q`-dispersion searched for the universal denominator
/// (`_MAX_DISPERSION`).
const MAX_DISPERSION: i64 = 24;

/// The largest exponent `|mu|` of `c**mu` searched among the roots of the
/// indicial equations (`_MAX_EXPONENT`).
const MAX_EXPONENT: i64 = 24;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn mul2(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn pow(b: &Basic, k: i64) -> R {
    crate::core::power::pow(b, &int(k))
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn gcd(a: &Basic, b: &Basic) -> R {
    gcd_expr(a, b, &[])
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn dummy(name: &str) -> Basic {
    Dummy::new(name, &[]).0
}
fn small(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
fn rational_in(e: &Basic, q: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(q), PolynomialKind::Rational) == Some(true)
}
/// An error which the polynomials raise for an expression they do not take.
fn not_a_polynomial(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_))
}

/// A recurrence `sum coefficients[i] y(n + i) = rhs` with `c**(j*n + k)`
/// written `Q**j*c**k`: `coefficients` rational in `Q` (free of `n`), `rhs`
/// polynomial in `n` and rational in `Q` (`QForm`).
#[derive(Debug, Clone)]
pub struct QForm {
    pub base: Basic,
    pub q: Basic,
    pub coefficients: Vec<Basic>,
    pub rhs: Basic,
}

/// `(j, k)` with `e = j*n + k`, `j != 0` and `k` integers
/// (`_linear_exponent`).
fn linear_exponent(e: &Basic, n: &Basic) -> PolyResult<Option<(i64, i64)>> {
    let slope: Basic = derivative(&expand(e)?, n)?;
    let rest: Basic = expand(&sub(e, &mul2(&slope, n)?)?)?;
    Ok(match (small(&slope), small(&rest)) {
        (Some(j), Some(k)) if j != 0 => Some((j, k)),
        _ => None,
    })
}

/// The recurrence as a [`QForm`] when its coefficients contain powers `c**(j*n
/// + k)` of one base `c` free of `n` (`j`, `k` integers) and no other `n` once
/// they are written `Q**j*c**k`, and its right-hand side is polynomial in `n`
/// and rational in `Q`; `None` otherwise. With `mixed`, the coefficients may be
/// rational in `n` too (an expression to rewrite, not a recurrence to solve)
/// (`q_form`).
pub fn q_form(coefficients: &[Basic], rhs: &Basic, n: &Basic, mixed: bool) -> PolyResult<Option<QForm>> {
    let power_of_n = |e: &Basic| e.is_pow() && e.args()[1].free_symbols().contains(n);
    let mut exprs: Vec<Basic> = coefficients.to_vec();
    exprs.push(rhs.clone());
    let mut base: Option<Basic> = None;
    for e in &exprs {
        for node in e.atoms(Some(&power_of_n)) {
            let (b, exponent) = (&node.args()[0], &node.args()[1]);
            if b.free_symbols().contains(n) || linear_exponent(exponent, n)?.is_none() {
                return Ok(None);
            }
            if base.as_ref().is_some_and(|known| known != b) {
                return Ok(None);
            }
            base = Some(b.clone());
        }
    }
    let Some(base) = base.filter(|b| ![int(0), int(1), int(-1)].contains(b)) else {
        return Ok(None);
    };
    let q: Basic = dummy(&format!("Q_q{}", COUNTER.fetch_add(1, Ordering::Relaxed)));
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for e in &exprs {
        for node in e.atoms(Some(&power_of_n)) {
            if let Some((j, k)) = linear_exponent(&node.args()[1], n)? {
                let value: Basic = mul2(&pow(&q, j)?, &pow(&base, k)?)?;
                rule.insert(node, value);
            }
        }
    }
    let mut written: Vec<Basic> = exprs
        .iter()
        .map(|e| cancel(&e.xreplace(&rule)))
        .collect::<PolyResult<_>>()?;
    let right: Basic = written.pop().unwrap_or_else(Basic::zero);
    if written
        .iter()
        .any(|c| (c.free_symbols().contains(n) && !mixed) || !rational_in(c, &q))
    {
        return Ok(None);
    }
    let (numerator, denominator) = as_numer_denom(&right)?;
    if denominator.free_symbols().contains(n)
        || polynomial_like(&numerator, std::slice::from_ref(n), PolynomialKind::Polynomial) != Some(true)
        || !rational_in(&right, &q)
    {
        return Ok(None);
    }
    Ok(Some(QForm {
        base,
        q,
        coefficients: written,
        rhs: right,
    }))
}

/// The coefficients of `e` in `q` from the constant one on, `None` when `e` is
/// not a polynomial in it (`_poly`).
fn coefficients_in(e: &Basic, q: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    match Poly::new(e, std::slice::from_ref(q)) {
        Ok(p) if p.is_zero() => Ok(Some(Vec::new())),
        Ok(p) => {
            let mut values: Vec<Basic> = p.all_coeffs()?;
            values.reverse();
            Ok(Some(values))
        }
        Err(e) if not_a_polynomial(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `e` divided by the largest power of `q` dividing it
/// (`_without_powers_of_q`).
fn without_powers_of_q(e: &Basic, q: &Basic) -> R {
    let Some(coefficients) = coefficients_in(e, q)? else {
        return Ok(e.clone());
    };
    match coefficients.iter().position(|c| !is_zero(c)) {
        Some(k) if k > 0 => cancel(&div(e, &pow(q, k as i64)?)?),
        _ => Ok(e.clone()),
    }
}

/// The universal denominator (step 1 of the module documentation)
/// (`_universal_denominator`).
fn universal_denominator(a: &[Basic], q: &Basic, c: &Basic) -> R {
    // e at c**k*Q
    let at = |e: &Basic, k: i64| -> R { subs(e, q, &mul2(q, &pow(c, k)?)?) };
    let d: usize = a.len() - 1;
    let mut big_a: Basic = without_powers_of_q(&cancel(&at(&a[d], -(d as i64))?)?, q)?;
    let mut big_b: Basic = without_powers_of_q(&a[0], q)?;
    let mut dispersions: Vec<i64> = Vec::new();
    for h in 0..=MAX_DISPERSION {
        if gcd(&big_a, &cancel(&at(&big_b, h)?)?)?.has(q) {
            dispersions.push(h);
        }
    }
    let mut u: Basic = Basic::one();
    for h in dispersions.into_iter().rev() {
        let g: Basic = gcd(&big_a, &cancel(&at(&big_b, h)?)?)?;
        if !g.has(q) {
            continue;
        }
        big_a = cancel(&div(&big_a, &g)?)?;
        big_b = cancel(&div(&big_b, &at(&g, -h)?)?)?;
        let orbit: Vec<Basic> = (0..=h).map(|i| at(&g, -i)).collect::<PolyResult<_>>()?;
        u = mul2(&u, &mul(&orbit)?)?;
    }
    cancel(&u)
}

/// The coefficients of the polynomials `a` in `q` with the index of the first
/// nonzero one (`at_zero`) or of the last one, the zero polynomials left out:
/// `(i, coefficient, index)`.
fn extreme_terms(a: &[Basic], q: &Basic, at_zero: bool) -> PolyResult<Vec<(usize, Basic, i64)>> {
    let mut terms: Vec<(usize, Basic, i64)> = Vec::new();
    for (i, coefficient) in a.iter().enumerate() {
        let Some(values) = coefficients_in(coefficient, q)? else {
            continue;
        };
        let k: Option<usize> = if at_zero {
            values.iter().position(|v| !is_zero(v))
        } else {
            values.len().checked_sub(1)
        };
        if let Some(k) = k {
            terms.push((i, values[k].clone(), k as i64));
        }
    }
    Ok(terms)
}

/// The least (`at_zero`) or the greatest of the indices of the terms.
fn extreme_index(terms: &[(usize, Basic, i64)], at_zero: bool) -> Option<i64> {
    let indices = terms.iter().map(|(_, _, k)| *k);
    if at_zero {
        indices.min()
    } else {
        indices.max()
    }
}

/// The exponents `mu` with `c**mu` a root of the indicial equation at `Q = 0`
/// (`at_zero`) or at infinity (`_exponents`).
fn exponents(a: &[Basic], q: &Basic, c: &Basic, at_zero: bool) -> PolyResult<Vec<i64>> {
    let terms: Vec<(usize, Basic, i64)> = extreme_terms(a, q, at_zero)?;
    let Some(extreme) = extreme_index(&terms, at_zero) else {
        return Ok(Vec::new());
    };
    let x: Basic = dummy("X");
    let parts: Vec<Basic> = terms
        .iter()
        .filter(|(_, _, k)| *k == extreme)
        .map(|(i, v, _)| mul2(v, &pow(&x, *i as i64)?))
        .collect::<PolyResult<_>>()?;
    let indicial: Basic = add(&parts)?;
    let mut found: Vec<i64> = Vec::new();
    for mu in -MAX_EXPONENT..=MAX_EXPONENT {
        if is_zero(&cancel(&subs(&indicial, &x, &pow(c, mu)?)?)?) {
            found.push(mu);
        }
    }
    Ok(found)
}

/// The least valuation (`at_zero`) or the greatest degree in `q` of the
/// coefficients (`_extreme_degree`).
fn extreme_degree(a: &[Basic], q: &Basic, at_zero: bool) -> PolyResult<i64> {
    extreme_index(&extreme_terms(a, q, at_zero)?, at_zero)
        .ok_or_else(|| value_error("no coefficient is a nonzero polynomial".to_string()))
}

/// The factors of a term free of `symbols` and the others
/// (`as_independent(*symbols, as_Add=False)`).
fn split(term: &Basic, symbols: &[Basic]) -> PolyResult<(Basic, Basic)> {
    if is_zero(term) {
        return Ok((term.clone(), term.clone()));
    }
    let depends = |e: &Basic| {
        let free = e.free_symbols();
        symbols.iter().any(|s| free.contains(s))
    };
    let (dependent, free): (Vec<Basic>, Vec<Basic>) = factors_of(term).into_iter().partition(depends);
    Ok((mul(&free)?, mul(&dependent)?))
}

/// `(particular, basis)`: a solution of the recurrence and a basis of the
/// solutions of its homogeneous part, polynomials in `n` with coefficients
/// rational in `Q` (module documentation), written with `c**n`; `None` when
/// the equation has no such particular solution (`q_polynomial_solutions`):
/// `(c**n*n/c, [c**n])` for `y(n + 1) = c*y(n) + c**n`, `None` for `y(n + 1) =
/// c**n*y(n) + 1`.
pub fn q_polynomial_solutions(form: &QForm, n: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let (q, c): (&Basic, &Basic) = (&form.q, &form.base);
    let mut common: Basic = Basic::one();
    for e in form.coefficients.iter().chain(std::iter::once(&form.rhs)) {
        let den: Basic = together_denominator(e)?;
        common = cancel(&div(&mul2(&common, &den)?, &gcd(&common, &den)?)?)?;
    }
    let mut a: Vec<Basic> = form
        .coefficients
        .iter()
        .map(|e| cancel(&mul2(e, &common)?))
        .collect::<PolyResult<_>>()?;
    let right: Basic = cancel(&mul2(&form.rhs, &common)?)?;
    while a.last().is_some_and(is_zero) {
        a.pop();
    }
    if a.len() < 2 || is_zero(&a[0]) {
        return Ok(None);
    }
    let order: usize = a.len() - 1;
    // (the denominator of the right-hand side is in `common`: the coefficients carry it)
    let u: Basic = universal_denominator(&a, q, c)?;
    let (v0, d0): (i64, i64) = (extreme_degree(&a, q, true)?, extreme_degree(&a, q, false)?);
    let mut lows: Vec<i64> = exponents(&a, q, c, true)?;
    let mut highs: Vec<i64> = exponents(&a, q, c, false)?;
    let rhs_degree: i64 = degree_in(&right, n)?;
    if !is_zero(&right) {
        let mut valuations: Vec<i64> = Vec::new();
        for t in terms_of(&expand(&right)?) {
            let Some(v) = q_exponent(&split(&t, std::slice::from_ref(q))?.1, q) else {
                return Ok(None);
            };
            valuations.push(v);
        }
        lows.extend(valuations.iter().min().map(|v| v - v0));
        highs.extend(valuations.iter().max().map(|v| v - d0));
    }
    let (Some(lo), Some(high)) = (lows.iter().min().copied(), highs.iter().max().copied()) else {
        return Ok(None);
    };
    let u_degree: i64 = if u.has(q) {
        Poly::new(&u, std::slice::from_ref(q))?.degree(0)?
    } else {
        0
    };
    let hi: i64 = high + u_degree;
    if hi < lo {
        return Ok(None);
    }
    let e: i64 = rhs_degree + order as i64;
    let mut monomials: Vec<Basic> = Vec::new();
    for k in 0..=e {
        for j in lo..=hi {
            monomials.push(mul2(&pow(n, k)?, &pow(q, j)?)?);
        }
    }
    let unknowns: Vec<Basic> = monomials.iter().map(|_| dummy("u")).collect();
    let parts: Vec<Basic> = unknowns
        .iter()
        .zip(&monomials)
        .map(|(u, m)| mul2(u, m))
        .collect::<PolyResult<_>>()?;
    let p: Basic = add(&parts)?;
    let shifted_u: Vec<Basic> = (0..=order)
        .map(|i| cancel(&subs(&u, q, &mul2(q, &pow(c, i as i64)?)?)?))
        .collect::<PolyResult<_>>()?;
    let mut w: Basic = Basic::one();
    for s in &shifted_u {
        w = cancel(&div(&mul2(&w, s)?, &gcd(&w, s)?)?)?;
    }
    let mut parts: Vec<Basic> = Vec::new();
    for i in 0..=order {
        let shift: [(Basic, Basic); 2] = [
            (n.clone(), add(&[n.clone(), int(i as i64)])?),
            (q.clone(), mul2(q, &pow(c, i as i64)?)?),
        ];
        parts.push(mul(&[
            a[i].clone(),
            subs_mapping(&p, &shift)?,
            cancel(&div(&w, &shifted_u[i])?)?,
        ])?);
    }
    let total: Basic = sub(&add(&parts)?, &mul2(&right, &w)?)?;
    let total: Basic = expand(&mul2(&total, &pow(q, (-lo).max(0))?)?)?;
    // the equations by the monomial in n and Q, with their constant terms
    let mut rows: Vec<(Basic, BTreeMap<usize, Basic>, Basic)> = Vec::new();
    for term in terms_of(&total) {
        let (independent, dependent) = split(&term, &unknowns)?;
        let (scalar, monomial) = split(&independent, &[n.clone(), q.clone()])?;
        let column: Option<usize> = unknowns.iter().position(|u| *u == dependent);
        if column.is_none() && dependent != Basic::one() {
            return Ok(None);
        }
        let at: usize = match rows.iter().position(|(key, _, _)| *key == monomial) {
            Some(at) => at,
            None => {
                rows.push((monomial, BTreeMap::new(), Basic::zero()));
                rows.len() - 1
            }
        };
        let row = &mut rows[at];
        let entry: &mut Basic = match column {
            Some(column) => row.1.entry(column).or_insert_with(Basic::zero),
            None => &mut row.2,
        };
        *entry = add(&[entry.clone(), scalar])?;
    }
    let columns: usize = unknowns.len();
    let mut matrix: Vec<Vec<Basic>> = Vec::new();
    for (_, row, constant) in &rows {
        let mut line: Vec<Basic> = (0..columns)
            .map(|j| row.get(&j).cloned().unwrap_or_else(Basic::zero))
            .collect();
        line.push(crate::core::mul::neg(constant)?);
        matrix.push(line);
    }
    let (reduced, pivots) = super::recurr::row_reduce(&matrix)?;
    if pivots.contains(&columns) {
        return Ok(None);
    }
    let back: HashMap<Basic, Basic> = HashMap::from([(q.clone(), crate::core::power::pow(c, n)?)]);
    let written = |vector: &[(usize, Basic)]| -> R {
        let terms: Vec<Basic> = vector
            .iter()
            .map(|(i, v)| mul2(v, &monomials[*i]))
            .collect::<PolyResult<_>>()?;
        Ok(cancel(&div(&add(&terms)?, &u)?)?.xreplace(&back))
    };
    let particular: Vec<(usize, Basic)> = pivots
        .iter()
        .enumerate()
        .map(|(at, column)| (*column, reduced[at][columns].clone()))
        .collect();
    let mut basis: Vec<Basic> = Vec::new();
    for free in (0..columns).filter(|f| !pivots.contains(f)) {
        let mut vector: Vec<(usize, Basic)> = vec![(free, Basic::one())];
        for (at, column) in pivots.iter().enumerate() {
            vector.push((*column, crate::core::mul::neg(&reduced[at][free])?));
        }
        basis.push(written(&vector)?);
    }
    Ok(Some((written(&particular)?, basis)))
}

/// The denominator of `e` written as one fraction (`together_denominator`).
pub fn together_denominator(e: &Basic) -> R {
    Ok(as_numer_denom(&cancel(e)?)?.1)
}

/// The degree of `e` in `n` (`0` when free of it) (`_poly_in`).
fn degree_in(e: &Basic, n: &Basic) -> PolyResult<i64> {
    if !e.free_symbols().contains(n) {
        return Ok(0);
    }
    Poly::new(&expand(e)?, std::slice::from_ref(n))?.degree(0)
}

/// `k` with `monomial = q**k` (times a factor free of `q`) (`_q_exponent`).
fn q_exponent(monomial: &Basic, q: &Basic) -> Option<i64> {
    let mut k: i64 = 0;
    for factor in factors_of(monomial) {
        if factor == *q {
            k += 1;
        } else if factor.is_pow() && factor.args()[0] == *q && is_integer_class(&factor.args()[1]) {
            k += small(&factor.args()[1])?;
        } else if factor.has(q) {
            return None;
        }
    }
    Some(k)
}

/// `e`, a rational function of `n` and of the powers `c**(j*n + k)` of one
/// base, as one factored fraction in `c**n` (`e` as it is otherwise)
/// (`q_normalized`).
pub fn q_normalized(e: &Basic, n: &Basic) -> R {
    let Some(form) = q_form(std::slice::from_ref(e), &Basic::zero(), n, true)? else {
        return Ok(e.clone());
    };
    let back: HashMap<Basic, Basic> = HashMap::from([(form.q.clone(), crate::core::power::pow(&form.base, n)?)]);
    match factor(&form.coefficients[0], &[], false, true) {
        Ok(factored) => Ok(factored.xreplace(&back)),
        Err(error) if not_a_polynomial(&error) => Ok(e.clone()),
        Err(error) => Err(error),
    }
}

/// The integers `0 <= m < limit` at which `e`, a rational function of `n` and
/// of powers `c**(j*n + k)`, has a zero of its numerator for every value of
/// `c`; `None` when `e` is not of that form (`q_integer_zeros`).
pub fn q_integer_zeros(e: &Basic, n: &Basic, limit: i64) -> PolyResult<Option<Vec<i64>>> {
    if !e.free_symbols().contains(n) {
        return Ok(Some(Vec::new()));
    }
    let Some(form) = q_form(std::slice::from_ref(e), &Basic::zero(), n, false)? else {
        return Ok(None);
    };
    let numerator: Basic = as_numer_denom(&form.coefficients[0])?.0;
    let mut zeros: Vec<i64> = Vec::new();
    for m in 0..limit {
        if is_zero(&cancel(&subs(&numerator, &form.q, &pow(&form.base, m)?)?)?) {
            zeros.push(m);
        }
    }
    Ok(Some(zeros))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn symbol(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    #[test]
    fn solutions_polynomial_in_n_and_rational_in_the_power() {
        let (n, c): (Basic, Basic) = (symbol("n"), symbol("c"));
        let power: Basic = crate::core::power::pow(&c, &n).unwrap();
        let one: Basic = Basic::one();
        // y(n + 1) = c**n*y(n) + 1
        let negative = |e: &Basic| crate::core::mul::neg(e).unwrap();
        let form = q_form(&[negative(&power), one.clone()], &one, &n, false)
            .unwrap()
            .unwrap();
        assert!(q_polynomial_solutions(&form, &n).unwrap().is_none());
        // y(n + 1) = c*y(n) + c**n, without a coefficient in c**n
        let form = q_form(&[negative(&c), one], &power, &n, false).unwrap().unwrap();
        let (particular, basis) = q_polynomial_solutions(&form, &n).unwrap().unwrap();
        assert_eq!(particular.to_string(), "c**n*n/c");
        assert_eq!(basis, vec![power]);
    }

    #[test]
    fn integer_zeros_of_a_polynomial_in_the_power() {
        let (n, c): (Basic, Basic) = (symbol("n"), symbol("c"));
        let shifted: Basic = add(&[n.clone(), int(-2)]).unwrap();
        let e: Basic = add(&[crate::core::power::pow(&c, &shifted).unwrap(), int(-1)]).unwrap();
        assert_eq!(q_integer_zeros(&e, &n, 10).unwrap(), Some(vec![2]));
        assert_eq!(q_integer_zeros(&n, &n, 10).unwrap(), None);
    }
}
