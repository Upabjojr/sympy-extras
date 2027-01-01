//! Port of `sympy_extras/concrete/zeilberger.py`: Zeilberger's algorithm
//! (creative telescoping) for definite sums of hypergeometric terms, the
//! Wilf–Zeilberger certificates and proofs, and the closed forms of
//! definite sums through the recurrence of the algorithm solved by
//! [`crate::solvers::recurr::rsolve_linear`].

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;
use std::sync::Arc;

use crate::concrete::gosper::{gosper_normal, UPoly};
use crate::concrete::karr::SumPoint;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::{is, polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::rationalfield::QQ;
use crate::polys::domains::sparsefractionfield::SparseFractionField;
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &int(-1))?])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}
/// `combsimp(e, generic=True)`: the identity of meromorphic functions the
/// algorithms on hypergeometric terms need.
fn combsimp(e: &Basic) -> R {
    crate::simplify::gammasimp::combsimp_generic(e)
}
/// `gammasimp(e, generic=True)`.
fn gammasimp(e: &Basic) -> R {
    crate::simplify::gammasimp::gammasimp_generic(e)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn lcm_list(seq: &[Basic]) -> R {
    crate::polys::polytools::lcm_list(seq, &[])
}
fn gcd_list(seq: &[Basic]) -> R {
    crate::polys::polytools::gcd_list(seq, &[])
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn limit(e: &Basic, z: &Basic, z0: &Basic) -> R {
    crate::core::limits::limit(e, z, z0, "+")
}
fn rewrite(e: &Basic, target: &str) -> R {
    crate::core::rewriting::rewrite(e, &[], target, &crate::core::rewriting::RewriteHints::default())
}
fn is_rational_function(e: &Basic, k: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(k), PolynomialKind::Rational) == Some(true)
}
fn is_polynomial(e: &Basic, k: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(k), PolynomialKind::Polynomial) == Some(true)
}
fn integer_of(e: &Basic) -> Option<i64> {
    if !matches!(e.head(), Head::Rational { value, .. } if value.is_int()) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}
fn has_nan_or_zoo(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}
fn has_sum_or_product(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Sum | Head::Product))
}
fn is_expr(b: &Basic) -> bool {
    !crate::core::logic::is_boolean(b) && !crate::sets::sets::is_set(b) && !matches!(b.head(), Head::Tuple)
}
/// `to_expr`: `TypeError` for an object which is no expression.
fn to_expr(e: &Basic) -> R {
    if !is_expr(e) {
        return Err(PolyError::Type(format!("an expression is expected, got {}", e)));
    }
    Ok(e.clone())
}

/// The function `S` of the recurrences.
fn s_function() -> Arc<UndefinedFunction> {
    Arc::new(UndefinedFunction::new("S", None, &[]))
}
fn dummy(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    crate::core::symbol::Dummy::new(name, assumptions).0
}

/// The errors of the native algebra on input it does not handle
/// (`_Failures`: `ValueError`, `TypeError`, `NotImplementedError`,
/// `AttributeError`, `BasePolynomialError`); a part of the core which is not
/// ported is no such failure.
fn failure(e: &PolyError) -> bool {
    match e {
        PolyError::Value(_) | PolyError::Type(_) | PolyError::Polys(..) => true,
        PolyError::NotImplemented(m) => !m.starts_with(NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// The output of Zeilberger's algorithm for a term `F(n, k)`
/// (`Telescoper`): the polynomials `a_0(n), ..., a_J(n)` of the recurrence
/// and the rational function `R(n, k)` with `G = R*F`.
#[derive(Clone, Debug)]
pub struct Telescoper {
    pub term: Basic,
    pub n: Basic,
    pub k: Basic,
    pub coefficients: Vec<Basic>,
    pub certificate: Basic,
}

impl Telescoper {
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// The recurrence `sum_j a_j(n) S(n + j)` satisfied by the sum over
    /// `k`, as an expression in the function `name(n)` (`recurrence`).
    pub fn recurrence(&self, name: &str) -> R {
        let f: Arc<UndefinedFunction> = Arc::new(UndefinedFunction::new(name, None, &[]));
        let mut terms: Vec<Basic> = Vec::new();
        for (j, a) in self.coefficients.iter().enumerate() {
            terms.push(mul(&[
                a.clone(),
                f.apply(vec![add(&[self.n.clone(), int(j as i64)])?])?,
            ])?);
        }
        add(&terms)
    }

    /// Verify `sum_j a_j F(n + j, k) = G(n, k + 1) - G(n, k)` by
    /// simplification (`check`).
    pub fn check(&self) -> PolyResult<bool> {
        let (n, k, f) = (&self.n, &self.k, &self.term);
        let mut terms: Vec<Basic> = Vec::new();
        for (j, a) in self.coefficients.iter().enumerate() {
            terms.push(mul(&[a.clone(), subs(f, n, &add(&[n.clone(), int(j as i64)])?)?])?);
        }
        let lhs: Basic = add(&terms)?;
        let g: Basic = mul(&[self.certificate.clone(), f.clone()])?;
        let shifted: Basic = subs(&g, k, &add(&[k.clone(), int(1)])?)?;
        let difference: Basic = combsimp(&div(&add(&[lhs, neg(&shifted)?, g])?, f)?)?;
        Ok(simplify(&difference)? == Basic::zero())
    }
}

/// `f/g` as a rational function of `k`, or `None` (`_rational_ratio`).
fn rational_ratio(f: &Basic, g: &Basic, k: &Basic) -> R2 {
    let mut ratio: Basic = cancel(&combsimp(&div(f, g)?)?)?;
    if !is_rational_function(&ratio, k) {
        // a second attempt through the hypergeometric simplifier
        ratio = match rewrite(&ratio, "gamma")
            .and_then(|r| combsimp(&r))
            .and_then(|r| cancel(&r))
        {
            Ok(r) => r,
            Err(e) if failure(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        if !is_rational_function(&ratio, k) {
            return Ok(None);
        }
    }
    Ok(Some(ratio))
}

/// The bound of Gosper's algorithm on the degree of the polynomial
/// solution `f` of `A(k) f(k+1) - B(k-1) f(k) = c(k)`
/// (`_gosper_degree_bound`).
fn gosper_degree_bound(a: &UPoly, b_shifted: &UPoly, degree_c: i64) -> PolyResult<i64> {
    let (da, db) = (a.degree(), b_shifted.degree());
    if da != db || cancel(&sub(&a.lc(), &b_shifted.lc())?)? != Basic::zero() {
        return Ok(degree_c - da.max(db));
    }
    let m: i64 = da;
    let mut candidates: Vec<i64> = vec![degree_c - m + 1];
    if m >= 1 {
        let d0: Basic = cancel(&div(&sub(&b_shifted.nth(m - 1), &a.nth(m - 1))?, &a.lc())?)?;
        if let Some(v) = integer_of(&d0).filter(|v| *v >= 0) {
            candidates.push(v);
        }
    }
    Ok(*candidates.iter().max().expect("nonempty"))
}

/// Zeilberger's algorithm: a recurrence in `n` for the sum over `k` of a
/// term hypergeometric in `n` and `k`, with its certificate; the orders
/// `min_order` to `max_order` tried in turn (`zeilberger`).
pub fn zeilberger(
    term: &Basic,
    n: &Basic,
    k: &Basic,
    max_order: usize,
    min_order: usize,
) -> PolyResult<Option<Telescoper>> {
    let f: Basic = to_expr(term)?;
    let Some(r) = rational_ratio(&subs(&f, k, &add(&[k.clone(), int(1)])?)?, &f, k)? else {
        return Err(PolyError::Value(format!("{} is not hypergeometric in {}", f, k)));
    };
    let mut ratios: Vec<Basic> = Vec::new();
    for j in 0..=max_order {
        let Some(s) = rational_ratio(&subs(&f, n, &add(&[n.clone(), int(j as i64)])?)?, &f, k)? else {
            return Err(PolyError::Value(format!("{} is not hypergeometric in {}", f, n)));
        };
        ratios.push(s);
    }
    for order in min_order..=max_order {
        if let Some(result) = telescope(&f, n, k, &r, &ratios[..order + 1])? {
            return Ok(Some(result));
        }
    }
    Ok(None)
}

fn upoly(e: &Basic, k: &Basic) -> PolyResult<Option<UPoly>> {
    match UPoly::of(e, k) {
        Ok(p) => Ok(Some(p)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn telescope(f: &Basic, n: &Basic, k: &Basic, r: &Basic, ratios: &[Basic]) -> PolyResult<Option<Telescoper>> {
    let order: usize = ratios.len() - 1;
    let a: Vec<Basic> = (0..=order).map(|j| dummy(&format!("a{}", j), &[])).collect();
    // sum_j a_j F(n+j, k) = F(n, k) P(k)/D(k)
    let parts: Vec<(Basic, Basic)> = ratios.iter().map(numer_denom).collect::<PolyResult<_>>()?;
    let denominators: Vec<Basic> = parts.iter().map(|p| p.1.clone()).collect();
    let d: Basic = lcm_list(&denominators)?;
    let mut terms: Vec<Basic> = Vec::new();
    for j in 0..=order {
        terms.push(mul(&[
            a[j].clone(),
            cancel(&div(&mul(&[parts[j].0.clone(), d.clone()])?, &parts[j].1)?)?,
        ])?);
    }
    let p: Basic = add(&terms)?;
    let Some(p_poly) = upoly(&p, k)? else {
        return Ok(None);
    };
    // the ratio of the term without P: r(k) D(k)/D(k+1)
    let rho: Basic = cancel(&div(
        &mul(&[r.clone(), d.clone()])?,
        &subs(&d, k, &add(&[k.clone(), int(1)])?)?,
    )?)?;
    let (num, den) = numer_denom(&rho)?;
    let (ga, gb, gc) = match gosper_normal(&num, &den, k) {
        Ok(normal) => normal,
        Err(e) if failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let b_shift: UPoly = gb.shift(&int(-1))?;
    let degree_c: i64 = gc.degree() + p_poly.degree();
    let bound: i64 = gosper_degree_bound(&ga, &b_shift, degree_c)?;
    // d < 0 leaves f = 0: the shifts of the term in n may still be
    // linearly dependent over K(n)
    let f_coefficients: Vec<Basic> = (0..bound.max(-1) + 1).map(|i| dummy(&format!("f{}", i), &[])).collect();
    let polynomial = |cs: &[Basic]| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in cs.iter().enumerate() {
            terms.push(mul(&[c.clone(), pow(k, &int(i as i64))?])?);
        }
        add(&terms)
    };
    let fk: Basic = polynomial(&f_coefficients)?;
    let equation: Basic = add(&[
        mul(&[ga.as_expr(k)?, subs(&fk, k, &add(&[k.clone(), int(1)])?)?])?,
        neg(&mul(&[b_shift.as_expr(k)?, fk.clone()])?)?,
        neg(&mul(&[gc.as_expr(k)?, p.clone()])?)?,
    ])?;
    let mut unknowns: Vec<Basic> = f_coefficients.clone();
    unknowns.extend(a.iter().cloned());
    let Some(rows) = upoly(&equation, k)? else {
        return Ok(None);
    };
    let matrix: Vec<Vec<Basic>> = rows
        .c
        .iter()
        .map(|row| {
            unknowns
                .iter()
                .map(|u| cancel(&crate::core::function::diff(row, &[(u.clone(), 1)])?))
                .collect::<PolyResult<Vec<Basic>>>()
        })
        .collect::<PolyResult<_>>()?;
    let nf: usize = f_coefficients.len();
    for vector in nullspace(&matrix, unknowns.len())? {
        let cancelled: Vec<Basic> = vector.iter().map(cancel).collect::<PolyResult<_>>()?;
        let values: Vec<Basic> = normalized(&cancelled, nf, n)?;
        let coefficients: Vec<Basic> = values[nf..].to_vec();
        if coefficients.iter().all(|c| *c == Basic::zero()) {
            continue;
        }
        let f_value: Basic = polynomial(&values[..nf])?;
        let certificate: Basic = factor(&cancel(&div(
            &mul(&[b_shift.as_expr(k)?, f_value])?,
            &mul(&[gc.as_expr(k)?, d.clone()])?,
        )?)?)?;
        return Ok(Some(Telescoper {
            term: f.clone(),
            n: n.clone(),
            k: k.clone(),
            coefficients: coefficients.iter().map(factor).collect::<PolyResult<_>>()?,
            certificate,
        }));
    }
    Ok(None)
}

/// The basis of the null space of a matrix of rational functions read from
/// its reduced row echelon form, the free coordinate one, over the
/// rational functions of its symbols; over the expressions when an entry
/// is not a rational function (`_nullspace`).
pub(crate) fn nullspace(rows: &[Vec<Basic>], columns: usize) -> PolyResult<Vec<Vec<Basic>>> {
    let mut symbols: Vec<Basic> = Vec::new();
    for row in rows {
        for e in row {
            for s in e.free_symbols() {
                if !symbols.contains(&s) {
                    symbols.push(s);
                }
            }
        }
    }
    symbols.sort_by_cached_key(crate::core::sorting::sort_key);
    let mut names: Vec<String> = (0..symbols.len()).map(|i| format!("_zn{}", i)).collect();
    if names.is_empty() {
        names.push("_zn".to_string());
    }
    let symbol = |name: &str| crate::core::symbol::Symbol::new(name, &[]).0;
    let renamed: HashMap<Basic, Basic> = symbols
        .iter()
        .zip(&names)
        .map(|(s, name)| (s.clone(), symbol(name)))
        .collect();
    let restored: HashMap<Basic, Basic> = symbols
        .iter()
        .zip(&names)
        .map(|(s, name)| (symbol(name), s.clone()))
        .collect();
    let field = SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names));
    let mut converted = Vec::new();
    for row in rows {
        let mut line = Vec::new();
        for e in row {
            match field.from_expr(&e.xreplace(&renamed)) {
                Ok(v) => line.push(v),
                Err(err) if failure(&err) => return expression_nullspace(rows, columns),
                Err(err) => return Err(err),
            }
        }
        converted.push(line);
    }
    field
        .nullspace(&converted, columns)?
        .iter()
        .map(|vector| {
            vector
                .iter()
                .map(|v| Ok(field.to_expr(v)?.xreplace(&restored)))
                .collect()
        })
        .collect()
}

/// [`nullspace`] over the expressions (`_expression_nullspace`).
fn expression_nullspace(rows: &[Vec<Basic>], columns: usize) -> PolyResult<Vec<Vec<Basic>>> {
    let (reduced, pivots) = crate::solvers::recurr::row_reduce(rows)?;
    let mut basis: Vec<Vec<Basic>> = Vec::new();
    for free in 0..columns {
        if pivots.contains(&free) {
            continue;
        }
        let mut vector: Vec<Basic> = vec![Basic::zero(); columns];
        vector[free] = Basic::one();
        for (row, pivot) in pivots.iter().enumerate() {
            vector[*pivot] = neg(&reduced[row][free])?;
        }
        basis.push(vector);
    }
    Ok(basis)
}

/// The solution scaled so that the recurrence coefficients are polynomials
/// in `n` without a common factor (`_normalized`).
fn normalized(values: &[Basic], nf: usize, n: &Basic) -> PolyResult<Vec<Basic>> {
    let mut denominators: Vec<Basic> = Vec::new();
    for c in &values[nf..] {
        if *c != Basic::zero() {
            denominators.push(numer_denom(c)?.1);
        }
    }
    if denominators.is_empty() {
        return Ok(values.to_vec());
    }
    let scale: Basic = lcm_list(&denominators)?;
    let mut scaled: Vec<Basic> = values
        .iter()
        .map(|v| cancel(&mul(&[v.clone(), scale.clone()])?))
        .collect::<PolyResult<_>>()?;
    let numerators: Vec<Basic> = scaled[nf..].iter().filter(|c| **c != Basic::zero()).cloned().collect();
    if !numerators.is_empty() && numerators.iter().all(|c| is_polynomial(c, n)) {
        let common: Basic = gcd_list(&numerators)?;
        if common != Basic::zero() && common != Basic::one() {
            scaled = scaled
                .iter()
                .map(|v| cancel(&div(v, &common)?))
                .collect::<PolyResult<_>>()?;
        }
    }
    Ok(scaled)
}

/// The Wilf–Zeilberger certificate `R(n, k)` proving
/// `sum_k term(n, k) == closed_form(n)`; `None` when there is no such
/// rational function (`wz_certificate`).
pub fn wz_certificate(term: &Basic, closed_form: &Basic, n: &Basic, k: &Basic) -> R2 {
    let f: Basic = div(&to_expr(term)?, &to_expr(closed_form)?)?;
    let Some(z) = zeilberger(&f, n, k, 1, 1)? else {
        return Ok(None);
    };
    let (a0, a1) = (&z.coefficients[0], &z.coefficients[1]);
    if cancel(&div(a0, a1)?)? != int(-1) {
        return Ok(None);
    }
    Ok(Some(factor(&cancel(&div(&z.certificate, a1)?)?)?))
}

/// Prove `sum_k term(n, k) == closed_form(n)` for `n >= n0` with a WZ
/// certificate (the sum over all integers `k`, the term vanishing outside a
/// finite range): `Some(true)` when a certificate exists and the identity holds
/// at `n0`, `None` when no certificate is found, `Some(false)` when the identity
/// fails at `n0` or at one of the next two values (where the sums are compared
/// too: the certificate does not see a boundary term which does not vanish)
/// (`wz_prove`).
///
/// The other symbols are parameters: the identity is proved for their generic
/// values, and holds wherever both sides are defined when, as for the binomials
/// of a parameter, the sums are rational functions of them (the certificate may
/// have poles at isolated values of the parameters, `a + b = n` for
/// Vandermonde's identity, where the identity still holds).
pub fn wz_prove(term: &Basic, closed_form: &Basic, n: &Basic, k: &Basic, n0: i64) -> PolyResult<Option<bool>> {
    let Some(r) = wz_certificate(term, closed_form, n, k)? else {
        return Ok(None);
    };
    let f: Basic = div(term, closed_form)?;
    if !wz_identity(&f, &r, n, k)? {
        return Ok(None);
    }
    // the base case, and the two next values, summed over the support
    for v in n0..n0 + 3 {
        let Some(base) = finite_sum(term, k, n, v)? else {
            if v == n0 {
                return Ok(None);
            }
            continue;
        };
        let difference: Basic = sub(&base, &subs(closed_form, n, &int(v))?)?;
        if cancel(&difference)? != Basic::zero() && simplify(&difference)? != Basic::zero() {
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}

/// Whether `F(n + 1, k) - F(n, k) = G(n, k + 1) - G(n, k)` for `G = R*F`:
/// divided by `F`, an identity of rational functions in the shift quotients of
/// `F` (the powers `x**k` and `(x + 1)**n` of a parameter are not combined by the
/// simplification of the whole difference), else by simplification
/// (`_wz_identity`).
fn wz_identity(f: &Basic, r: &Basic, n: &Basic, k: &Basic) -> PolyResult<bool> {
    let next = |x: &Basic| add(&[x.clone(), int(1)]);
    let quotients = || -> PolyResult<(Basic, Basic)> {
        Ok((
            cancel(&combsimp(&div(&subs(f, n, &next(n)?)?, f)?)?)?,
            cancel(&combsimp(&div(&subs(f, k, &next(k)?)?, f)?)?)?,
        ))
    };
    let (in_n, in_k) = match quotients() {
        Ok(found) => found,
        Err(e) if failure(&e) => (Basic::zero(), Basic::zero()),
        Err(e) => return Err(e),
    };
    let rational = |e: &Basic| polynomial_like(e, &[n.clone(), k.clone()], PolynomialKind::Rational) == Some(true);
    if rational(&in_n) && rational(&in_k) {
        let moved: Basic = mul(&[subs(r, k, &next(k)?)?, in_k])?;
        if cancel(&add(&[in_n, int(-1), neg(&moved)?, r.clone()])?)? == Basic::zero() {
            return Ok(true);
        }
    }
    let g: Basic = mul(&[r.clone(), f.clone()])?;
    let difference: Basic = add(&[
        subs(f, n, &next(n)?)?,
        neg(f)?,
        neg(&subs(&g, k, &next(k)?)?)?,
        g.clone(),
    ])?;
    Ok(simplify(&combsimp(&div(&difference, f)?)?)? == Basic::zero())
}

/// The most terms of a base case of [`wz_prove`] with parameters (each term an
/// expression in them) (`_SYMBOLIC_TERMS`).
const SYMBOLIC_TERMS: i64 = 60;

/// `sum_k term(value, k)` over the support of the term, found by expanding
/// from `k = 0` in both directions while the terms are nonzero (at most a few
/// hundred terms, or [`SYMBOLIC_TERMS`] when they are expressions in
/// parameters) (`_finite_sum`).
fn finite_sum(term: &Basic, k: &Basic, n: &Basic, value: i64) -> R2 {
    let f: Basic = subs(term, n, &int(value))?;
    let mut total: Basic = Basic::zero();
    let mut symbolic: bool = false;
    for direction in [1i64, -1] {
        let mut i: i64 = if direction == 1 { 0 } else { -1 };
        let mut zeros: i64 = 0;
        while zeros < 3 && i.abs() < (if symbolic { SYMBOLIC_TERMS } else { 400 }) {
            let t: Basic = subs(&f, k, &int(i))?;
            if t.has(k) || has_nan_or_zoo(&t) {
                return Ok(None);
            }
            if !crate::core::assumptions::is_number(&t) {
                symbolic = true;
            }
            if t == Basic::zero() {
                zeros += 1;
            } else {
                zeros = 0;
                total = add(&[total, t])?;
            }
            i += direction;
        }
        if zeros < 3 {
            return Ok(None);
        }
    }
    Ok(Some(total))
}

/// A closed form of the definite sum `sum_{k=lo}^{hi} term` with `lo` an
/// integer and `hi` either `n` (plus an integer) or `oo`, through the
/// recurrence of Zeilberger's algorithm solved by `rsolve_linear`; the
/// recurrence itself (an equation in `S(n)`) when it finds no closed form (with
/// its first values: [`sum_recurrence`](crate::concrete::creative::sum_recurrence));
/// `None` when there is no recurrence (`zeilberger_sum`).
pub fn zeilberger_sum(term: &Basic, limits: &[Basic], n: Option<&Basic>, max_order: usize, special_values: bool) -> R2 {
    let _evaluating = crate::core::parameters::evaluating();
    if limits.len() != 3 {
        let shown: Vec<String> = limits.iter().map(|l| l.to_string()).collect();
        return Err(PolyError::Value(format!(
            "the limits of a sum are (k, lo, hi), not ({})",
            shown.join(", ")
        )));
    }
    let k: Basic = if limits[0].is_symbol() {
        limits[0].clone()
    } else {
        crate::core::symbol::Symbol::new(&limits[0].to_string(), &[]).0
    };
    let (lo, hi) = (to_expr(&limits[1])?, to_expr(&limits[2])?);
    let f: Basic = to_expr(term)?;
    let n: Basic = match n {
        Some(n) => n.clone(),
        None => {
            let mut candidates: Vec<Basic> = f.free_symbols().into_iter().filter(|s| *s != k).collect();
            candidates.sort_by_key(crate::core::symbol::name_key);
            let mut inside: Vec<Basic> = candidates.iter().filter(|s| hi.has(s)).cloned().collect();
            if inside.is_empty() {
                // the upper limit itself when it is a symbol
                inside = if hi.is_symbol() && hi != k {
                    vec![hi.clone()]
                } else {
                    candidates
                };
            }
            if inside.len() != 1 {
                return Err(PolyError::Value("the summation variable n must be given".to_string()));
            }
            inside[0].clone()
        }
    };
    let solution: Option<Basic> = zeilberger_sum_cases_free(&f, &k, &lo, &hi, &n, max_order)?;
    let Some(solution) = solution else {
        return Ok(None);
    };
    if !special_values || !is_expr(&solution) {
        return Ok(Some(solution));
    }
    let at_point = |point: &SumPoint| -> R2 {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        sum_at_point(&f.xreplace(&rule), &k, &lo, &hi, &n, max_order)
    };
    let found: Basic = crate::concrete::karr::with_special_values_sum(
        &solution,
        &f,
        &[k.clone(), n.clone()],
        &[lo.clone(), hi.clone()],
        &at_point,
        true,
        None,
    )?;
    // (a/(a + n), the sum of (-1)**k*binomial(n, k)/binomial(a + k, k) from 0 to n, was 0 at a = 0, n = 0)
    Ok(Some(crate::concrete::sum_checks::with_cases_at_joint_points(
        &found, &f, &k, &lo, &hi,
    )?))
}

/// The sum at a point of the parameters: by [`zeilberger_sum`], else by
/// Karr's summation when Zeilberger's algorithm gives no closed form there
/// (`_sum_at_point`).
fn sum_at_point(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic, n: &Basic, max_order: usize) -> R2 {
    let limits: [Basic; 3] = [k.clone(), lo.clone(), hi.clone()];
    let found: Option<Basic> = match zeilberger_sum(f, &limits, Some(n), max_order, true) {
        Ok(found) => found,
        Err(PolyError::Value(_)) => None,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(NOT_PORTED_PREFIX) => None,
        Err(e) => return Err(e),
    };
    if let Some(found) = found.filter(is_expr) {
        return Ok(Some(found));
    }
    Ok(Some(crate::concrete::karr::summation(
        f,
        &[(k.clone(), lo.clone(), hi.clone())],
        &[],
        true,
        true,
    )?))
}

/// `Sum(F, (k, lo, hi))` evaluated (left as a sum where it is not)
/// (`_direct_sum`).
fn direct_sum(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic) -> R {
    let s: Basic = crate::concrete::expr_with_limits::sum_(f, &[tuple(vec![k.clone(), lo.clone(), hi.clone()])])?;
    crate::core::function::doit(&s)
}

/// [`zeilberger_sum`] without the cases of the parameters
/// (`_zeilberger_sum`).
fn zeilberger_sum_cases_free(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic, n: &Basic, max_order: usize) -> R2 {
    let Some(z) = zeilberger(f, n, k, max_order, 0)? else {
        return Ok(None);
    };
    let order: usize = z.order();
    // G in a form which is finite where the term vanishes
    let g: Basic = gammasimp(&combsimp(&mul(&[z.certificate.clone(), f.clone()])?)?)?;
    let infinite: bool = matches!(hi.head(), Head::Infinity);
    let shifted_n = |j: usize| add(&[n.clone(), int(j as i64)]);
    let mut rhs: Basic;
    if infinite {
        let top: Basic = limit(&g, k, hi)?;
        if top.has(k) {
            return Ok(None);
        }
        rhs = sub(&top, &value(&g, k, lo)?)?;
    } else {
        let big_k: Basic = subs(hi, n, &shifted_n(order)?)?;
        rhs = sub(&value(&g, k, &add(&[big_k.clone(), int(1)])?)?, &value(&g, k, lo)?)?;
        for (j, a) in z.coefficients.iter().enumerate() {
            let upper: Basic = subs(hi, n, &shifted_n(j)?)?;
            let count: Basic = simplify(&sub(&big_k, &upper)?)?;
            let Some(count) = integer_of(&count).filter(|c| *c >= 0) else {
                return Ok(None);
            };
            for i in 1..=count {
                let at: Basic = subs(&subs(f, n, &shifted_n(j)?)?, k, &add(&[upper.clone(), int(i)])?)?;
                rhs = sub(&rhs, &mul(&[a.clone(), at])?)?;
            }
        }
    }
    let rhs: Basic = simplify(&combsimp(&rhs)?)?;
    let found: Option<Basic> = solved(f, k, lo, hi, n, &z, &rhs, infinite, 0)?;
    if infinite || found.as_ref().is_some_and(is_expr) {
        return Ok(found);
    }
    // known bugs, batch 31: the recurrence summed over the range of S(n) itself (natural boundaries), when the
    // values of G and F beyond it are no help: the sum of binomial(n - k, k) from 0 to n, whose terms vanish for
    // k > n/2, got G(n, n + 3) = -2*(-1)**n*(n + 3) from a limit of gamma functions where binomial(-2, n + 2) is
    // (-1)**n*(n + 3), and no recurrence
    let Some((natural, least)) = natural_boundaries(f, &g, &z, k, lo, hi, n)? else {
        return Ok(found);
    };
    let again: Option<Basic> = solved(f, k, lo, hi, n, &z, &natural, false, least)?;
    Ok(if again.as_ref().is_some_and(is_expr) || found.is_none() {
        again
    } else {
        found
    })
}

/// The sum of `F` from `lo` to `hi` (in `n`) as the solution of the recurrence
/// of `Z` with the right-hand side `rhs`, holding from `n = least` (the first
/// values computed directly); the recurrence when it has no closed form,
/// `None` when it is no equation (`_solved`).
#[allow(clippy::too_many_arguments)]
fn solved(
    f: &Basic,
    k: &Basic,
    lo: &Basic,
    hi: &Basic,
    n: &Basic,
    z: &Telescoper,
    rhs: &Basic,
    infinite: bool,
    least: i64,
) -> R2 {
    let order: usize = z.order();
    let s_fun: Arc<UndefinedFunction> = s_function();
    let shifted_n = |j: usize| add(&[n.clone(), int(j as i64)]);
    let mut terms: Vec<Basic> = Vec::new();
    for (j, a) in z.coefficients.iter().enumerate() {
        terms.push(mul(&[a.clone(), s_fun.apply(vec![shifted_n(j)?])?])?);
    }
    let recurrence: Basic = sub(&add(&terms)?, rhs)?;
    // initial values, from the first n at which the leading coefficient of
    // the recurrence does not vanish any more
    let mut initial: Vec<(Basic, Basic)> = Vec::new();
    let n0: i64 = start(z.coefficients.last().expect("nonempty"), n)?.max(least);
    for i in 0..order as i64 {
        let at: Basic = int(n0 + i);
        let v: Basic = direct_sum(&subs(f, n, &at)?, k, lo, &subs(hi, n, &at)?)?;
        if matches!(v.head(), Head::Sum) || (infinite && !crate::core::assumptions::is_number(&v)) {
            return Ok(recurrence_equation(&recurrence));
        }
        initial.push((s_fun.apply(vec![at])?, v));
    }
    let mut solution: Option<Basic> = None;
    if order == 2 && *rhs == Basic::zero() {
        // S(n + 2) = S(n + 1) + S(n): Fibonacci numbers rather than their Binet form (known bugs, batch 31)
        if let [(_, s0), (_, s1)] = initial.as_slice() {
            solution = fibonacci_solution(&z.coefficients, [s0, s1], n, n0)?;
        }
    }
    if solution.is_some() {
        // (found above)
    } else if order == 0 {
        // the term is Gosper-summable: a_0 S(n) = rhs
        solution = Some(cancel(&div(rhs, &z.coefficients[0])?)?);
    } else if order == 1 && *rhs == Basic::zero() && !initial.is_empty() {
        // a first order homogeneous recurrence: a product of its ratio
        let (a0, a1) = (&z.coefficients[0], &z.coefficients[1]);
        let idx: Basic = dummy("i", &[(Predicate::integer, true)]);
        let ratio: Basic = subs(&cancel(&neg(&div(a0, a1)?)?)?, n, &idx)?;
        let prod: Basic = crate::concrete::products::product(&ratio, &(idx, int(n0), sub(n, &int(1))?))?;
        if !matches!(prod.head(), Head::Product) {
            solution = Some(mul(&[initial[0].1.clone(), prod])?);
        }
    }
    if solution.is_none() {
        // the hypergeometric and d'Alembertian solutions; a solution which
        // is itself a sum is no closed form
        let given: Option<&[(Basic, Basic)]> = if initial.is_empty() { None } else { Some(&initial) };
        let solved: Option<Basic> =
            match crate::solvers::recurr::rsolve_linear(&recurrence, &s_fun.apply(vec![n.clone()])?, given) {
                Ok(solved) => solved,
                Err(e) if failure(&e) => None,
                Err(e) => return Err(e),
            };
        if let Some(solved) = solved.filter(|s| !has_sum_or_product(s)) {
            solution = Some(solved);
        }
    }
    let Some(solution) = solution else {
        return Ok(recurrence_equation(&recurrence));
    };
    let mut solution: Basic = nicer(&solution, n)?;
    if !infinite {
        // gamma(n - a + 1)/gamma(1 - a) as RisingFactorial(1 - a, n), defined at the integers a > 0: the sum of
        // (-1)**k*RisingFactorial(a, k)*binomial(n, k)/factorial(k) from 1 to n was -1 at a = 1, n = 0 (an empty
        // sum)
        solution = crate::concrete::sum_checks::with_rising_factorials(&solution, n)?;
    }
    // the closed form is checked at a few values
    for v in n0..n0 + order as i64 + 3 {
        let at: Basic = int(v);
        let direct: Basic = direct_sum(&subs(f, n, &at)?, k, lo, &subs(hi, n, &at)?)?;
        if matches!(direct.head(), Head::Sum) {
            break;
        }
        if simplify(&sub(&direct, &subs(&solution, n, &at)?)?)? != Basic::zero() {
            // an order-zero recurrence a0 S(n) = rhs would only re-assert
            // the answer the check has just rejected (sympy-extras#33)
            return Ok(if order == 0 {
                None
            } else {
                recurrence_equation(&recurrence)
            });
        }
    }
    if infinite {
        return Ok(Some(solution));
    }
    // the cases at the zero of the base of a power in n: (-1)**n*a*n*(a - 1)**(n - 1), the sum of
    // k*(-a)**k*binomial(n, k) from 0 to n, is undefined at a = 1, n = 0, an empty sum
    let below: Basic = below_the_start(&solution, f, k, lo, hi, n, n0)?;
    Ok(Some(crate::concrete::sum_checks::with_cases_at_zero_powers(
        &below, f, k, lo, hi,
    )?))
}

/// The values of `n` below the start of the recurrence at which a closed form
/// is compared with the sum (`_BELOW`).
const BELOW: i64 = 6;

/// `solution`, the sum of `F` from `lo` to `hi(n)` for `n >= n0`, compared
/// with the sums below `n0` (the empty sum, and those of Karr's convention);
/// on the condition `n >= m` when it is shown wrong at `m - 1`, the
/// unevaluated sum below. The sum of `(-1)**k*binomial(n, k)*binomial(n + k,
/// k)` from 0 to `n` was `(-1)**n`, also at `n = -1`, where the sum is empty;
/// that of `a**k*k*binomial(n, k)` from 0 to `n + 1` was `a*n*(a + 1)**(n -
/// 1)` at `n = -2` (`_below_the_start`).
fn below_the_start(solution: &Basic, f: &Basic, k: &Basic, lo: &Basic, hi: &Basic, n: &Basic, n0: i64) -> R {
    let nonnegative: bool = is_true(n, Predicate::nonnegative);
    if nonnegative && n0 <= 0 {
        return Ok(solution.clone());
    }
    let mut lowest: i64 = n0;
    let mut wrong: bool = false;
    for v in (n0 - BELOW..n0).rev() {
        if nonnegative && v < 0 {
            return Ok(solution.clone());
        }
        let point: Basic = int(v);
        let direct: Basic = direct_sum(&subs(f, n, &point)?, k, lo, &subs(hi, n, &point)?)?;
        if matches!(direct.head(), Head::Sum) {
            wrong = true;
            break;
        }
        if has_nan_or_zoo(&direct) {
            // (no sum there: any value will do)
            continue;
        }
        let at: Basic = subs(solution, n, &point)?;
        if has_nan_or_zoo(&at) || simplify(&sub(&direct, &at)?)? != Basic::zero() {
            wrong = true;
            break;
        }
        lowest = v;
    }
    if !wrong {
        return Ok(solution.clone());
    }
    let holds: Basic = crate::core::relational::ge(n, &int(lowest))?;
    let left: Basic = crate::concrete::expr_with_limits::node(Head::Sum, f, &[(k.clone(), lo.clone(), hi.clone())])?;
    crate::functions::elementary::piecewise::piecewise(&[
        (solution.clone(), holds),
        (left, crate::core::logic::true_()),
    ])
}

fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

fn is_true(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

/// The closed form simplified, the gamma functions of half-integer
/// arguments removed with the duplication formula and factorials or
/// binomials preferred when smaller (`_nicer`).
fn nicer(solution: &Basic, n: &Basic) -> R {
    use crate::functions::special::gamma_functions::gamma;
    let half: Basic = Basic::half();
    let third: Basic = Basic::rational(crate::numbers::Int::ONE, crate::numbers::Int::from(3))?;
    let pi: Basic = Basic::atom(Head::Pi);
    let rule = |g: &Basic| -> R {
        let z: &Basic = &g.args()[0];
        if !is_expr(z) {
            return Ok(g.clone());
        }
        let shifted: Basic = sub(z, &half)?;
        let integral: bool = is_true(&shifted, Predicate::integer)
            || (is_polynomial(&shifted, n)
                && is_true(&constant_term(&shifted, n)?, Predicate::integer)
                && is(&shifted, Predicate::integer) != Some(false));
        if integral {
            let doubled: Basic = mul(&[int(2), shifted.clone()])?;
            return div(
                &mul(&[
                    gamma(&doubled)?,
                    pow(&pi, &half)?,
                    pow(&int(2), &sub(&int(1), &doubled)?)?,
                ])?,
                &gamma(&shifted)?,
            );
        }
        Ok(g.clone())
    };
    let duplicate = |e: &Basic| -> R {
        crate::core::function::replace_where(e, &|g: &Basic| g.is_function(Function::Gamma), &rule)
    };
    let triplicate = |e: &Basic| -> R {
        // gamma(z + 1/3) gamma(z + 2/3) = 2 pi 3**(1/2 - 3z) gamma(3z)/gamma(z)
        let gammas: Vec<Basic> = e.atoms(Some(&|g: &Basic| g.is_function(Function::Gamma)));
        for g in &gammas {
            let a: &Basic = &g.args()[0];
            for h in &gammas {
                let b: &Basic = &h.args()[0];
                if !is_expr(a) || !is_expr(b) {
                    continue;
                }
                let z: Basic = sub(a, &third)?;
                if sub(b, a)? == third && is_polynomial(&z, n) {
                    let three_z: Basic = mul(&[int(3), z.clone()])?;
                    let formula: Basic = div(
                        &mul(&[
                            int(2),
                            pi.clone(),
                            pow(&int(3), &sub(&half, &three_z)?)?,
                            gamma(&three_z)?,
                        ])?,
                        &mul(&[gamma(&z)?, h.clone()])?,
                    )?;
                    let replacement: HashMap<Basic, Basic> = [(g.clone(), formula)].into_iter().collect();
                    return Ok(e.xreplace(&replacement));
                }
            }
        }
        Ok(e.clone())
    };
    let mut candidates: Vec<Basic> = vec![simplify(&combsimp(solution)?)?];
    candidates.push(combsimp(&duplicate(&candidates[0])?)?);
    let last = candidates.last().expect("nonempty").clone();
    candidates.push(combsimp(&triplicate(&last)?)?);
    let last = candidates.last().expect("nonempty").clone();
    candidates.push(combsimp(&rewrite(&last, "factorial")?)?);
    let last = candidates.last().expect("nonempty").clone();
    candidates.push(rewrite(&last, "binomial")?);
    let last = candidates.last().expect("nonempty").clone();
    candidates.push(simplify(&last)?);
    let mut best: Option<((i64, usize), Basic)> = None;
    for c in candidates {
        let key: (i64, usize) = (ops(&c)?, c.to_string().chars().count());
        if best.as_ref().map_or(true, |(b, _)| key < *b) {
            best = Some((key, c));
        }
    }
    Ok(best.expect("nonempty").1)
}

/// The term of degree zero of the polynomial `e` in `n`
/// (`_constant_term`).
fn constant_term(e: &Basic, n: &Basic) -> R {
    Ok(match upoly(e, n)? {
        Some(p) => p.nth(0),
        None => e.clone(),
    })
}

/// The first nonnegative integer from which the leading coefficient has no
/// more integer zeros (`_start`).
fn start(leading: &Basic, n: &Basic) -> PolyResult<i64> {
    if !is_polynomial(leading, n) || !leading.has(n) {
        return Ok(0);
    }
    let mut first: i64 = 0;
    for (f, _) in crate::polys::polytools::factor_list(leading, std::slice::from_ref(n))?.1 {
        let Some(linear) = upoly(&f, n)? else {
            continue;
        };
        if linear.degree() != 1 {
            continue;
        }
        let root: Basic = cancel(&neg(&div(&linear.nth(0), &linear.lc())?)?)?;
        if let Some(r) = integer_of(&root).filter(|r| *r >= first) {
            first = r + 1;
        }
    }
    Ok(first)
}

/// The values of `n` at which the right-hand side of [`natural_boundaries`] is
/// compared with the sums (`_NATURAL_CHECKS`).
const NATURAL_CHECKS: i64 = 6;

/// The right-hand side of the recurrence of `Z` for the sum of `F` from `lo` to
/// `hi(n)`, with the telescoping identity summed over the range of `S(n)`
/// itself, `lo <= k <= hi(n)`, and the terms of `S(n + j)` beyond `hi(n)` added:
///
/// `sum_j a_j S(n + j) = G(n, hi(n) + 1) - G(n, lo) + sum_j a_j
/// sum_{k=hi(n)+1}^{hi(n+j)} F(n + j, k)`
///
/// (the natural boundaries of a term which vanishes in the range beyond its
/// support, `binomial(n - k, k)` for `k > n/2`, rather than the values beyond
/// the range, which the gamma form of `G` gives as limits in `k`, not as the
/// binomials of negative integers). The values are taken at `n = m + n1`, `m >=
/// 0`, from the first `n1 >= 0` at which they are written without a pole (the
/// reciprocal of a gamma function at a nonpositive integer is 0), and the
/// right-hand side is compared with the sums themselves at `n = n1, ..., n1 +
/// 5`. `(rhs, n1)`, the recurrence holding for `n >= n1`; `None` when no such
/// `n1 <= J + 1` is found (known bugs, batch 31) (`_natural_boundaries`).
fn natural_boundaries(
    f: &Basic,
    g: &Basic,
    z: &Telescoper,
    k: &Basic,
    lo: &Basic,
    hi: &Basic,
    n: &Basic,
) -> PolyResult<Option<(Basic, i64)>> {
    let order: i64 = z.order() as i64;
    let mut extra: Vec<i64> = Vec::new();
    for j in 0..=order {
        let count: Basic = simplify(&sub(&subs(hi, n, &add(&[n.clone(), int(j)])?)?, hi)?)?;
        let Some(count) = integer_of(&count).filter(|c| *c >= 0) else {
            return Ok(None);
        };
        extra.push(count);
    }
    let m: Basic = dummy("m", &[(Predicate::integer, true), (Predicate::nonnegative, true)]);
    for least in 0..order + 2 {
        let at: Basic = add(&[m.clone(), int(least)])?;
        let top: Basic = subs(hi, n, &at)?;
        let written = || -> R {
            let gm: Basic = subs(g, n, &at)?;
            let mut rhs: Basic = sub(
                &natural_value(&value(&gm, k, &add(&[top.clone(), int(1)])?)?)?,
                &natural_value(&value(&gm, k, lo)?)?,
            )?;
            for (j, (a, beyond)) in z.coefficients.iter().zip(&extra).enumerate() {
                let fj: Basic = subs(f, n, &add(&[at.clone(), int(j as i64)])?)?;
                for i in 1..=*beyond {
                    let term: Basic = crate::concrete::sum_checks::term_at(&fj, k, &add(&[top.clone(), int(i)])?)?;
                    rhs = add(&[rhs, mul(&[subs(a, n, &at)?, natural_value(&term)?])?])?;
                }
            }
            simplify(&rhs)
        };
        let rhs: Basic = match written() {
            Ok(rhs) => rhs,
            Err(e) if failure(&e) => continue,
            Err(e) => return Err(e),
        };
        let gammas = |node: &Basic| node.is_function(Function::Gamma) || node.is_function(Function::Factorial);
        if has_nan_or_zoo(&rhs) || rhs.preorder().iter().any(gammas) {
            continue;
        }
        let back: Basic = subs(&rhs, &m, &sub(n, &int(least))?)?;
        if natural_rhs_holds(f, k, lo, hi, n, z, &back, least)? {
            return Ok(Some((back, least)));
        }
    }
    Ok(None)
}

/// `e` with the gamma functions at the nonpositive integers and the factorials
/// at the negative integers written `zoo` (so that their reciprocals vanish)
/// (`_natural_value`).
fn natural_value(e: &Basic) -> R {
    let at_pole = |node: &Basic| -> bool {
        let sign: Predicate = if node.is_function(Function::Gamma) {
            Predicate::nonpositive
        } else if node.is_function(Function::Factorial) {
            Predicate::negative
        } else {
            return false;
        };
        let argument: &Basic = &node.args()[0];
        is_expr(argument) && is_true(argument, Predicate::integer) && is_true(argument, sign)
    };
    crate::core::function::replace_where(e, &at_pole, &|_: &Basic| Ok(Basic::zoo()))
}

/// Whether `sum_j a_j(v) S(v + j) = rhs(v)` at `v = least, ..., least + 5`, the
/// sums `S` computed term by term (`_natural_rhs_holds`).
#[allow(clippy::too_many_arguments)]
fn natural_rhs_holds(
    f: &Basic,
    k: &Basic,
    lo: &Basic,
    hi: &Basic,
    n: &Basic,
    z: &Telescoper,
    rhs: &Basic,
    least: i64,
) -> PolyResult<bool> {
    for v in least..least + NATURAL_CHECKS {
        let mut total: Basic = Basic::zero();
        for (j, a) in z.coefficients.iter().enumerate() {
            let at: Basic = int(v + j as i64);
            let direct: Basic = direct_sum(&subs(f, n, &at)?, k, lo, &subs(hi, n, &at)?)?;
            if matches!(direct.head(), Head::Sum) || has_nan_or_zoo(&direct) {
                return Ok(false);
            }
            total = add(&[total, mul(&[subs(a, n, &int(v))?, direct])?])?;
        }
        if simplify(&sub(&total, &subs(rhs, n, &int(v))?)?)? != Basic::zero() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The solution of `a*(S(n + 2) - S(n + 1) - S(n)) = 0` with `S(n0)`, `S(n0 +
/// 1)` given, in Fibonacci numbers: `c*fibonacci(n + t)` or `c*lucas(n + t)`
/// (`|t| <= 3`) when the first values are proportional to those of one of them
/// (for every solution `X` of the recurrence, `X(m + s) = X(s -
/// 1)*fibonacci(m) + X(s)*fibonacci(m + 1)` at every integer `m`), else
/// `A*fibonacci(n - n0) + B*fibonacci(n - n0 + 1)`; `None` for another
/// recurrence (`_fibonacci_solution`).
pub fn fibonacci_solution(coefficients: &[Basic], values: [&Basic; 2], n: &Basic, n0: i64) -> R2 {
    use crate::functions::combinatorial::numbers::{fibonacci, lucas};
    let [a0, a1, a2] = coefficients else {
        return Err(PolyError::Value("a recurrence of order two is expected".to_string()));
    };
    if a2.has(n) || *a2 == Basic::zero() || cancel(&div(a0, a2)?)? != int(-1) || cancel(&div(a1, a2)?)? != int(-1) {
        return Ok(None);
    }
    let [s0, s1] = values;
    let (a, b): (Basic, Basic) = (cancel(&sub(s1, s0)?)?, s0.clone());
    let numbers: [fn(&Basic) -> R; 2] = [|x| fibonacci(x, None), lucas];
    for offset in [0, 1, -1, 2, -2, 3, -3] {
        // (X(n + offset) = X(m + s) for m = n - n0, s = n0 + offset)
        let shift: i64 = n0 + offset;
        for function in numbers {
            let (before, here): (Basic, Basic) = (function(&int(shift - 1))?, function(&int(shift))?);
            let difference: Basic = sub(&mul(&[a.clone(), here.clone()])?, &mul(&[b.clone(), before.clone()])?)?;
            if cancel(&difference)? != Basic::zero() {
                continue;
            }
            let c: Basic = if here != Basic::zero() {
                cancel(&div(&b, &here)?)?
            } else {
                cancel(&div(&a, &before)?)?
            };
            return mul(&[c, function(&add(&[n.clone(), int(offset)])?)?]).map(Some);
        }
    }
    let m: Basic = sub(n, &int(n0))?;
    add(&[
        mul(&[a, fibonacci(&m, None)?])?,
        mul(&[b, fibonacci(&add(&[m.clone(), int(1)])?, None)?])?,
    ])
    .map(Some)
}

/// `G` at `k = at`, by a limit when the substitution is not defined
/// (`_value`).
fn value(g: &Basic, k: &Basic, at: &Basic) -> R {
    let mut v: Basic = subs(g, k, at)?;
    if has_nan_or_zoo(&v) {
        v = limit(g, k, at)?;
    }
    simplify(&v)
}

/// The recurrence as an unevaluated equation, or `None` when it is not one
/// (`_Recurrence`).
fn recurrence_equation(recurrence: &Basic) -> Option<Basic> {
    if has_nan_or_zoo(recurrence) {
        return None;
    }
    Some(crate::core::relational::rel(RelOp::Eq, recurrence, &Basic::zero()))
}

/// The share of the time limit of the settings which
/// [`creative_telescoping_sum`] takes (`Sum.doit` tries it last, on every
/// hypergeometric sum which nothing else evaluated) (`_TELESCOPING_SHARE`).
const TELESCOPING_SHARE: f64 = 0.1;

/// The values of the variable of the recurrence at which a closed form of
/// [`creative_telescoping_sum`] is compared with the sum of the terms
/// (`_CHECKED_VALUES`).
const CHECKED_VALUES: std::ops::Range<i64> = 0..11;

/// The values of the other parameters at the points of that comparison:
/// rationals, and integers (with their signs) for the integer symbols
/// (`_POINT_RATIONALS`, `_POINT_INTEGERS`).
const POINT_RATIONALS: [[(i64, i64); 5]; 3] = [
    [(2, 7), (-5, 11), (13, 3), (-7, 13), (11, 17)],
    [(-3, 19), (23, 9), (7, 31), (-29, 11), (37, 13)],
    [(43, 7), (5, 13), (-5, 47), (53, 11), (3, 61)],
];
const POINT_INTEGERS: [[i64; 7]; 3] = [
    [3, 5, 2, -2, 4, 0, -3],
    [5, 2, 4, -3, 6, 1, -4],
    [4, 6, 3, -5, 2, 0, -1],
];

/// Whether a function may be in a summand of [`creative_telescoping_sum`] (with
/// powers and rational functions): those whose isolated values `eval_sum`
/// turns into cases (`exp(l*k)` has the values `l = 2*pi*I*j` too, where the
/// case `Eq(l, 0)` found for the closed form misses them)
/// (`_TELESCOPED_FUNCTIONS`).
fn telescoped_function(f: Function) -> bool {
    matches!(
        f,
        Function::Binomial
            | Function::Factorial
            | Function::FallingFactorial
            | Function::RisingFactorial
            | Function::Gamma
    )
}

thread_local! {
    /// Whether [`creative_telescoping_sum`] is running: the sums it evaluates on
    /// its way (initial values, sums at points) do not start it again
    /// (`_Telescoping.active`).
    static TELESCOPING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`TELESCOPING`] set until the value is dropped (at an error and at the
/// expiry of the time limit too: the `finally` of the Python).
struct Telescoping;

impl Telescoping {
    fn start() -> Telescoping {
        TELESCOPING.with(|active| active.set(true));
        Telescoping
    }
}

impl Drop for Telescoping {
    fn drop(&mut self) {
        TELESCOPING.with(|active| active.set(false));
    }
}

/// Whether the number `p/q` satisfies the assumptions of `s` which the points
/// of the check may meet (integer, sign, parity) (`_admissible`).
fn admissible(s: &Basic, (p, q): (i64, i64)) -> bool {
    let whole: bool = q == 1;
    [
        (Predicate::integer, whole),
        (Predicate::positive, p > 0),
        (Predicate::negative, p < 0),
        (Predicate::nonnegative, p >= 0),
        (Predicate::nonpositive, p <= 0),
        (Predicate::zero, p == 0),
        (Predicate::even, whole && p % 2 == 0),
        (Predicate::odd, whole && p % 2 != 0),
    ]
    .into_iter()
    .all(|(predicate, holds)| is(s, predicate).map_or(true, |wanted| wanted == holds))
}

/// Points of the `parameters` which satisfy their assumptions (none when one
/// of them has no value among the candidates) (`_check_points`).
fn check_points(parameters: &[Basic]) -> PolyResult<Vec<HashMap<Basic, Basic>>> {
    let mut points: Vec<HashMap<Basic, Basic>> = Vec::new();
    for (rationals, integers) in POINT_RATIONALS.iter().zip(&POINT_INTEGERS) {
        let mut point: HashMap<Basic, Basic> = HashMap::new();
        for (index, s) in parameters.iter().enumerate() {
            let whole = |v: &i64| (*v, 1i64);
            let candidates: Vec<(i64, i64)> = if is_true(s, Predicate::integer) {
                let (before, after) = integers.split_at(index.min(integers.len()));
                after.iter().chain(before).map(whole).collect()
            } else {
                let (before, after) = rationals.split_at(index % rationals.len());
                after
                    .iter()
                    .chain(before)
                    .copied()
                    .chain(integers.iter().map(whole))
                    .collect()
            };
            let Some((p, q)) = candidates.into_iter().find(|v| admissible(s, *v)) else {
                return Ok(Vec::new());
            };
            point.insert(
                s.clone(),
                Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(q))?,
            );
        }
        points.push(point);
    }
    Ok(points)
}

/// Whether two values of a sum at a point are equal: exactly, else to 30
/// digits (gamma functions at half-integers and other constants which the exact
/// difference keeps) (`_agrees`).
fn agrees(closed: &Basic, direct: &Basic) -> PolyResult<bool> {
    let difference: Basic = crate::core::function::expand_default(&sub(closed, direct)?)?;
    if difference == Basic::zero() {
        return Ok(true);
    }
    let modulus =
        |e: &Basic| -> Option<f64> { crate::numeric::reliable_complex(e, 30, &[]).map(|(re, im)| re.hypot(im)) };
    Ok(match (modulus(&difference), modulus(direct)) {
        (Some(value), Some(size)) => value <= 1e-25 * (1.0 + size),
        _ => false,
    })
}

/// Whether `value` is the sum of the terms of `f` from `a` to `b` at `n = 0,
/// ..., 10`, at two points of the other parameters where both sides are defined
/// (of three tried) (`_closed_form_checked`).
fn closed_form_checked(f: &Basic, i: &Basic, a: i64, b: &Basic, n: &Basic, value: &Basic) -> PolyResult<bool> {
    use crate::concrete::sum_checks::{term_at, value_at};
    let mut free = f.free_symbols();
    free.extend(value.free_symbols());
    let mut parameters: Vec<Basic> = free.into_iter().filter(|s| s.is_symbol() && s != i && s != n).collect();
    parameters.sort_by_cached_key(crate::concrete::common_zeros::symbol_name);
    let mut compared: usize = 0;
    for point in check_points(&parameters)? {
        let (f_at, closed_at): (Basic, Basic) = (value_at(f, &point)?, value_at(value, &point)?);
        let mut defined: bool = true;
        for v in CHECKED_VALUES {
            let at: HashMap<Basic, Basic> = HashMap::from([(n.clone(), int(v))]);
            let top: Basic = value_at(b, &at)?;
            let Some(top) = integer_of(&top) else {
                return Ok(false);
            };
            // (Karr's convention below the range: minus the terms between)
            let (reversed, span) = if top >= a - 1 {
                (false, a..top + 1)
            } else {
                (true, top + 1..a)
            };
            let mut terms: Vec<Basic> = Vec::new();
            for j in span {
                terms.push(term_at(&value_at(&f_at, &at)?, i, &int(j))?);
            }
            let closed: Basic = value_at(&closed_at, &at)?;
            if terms.iter().any(has_nan_or_zoo) || has_nan_or_zoo(&closed) {
                // (a pole at the point: another one)
                defined = false;
                break;
            }
            let total: Basic = add(&terms)?;
            if !agrees(&closed, &if reversed { neg(&total)? } else { total })? {
                return Ok(false);
            }
        }
        if defined {
            compared += 1;
            if compared == 2 {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The sum of `f` from `a` to `b` by creative telescoping (the method of
/// [`sum_methods`](super::sum_methods), tried last): the closed form which
/// [`zeilberger_sum`] finds through a recurrence of order at most 2 in the
/// symbol `n` of `b = s*n + c` (`s >= 1`, `c` and `a` integers), within a tenth
/// of the time limit of the settings; `None` when the summand is not
/// hypergeometric in `i` and `n`, there is no such recurrence, or its solution
/// is no closed form. The summand is a product of powers, rational functions,
/// factorials, binomials, rising and falling factorials and gamma functions:
/// the cases of the isolated values of the parameters which `eval_sum` adds are
/// those of the zeros of polynomials (not `exp(l) = 1` at `l = 2*pi*I*j`).
///
/// The closed form is computed for `n >= 0`, its condition when `n` may be
/// negative (the sum unevaluated below, where `eval_sum` extends it as far as
/// Karr's sums agree), and compared with the sum of the terms (Karr's sums for
/// an empty range) at `n = 0, ..., 10`, at two points of the other parameters
/// (rationals, integers within their signs for the integer symbols); a value
/// not compared so is refused. The cases of the parameters are added by
/// `eval_sum`, as for the other methods.
///
/// Known bugs, batch 30: `Sum.doit` did not try creative telescoping, and
/// `Sum(rf(a, k)*rf(b, n - k)*binomial(n, k), (k, 0, n))` stayed unevaluated
/// (`creative_telescoping_sum`).
pub fn creative_telescoping_sum(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    let Some(low) = integer_of(a).filter(|_| crate::core::expr::is_integer_class(a)) else {
        return Ok(None);
    };
    if TELESCOPING.with(std::cell::Cell::get) || b.has(&Basic::oo()) || has_sum_or_product(f) {
        return Ok(None);
    }
    // (Mod, a Function of the port, is no DefinedFunction of the Python)
    let other =
        |node: &Basic| matches!(node.head(), Head::Function(g) if *g != Function::Mod && !telescoped_function(*g));
    if f.preorder().iter().any(other) {
        return Ok(None);
    }
    let symbols: Vec<Basic> = b.free_symbols().into_iter().filter(Basic::is_symbol).collect();
    let [n] = symbols.as_slice() else {
        return Ok(None);
    };
    if is(n, Predicate::integer) == Some(false) {
        return Ok(None);
    }
    let slope: Basic = crate::core::function::derivative(b, n)?;
    let Some(s) = integer_of(&slope).filter(|s| *s >= 1) else {
        return Ok(None);
    };
    let constant: Basic = crate::core::function::expand_default(&sub(b, &mul(&[slope, n.clone()])?)?)?;
    if !crate::core::expr::is_integer_class(&constant) {
        return Ok(None);
    }
    if s == 1 && !f.has(n) {
        // an indefinite sum: the recurrence is S(n + 1) - S(n) = f(n + c + 1), whose hypergeometric solutions are
        // those of Gosper's algorithm, which eval_sum has tried (known bugs, batch 31: the sum of
        // 2**k*k*factorial(k + 2) solved that recurrence again in rsolve_linear, whose closed form tries the sum,
        // and the solution of a recurrence at a = -1 ran out of the time of its cases)
        return Ok(None);
    }
    let m: Basic = dummy("n", &[(Predicate::integer, true), (Predicate::nonnegative, true)]);
    let there: HashMap<Basic, Basic> = HashMap::from([(n.clone(), m.clone())]);
    let (term, top): (Basic, Basic) = (f.xreplace(&there), b.xreplace(&there));
    let compute = || -> R2 {
        let _telescoping = Telescoping::start();
        match zeilberger_sum(&term, &[i.clone(), a.clone(), top.clone()], Some(&m), 2, false) {
            Err(e) if failure(&e) => Ok(None),
            other => other,
        }
    };
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t * TELESCOPING_SHARE);
    let Some(found) = crate::timeout::attempt_within(budget, compute)?.flatten() else {
        return Ok(None);
    };
    let undefined_function = |node: &Basic| matches!(node.head(), Head::Undefined(_));
    if !is_expr(&found)
        || has_sum_or_product(&found)
        || has_nan_or_zoo(&found)
        || found.preorder().iter().any(undefined_function)
    {
        return Ok(None);
    }
    if !closed_form_checked(&term, i, low, &top, &m, &found)? {
        return Ok(None);
    }
    let value: Basic = found.xreplace(&HashMap::from([(m, n.clone())]));
    if is_true(n, Predicate::nonnegative) {
        return Ok(Some(value));
    }
    // (the sums below n = 0 are left to Karr's convention: the closed form of the sum of rf(a, k)*rf(b, 2*n -
    // k)*binomial(2*n, k), rf(a + b, 2*n), is not 0 at n = -1)
    let left: Basic = crate::concrete::expr_with_limits::node(Head::Sum, f, &[(i.clone(), a.clone(), b.clone())])?;
    crate::functions::elementary::piecewise::piecewise(&[
        (value, crate::core::relational::ge(n, &int(0))?),
        (left, crate::core::logic::true_()),
    ])
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::{fibonacci_solution, wz_prove, Basic};
    use crate::core::parsing::parse;

    #[test]
    fn solutions_in_fibonacci_numbers() {
        // Python: test_zeilberger_sum_of_binomials_in_fibonacci_numbers
        let m: Basic = parse("m", true).unwrap();
        for (coefficients, values, n0, expected) in [
            ([-1, -1, 1], [2, 1], 0, Some("lucas(m)")),
            ([-1, -1, 1], [3, 5], 2, Some("fibonacci(m + 2)")),
            ([-1, -1, 1], [1, 3], 0, Some("lucas(m + 1)")),
            ([-1, 1, 1], [1, 1], 0, None),
        ] {
            let given = coefficients.map(Basic::int);
            let [s0, s1] = values.map(Basic::int);
            let found = fibonacci_solution(&given, [&s0, &s1], &m, n0).unwrap();
            assert_eq!(found, expected.map(|e| parse(e, true).unwrap()));
        }
    }

    #[test]
    fn wz_proofs_with_parameters() {
        // Python: test_wz_with_parameters
        let read = |text: &str| parse(text, true).unwrap();
        for (term, closed, expected) in [
            ("binomial(a, k)*binomial(b, n - k)", "binomial(a + b, n)", true),
            ("binomial(n, k)*x**k", "(1 + x)**n", true),
            ("binomial(n, k)", "2**(n + 1)", false),
            ("binomial(n, k)*x**k", "2*(1 + x)**n", false),
        ] {
            let found = wz_prove(&read(term), &read(closed), &read("n"), &read("k"), 0).unwrap();
            assert_eq!(found, Some(expected), "{} {}", term, closed);
        }
    }
}
