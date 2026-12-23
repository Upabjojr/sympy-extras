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

// PORTED FROM SYMPY: sympy/polys/partfrac.py (apart, apart_undetermined_coeffs,
// apart_full_decomposition, apart_list_full_decomposition,
// assemble_partfrac_list) (SymPy 1.14), through sympy_extras; BSD 3-clause license, see
// sympy_extras/LICENSE-SymPy.

use crate::core::add::add;
use crate::core::basic::Basic;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::error::{polys_error, value_error, PolyError, PolyResult, PolysErrorKind};
use crate::numbers::Rat;

use super::densearith::{dup_add, dup_div, dup_mul, dup_pow, dup_quo, dup_rem, dup_sub};
use super::densebasic::{dup_degree, dup_strip};
use super::densetools::{dup_diff, dup_monic};
use super::domains::{Domain, QQ};
use super::euclidtools::{dup_gcd, dup_invert};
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
/// every root. The terms whose coefficient vanishes at a root drop out
/// (`full_decomposition`).
pub fn full_decomposition<K: Domain>(
    p: &[K::Elem],
    q: &[K::Elem],
    x: &Basic,
    k: &K,
    to_expr: ToExpr<K::Elem>,
    summand: Option<Summand>,
) -> PolyResult<Basic> {
    // PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_list_full_decomposition, assemble_partfrac_list
    let (_, factors) = dup_sqf_list(&dup_monic(q, k)?, k);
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
        let inverse: Vec<K::Elem> = dup_invert(&s[0], d, k)?;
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
            let roots: Vec<K::Elem> = dup_monic(&dup_quo(d, &dup_gcd(c, d, k), k)?, k)?;
            if dup_degree(&roots) < 1 {
                continue;
            }
            let b: Vec<K::Elem> = dup_rem(c, &roots, k)?;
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

/// The full decomposition of `P/Q` over the field `K` (`QQ(a, b, ...)` or a
/// number field), its elements written back by `to_expr` (generic in the
/// parameters, as SymPy): the fraction reduced, its polynomial part split off
/// (`_full_over`).
fn full_over<K: Domain>(k: &K, p: &[K::Elem], q: &[K::Elem], x: &Basic, to_expr: ToExpr<K::Elem>) -> PolyResult<Basic> {
    if q.is_empty() {
        return Err(PolyError::ZeroDivision("division by zero".to_string()));
    }
    let h: Vec<K::Elem> = dup_gcd(p, q, k);
    let (p, q) = (dup_quo(p, &h, k)?, dup_quo(q, &h, k)?);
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
        full_decomposition(&p, &q, x, k, to_expr, None)?
    };
    add(&[whole, proper])
}

/// The full decomposition of `numer/denom` whose coefficients have
/// parameters or algebraic numbers: over `QQ(a, b, ...)` or the number field
/// of the algebraic numbers. `NotImplemented` when a coefficient is in
/// neither (`pi`, `exp(a)`, `I*a`) (`_full_apart`).
fn full_apart(numer: &Basic, denom: &Basic, x: &Basic) -> PolyResult<Basic> {
    use crate::integrals::trager;
    let mut coefficients: Vec<Basic> = Vec::new();
    for e in [numer, denom] {
        match trager::powers_of(e, x) {
            Ok(found) => coefficients.extend(found.into_iter().map(|(_, c)| c)),
            Err(PolyError::Value(_)) => {
                return Err(PolyError::NotImplemented(format!("{} is not a polynomial in {}", e, x)))
            }
            Err(error) => return Err(error),
        }
    }
    let mut parameters: Vec<Basic> = Vec::new();
    for c in &coefficients {
        for s in trager::symbols(c) {
            if !parameters.contains(&s) {
                parameters.push(s);
            }
        }
    }
    parameters.sort_by_key(|s| s.to_string());
    if !coefficients.iter().all(|c| {
        !trager::algebraic_atoms(std::slice::from_ref(c)).is_empty() || trager::is_rational_function(c, &parameters)
    }) {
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
            return full_over(&field.domain, &p.rep, &q.rep, x, &|c| field.expr(c));
        }
        if !parameters.is_empty() {
            return Err(PolyError::NotImplemented(
                "the full partial fraction decomposition with algebraic coefficients and parameters together is not \
                 ported yet"
                    .to_string(),
            ));
        }
        let field = trager::algebraic(&trager::NumberField::new(&numbers, trager::MAX_FIELD_DEGREE)?);
        let (p, q) = (field.from_expr(numer, x)?, field.from_expr(denom, x)?);
        full_over(&field.domain, &p.rep, &q.rep, x, &|c| field.expr(c))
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
    let cancelled_polys =
        || -> PolyResult<(Basic, Poly, Poly)> { Poly::new(&numer, gens)?.cancel(&Poly::new(&denom, gens)?) };
    let (common, p, q) = match cancelled_polys() {
        Ok(found) => found,
        Err(PolyError::Polys(..)) => return full_apart(&numer, &denom, &variable),
        Err(error) => return Err(error),
    };
    let (polynomial, p) = p.div(&q)?;
    let (Some(dense_p), Some(dense_q)) = (dense_qq(&p)?, dense_qq(&q)?) else {
        return full_apart(&numer, &denom, &variable);
    };
    let proper: Basic = if dup_degree(&dense_q) <= 1 {
        mul(&[p.as_expr()?, pow(&q.as_expr()?, &Basic::negative_one())?])?
    } else {
        let to_expr = |c: &Rat| -> PolyResult<Basic> { Ok(Basic::from_rational(c.clone())) };
        full_decomposition(&dense_p, &dense_q, &variable, &QQ, &to_expr, None)?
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

/// [`apart`] over the number field of the options `extension` and `gaussian`
/// and of the algebraic coefficients (`apart(..., extension=, gaussian=)`).
pub fn apart_ext(e: &Basic, x: Option<&Basic>, full: bool, extension: &Extension, gaussian: bool) -> PolyResult<Basic> {
    let commutative: bool = !crate::core::expr::is_false(e, crate::core::assumptions::Predicate::commutative);
    if !e.args().is_empty() && !full && commutative {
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
    if e.args().is_empty() {
        return Ok(e.clone());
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
    let cancelled_polys =
        || -> PolyResult<(Basic, Poly, Poly)> { Poly::new(&numer, &gens)?.cancel(&Poly::new(&denom, &gens)?) };
    let (common, p, q) = match cancelled_polys() {
        Ok(found) => found,
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed, m)) => {
            return number_field_apart(e, x, &[])?.ok_or_else(|| polys_error(PolysErrorKind::CoercionFailed, m));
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
