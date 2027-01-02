//! Formal power series, ported from `sympy_extras.series.formal` (SymPy's
//! `sympy.series.formal`): the formula of the coefficients of the power
//! series of a function by the rational algorithm, by a simple
//! differential equation and its recurrence (the hypergeometric
//! algorithm), and the series built on it.
//!
//! Additions to SymPy's algorithm. The functions whose coefficients are no
//! hypergeometric terms but known in closed form are read off tables, before
//! the two algorithms ([`named_series`]): `tan`, `cot`, `sec`, `csc`, their
//! hyperbolic counterparts, the squares of `sec` and `csc` and `1/(exp(u) -+
//! 1)` by the Bernoulli and Euler numbers (Laurent series included),
//! `log(cos(u))` and `log(cosh(u))`, `besselj` and `besseli` of any order,
//! `hyper`, `lowergamma` and `uppergamma`, `loggamma`, `digamma` and
//! `polygamma` at `1 + u` (DLMF 4.19, 4.33, 5.7.3, 5.15.1, 8.7.1, 10.2.2,
//! 10.25.2, 16.2.1, 24.2), `exp(a*exp(u))` by the Bell polynomials, for `u =
//! c*x**m`; `erf`, `erfc`, `erfi` of `a + c*x` by the Hermite polynomials; a
//! function `H(LambertW(u))` by the Lagrange-Bürmann formula (Comtet,
//! *Advanced Combinatorics*, 3.8), whose right-hand side is again a formal
//! power series. When no simple differential equation is found, the
//! *holonomic route* takes the differential equation of least order of the
//! closure of the D-finite functions ([`crate::integrals::dfinite`], after
//! Chyzak) and solves its recurrence the same way. A function with an
//! essential singularity at the point (`exp(-x)` at `oo`, `exp(-1/x)` at 0)
//! has no formal power series and is refused (SymPy returned the series with
//! the exponentially small part dropped: the zero series of `exp(-x)` at
//! `oo`). [`fps`] returns within the `timeout` of the settings.

// PORTED FROM SYMPY: sympy/series/formal.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.
// Changes: strict typing; the helpers of the Python port (its linsolve,
// full partial fractions in place of the RootSum of SymPy's
// apart(full=True), the terms being needed one by one, the rsolve with
// initial values).

use std::sync::Arc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, UndefinedFunction};
use crate::core::expr::is_true;
use crate::error::{PolyError, PolyResult};
use crate::timeout::attempt_within;

type R = PolyResult<Basic>;

/// A formula of the coefficients: `(formula, independent terms, first
/// index)`.
pub type Formula = (Basic, Basic, Basic);

/// Hypergeometric solutions: pairs `(term, exponent)`.
pub type Solutions = Vec<(Basic, Basic)>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn independent(e: &Basic, x: &Basic, as_add: bool) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_independent(e, x, as_add)
}
fn rational_in(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(x), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}
fn has_infinity(e: &Basic) -> bool {
    e.has(&Basic::zoo()) || e.has(&Basic::oo()) || e.has(&Basic::nan())
}

/// `isinstance(e, Integer)`: its value.
fn integer_class(e: &Basic) -> Option<i64> {
    if !matches!(
        e.head(),
        Head::Rational {
            integer_class: true,
            ..
        }
    ) {
        return None;
    }
    e.to_string().parse::<i64>().ok()
}

/// `a < b` decided (SymPy raises `TypeError` when it cannot) (`_lt`).
fn lt(a: &Basic, b: &Basic) -> PolyResult<bool> {
    let d: Basic = sub(b, a)?;
    if is_true(&d, Predicate::extended_positive) {
        return Ok(true);
    }
    if is_true(&d, Predicate::extended_nonpositive) {
        return Ok(false);
    }
    Err(PolyError::Type(format!(
        "cannot determine truth value of {} < {}",
        a, b
    )))
}

/// `isinstance(e, Number) and e == 0` (`_is_zero`).
fn is_zero(e: &Basic) -> bool {
    e.is_number_class() && *e == Basic::zero()
}

/// SymPy's `e.as_coeff_add(*deps)`: the terms free of `deps` added, and
/// the others (`_coeff_add`).
fn coeff_add(e: &Basic, deps: &[Basic]) -> PolyResult<(Basic, Vec<Basic>)> {
    let mut free: Vec<Basic> = Vec::new();
    let mut dependent: Vec<Basic> = Vec::new();
    for t in crate::core::expr::terms_of(e) {
        if deps.iter().any(|d| t.has(d)) {
            dependent.push(t);
        } else {
            free.push(t);
        }
    }
    Ok((add(&free)?, dependent))
}

/// `Derivative(g(x), x, i)`: `g(x)` itself for `i = 0` (`_derivative`).
fn derivative_of(gx: &Basic, x: &Basic, i: u64) -> Basic {
    if i == 0 {
        return gx.clone();
    }
    crate::core::function::derivative_node(gx, &[(x.clone(), i)])
}

fn limit0(e: &Basic, x: &Basic) -> R {
    crate::core::limits::limit(e, x, &Basic::zero(), "+")
}

/// The finite limit of `e` at 0 from the right, or `None` (`_limit_right`).
fn limit_right(e: &Basic, w: &Basic) -> PolyResult<Option<Basic>> {
    let found: Basic = match crate::core::limits::limit(e, w, &Basic::zero(), "+") {
        Ok(found) => found,
        Err(PolyError::Value(_) | PolyError::Pole(_)) => return Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(err) => return Err(err),
    };
    let unevaluated: bool = found.preorder().iter().any(|n| matches!(n.head(), Head::Limit));
    if unevaluated
        || found.has(w)
        || (!is_true(&found, Predicate::finite) && crate::core::assumptions::is_number(&found))
    {
        return Ok(None);
    }
    Ok(Some(found))
}

/// SymPy's `integrate(e, x)`: an antiderivative, the unevaluated integral
/// when there is none (`_integrate`).
fn integrate(e: &Basic, x: &Basic) -> R {
    if !e.has(x) {
        return mul(&[e.clone(), x.clone()]);
    }
    crate::integrals::indefinite::indefinite_integral(e, x, &[], true)
}

/// The roots of the polynomial `p` in `k` (none for a constant), in their
/// order (`_roots`).
fn roots_of(p: &Basic, k: &Basic) -> PolyResult<Vec<(Basic, usize)>> {
    if !p.has(k) {
        return Ok(Vec::new());
    }
    match crate::polys::polyroots::roots(p, std::slice::from_ref(k), true, true, None) {
        Ok(found) => Ok(found.iter().map(|(r, m)| (r.clone(), *m)).collect()),
        Err(PolyError::Polys(..)) => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

fn numerator(e: &Basic) -> R {
    Ok(numer_denom(e)?.0)
}

/// SymPy's `linsolve` as `fps` reads it: the unknowns with their values,
/// the free unknowns with themselves; empty when there is no solution
/// (Gauss-Jordan elimination, `cancel` deciding the zeros) (`_linsolve`).
fn linsolve(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for e in equations {
        let mut row: Vec<Basic> = Vec::new();
        for u in unknowns {
            let c: Basic = cancel(&diff(e, u, 1)?)?;
            if unknowns.iter().any(|v| c.has(v)) {
                return Ok(Vec::new());
            }
            row.push(c);
        }
        let mut at_zero: Basic = e.clone();
        for u in unknowns {
            at_zero = subs(&at_zero, u, &Basic::zero())?;
        }
        row.push(cancel(&at_zero)?);
        rows.push(row);
    }
    let n: usize = unknowns.len();
    let mut pivots: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    for c in 0..n {
        let mut p: Option<usize> = None;
        for (i, row) in rows.iter().enumerate().skip(r) {
            if cancel(&row[c])? != Basic::zero() {
                p = Some(i);
                break;
            }
        }
        let Some(p) = p else { continue };
        rows.swap(r, p);
        let lead: Basic = rows[r][c].clone();
        rows[r] = rows[r]
            .iter()
            .map(|v| cancel(&div(v, &lead)?))
            .collect::<PolyResult<_>>()?;
        for i in 0..rows.len() {
            if i != r && rows[i][c] != Basic::zero() {
                let factor: Basic = rows[i][c].clone();
                let pivot_row: Vec<Basic> = rows[r].clone();
                rows[i] = rows[i]
                    .iter()
                    .zip(&pivot_row)
                    .map(|(a, b)| cancel(&sub(a, &mul(&[factor.clone(), b.clone()])?)?))
                    .collect::<PolyResult<_>>()?;
            }
        }
        pivots.push(c);
        r += 1;
    }
    for row in &rows[r..] {
        if cancel(&row[n])? != Basic::zero() {
            return Ok(Vec::new());
        }
    }
    let mut solution: Vec<(Basic, Basic)> = unknowns.iter().map(|u| (u.clone(), u.clone())).collect();
    for (i, &c) in pivots.iter().enumerate() {
        let mut value: Basic = neg(&rows[i][n])?;
        for j in 0..n {
            if j != c && !pivots[..i].contains(&j) && rows[i][j] != Basic::zero() {
                value = sub(&value, &mul(&[rows[i][j].clone(), unknowns[j].clone()])?)?;
            }
        }
        solution[c].1 = cancel(&value)?;
    }
    Ok(solution)
}

/// SymPy's `rsolve` with initial values: `None` when no closed form is
/// found (`_rsolve`).
fn rsolve(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    match crate::solvers::recurr::rsolve_linear(equation, y, Some(init)) {
        Ok(v) => Ok(v),
        Err(PolyError::Value(_) | PolyError::NotImplemented(_) | PolyError::Type(_) | PolyError::ZeroDivision(_)) => {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// The quotient of the polynomial of coefficients `d` (highest first) by
/// `x - a`, `a` a root (synthetic division) (`_taylor_shift_division`).
fn taylor_shift_division(d: &[Basic], a: &Basic) -> PolyResult<Vec<Basic>> {
    let mut quotient: Vec<Basic> = Vec::new();
    let mut carry: Basic = Basic::zero();
    for c in &d[..d.len() - 1] {
        carry = expand(&add(&[c.clone(), mul(&[a.clone(), carry])?])?)?;
        quotient.push(carry.clone());
    }
    Ok(quotient)
}

/// The full partial fraction decomposition of the rational function `f`
/// with numerical coefficients over the roots of its denominator; `None`
/// when a root is not found or a coefficient is symbolic (`_apart_full`).
fn apart_full(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::polys::polytools::Poly;
    let (num, den) = numer_denom(&cancel(f)?)?;
    if num
        .free_symbols()
        .iter()
        .chain(den.free_symbols().iter())
        .any(|s| s != x)
    {
        return Ok(None);
    }
    let gens: &[Basic] = std::slice::from_ref(x);
    let (p, q) = (Poly::new(&num, gens)?, Poly::new(&den, gens)?);
    let (polynomial, remainder) = p.div(&q)?;
    let mut terms: Vec<Basic> = vec![polynomial.as_expr()?];
    let (_, factors) = q.sqf_list()?;
    let whole: Basic = div(&remainder.as_expr()?, &q.as_expr()?)?;
    for (d, n) in factors {
        if d.degree(0)? <= 0 {
            continue;
        }
        let found: Vec<(Basic, usize)> = roots_of(&d.as_expr()?, x)?;
        if found.iter().map(|(_, m)| *m).sum::<usize>() as i64 != d.degree(0)? {
            return Ok(None);
        }
        let cofactor: Basic = cancel(&mul(&[whole.clone(), pow(&d.as_expr()?, &int(n as i64))?])?)?;
        let coefficients: Vec<Basic> = d.all_coeffs()?;
        for (a, _) in &found {
            let quotient: Vec<Basic> = taylor_shift_division(&coefficients, a)?;
            let mut w_terms: Vec<Basic> = Vec::new();
            for (i, c) in quotient.iter().enumerate() {
                w_terms.push(mul(&[c.clone(), pow(x, &int((coefficients.len() - 2 - i) as i64))?])?);
            }
            let w: Basic = add(&w_terms)?;
            let g: Basic = div(&cofactor, &pow(&w, &int(n as i64))?)?;
            let mut derivative: Basic = g;
            for j in 0..n {
                if j > 0 {
                    derivative = div(&diff(&derivative, x, 1)?, &int(j as i64))?;
                }
                let c: Basic = crate::simplify::radsimp::radsimp(&expand(&subs(&derivative, x, a)?)?, true, 4)?;
                terms.push(div(&c, &pow(&sub(x, a)?, &int((n - j) as i64))?)?);
            }
        }
    }
    Ok(Some(add(&terms)?))
}

fn apart(f: &Basic, x: &Basic, full: bool) -> PolyResult<Option<Basic>> {
    if full {
        if let Some(found) = apart_full(f, x)? {
            return Ok(Some(found));
        }
    }
    match crate::polys::partfrac::apart(f, Some(x), false) {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_)) => {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

// -- the rational algorithm

/// The formula of the coefficients of the power series of `f` at 0 by the
/// rational algorithm, when `f` or one of its first `order` derivatives is
/// a rational function: `(formula, independent terms, first index)`
/// (`rational_algorithm`).
pub fn rational_algorithm(f: &Basic, x: &Basic, k: &Basic, order: usize, full: bool) -> PolyResult<Option<Formula>> {
    use crate::functions::combinatorial::factorials::factorial;
    let mut derivative: Basic = f.clone();
    let mut ds: Vec<Basic> = Vec::new();
    for i in 0..=order {
        if i > 0 {
            derivative = diff(&derivative, x, 1)?;
        }
        if rational_in(&derivative, x) {
            let mut coeff: Basic = Basic::zero();
            let mut sep: Basic = Basic::zero();
            let Some(terms) = apart(&derivative, x, full)? else {
                return Ok(None);
            };
            for t in crate::core::expr::terms_of(&terms) {
                let (mut num, mut den) = numer_denom(&t)?;
                if !den.has(x) {
                    sep = add(&[sep, t.clone()])?;
                    continue;
                }
                if den.is_mul() {
                    let (ind, rest) = independent(&den, x, false)?;
                    den = rest;
                    num = div(&num, &ind)?;
                }
                let (base, exponent) = crate::core::expr::as_base_exp(&den)?;
                let Some(j) = integer_class(&exponent) else {
                    return Ok(None);
                };
                let (a, xterms) = coeff_add(&base, std::slice::from_ref(x))?;
                if is_zero(&a) {
                    sep = add(&[sep, t.clone()])?;
                    continue;
                }
                // an irreducible quadratic (kept by apart without full) gave
                // a wrong formula in SymPy; the algorithm declines
                if xterms.len() != 1 {
                    return Ok(None);
                }
                let (xc, rest) = independent(&xterms[0], x, false)?;
                if rest != *x {
                    return Ok(None);
                }
                let a: Basic = neg(&div(&a, &xc)?)?;
                num = div(&num, &pow(&xc, &int(j))?)?;
                // binomial(j + k - 1, k) rewritten with factorials
                let binom: Basic = div(
                    &factorial(&add(&[int(j - 1), k.clone()])?)?,
                    &mul(&[factorial(k)?, factorial(&int(j - 1))?])?,
                )?;
                let sign: Basic = pow(&int(-1), &int(j))?;
                let term: Basic = div(&mul(&[sign, num, binom])?, &pow(&a, &add(&[int(j), k.clone()])?)?)?;
                coeff = add(&[coeff, term])?;
            }
            if is_true(&coeff, Predicate::zero) {
                return Ok(None);
            }
            if coeff.has(x) || has_infinity(&coeff) {
                return Ok(None);
            }
            for j in 0..i {
                coeff = div(&coeff, &add(&[k.clone(), int(j as i64 + 1)])?)?;
                sep = integrate(&sep, x)?;
                let previous: Basic = ds.pop().expect("a derivative");
                // the constant of integration
                sep = add(&[sep.clone(), limit0(&sub(&previous, &sep)?, x)?])?;
            }
            let shifted: Basic = subs(&coeff, k, &sub(k, &int(i as i64))?)?;
            return Ok(Some((shifted, sep, int(i as i64))));
        }
        ds.push(derivative.clone());
    }
    Ok(None)
}

/// The terms grouped into sums whose quotients are not rational functions
/// of `x` (`rational_independent`).
pub fn rational_independent(terms: &[Basic], x: &Basic) -> PolyResult<Vec<Basic>> {
    if terms.is_empty() {
        return Ok(Vec::new());
    }
    let mut ind: Vec<Basic> = vec![terms[0].clone()];
    for t in &terms[1..] {
        let n: Basic = independent(t, x, true)?.1;
        let mut placed: bool = false;
        for term in ind.iter_mut() {
            let d: Basic = independent(term, x, true)?.1;
            let q: Basic = cancel(&div(&n, &d)?)?;
            if rational_in(&q, x) {
                *term = add(&[term.clone(), t.clone()])?;
                placed = true;
                break;
            }
        }
        if !placed {
            ind.push(t.clone());
        }
    }
    Ok(ind)
}

/// The undefined function `name`.
pub fn undefined(name: &str) -> Arc<UndefinedFunction> {
    Arc::new(UndefinedFunction::new(name, None, &[]))
}

fn apply(g: &Arc<UndefinedFunction>, arg: &Basic) -> R {
    g.apply(vec![arg.clone()])
}

/// The simple differential equations `g**(k) + sum A_j g**(j) = 0` with
/// rational coefficients which `f` satisfies, for `k` up to `order`, one
/// at a time as Python's generator yields them (`simpleDE`).
pub struct SimpleDe {
    f: Basic,
    x: Basic,
    gx: Basic,
    a: Vec<Basic>,
    order: usize,
    k: usize,
    found: bool,
}

impl SimpleDe {
    pub fn new(f: &Basic, x: &Basic, g: &Arc<UndefinedFunction>, order: usize) -> PolyResult<SimpleDe> {
        Ok(SimpleDe {
            f: f.clone(),
            x: x.clone(),
            gx: apply(g, x)?,
            a: (0..order)
                .map(|i| crate::core::symbol::Symbol::new(&format!("a{}", i), &[]).0)
                .collect(),
            order,
            k: 0,
            found: false,
        })
    }

    fn make(&self, k: usize) -> PolyResult<(Basic, Basic)> {
        let (f, x) = (&self.f, &self.x);
        let mut eq_terms: Vec<Basic> = vec![diff(f, x, k as u64)?];
        let mut de_terms: Vec<Basic> = vec![derivative_of(&self.gx, x, k as u64)];
        for (i, ai) in self.a.iter().enumerate().take(k) {
            eq_terms.push(mul(&[ai.clone(), diff(f, x, i as u64)?])?);
            de_terms.push(mul(&[ai.clone(), derivative_of(&self.gx, x, i as u64)])?);
        }
        Ok((add(&eq_terms)?, add(&de_terms)?))
    }

    /// The next equation `(DE, k)`, `None` when there are no more.
    pub fn next_de(&mut self) -> PolyResult<Option<(Basic, usize)>> {
        while self.k < self.order {
            self.k += 1;
            let k: usize = self.k;
            let (eq_, mut de) = self.make(k)?;
            let terms: Vec<Basic> = crate::core::printing::ordered_terms(&crate::core::expr::terms_of(&expand(&eq_)?));
            let ind: Vec<Basic> = rational_independent(&terms, &self.x)?;
            if self.found || ind.len() == k {
                let sol: Vec<(Basic, Basic)> = linsolve(&ind, &self.a[..k])?;
                if !sol.is_empty() {
                    self.found = true;
                    de = crate::core::subs::subs_mapping(&de, &sol)?;
                }
                de = numerator(&de)?;
                let factored: Basic = crate::polys::polytools::factor(&de, &[], false, true)?;
                de = dependent_factor_derivative(&factored)?;
                let first: Basic = crate::core::function::derivative_node(&self.gx, &[(self.x.clone(), 1)]);
                return Ok(Some((
                    crate::simplify::radsimp::collect(&de, &[first], None, Some(false))?,
                    k,
                )));
            }
        }
        Ok(None)
    }
}

/// All the equations of [`SimpleDe`] (`list(simpleDE(...))`).
pub fn simple_de(f: &Basic, x: &Basic, g: &Arc<UndefinedFunction>, order: usize) -> PolyResult<Vec<(Basic, usize)>> {
    let mut iter: SimpleDe = SimpleDe::new(f, x, g, order)?;
    let mut result: Vec<(Basic, usize)> = Vec::new();
    while let Some(item) = iter.next_de()? {
        result.push(item);
    }
    Ok(result)
}

/// The first factor of `e` with a `Derivative` (SymPy's
/// `e.as_coeff_mul(Derivative)[1][0]`) (`_dependent_factor`).
fn dependent_factor_derivative(e: &Basic) -> R {
    for f in crate::core::expr::factors_of(e) {
        if f.preorder().iter().any(|n| matches!(n.head(), Head::Derivative)) {
            return Ok(f);
        }
    }
    Err(PolyError::Value(format!("no factor of {} has Derivative", e)))
}

/// The applied unknown function of a differential equation, the first by
/// the sort key (`_applied`).
fn applied(de: &Basic) -> R {
    let mut found: Vec<Basic> = de.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Undefined(_))));
    found.sort_by_key(crate::core::sorting::sort_key);
    found
        .into_iter()
        .next()
        .ok_or_else(|| PolyError::Value(format!("no unknown function in {}", de)))
}

/// The total order of a derivative, 0 for anything else (`_order_of`).
fn order_of(d: &Basic) -> PolyResult<i64> {
    if !matches!(d.head(), Head::Derivative) {
        return Ok(0);
    }
    let mut total: i64 = 0;
    for (_, n) in crate::core::function::derivative_orders(d) {
        total += integer_class(&n).ok_or_else(|| PolyError::Value(format!("a symbolic order in {}", d)))?;
    }
    Ok(total)
}

/// The recurrence of a differential equation with constant coefficients:
/// `f**(j) -> r(k + j)`, the lowest term `r(k)` (`exp_re`).
pub fn exp_re(de: &Basic, r: &Arc<UndefinedFunction>, k: &Basic) -> R {
    let mut re: Basic = Basic::zero();
    let g: Basic = applied(de)?;
    let mut mini: Option<i64> = None;
    for t in crate::core::expr::terms_of(de) {
        let (coeff, d) = independent(&t, &g, false)?;
        let j: i64 = order_of(&d)?;
        if mini.map_or(true, |m| j < m) {
            mini = Some(j);
        }
        re = add(&[re, mul(&[coeff, apply(r, &add(&[k.clone(), int(j)])?)?])?])?;
    }
    if let Some(m) = mini.filter(|m| *m != 0) {
        re = subs(&re, k, &sub(k, &int(m))?)?;
    }
    Ok(re)
}

/// The recurrence of a differential equation with polynomial
/// coefficients: `x**l f**(j) -> rf(k + 1 - l, j) r(k + j - l)`, the
/// lowest term `r(k)` (`hyper_re`).
pub fn hyper_re(de: &Basic, r: &Arc<UndefinedFunction>, k: &Basic) -> R {
    use crate::functions::combinatorial::factorials::rf;
    let mut re: Basic = Basic::zero();
    let g: Basic = applied(de)?;
    let mut xs: Vec<Basic> = g.free_symbols().into_iter().collect();
    xs.sort_by_key(crate::core::sorting::sort_key);
    let x: Basic = xs[0].clone();
    let mut mini: Option<Basic> = None;
    for t in crate::core::expr::terms_of(&expand(de)?) {
        let (coeff, d) = independent(&t, &g, false)?;
        let (c, v) = independent(&coeff, &x, false)?;
        let l: Basic = crate::solvers::solvers::as_coeff_exponent(&v, &x)?.1;
        let j: i64 = order_of(&d)?;
        let shift: Basic = sub(&add(&[k.clone(), int(1)])?, &l)?;
        let at: Basic = sub(&add(&[k.clone(), int(j)])?, &l)?;
        re = add(&[re, mul(&[c, rf(&shift, &int(j))?, apply(r, &at)?])?])?;
        let jl: Basic = sub(&int(j), &l)?;
        let smaller: bool = match &mini {
            None => true,
            Some(m) => lt(&jl, m)?,
        };
        if smaller {
            mini = Some(jl);
        }
    }
    if let Some(m) = mini {
        re = subs(&re, k, &sub(k, &m)?)?;
    }
    let m: Basic = crate::core::symbol::Wild::new("m", Vec::new(), Vec::new(), &[]).0;
    crate::simplify::radsimp::collect(&re, &[apply(r, &add(&[k.clone(), m])?)?], None, Some(false))
}

// -- the hypergeometric algorithm

/// The function and the recurrence `Q(k) a(k + m) = P(k) a(k)` under the
/// transformations of [`rsolve_hypergeometric`] (`_State`).
#[derive(Clone, Debug)]
struct State {
    f: Basic,
    p: Basic,
    q: Basic,
    m: Basic,
}

fn transformation_a(s: &State, x: &Basic, k: &Basic, shift: &Basic) -> PolyResult<State> {
    let k_shift: Basic = add(&[k.clone(), shift.clone()])?;
    Ok(State {
        f: mul(&[s.f.clone(), pow(x, &neg(shift)?)?])?,
        p: subs(&s.p, k, &k_shift)?,
        q: subs(&s.q, k, &k_shift)?,
        m: s.m.clone(),
    })
}

fn transformation_c(s: &State, x: &Basic, k: &Basic, scale: &Basic) -> PolyResult<State> {
    let k_scale: Basic = div(k, scale)?;
    Ok(State {
        f: subs(&s.f, x, &pow(x, scale)?)?,
        p: subs(&s.p, k, &k_scale)?,
        q: subs(&s.q, k, &k_scale)?,
        m: mul(&[s.m.clone(), scale.clone()])?,
    })
}

fn transformation_e(s: &State, x: &Basic, k: &Basic) -> PolyResult<State> {
    let k1: Basic = add(&[k.clone(), int(1)])?;
    Ok(State {
        f: diff(&s.f, x, 1)?,
        p: mul(&[subs(&s.p, k, &k1)?, add(&[k.clone(), s.m.clone(), int(1)])?])?,
        q: mul(&[subs(&s.q, k, &k1)?, k1.clone()])?,
        m: s.m.clone(),
    })
}

fn apply_shift(sol: &Solutions, shift: &Basic) -> PolyResult<Solutions> {
    sol.iter()
        .map(|(res, cond)| Ok((res.clone(), add(&[cond.clone(), shift.clone()])?)))
        .collect()
}

fn apply_scale(sol: &Solutions, scale: &Basic) -> PolyResult<Solutions> {
    sol.iter()
        .map(|(res, cond)| Ok((res.clone(), div(cond, scale)?)))
        .collect()
}

/// The term `res*x**cond` integrated is `res*x**(cond + 1)/(cond + 1)`;
/// SymPy divides by the coefficient of `k` in `cond` as well
/// (sympy/sympy#31275) (`_apply_integrate`).
fn apply_integrate(sol: &Solutions) -> PolyResult<Solutions> {
    sol.iter()
        .map(|(res, cond)| {
            let c1: Basic = add(&[cond.clone(), int(1)])?;
            Ok((div(res, &c1)?, c1))
        })
        .collect()
}

fn derivative_at_zero(f: &Basic, x: &Basic, i: i64) -> R {
    use crate::functions::combinatorial::factorials::factorial;
    div(&limit0(&diff(f, x, i as u64)?, x)?, &factorial(&int(i))?)
}

/// The formulas for `f` (`_compute_formula`).
fn compute_formula(s: &State, x: &Basic, k: &Basic, k_max: i64) -> PolyResult<Option<Solutions>> {
    use crate::functions::combinatorial::factorials::rf;
    let Some(m) = integer_class(&s.m) else {
        return Ok(None);
    };
    let mut sol: Solutions = Vec::new();
    let reciprocal: Basic = div(&int(1), k)?;
    for i in (k_max + 1)..(k_max + m + 1) {
        if i < 0 {
            continue;
        }
        let r: Basic = derivative_at_zero(&s.f, x, i)?;
        if is_true(&r, Predicate::zero) {
            continue;
        }
        let kterm: Basic = add(&[mul(&[int(m), k.clone()])?, int(i)])?;
        let p: Basic = subs(&s.p, k, &kterm)?;
        let q: Basic = subs(&s.q, k, &kterm)?;
        let c1: Basic = crate::core::series::leadterm(&subs(&p, k, &reciprocal)?, k, None, &Basic::zero())?.0;
        let c2: Basic = crate::core::series::leadterm(&subs(&q, k, &reciprocal)?, k, None, &Basic::zero())?.0;
        let mut res: Basic = mul(&[r, pow(&neg(&div(&c1, &c2)?)?, k)?])?;
        let mut up: Vec<Basic> = Vec::new();
        for (root, n) in roots_of(&p, k)? {
            up.push(pow(&rf(&neg(&root)?, k)?, &int(n as i64))?);
        }
        let mut down: Vec<Basic> = Vec::new();
        for (root, n) in roots_of(&q, k)? {
            down.push(pow(&rf(&neg(&root)?, k)?, &int(n as i64))?);
        }
        res = div(&mul(&[res, mul(&up)?])?, &mul(&down)?)?;
        sol.push((res, kterm));
    }
    Ok(Some(sol))
}

fn rational_denominator(r: &Basic) -> Option<i64> {
    let q = r.as_rational()?;
    q.denominator().to_string().parse::<i64>().ok()
}

fn lcm(a: i64, b: i64) -> i64 {
    fn gcd(a: i64, b: i64) -> i64 {
        if b == 0 {
            a.abs()
        } else {
            gcd(b, a % b)
        }
    }
    a / gcd(a, b) * b
}

fn is_unevaluated_limit(e: &Basic) -> bool {
    matches!(e.head(), Head::Limit)
}

/// The recursive part of [`rsolve_hypergeometric`]: `(formulas,
/// independent terms, highest power of x among them)` or `None`
/// (`_rsolve_hypergeometric`).
fn rsolve_hypergeometric_inner(
    f: &Basic,
    x: &Basic,
    p: &Basic,
    q: &Basic,
    k: &Basic,
    m: &Basic,
) -> PolyResult<Option<(Solutions, Basic, Basic)>> {
    use crate::functions::elementary::miscellaneous::{max_, min_};
    let mut s: State = State {
        f: f.clone(),
        p: p.clone(),
        q: q.clone(),
        m: m.clone(),
    };
    // transformation c
    let mut all_roots: Vec<Basic> = roots_of(p, k)?.into_iter().map(|(r, _)| r).collect();
    for (r, _) in roots_of(q, k)? {
        if !all_roots.contains(&r) {
            all_roots.push(r);
        }
    }
    let denominators: Vec<i64> = all_roots.iter().filter_map(rational_denominator).collect();
    let scale: Basic = int(denominators.iter().copied().fold(1, lcm));
    s = transformation_c(&s, x, k, &scale)?;
    // transformation a
    let qroots: Vec<Basic> = roots_of(&s.q, k)?.into_iter().map(|(r, _)| r).collect();
    let k_min: Basic = if qroots.is_empty() {
        Basic::zero()
    } else {
        min_(&qroots)?
    };
    let shift: Basic = add(&[k_min, s.m.clone()])?;
    s = transformation_a(&s, x, k, &shift)?;
    let l_: Basic = limit0(&mul(&[x.clone(), s.f.clone()])?, x)?;
    if !is_unevaluated_limit(&l_) && l_ != Basic::zero() {
        return Ok(None);
    }
    let qroots: Vec<Basic> = roots_of(&s.q, k)?.into_iter().map(|(r, _)| r).collect();
    let k_max_e: Basic = if qroots.is_empty() {
        Basic::zero()
    } else {
        max_(&qroots)?
    };
    let (Some(k_max), Some(m_int)) = (integer_class(&k_max_e), integer_class(&s.m)) else {
        return Ok(None);
    };
    let mut ind: Basic = Basic::zero();
    let mut mp: Basic = neg(&Basic::oo())?;
    for i in 0..(k_max + m_int + 1) {
        let r: Basic = derivative_at_zero(&s.f, x, i)?;
        if crate::core::expr::is(&r, Predicate::finite) == Some(false) {
            let old_f: Basic = s.f.clone();
            s = transformation_a(&s, x, k, &int(i))?;
            s = transformation_e(&s, x, k)?;
            let Some((sol, ind_inner, mp_inner)) = rsolve_hypergeometric_inner(&s.f, x, &s.p, &s.q, k, &s.m)? else {
                return Ok(None);
            };
            let mut sol: Solutions = apply_integrate(&sol)?;
            sol = apply_shift(&sol, &int(i))?;
            let mut ind: Basic = integrate(&ind_inner, x)?;
            // the constant of integration
            let constant: Basic = limit0(&sub(&div(&old_f, &pow(x, &int(i))?)?, &ind)?, x)?;
            if crate::core::expr::is(&constant, Predicate::finite) != Some(true) {
                return Ok(None);
            }
            ind = expand(&mul(&[add(&[ind, constant])?, pow(x, &int(i))?])?)?;
            let mut mp: Basic = add(&[mp_inner, int(1 + i)])?;
            // the series so far is that of old_f, the function after the
            // transformations c and a of this call: undone as for the
            // regular case (SymPy returns without undoing them)
            sol = apply_scale(&apply_shift(&sol, &shift)?, &scale)?;
            ind = subs(
                &expand(&mul(&[ind, pow(x, &shift)?])?)?,
                x,
                &pow(x, &div(&int(1), &scale)?)?,
            )?;
            mp = div(&add(&[mp, shift.clone()])?, &scale)?;
            return Ok(Some((sol, ind, mp)));
        }
        if !is_zero(&r) {
            let power: Basic = add(&[int(i), shift.clone()])?;
            ind = add(&[ind, mul(&[r, pow(x, &power)?])?])?;
            let pow_x: Basic = div(&power, &scale)?;
            if lt(&mp, &pow_x)? {
                // the highest power of x
                mp = pow_x;
            }
        }
    }
    ind = subs(&ind, x, &pow(x, &div(&int(1), &scale)?)?)?;
    let Some(formulas) = compute_formula(&s, x, k, k_max)? else {
        return Ok(None);
    };
    let formulas: Solutions = apply_scale(&apply_shift(&formulas, &shift)?, &scale)?;
    Ok(Some((formulas, ind, mp)))
}

/// The coefficients of the series of `f` from the recurrence `Q(k) a(k +
/// m) = P(k) a(k)` of hypergeometric type: `(formula, independent terms,
/// first index)` or `None` (`rsolve_hypergeometric`).
pub fn rsolve_hypergeometric(
    f: &Basic,
    x: &Basic,
    p: &Basic,
    q: &Basic,
    k: &Basic,
    m: &Basic,
) -> PolyResult<Option<Formula>> {
    use crate::functions::elementary::integers::{ceiling, floor, frac};
    let Some((sol_list, mut ind, mp)) = rsolve_hypergeometric_inner(f, x, p, q, k, m)? else {
        return Ok(None);
    };
    let mut sol_dict: Vec<(Basic, Basic)> = Vec::new();
    for (mut res, cond) in sol_list {
        let (j, mk) = crate::core::expr::as_coeff_add(&cond);
        let c: Basic = crate::core::expr::coeff(&mk, k)?;
        let mut jj: Basic = j.clone();
        if crate::core::expr::is(&j, Predicate::integer) == Some(false) {
            res = mul(&[res, pow(x, &frac(&j)?)?])?;
            jj = floor(&j)?;
        }
        res = subs(&res, k, &div(&sub(k, &jj)?, &c)?)?;
        let condition: Basic = crate::core::relational::eq(
            &crate::core::modulo::modulo(k, &c)?,
            &crate::core::modulo::modulo(&jj, &c)?,
        )?;
        match sol_dict.iter_mut().find(|(cnd, _)| *cnd == condition) {
            Some(entry) => entry.1 = add(&[entry.1.clone(), res])?,
            None => sol_dict.push((condition, res)),
        }
    }
    let mut pairs: Vec<(Basic, Basic)> = sol_dict.into_iter().map(|(cond, res)| (res, cond)).collect();
    pairs.push((Basic::zero(), crate::core::logic::true_()));
    let sol: Basic = crate::functions::elementary::piecewise::piecewise(&pairs)?;
    let mut s: Basic = if matches!(mp.head(), Head::NegativeInfinity) {
        Basic::zero()
    } else if crate::core::expr::is(&mp, Predicate::integer) == Some(false) {
        ceiling(&mp)?
    } else {
        add(&[mp.clone(), int(1)])?
    };
    if lt(&s, &Basic::zero())? {
        let term: Basic = mul(&[sol.clone(), pow(x, k)?])?;
        let seq = crate::series::sequences::sequence(
            &crate::series::sequences::SeqSource::Formula(term),
            Some(&crate::series::sequences::SeqLimits::Variable(
                k.clone(),
                s.clone(),
                int(-1),
            )),
        )?;
        let mut terms: Vec<Basic> = vec![ind];
        terms.extend(seq.slice(Some(0), None, None)?);
        ind = add(&terms)?;
        s = Basic::zero();
    }
    Ok(Some((sol, ind, s)))
}

/// The applications of `g` in a recurrence, by the sort key
/// (`_function_terms`).
fn function_terms(re: &Basic, g: &Arc<UndefinedFunction>) -> Vec<Basic> {
    let head: Head = Head::Undefined(g.clone());
    let mut found: Vec<Basic> = re.atoms(Some(&|n: &Basic| n.head().same_head(&head)));
    found.sort_by_key(crate::core::sorting::sort_key);
    found
}

/// See [`rsolve_hypergeometric`] (`_solve_hyper_RE`).
fn solve_hyper_re(
    f: &Basic,
    x: &Basic,
    re: &Basic,
    g: &Arc<UndefinedFunction>,
    k: &Basic,
) -> PolyResult<Option<Formula>> {
    let terms: Vec<Basic> = crate::core::expr::terms_of(re);
    if terms.len() != 2 {
        return Ok(None);
    }
    let gs: Vec<Basic> = function_terms(re, g);
    if gs.len() != 2 {
        return Ok(None);
    }
    let (mut p, mut q) = (
        crate::core::expr::coeff(re, &gs[0])?,
        crate::core::expr::coeff(re, &gs[1])?,
    );
    let mut m: Basic = sub(&gs[1].args()[0], &gs[0].args()[0])?;
    let Some(mv) = integer_class(&m) else {
        return Ok(None);
    };
    if mv < 0 {
        std::mem::swap(&mut p, &mut q);
        m = int(-mv);
    }
    rsolve_hypergeometric(f, x, &p, &q, k, &m)
}

/// The values `g(i)` of the first `n` derivatives at 0, each divided by
/// `i!` when `scaled` (the initial values of `_solve_explike_DE` and
/// `_solve_simple`).
fn initial_values(
    f: &Basic,
    x: &Basic,
    g: &Arc<UndefinedFunction>,
    n: usize,
    scaled: bool,
) -> PolyResult<Vec<(Basic, Basic)>> {
    use crate::functions::combinatorial::factorials::factorial;
    let mut init: Vec<(Basic, Basic)> = Vec::new();
    let mut f: Basic = f.clone();
    for i in 0..n {
        if i > 0 {
            f = diff(&f, x, 1)?;
        }
        let mut value: Basic = limit0(&f, x)?;
        if scaled {
            value = div(&value, &factorial(&int(i as i64))?)?;
        }
        init.push((apply(g, &int(i as i64))?, value));
    }
    Ok(init)
}

/// The number of initial values of the recurrence: its order (the spread of
/// the shifts of `g`), not only its number of terms (SymPy's, two for `g(k +
/// 4) + g(k)`; not SymPy's: the constants left free stayed in the formula,
/// and the coefficient of `x**3` in the series of `1/(1 + x**2 + x**4)` had a
/// `C3`) (`_initial_count`).
fn initial_count(re: &Basic, g: &Arc<UndefinedFunction>, k: &Basic) -> PolyResult<usize> {
    let mut shifts: Vec<i64> = Vec::new();
    for a in function_terms(re, g) {
        if let Some(shift) = integer_class(&sub(&a.args()[0], k)?) {
            shifts.push(shift);
        }
    }
    let spread: i64 = match (shifts.iter().max(), shifts.iter().min()) {
        (Some(largest), Some(smallest)) => largest - smallest,
        _ => 0,
    };
    Ok(crate::core::expr::terms_of(re)
        .len()
        .max(usize::try_from(spread).unwrap_or(0)))
}

/// Whether the solution of the recurrence has no constant left free by the
/// initial values (no symbol which is not of `f` or `k`) (`_determined`).
fn determined(sol: &Basic, f: &Basic, k: &Basic) -> bool {
    #[allow(clippy::mutable_key_type)]
    let known = f.free_symbols();
    sol.free_symbols().iter().all(|s| s == k || known.contains(s))
}

/// Solves a differential equation with constant coefficients
/// (`_solve_explike_DE`).
fn solve_explike_de(
    f: &Basic,
    x: &Basic,
    de: &Basic,
    g: &Arc<UndefinedFunction>,
    k: &Basic,
) -> PolyResult<Option<Formula>> {
    use crate::functions::combinatorial::factorials::factorial;
    let gx: Basic = applied(de)?;
    for t in crate::core::expr::terms_of(de) {
        let (coeff, _) = independent(&t, &gx, false)?;
        if coeff.has(x) || !free_besides(&coeff, &f.free_symbols()).is_empty() {
            return Ok(None);
        }
    }
    let re: Basic = exp_re(de, g, k)?;
    let init: Vec<(Basic, Basic)> = initial_values(f, x, g, initial_count(&re, g, k)?, false)?;
    match rsolve(&re, &apply(g, k)?, &init)? {
        Some(sol) if sol != Basic::zero() && determined(&sol, f, k) => {
            Ok(Some((div(&sol, &factorial(k)?)?, Basic::zero(), Basic::zero())))
        }
        _ => Ok(None),
    }
}

/// Turns the differential equation into a recurrence solved by `rsolve`
/// (`_solve_simple`).
fn solve_simple(
    f: &Basic,
    x: &Basic,
    de: &Basic,
    g: &Arc<UndefinedFunction>,
    k: &Basic,
) -> PolyResult<Option<Formula>> {
    let re: Basic = hyper_re(de, g, k)?;
    let init: Vec<(Basic, Basic)> = initial_values(f, x, g, initial_count(&re, g, k)?, true)?;
    match rsolve(&re, &apply(g, k)?, &init)? {
        Some(sol) if sol != Basic::zero() && determined(&sol, f, k) => Ok(Some((sol, Basic::zero(), Basic::zero()))),
        _ => Ok(None),
    }
}

fn sorted_symbols(syms: &[Basic]) -> Vec<Basic> {
    let mut v: Vec<Basic> = syms.to_vec();
    v.sort_by_key(crate::core::sorting::sort_key);
    v
}

/// `e.subs(dict(sol))`.
fn subs_solution(e: &Basic, sol: Vec<(Basic, Basic)>) -> R {
    crate::core::subs::subs_mapping(e, &sol)
}

/// The first factor of `e` with an applied undefined function (`_dependent_factor(e, AppliedUndef)`).
fn dependent_factor_applied(e: &Basic) -> R {
    for f in crate::core::expr::factors_of(e) {
        if f.preorder().iter().any(|n| matches!(n.head(), Head::Undefined(_))) {
            return Ok(f);
        }
    }
    Err(PolyError::Value(format!("no factor of {} has AppliedUndef", e)))
}

fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}

/// Turns a differential equation with free parameters into one with
/// constant coefficients (`_transform_explike_DE`).
fn transform_explike_de(de: &Basic, g: &Arc<UndefinedFunction>, x: &Basic, order: usize, syms: &[Basic]) -> R {
    let gx: Basic = apply(g, x)?;
    let mut eqs: Vec<Basic> = Vec::new();
    let highest_coeff: Basic = crate::core::expr::coeff(de, &derivative_of(&gx, x, order as u64))?;
    for i in 0..order {
        let coeff: Basic = crate::core::expr::coeff(de, &derivative_of(&gx, x, i as u64))?;
        let collected: Basic = crate::simplify::radsimp::collect(
            &expand(&div(&coeff, &highest_coeff)?)?,
            std::slice::from_ref(x),
            None,
            Some(false),
        )?;
        eqs.extend(crate::core::expr::terms_of(&collected));
    }
    let mut temp: Vec<Basic> = Vec::new();
    let mut broke: bool = false;
    for e in &eqs {
        if e.has(x) {
            broke = true;
            break;
        }
        if e.preorder().iter().any(|n| n.is_symbol()) {
            temp.push(e.clone());
        }
    }
    if !broke {
        eqs = temp;
    }
    let mut de: Basic = de.clone();
    if !eqs.is_empty() {
        let sol: Vec<(Basic, Basic)> = linsolve(&eqs, &sorted_symbols(syms))?;
        if !sol.is_empty() {
            de = subs_solution(&de, sol)?;
            de = dependent_factor_derivative(&factor(&de)?)?;
            let first: Basic = crate::core::function::derivative_node(&gx, &[(x.clone(), 1)]);
            de = crate::simplify::radsimp::collect(&de, &[first], None, Some(false))?;
        }
    }
    Ok(de)
}

/// Turns a differential equation with free parameters into a recurrence
/// of hypergeometric type (`_transform_DE_RE`).
fn transform_de_re(de: &Basic, g: &Arc<UndefinedFunction>, k: &Basic, order: usize, syms: &[Basic]) -> R {
    let mut re: Basic = hyper_re(de, g, k)?;
    let mut eqs: Vec<Basic> = Vec::new();
    for i in 1..order {
        eqs.push(crate::core::expr::coeff(
            &re,
            &apply(g, &add(&[k.clone(), int(i as i64)])?)?,
        )?);
    }
    let sol: Vec<(Basic, Basic)> = linsolve(&eqs, &sorted_symbols(syms))?;
    if !sol.is_empty() {
        let m: Basic = crate::core::symbol::Wild::new("m", Vec::new(), Vec::new(), &[]).0;
        re = subs_solution(&re, sol)?;
        re = crate::simplify::radsimp::collect(
            &numerator(&factor(&re)?)?,
            &[apply(g, &add(&[k.clone(), m])?)?],
            None,
            Some(false),
        )?;
        re = dependent_factor_applied(&re)?;
        for i in 1..order {
            if crate::core::expr::coeff(&re, &apply(g, &add(&[k.clone(), int(i as i64)])?)?)? != Basic::zero() {
                re = subs(&re, k, &sub(k, &int(i as i64))?)?;
                break;
            }
        }
    }
    Ok(re)
}

fn free_except(e: &Basic, x: &Basic) -> Vec<Basic> {
    e.free_symbols().into_iter().filter(|s| s != x).collect()
}

/// The free symbols of `e` which are not `known`.
#[allow(clippy::mutable_key_type)]
fn free_besides(e: &Basic, known: &std::collections::BTreeSet<Basic>) -> Vec<Basic> {
    e.free_symbols().into_iter().filter(|s| !known.contains(s)).collect()
}

/// The coefficients of the series of `f` from its differential equation
/// `DE`: by a recurrence of two terms, or as an equation with constant
/// coefficients (`solve_de`).
pub fn solve_de(
    f: &Basic,
    x: &Basic,
    de: &Basic,
    order: usize,
    g: &Arc<UndefinedFunction>,
    k: &Basic,
) -> PolyResult<Option<Formula>> {
    // (the parameters of f are no unknowns: SymPy solves for them, and exp(b*x)*sin(x) had the formula of b = 0)
    #[allow(clippy::mutable_key_type)]
    let mut given = f.free_symbols();
    given.remove(x);
    let unknowns = |e: &Basic, variable: &Basic| -> Vec<Basic> {
        free_besides(e, &given).into_iter().filter(|s| s != variable).collect()
    };
    let syms: Vec<Basic> = unknowns(de, x);
    let re: Basic = if syms.is_empty() {
        hyper_re(de, g, k)?
    } else {
        transform_de_re(de, g, k, order, &syms)?
    };
    if unknowns(&re, k).is_empty() {
        if let Some(sol) = solve_hyper_re(f, x, &re, g, k)? {
            return Ok(Some(sol));
        }
    }
    let de: Basic = if syms.is_empty() {
        de.clone()
    } else {
        transform_explike_de(de, g, x, order, &syms)?
    };
    if unknowns(&de, x).is_empty() {
        return solve_explike_de(f, x, &de, g, k);
    }
    Ok(None)
}

/// The coefficients of the series of `f` by the hypergeometric algorithm:
/// a differential equation, its recurrence, the solution of the
/// recurrence (`hyper_algorithm`).
pub fn hyper_algorithm(f: &Basic, x: &Basic, k: &Basic, order: usize) -> PolyResult<Option<Formula>> {
    let g: Arc<UndefinedFunction> = undefined("g");
    let mut des: Vec<Basic> = Vec::new();
    // simpleDE is a generator in Python: the equations come one at a time,
    // and the first solution stops it
    let mut equations: SimpleDe = SimpleDe::new(f, x, &g, order)?;
    let parameters_only = |de: &Basic| -> bool { free_besides(de, &f.free_symbols()).iter().all(|s| s == x) };
    // (each step under a time limit: the equations of order 4 of atan(x)**2 took 24 s)
    while let Some((de, i)) = attempt_within(step_time(), || equations.next_de())?.flatten() {
        if let Some(sol) = attempt_within(step_time(), || solve_de(f, x, &de, i, &g, k))?.flatten() {
            return Ok(Some(sol));
        }
        if parameters_only(&de) {
            des.push(de);
        }
    }
    // the holonomic route: the equation of least order in the closure of the terms, which simpleDE does not
    // find for the Bessel functions and their products (the derivatives are not rationally independent)
    if let Some((de, i)) = attempt_within(step_time(), || holonomic_de(f, x, &g))?.flatten() {
        if let Some(sol) = attempt_within(step_time(), || solve_de(f, x, &de, i, &g, k))?.flatten() {
            return Ok(Some(sol));
        }
        if parameters_only(&de) {
            des.insert(0, de);
        }
    }
    // nothing works: plain rsolve
    for de in &des {
        if let Some(sol) = attempt_within(step_time(), || solve_simple(f, x, de, &g, k))?.flatten() {
            return Ok(Some(sol));
        }
    }
    Ok(None)
}

/// The seconds given to one step of the hypergeometric algorithm (an
/// equation, a recurrence solved): a third of the `timeout` of the settings
/// (`_step_time`).
fn step_time() -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / 3.0)
}

/// The linear differential equation of least order with polynomial
/// coefficients which `f` satisfies in the closure of its terms
/// ([`crate::integrals::dfinite::annihilators`]: sums and products of the
/// exponential, trigonometric, hyperbolic, error, Bessel and Airy functions
/// and the logarithm of polynomial arguments, algebraic powers of rational
/// functions and the integrals of these), written in `g(x)`, with its order;
/// `None` when `f` is not of this kind (`_holonomic_DE`).
fn holonomic_de(f: &Basic, x: &Basic, g: &Arc<UndefinedFunction>) -> PolyResult<Option<(Basic, usize)>> {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let Some((l, _)) = crate::integrals::dfinite::annihilators(f, x, &t)? else {
        return Ok(None);
    };
    let gx: Basic = apply(g, x)?;
    let terms: Vec<Basic> = l
        .coefficients
        .iter()
        .enumerate()
        .map(|(i, c)| mul(&[c.clone(), derivative_of(&gx, x, i as u64)]))
        .collect::<PolyResult<_>>()?;
    Ok(Some((add(&terms)?, l.order())))
}

// ----------------------------------------------------------------------
// the series of named functions (DLMF) and Lagrange inversion

use crate::core::basic::Function;
use crate::functions::elementary::inverse_rewrites::{call, i as imaginary, n as num, pi, sqrt, X};

/// `a**b` of Python, evaluated.
fn power(a: X, b: X) -> X {
    a.binary(b, crate::core::power::pow)
}

/// `(-1)**e`.
fn sign_power(e: X) -> X {
    power(num(-1), e)
}

fn bernoulli(e: X) -> X {
    X(e.0.and_then(|e| crate::functions::combinatorial::numbers::bernoulli(&e, None)))
}

fn zeta(e: X) -> X {
    X(e.0.and_then(|e| crate::functions::special::zeta_functions::zeta(&e, None)))
}

/// The series `constant + sum_{j >= first} term(j) x**(step*j + offset)` of a
/// named function of `c*x**m` (`x > 0`), the coefficients from the
/// literature (`_Family`).
struct Family {
    term: Basic,
    j: Basic,
    first: i64,
    step: Basic,
    offset: Basic,
    constant: Basic,
}

impl Family {
    fn new(term: X, j: &Basic, first: i64, step: X, offset: X, constant: X) -> PolyResult<Option<Family>> {
        Ok(Some(Family {
            term: term.0?,
            j: j.clone(),
            first,
            step: step.0?,
            offset: offset.0?,
            constant: constant.0?,
        }))
    }

    /// The series times `factor*x**power` (`scaled`).
    fn scaled(self, factor: &Basic, x: &Basic, exponent: &Basic) -> PolyResult<Family> {
        let of = X::of;
        Ok(Family {
            term: mul(&[self.term, factor.clone()])?,
            offset: add(&[self.offset, exponent.clone()])?,
            constant: (of(&self.constant) * of(factor) * power(of(x), of(exponent))).0?,
            j: self.j,
            first: self.first,
            step: self.step,
        })
    }
}

/// `(c, m)` with `u = c*x**m`, `c` free of `x` and `m` a positive rational
/// number; `None` for another argument (`_monomial`).
fn monomial(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if !u.has(x) {
        return Ok(None);
    }
    let (c, m) = crate::solvers::solvers::as_coeff_exponent(u, x)?;
    if c.has(x) || !m.is_rational_class() || !is_true(&m, Predicate::positive) || c == Basic::zero() {
        return Ok(None);
    }
    let rest: Basic = (X::of(&c) * power(X::of(x), X::of(&m)) - X::of(u)).0?;
    if expand(&rest)? != Basic::zero() {
        return Ok(None);
    }
    Ok(Some((c, m)))
}

/// `isinstance(e, Integer) and e <= 0` (`_nonpositive_integer`).
fn nonpositive_integer(e: &Basic) -> bool {
    crate::core::expr::is_integer_class(e) && is_true(e, Predicate::nonpositive)
}

/// The functions of [`trigonometric_family`]; `Sec2` is `sec(u)**2`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Tan,
    Cot,
    Sec,
    Csc,
    Tanh,
    Coth,
    Sech,
    Csch,
    Sec2,
    Csc2,
    Sech2,
    Csch2,
}

/// The Laurent series of `tan`, `cot`, `sec`, `csc` and their hyperbolic
/// counterparts of `c*x**m` with the Bernoulli and Euler numbers (DLMF
/// 4.19.3-4.19.6, 4.33.3-4.33.5): odd ones in the powers `(c*x**m)**(2*j -
/// 1)`, `sec` and `sech` in `(c*x**m)**(2*j)`; the squares of `sec`, `csc`,
/// `sech` and `csch` as derivatives of `tan`, `-cot`, `tanh` and `-coth`
/// (`_trigonometric_family`).
fn trigonometric_family(f: &Basic, kind: Kind, x: &Basic, j: &Basic) -> PolyResult<Option<Family>> {
    let Some((c, m)) = monomial(&f.args()[0], x)? else {
        return Ok(None);
    };
    let jj = || X::of(j);
    let even = || num(2) * jj();
    let four = || power(num(4), jj());
    let cc = || X::of(&c);
    let step = || num(2) * X::of(&m);
    let b = bernoulli(even());
    let odd = power(cc(), even() - 1) / call(Function::Factorial, even());
    // the squares of sec, csc, sech, csch: the derivatives of tan, -cot, tanh, -coth in u = c*x**m
    let (base, derivative, sign): (Kind, bool, i64) = match kind {
        Kind::Sec2 => (Kind::Tan, true, 1),
        Kind::Csc2 => (Kind::Cot, true, -1),
        Kind::Sech2 => (Kind::Tanh, true, 1),
        Kind::Csch2 => (Kind::Coth, true, -1),
        other => (other, false, 1),
    };
    let (term, first): (X, i64) = match base {
        Kind::Tan => (sign_power(jj() - 1) * four() * (four() - 1) * b * odd, 1),
        Kind::Tanh => (four() * (four() - 1) * b * odd, 1),
        Kind::Cot => (sign_power(jj()) * four() * b * odd, 0),
        Kind::Coth => (four() * b * odd, 0),
        Kind::Csc => (sign_power(jj() + 1) * (four() - 2) * b * odd, 0),
        Kind::Csch => (-(four() - 2) * b * odd, 0),
        _ => {
            let euler = X(crate::functions::combinatorial::numbers::euler(&even().0?, None));
            let e = euler * power(cc(), even()) / call(Function::Factorial, even());
            let term: X = if base == Kind::Sec { sign_power(jj()) * e } else { e };
            return Family::new(term, j, 0, step(), num(0), num(0));
        }
    };
    if derivative {
        let term: X = num(sign) * term * (even() - 1) / cc();
        return Family::new(term, j, first, step(), num(-2) * X::of(&m), num(0));
    }
    Family::new(term, j, first, step(), -X::of(&m), num(0))
}

/// The function of [`trigonometric_family`] which `f` is, written as itself
/// or as the reciprocal of its reciprocal (`_trigonometric_kind`).
fn trigonometric_kind(f: &Basic) -> Option<Kind> {
    use Function as F;
    let (base, exponent): (&Basic, i64) = if f.is_pow() {
        (&f.args()[0], integer_class(&f.args()[1])?)
    } else {
        (f, 1)
    };
    let Head::Function(name) = base.head() else {
        return None;
    };
    Some(match (exponent, name) {
        (1, F::Tan) | (-1, F::Cot) => Kind::Tan,
        (1, F::Cot) | (-1, F::Tan) => Kind::Cot,
        (1, F::Sec) | (-1, F::Cos) => Kind::Sec,
        (1, F::Csc) | (-1, F::Sin) => Kind::Csc,
        (1, F::Tanh) | (-1, F::Coth) => Kind::Tanh,
        (1, F::Coth) | (-1, F::Tanh) => Kind::Coth,
        (1, F::Sech) | (-1, F::Cosh) => Kind::Sech,
        (1, F::Csch) | (-1, F::Sinh) => Kind::Csch,
        (2, F::Sec) | (-2, F::Cos) => Kind::Sec2,
        (2, F::Csc) | (-2, F::Sin) => Kind::Csc2,
        (2, F::Sech) | (-2, F::Cosh) => Kind::Sech2,
        (2, F::Csch) | (-2, F::Sinh) => Kind::Csch2,
        _ => return None,
    })
}

fn is_exp(e: &Basic) -> bool {
    e.is_function(Function::Exp)
}

/// `1/(exp(c*x**m) - 1)` (the Bernoulli numbers, DLMF 24.2.1) and
/// `1/(exp(c*x**m) + 1)` (`1/(e**t - 1) - 2/(e**(2*t) - 1)`)
/// (`_reciprocal_exponential_family`).
fn reciprocal_exponential_family(f: &Basic, x: &Basic, j: &Basic) -> PolyResult<Option<Family>> {
    if !(f.is_pow() && f.args()[1] == Basic::negative_one() && f.args()[0].is_add()) {
        return Ok(None);
    }
    let (constant, rest) = coeff_add(&f.args()[0], std::slice::from_ref(x))?;
    let minus: bool = constant == Basic::negative_one();
    if rest.len() != 1 || !(minus || constant == Basic::one()) || !is_exp(&rest[0]) {
        return Ok(None);
    }
    let Some((c, m)) = monomial(&rest[0].args()[0], x)? else {
        return Ok(None);
    };
    let even = || num(2) * X::of(j);
    let odd: X = bernoulli(even()) * power(X::of(&c), even() - 1) / call(Function::Factorial, even());
    let (step, offset): (X, X) = (num(2) * X::of(&m), -X::of(&m));
    if minus {
        return Family::new(odd, j, 0, step, offset, -X::of(&Basic::half()));
    }
    let term: X = (num(1) - power(num(4), X::of(j))) * odd;
    Family::new(term, j, 1, step, offset, X::of(&Basic::half()))
}

/// The Taylor series of `erf`, `erfc` and `erfi` of `a + c*x` with `a != 0` by
/// the Hermite polynomials (the derivatives of `exp(-z**2)`, DLMF 7.10.1 and
/// 18.5.5): the coefficients satisfy a recurrence of three terms, which the
/// hypergeometric algorithm does not solve. At `a = 0` (`c*x**m`) that
/// algorithm gives a nicer formula and `None` is returned
/// (`_error_function_family`).
fn error_function_family(f: &Basic, x: &Basic, j: &Basic) -> PolyResult<Option<Family>> {
    let Head::Function(kind @ (Function::Erf | Function::Erfc | Function::Erfi)) = f.head() else {
        return Ok(None);
    };
    if f.args().len() != 1 {
        return Ok(None);
    }
    let of = X::of;
    let u: &Basic = &f.args()[0];
    let c: Basic = diff(u, x, 1)?;
    let a: Basic = subs(u, x, &Basic::zero())?;
    if c.has(x) || c == Basic::zero() || a == Basic::zero() || a.has(x) {
        return Ok(None);
    }
    if expand(&(of(u) - of(&c) * of(x) - of(&a)).0?)? != Basic::zero() {
        return Ok(None);
    }
    // d**n/dz**n exp(-z**2) = (-1)**n*H_n(z)*exp(-z**2), d**n/dz**n exp(z**2) = (-I)**n*H_n(I*z)*exp(z**2)
    let hermite = |z: X| {
        (of(j) - 1).binary(z, |n: &Basic, z: &Basic| {
            crate::functions::special::polynomials::hermite(n, z)
        })
    };
    let derivative: X = if *kind == Function::Erfi {
        power(-imaginary(), of(j) - 1) * hermite(imaginary() * of(&a)) * call(Function::Exp, of(&a).pw(2))
    } else {
        sign_power(of(j) - 1) * hermite(of(&a)) * call(Function::Exp, -of(&a).pw(2))
    };
    let sign: i64 = if *kind == Function::Erfc { -2 } else { 2 };
    let term: X = num(sign) / sqrt(pi()) * derivative * power(of(&c), of(j)) / call(Function::Factorial, of(j));
    Family::new(term, j, 1, num(1), num(0), call(*kind, of(&a)))
}

/// The series of `exp(a*exp(u))`, `u = c*x**m`, by the Bell (Touchard)
/// polynomials: `exp(a*(exp(u) - 1)) = sum B_j(a) u**j/j!` (Comtet 3.3);
/// `exp(exp(x) - 1)` has the coefficients `bell(k)/k!`. A recurrence with a
/// sum over all the earlier terms, out of reach of the hypergeometric
/// algorithm (`_touchard_family`).
fn touchard_family(f: &Basic, x: &Basic, j: &Basic) -> PolyResult<Option<Family>> {
    if !is_exp(f) {
        return Ok(None);
    }
    let argument: &Basic = &f.args()[0];
    let inner: Vec<Basic> = crate::core::expr::factors_of(argument)
        .into_iter()
        .filter(is_exp)
        .collect();
    let [inner] = inner.as_slice() else {
        return Ok(None);
    };
    let a: Basic = div(argument, inner)?;
    let Some((c, m)) = monomial(&inner.args()[0], x)? else {
        return Ok(None);
    };
    if a.has(x) || a == Basic::zero() {
        return Ok(None);
    }
    let of = X::of;
    let bell = X(crate::functions::combinatorial::numbers::bell(j, Some(&a)));
    let term: X = call(Function::Exp, of(&a)) * bell * power(of(&c), of(j)) / call(Function::Factorial, of(j));
    Family::new(term, j, 0, of(&m), num(0), num(0))
}

/// The series of the named function `f` of `c*x**m` (`x > 0`): the Bernoulli
/// and Euler families, the Bessel functions `J` and `I` of any order (DLMF
/// 10.2.2, 10.25.2), `hyper` (16.2.1), the incomplete gamma functions
/// (8.7.1, 8.4.15 generic `a`), `log` of `cos` and `cosh` (4.19.4
/// integrated), `loggamma`, `digamma` and `polygamma` at `1 + c*x**m` (5.7.3,
/// 5.15.1), `erf`, `erfc` and `erfi` of `a + c*x` (Hermite polynomials),
/// `exp(a*exp(u))` (Bell polynomials); `None` for another function
/// (`_family`).
fn family(f: &Basic, x: &Basic) -> PolyResult<Option<Family>> {
    let j: Basic =
        crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    let j: &Basic = &j;
    let of = X::of;
    let factorial = |e: X| call(Function::Factorial, e);
    if let Some(kind) = trigonometric_kind(f) {
        return trigonometric_family(if f.is_pow() { &f.args()[0] } else { f }, kind, x, j);
    }
    if let Some(found) = reciprocal_exponential_family(f, x, j)? {
        return Ok(Some(found));
    }
    if let Head::Function(kind @ (Function::BesselJ | Function::BesselI)) = f.head() {
        let (nu, u) = (&f.args()[0], &f.args()[1]);
        let Some((c, m)) = monomial(u, x)? else {
            return Ok(None);
        };
        if nu.has(x) || (nonpositive_integer(nu) && *nu != Basic::zero()) {
            return Ok(None);
        }
        let sign: X = if *kind == Function::BesselJ {
            sign_power(of(j))
        } else {
            num(1)
        };
        let term: X = sign * power(of(&c) / 2, num(2) * of(j) + of(nu))
            / (factorial(of(j)) * call(Function::Gamma, of(j) + of(nu) + 1));
        return Family::new(term, j, 0, num(2) * of(&m), of(&m) * of(nu), num(0));
    }
    if let Some(found) = error_function_family(f, x, j)? {
        return Ok(Some(found));
    }
    if let Some(found) = touchard_family(f, x, j)? {
        return Ok(Some(found));
    }
    if matches!(f.head(), Head::Hyper) {
        use crate::functions::special::hyper::{hyper_ap, hyper_bq};
        let Some((c, m)) = monomial(&f.args()[2], x)? else {
            return Ok(None);
        };
        let (ap, bq) = (hyper_ap(f), hyper_bq(f));
        if ap.iter().chain(bq).any(|p| p.has(x)) || bq.iter().any(nonpositive_integer) {
            return Ok(None);
        }
        let product = |parameters: &[Basic]| -> R {
            let factors: Vec<Basic> = parameters
                .iter()
                .map(|a| crate::functions::combinatorial::factorials::rf(a, j))
                .collect::<PolyResult<_>>()?;
            mul(&factors)
        };
        let term: X = power(of(&c), of(j)) / factorial(of(j)) * X(product(ap)) / X(product(bq));
        return Family::new(term, j, 0, of(&m), num(0), num(0));
    }
    if let Head::Function(kind @ (Function::LowerGamma | Function::UpperGamma)) = f.head() {
        let (a, u) = (&f.args()[0], &f.args()[1]);
        let Some((c, m)) = monomial(u, x)? else {
            return Ok(None);
        };
        if a.has(x) || (is_true(a, Predicate::integer) && is_true(a, Predicate::nonpositive)) {
            return Ok(None);
        }
        let lower: X = sign_power(of(j)) * power(of(&c), of(a) + of(j)) / (factorial(of(j)) * (of(a) + of(j)));
        let offset: X = of(&m) * of(a);
        if *kind == Function::LowerGamma {
            return Family::new(lower, j, 0, of(&m), offset, num(0));
        }
        return Family::new(-lower, j, 0, of(&m), offset, call(Function::Gamma, of(a)));
    }
    if is_log(f) && f.args().len() == 1 {
        let inner: &Basic = &f.args()[0];
        if let Head::Function(kind @ (Function::Cos | Function::Cosh)) = inner.head() {
            let Some((c, m)) = monomial(&inner.args()[0], x)? else {
                return Ok(None);
            };
            let sign: X = if *kind == Function::Cos {
                sign_power(of(j))
            } else {
                num(1)
            };
            let even = || num(2) * of(j);
            let term: X = sign
                * power(num(2), even() - 1)
                * (power(num(4), of(j)) - 1)
                * bernoulli(even())
                * power(of(&c), even())
                / (of(j) * factorial(even()));
            return Family::new(term, j, 1, num(2) * of(&m), num(0), num(0));
        }
    }
    if let Head::Function(kind @ (Function::LogGamma | Function::PolyGamma)) = f.head() {
        let argument: &Basic = f.args().last().expect("a function of an argument");
        let Some((c, m)) = monomial(&sub(argument, &Basic::one())?, x)? else {
            return Ok(None);
        };
        let gamma: Basic = Basic::euler_gamma();
        if *kind == Function::LogGamma {
            let term: X = sign_power(of(j)) * zeta(of(j)) * power(of(&c), of(j)) / of(j);
            let constant: X = -of(&gamma) * of(&c) * power(of(x), of(&m));
            return Family::new(term, j, 2, of(&m), num(0), constant);
        }
        let n: &Basic = &f.args()[0];
        let Some(order) = integer_class(n).filter(|n| *n >= 0) else {
            return Ok(None);
        };
        if order == 0 {
            let term: X = sign_power(of(j) + 1) * zeta(of(j) + 1) * power(of(&c), of(j));
            return Family::new(term, j, 1, of(&m), num(0), -of(&gamma));
        }
        let term: X =
            sign_power(of(n) + of(j) + 1) * factorial(of(n) + of(j)) * zeta(of(n) + of(j) + 1) * power(of(&c), of(j))
                / factorial(of(j));
        return Family::new(term, j, 0, of(&m), num(0), num(0));
    }
    Ok(None)
}

/// The coefficient of `w**i` in the expanded `p` (the terms free of `w` for
/// `i = 0`).
fn power_coefficient(p: &Basic, w: &Basic, i: i64) -> R {
    if i == 0 {
        let terms: Vec<Basic> = crate::core::expr::terms_of(p)
            .into_iter()
            .filter(|t| !t.has(w))
            .collect();
        return add(&terms);
    }
    crate::core::expr::coeff(p, &pow(w, &int(i))?)
}

/// The series of `f = H(W(c*x**m))`, `W` the principal branch of the Lambert
/// function, by the Lagrange-Bürmann formula: `W` is the inverse of
/// `w*exp(w)`, so that `[z**n] H(W(z)) = [w**(n - 1)] H'(w)*exp(-n*w)/n` for
/// `n >= 1` (Comtet, Theorem 3.8A), the coefficient by the formal power
/// series of `H'(w)*exp(-n*w)` with a symbolic `n`; `None` when that has no
/// formula valid from `n = 1` on (`_lagrange_family`).
fn lagrange_family(f: &Basic, x: &Basic) -> PolyResult<Option<Family>> {
    let nodes: Vec<Basic> = f.atoms(Some(&|n: &Basic| n.is_function(Function::LambertW)));
    let [node] = nodes.as_slice() else {
        return Ok(None);
    };
    if node.args().len() != 1 {
        return Ok(None);
    }
    let Some((c, m)) = monomial(&node.args()[0], x)? else {
        return Ok(None);
    };
    let of = X::of;
    let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
    #[allow(clippy::mutable_key_type)]
    let rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::from([(node.clone(), w.clone())]);
    let h: Basic = f.xreplace(&rule);
    if h.has(x) {
        return Ok(None);
    }
    let positive: [(Predicate, bool); 2] = [(Predicate::integer, true), (Predicate::positive, true)];
    let n: Basic = crate::core::symbol::Dummy::new("n", &positive).0;
    let integrand: Basic = (of(&diff(&h, &w, 1)?) * call(Function::Exp, -of(&n) * of(&w))).0?;
    let Some((ak, xk, ind)) = compute_fps(&integrand, &w, &Basic::zero(), 1, true, 4, true, false)? else {
        return Ok(None);
    };
    let kk: &Basic = &ak.variable;
    if subs(&xk.formula, &xk.variable, kk)? != pow(&w, kk)? {
        return Ok(None);
    }
    let Some(start) = integer_class(&ak.start) else {
        return Ok(None);
    };
    // the coefficients below the start of the formula are in ind: the formula must give them too
    let expanded: Basic = expand(&ind)?;
    let mut known: Vec<Basic> = Vec::new();
    for i in 0..start {
        let coefficient: Basic = power_coefficient(&expanded, &w, i)?;
        if cancel(&sub(&coefficient, &subs(&ak.formula, kk, &int(i))?)?)? != Basic::zero() {
            return Ok(None);
        }
        known.push(mul(&[coefficient, pow(&w, &int(i))?])?);
    }
    if cancel(&sub(&expanded, &add(&known)?)?)? != Basic::zero() {
        return Ok(None);
    }
    let j: Basic = crate::core::symbol::Dummy::new("j", &positive).0;
    let coefficient: Basic = subs(&subs(&ak.formula, kk, &sub(&j, &int(1))?)?, &n, &j)?;
    let term: X = power(of(&c), of(&j)) * of(&coefficient) / of(&j);
    Family::new(term, &j, 1, of(&m), num(0), X(subs(&h, &w, &Basic::zero())))
}

/// The formula of the coefficients of `f = C*x**p*F(c*x**m)`, `F` a named
/// function of [`family`] (or `H(W(...))`, [`lagrange_family`]): `((formula,
/// independent terms, first index), power)`, the coefficient of `x**(k +
/// power)` (the independent terms divided by `x**power`) (`_named_series`).
fn named_series(f: &Basic, x: &Basic, k: &Basic) -> PolyResult<Option<(Formula, Basic)>> {
    let of = X::of;
    let found: Option<Family> = if f.preorder().iter().any(|n| n.is_function(Function::LambertW)) {
        lagrange_family(f, x)?
    } else {
        let mut constant: Vec<Basic> = Vec::new();
        let mut exponent: Basic = Basic::zero();
        let mut named: Vec<Basic> = Vec::new();
        for p in crate::core::expr::factors_of(f) {
            if !p.has(x) {
                constant.push(p);
            } else if p == *x {
                exponent = add(&[exponent, int(1)])?;
            } else if p.is_pow() && p.args()[0] == *x && !p.args()[1].has(x) {
                exponent = add(&[exponent, p.args()[1].clone()])?;
            } else {
                named.push(p);
            }
        }
        match named.as_slice() {
            [only] => match family(only, x)? {
                Some(found) => Some(found.scaled(&mul(&constant)?, x, &exponent)?),
                None => None,
            },
            _ => None,
        }
    };
    let Some(family) = found else {
        return Ok(None);
    };
    let Some(step) = integer_class(&family.step) else {
        return Ok(None);
    };
    let offset: Basic = expand(&add(&[family.offset.clone(), int(step * family.first)])?)?;
    let shift: i64 = if offset.is_rational_class() {
        let below: Basic = crate::functions::elementary::integers::floor(&offset)?;
        match integer_class(&below) {
            Some(shift) => shift,
            None => return Ok(None),
        }
    } else {
        let free: Vec<Basic> = offset.free_symbols().into_iter().collect();
        integer_class(&coeff_add(&offset, &free)?.0).unwrap_or(0)
    };
    let rest: Basic = sub(&offset, &int(shift))?;
    // the coefficient of x**(k + rest): term(j) at k = M*(j - first) + shift
    let index: Basic = ((of(k) - shift) / step + family.first).0?;
    let at_k: Basic = subs(&family.term, &family.j, &index)?;
    let formula: Basic = if step == 1 {
        at_k
    } else {
        use crate::core::modulo::modulo;
        let condition: Basic = crate::core::relational::eq(&modulo(k, &int(step))?, &modulo(&int(shift), &int(step))?)?;
        crate::functions::elementary::piecewise::piecewise(&[
            (at_k, condition),
            (Basic::zero(), crate::core::logic::true_()),
        ])?
    };
    let mut ind: Basic = if is_zero(&family.constant) {
        Basic::zero()
    } else {
        expand(&div(&family.constant, &pow(x, &rest)?)?)?
    };
    let mut start: i64 = shift;
    if shift < 0 {
        let negative: Vec<Basic> = (shift..0)
            .map(|i| mul(&[subs(&formula, k, &int(i))?, pow(x, &int(i))?]))
            .collect::<PolyResult<_>>()?;
        ind = add(&[ind, add(&negative)?])?;
        start = 0;
    }
    Ok(Some(((formula, ind, int(start)), rest)))
}

// -- the driver

use crate::series::sequences::{Seq, SeqFormula, SeqLimits, SeqSource};

/// The coefficients, the powers and the independent terms of a series
/// (`SeriesTerms`).
pub type SeriesTerms = (SeqFormula, SeqFormula, Basic);

fn as_formula_seq(s: Seq) -> PolyResult<SeqFormula> {
    match s {
        Seq::Formula(f) => Ok(f),
        other => Err(PolyError::Type(format!(
            "a sequence of a formula is expected, got {}",
            other
        ))),
    }
}

/// `SeqFormula.subs(old, new)`: the bound variable stays.
fn seq_subs(s: &SeqFormula, old: &Basic, new: &Basic) -> PolyResult<SeqFormula> {
    as_formula_seq(Seq::Formula(s.clone()).subs(old, new)?)
}

fn formula_from(formula: &Basic, k: &Basic, start: &Basic, stop: &Basic) -> PolyResult<SeqFormula> {
    SeqFormula::new(
        formula,
        Some(&SeqLimits::Variable(k.clone(), start.clone(), stop.clone())),
    )
}

/// The sequence with `value` for `x`: the powers, and the coefficients too,
/// which have a factor `x**r` for a fractional series (SymPy leaves it:
/// `fps(sqrt(x - 1)*exp(x), x, 1)` had the terms `E*sqrt(x)*(x - 1)`)
/// (`_moved_seq`).
fn moved_seq(s: &SeqFormula, x: &Basic, value: &Basic) -> PolyResult<SeqFormula> {
    if s.formula.has(x) {
        seq_subs(s, x, value)
    } else {
        Ok(s.clone())
    }
}

/// As [`moved_seq`]; the `x` of the `k`-th coefficient of a polynomial in
/// `x` stays (`_moved_coefficients`).
fn moved_coefficients(s: &SeqFormula, x: &Basic, value: &Basic) -> PolyResult<SeqFormula> {
    use std::collections::HashMap;
    #[allow(clippy::mutable_key_type)]
    let mut hidden: HashMap<Basic, Basic> = HashMap::new();
    #[allow(clippy::mutable_key_type)]
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for node in s
        .formula
        .atoms(Some(&|n: &Basic| n.is_function(crate::core::basic::Function::Coeff)))
    {
        let c: Basic = crate::core::symbol::Dummy::new("c", &[]).0;
        back.insert(c.clone(), node.clone());
        hidden.insert(node, c);
    }
    let formula: Basic = subs(&s.formula.xreplace(&hidden), x, value)?.xreplace(&back);
    formula_from(&formula, &s.variable, &s.start, &s.stop)
}

fn is_log(e: &Basic) -> bool {
    e.is_function(crate::core::basic::Function::Log)
}

fn has_log(e: &Basic) -> bool {
    e.preorder().iter().any(is_log)
}

/// Whether `t` is `c*x**r*log(x)**j`, a term which a formal series has
/// besides its powers (`_is_singular_term`).
fn is_singular_term(t: &Basic, x: &Basic) -> PolyResult<bool> {
    for f in crate::core::expr::factors_of(t) {
        let (base, exponent) = crate::core::expr::as_base_exp(&f)?;
        if exponent.has(x) {
            return Ok(false);
        }
        if is_log(&base) {
            let inner: &Basic = &base.args()[0];
            if !inner.has(x) || (is_singular_term(inner, x)? && !has_log(inner)) {
                continue;
            }
            return Ok(false);
        }
        if base.has(x) && base != *x {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the function `e` has an algebraic-logarithmic expansion where its
/// argument tends to infinity (the logarithm and the inverse trigonometric
/// and hyperbolic functions); any other function of an unbounded argument
/// has an essential singularity there (`exp`, `sin`, `erfc`, the Bessel
/// functions, `gamma`, ...) (`_tame_at_infinity`).
fn tame_at_infinity(e: &Basic) -> bool {
    use Function as F;
    matches!(
        e.head(),
        Head::Function(
            F::Log
                | F::Atan
                | F::Acot
                | F::Asin
                | F::Acos
                | F::Asec
                | F::Acsc
                | F::Asinh
                | F::Acosh
                | F::Atanh
                | F::Acoth
                | F::Asech
                | F::Acsch
        )
    )
}

/// Whether `e` has a finite limit as `x` tends to 0 from the right (a
/// polynomial at once; `false` when the limit is not found)
/// (`_bounded_at_zero`).
fn bounded_at_zero(e: &Basic, x: &Basic) -> PolyResult<bool> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if !e.has(x) || polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true) {
        return Ok(true);
    }
    if rational_in(e, x) {
        let (_, denominator) = numer_denom(&cancel(e)?)?;
        if subs(&denominator, x, &Basic::zero())? != Basic::zero() {
            return Ok(true);
        }
    }
    Ok(limit_right(e, x)?.is_some())
}

/// Whether `f` may have an essential singularity at `x = 0` from the right: a
/// function, or a power with an exponent in `x`, whose argument is not
/// bounded there, outside the functions of [`tame_at_infinity`]. Its
/// exponentially small part is no power series: the limits of the
/// derivatives of `exp(-1/x)` from the right are all 0, and its "series"
/// would be zero (a series is refused then) (`_essential_singularity`).
fn essential_singularity(f: &Basic, x: &Basic) -> PolyResult<bool> {
    for node in f.preorder() {
        if node.is_pow() {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            if exponent.has(x) {
                let moved: Basic = mul(&[exponent.clone(), crate::functions::elementary::exponential::log(base)?])?;
                if !bounded_at_zero(&moved, x)? {
                    return Ok(true);
                }
            }
        } else if matches!(node.head(), Head::Function(_)) && !tame_at_infinity(&node) {
            for a in node.args() {
                if crate::core::expr::is_expr(a) && a.has(x) && !bounded_at_zero(a, x)? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Whether the factor `f` is free of `x`, or a power of `x` with a symbolic
/// exponent: what goes out of the function into the powers
/// (`_power_factor`).
fn power_factor(f: &Basic, x: &Basic) -> bool {
    !f.has(x) || (f.is_pow() && f.args()[0] == *x && !f.args()[1].has(x))
}

/// The coefficients `ak` moved `shift` places up: `a(k - shift)` from
/// `start + shift` on (`_shifted`).
fn shifted(ak: &SeqFormula, shift: i64) -> PolyResult<SeqFormula> {
    if shift == 0 {
        return Ok(ak.clone());
    }
    let k: &Basic = &ak.variable;
    formula_from(
        &subs(&ak.formula, k, &sub(k, &int(shift))?)?,
        k,
        &add(&[ak.start.clone(), int(shift)])?,
        &ak.stop,
    )
}

fn powsimp(e: &Basic) -> R {
    crate::simplify::powsimp::powsimp_default(e)
}

/// The integer `j` with `xk(k) == common(k + j)` for the powers `x**(k +
/// c)` of two series, `None` when they do not differ by an integer power
/// of `x` (`_power_shift`).
fn power_shift(xk: &SeqFormula, common: &SeqFormula, x: &Basic) -> PolyResult<Option<i64>> {
    if xk.formula == common.formula
        && xk.variable == common.variable
        && xk.start == common.start
        && xk.stop == common.stop
    {
        return Ok(Some(0));
    }
    let k: Basic = crate::core::symbol::Dummy::new("k", &[]).0;
    let at = |s: &SeqFormula| -> R { Seq::Formula(s.clone()).coeff(&k) };
    let ratio: Basic = powsimp(&div(&at(xk)?, &at(common)?)?)?;
    if ratio == Basic::one() {
        return Ok(Some(0));
    }
    let (base, exponent) = crate::core::expr::as_base_exp(&ratio)?;
    Ok(if base == *x { integer_class(&exponent) } else { None })
}

/// The formula of a function with a rational derivative whose denominators
/// do not split into linear factors over the rationals: by a recurrence of
/// two terms, that of `atan(x)`, or over the roots (the recurrences of more
/// terms took 10 s for `1/(x**2 + x + 1)`, and no end for `atan(x/(1 + x))`)
/// (`_split_denominators`).
fn split_denominators(f: &Basic, x: &Basic, k: &Basic, order: usize) -> PolyResult<Option<Formula>> {
    let mut derivative: Basic = f.clone();
    let mut rational: bool = false;
    for i in 0..=order {
        if i > 0 {
            derivative = diff(&derivative, x, 1)?;
        }
        if rational_in(&derivative, x) {
            rational = true;
            break;
        }
    }
    if !rational {
        return Ok(None);
    }
    let g: Arc<UndefinedFunction> = undefined("g");
    let mut equations: SimpleDe = SimpleDe::new(f, x, &g, 2)?;
    while let Some((de, i)) = equations.next_de()? {
        if let Some(found) = solve_de(f, x, &de, i, &g, k)? {
            return Ok(Some(found));
        }
    }
    rational_algorithm(f, x, k, order, true)
}

/// Whether `e` has `oo`, `-oo`, `zoo` or `nan`.
fn is_singular_value(e: &Basic) -> bool {
    has_infinity(e) || e.has(&Basic::negative_oo())
}

fn constant_term(p: &Basic, x: &Basic) -> R {
    let terms: Vec<Basic> = crate::core::expr::terms_of(&expand(p)?)
        .into_iter()
        .filter(|t| !t.has(x))
        .collect();
    add(&terms)
}

/// See [`compute_fps`] (`_compute_fps`).
#[allow(clippy::too_many_arguments)]
fn compute_fps_inner(
    f: &Basic,
    x: &Basic,
    x0: &Basic,
    dir: i64,
    hyper: bool,
    order: usize,
    rational: bool,
    full: bool,
) -> PolyResult<Option<SeriesTerms>> {
    let one_over_x: Basic = div(&int(1), x)?;
    if matches!(x0.head(), Head::Infinity | Head::NegativeInfinity) {
        let d: i64 = if matches!(x0.head(), Head::Infinity) { 1 } else { -1 };
        let temp: Basic = subs(f, x, &one_over_x)?;
        let Some((ak, xk, ind)) = compute_fps_inner(&temp, x, &Basic::zero(), d, hyper, order, rational, full)? else {
            return Ok(None);
        };
        return Ok(Some((
            moved_coefficients(&ak, x, &one_over_x)?,
            moved_seq(&xk, x, &one_over_x)?,
            subs(&ind, x, &one_over_x)?,
        )));
    }
    if *x0 != Basic::zero() || dir == -1 {
        let (rep, back): (Basic, Basic) = if dir == -1 {
            (add(&[neg(x)?, x0.clone()])?, add(&[neg(x)?, x0.clone()])?)
        } else {
            (add(&[x.clone(), x0.clone()])?, sub(x, x0)?)
        };
        let temp: Basic = subs(f, x, &rep)?;
        let Some((ak, xk, ind)) = compute_fps_inner(&temp, x, &Basic::zero(), 1, hyper, order, rational, full)? else {
            return Ok(None);
        };
        return Ok(Some((
            moved_coefficients(&ak, x, &back)?,
            moved_seq(&xk, x, &back)?,
            subs(&ind, x, &back)?,
        )));
    }
    let polynomial: bool = crate::core::expr::polynomial_like(
        f,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true);
    if polynomial {
        let k: Basic = crate::core::symbol::Dummy::new("k", &[]).0;
        let ak: SeqFormula = formula_from(&coeff_node(f, x, &k), &k, &int(1), &Basic::oo())?;
        let xk: SeqFormula = formula_from(&pow(x, &k)?, &k, &Basic::zero(), &Basic::oo())?;
        return Ok(Some((ak, xk, constant_term(f, x)?)));
    }
    // the terms of a sum separately: the different algorithms on different
    // terms widen the range of the functions
    if f.is_add() {
        let mut found: bool = false;
        let mut ak_seq: Seq = Seq::Formula(SeqFormula::new(
            &Basic::zero(),
            Some(&SeqLimits::Range(Basic::zero(), Basic::oo())),
        )?);
        let mut xk_found: Option<SeqFormula> = None;
        let mut sum_ind: Basic = Basic::zero();
        for t in crate::core::expr::terms_of(f) {
            if has_log(&t) && is_singular_term(&t, x)? {
                sum_ind = add(&[sum_ind, t])?;
                continue;
            }
            let Some((res_ak, res_xk, res_ind)) =
                compute_fps_inner(&t, x, &Basic::zero(), 1, hyper, order, rational, full)?
            else {
                if !is_singular_term(&t, x)? {
                    // (SymPy keeps any term it cannot expand: the series of exp(x) + tan(x) had tan(x) in it)
                    return Ok(None);
                }
                sum_ind = add(&[sum_ind, t])?;
                continue;
            };
            if !found {
                found = true;
                xk_found = Some(res_xk.clone());
            }
            let common: SeqFormula = xk_found.clone().expect("found");
            // the coefficients of two terms are added on the same powers of
            // x only (sympy/sympy#31275)
            let mut new_ak: SeqFormula = res_ak;
            let Some(shift) = power_shift(&res_xk, &common, x)? else {
                return Ok(None);
            };
            if shift < 0 {
                ak_seq = Seq::Formula(shifted(&as_formula_seq(ak_seq)?, -shift)?);
                xk_found = Some(res_xk.clone());
            } else {
                new_ak = shifted(&new_ak, shift)?;
            }
            let new_seq: Seq = Seq::Formula(new_ak);
            let (s, e, seq) = if lt(&ak_seq.start()?, &new_seq.start()?)? {
                (ak_seq.start()?, new_seq.start()?, ak_seq.clone())
            } else {
                (new_seq.start()?, ak_seq.start()?, new_seq.clone())
            };
            let (Some(si), Some(ei)) = (integer_class(&s), integer_class(&e)) else {
                return Ok(None);
            };
            let xk_seq: Seq = Seq::Formula(xk_found.clone().expect("found"));
            let firsts: Vec<Basic> = seq.slice(Some(0), Some(ei - si), None)?;
            let powers: Vec<Basic> = xk_seq.slice(Some(si), Some(ei), None)?;
            let products: Vec<Basic> = firsts
                .iter()
                .zip(&powers)
                .map(|(a, b)| mul(&[a.clone(), b.clone()]))
                .collect::<PolyResult<_>>()?;
            let save: Basic = add(&products)?;
            ak_seq = ak_seq.plus(&new_seq)?;
            sum_ind = add(&[sum_ind, res_ind, save])?;
        }
        if let (true, Some(xk)) = (found, xk_found) {
            return Ok(Some((as_formula_seq(ak_seq)?, xk, sum_ind)));
        }
        return Ok(None);
    }
    if essential_singularity(f, x)? {
        return Ok(None);
    }
    // the symbolic factor, if any, comes out of the function
    let syms: Vec<Basic> = free_except(f, x);
    // (only the powers of x and what is free of x: SymPy takes exp(b*x) out too, and the "series" of
    // exp(b*x)*sin(x) was x*exp(b*x) - x**3*exp(b*x)/6 + ...)
    let expanded: Basic = expand(f)?;
    let (f, mut symb): (Basic, Basic) = if syms.is_empty() {
        (expanded, Basic::one())
    } else {
        let (outer, inner): (Vec<Basic>, Vec<Basic>) = crate::core::expr::factors_of(&expanded)
            .into_iter()
            .partition(|p| syms.iter().any(|s| p.has(s)) && power_factor(p, x));
        (mul(&inner)?, mul(&outer)?)
    };
    // from here on x0 = 0 and dir = 1
    let k: Basic = crate::core::symbol::Dummy::new("k", &[]).0;
    let mut formula: Option<Formula> = None;
    if let Some((found, exponent)) = named_series(&f, x, &k)? {
        formula = Some(found);
        symb = mul(&[symb, pow(x, &exponent)?])?;
    }
    if formula.is_none() && rational {
        formula = rational_algorithm(&f, x, &k, order, full)?;
        if formula.is_none() && !full && hyper && !syms.iter().any(|s| f.has(s)) {
            formula = split_denominators(&f, x, &k, order)?;
        }
    }
    if formula.is_none() && hyper {
        formula = hyper_algorithm(&f, x, &k, order)?;
    }
    let Some((coefficients, independent_terms, first_index)) = formula else {
        return Ok(None);
    };
    if is_singular_value(&coefficients) || is_singular_value(&independent_terms) {
        // (SymPy keeps an infinite coefficient: that of log(x) was -oo)
        return Ok(None);
    }
    symb = if is_true(&symb, Predicate::zero) {
        Basic::one()
    } else {
        powsimp(&symb)?
    };
    let first: Seq = crate::series::sequences::sequence(
        &SeqSource::Formula(coefficients),
        Some(&SeqLimits::Variable(k.clone(), first_index, Basic::oo())),
    )?;
    if matches!(first, Seq::Empty) {
        return Ok(None);
    }
    let mut ak: SeqFormula = as_formula_seq(first)?;
    // (a factor free of x goes with the coefficients: the powers of two terms of a sum are the same then)
    let (constant, moving) = independent(&symb, x, false)?;
    if constant != Basic::one() {
        ak = as_formula_seq(Seq::Formula(ak).coeff_mul(&constant)?)?;
    }
    let xk: SeqFormula = formula_from(
        &powsimp(&mul(&[pow(x, &k)?, moving])?)?,
        &k,
        &Basic::zero(),
        &Basic::oo(),
    )?;
    let ind: Basic = powsimp(&mul(&[independent_terms, symb])?)?;
    Ok(Some((ak, xk, ind)))
}

/// The coefficients `ak`, the powers `xk` (sequences) and the independent
/// terms of the formal power series of `f` at `x0` (from the right for
/// `dir = 1`, from the left for `-1`), by the rational algorithm, then the
/// hypergeometric one; `None` when neither applies (`compute_fps`).
#[allow(clippy::too_many_arguments)]
pub fn compute_fps(
    f: &Basic,
    x: &Basic,
    x0: &Basic,
    dir: i64,
    hyper: bool,
    order: usize,
    rational: bool,
    full: bool,
) -> PolyResult<Option<SeriesTerms>> {
    if dir != 1 && dir != -1 {
        return Err(PolyError::Value("Dir must be '+' or '-'".to_string()));
    }
    if !f.has(x) {
        return Ok(None);
    }
    // (within the time limit: besselk(0, x), which has no formal power series, took a minute to be refused)
    let limit: Option<f64> = crate::settings::settings().timeout;
    let found = attempt_within(limit, || compute_fps_inner(f, x, x0, dir, hyper, order, rational, full))?;
    Ok(found.flatten())
}

// -- Coeff

/// The node `Coeff(p, x, n)`, unevaluated.
pub fn coeff_node(p: &Basic, x: &Basic, n: &Basic) -> Basic {
    Basic::new(
        Head::Function(crate::core::basic::Function::Coeff),
        vec![p.clone(), x.clone(), n.clone()],
    )
}

/// `Coeff.eval`: the `n`-th coefficient of the polynomial `p` in the
/// symbol `x` for an integer `n`, the node otherwise.
pub fn coeff_eval(p: &Basic, x: &Basic, n: &Basic) -> R {
    let polynomial: bool = x.is_symbol()
        && crate::core::expr::polynomial_like(
            p,
            std::slice::from_ref(x),
            crate::core::expr::PolynomialKind::Polynomial,
        ) == Some(true);
    if let (Some(nv), true) = (integer_class(n), polynomial) {
        if nv < 0 {
            return Ok(Basic::zero());
        }
        if nv == 0 {
            return constant_term(p, x);
        }
        // (of the expanded polynomial: the coefficients of (x + 1/3)*(x + 1) were 0, and its formal power
        // series 1/3 + O(x**6); SymPy has the same, with 0 for the constant term too)
        return crate::core::expr::coeff(&crate::core::function::expand_default(p)?, &pow(x, &int(nv))?);
    }
    Ok(coeff_node(p, x, n))
}

/// `Coeff(p, x, n)`, evaluated (`coeff_of`).
pub fn coeff_of(p: &Basic, x: &Basic, n: &Basic) -> R {
    coeff_eval(p, x, n)
}

// -- the series

fn bell_incomplete_poly(
    n: usize,
    k: usize,
    values: &[Basic],
    memo: &mut std::collections::HashMap<(usize, usize), Basic>,
) -> R {
    if n == 0 && k == 0 {
        return Ok(Basic::one());
    }
    if n == 0 || k == 0 {
        return Ok(Basic::zero());
    }
    if let Some(v) = memo.get(&(n, k)) {
        return Ok(v.clone());
    }
    let mut s: Basic = Basic::zero();
    let mut a: Basic = Basic::one();
    for m in 1..(n - k + 2) {
        let inner: Basic = bell_incomplete_poly(n - m, k - 1, values, memo)?;
        s = add(&[s, mul(&[a.clone(), inner, values[m - 1].clone()])?])?;
        a = mul(&[a, div(&int((n - m) as i64), &int(m as i64))?])?;
    }
    let result: Basic = crate::core::function::expand_mul(&s, true)?;
    memo.insert((n, k), result.clone());
    Ok(result)
}

/// The incomplete (partial) Bell polynomial `B_{n,k}(x_1, x_2, ...)` at
/// `values` (SymPy's `bell(n, k, values)`) (`bell_incomplete`).
pub fn bell_incomplete(n: usize, k: usize, values: &[Basic]) -> R {
    bell_incomplete_poly(n, k, values, &mut std::collections::HashMap::new())
}

/// The coefficient simplified, except a product of rational functions of the
/// parameters, which is kept as it is: `simplify` multiplied out the rising
/// factorials of `hyper([a, b], [c], x)`, and its terms up to `x**12` took 46
/// s (`_simplified_coefficient`).
fn simplified_coefficient(c: &Basic) -> R {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let free: Vec<Basic> = c.free_symbols().into_iter().collect();
    if !free.is_empty() && c.is_mul() && polynomial_like(c, &free, PolynomialKind::Rational) == Some(true) {
        return Ok(c.clone());
    }
    crate::simplify::simplify::simplify(c, &crate::simplify::simplify::Options::default())
}

/// The most terms of a finite sum added one by one (`_UNROLL_LIMIT`).
const UNROLL_LIMIT: i64 = 200;

/// `e` with its sums of an integer number of terms written out, the inner
/// ones first: the coefficient of a d'Alembertian solution at an index is a
/// number, where the summation of the nested sums gave
/// `lerchphi(-1, 1, 2)/2 + log(2)/2 + 1/2` for the 1 of `atan(x)**2`
/// (`_unrolled`).
fn unrolled(e: &Basic) -> R {
    if !e.preorder().iter().any(|n| matches!(n.head(), Head::Sum)) {
        return Ok(e.clone());
    }
    crate::timeout::check()?;
    if matches!(e.head(), Head::Sum) {
        let limits = crate::concrete::expr_with_limits::limits(e);
        if let [(i, lo, hi)] = limits.as_slice() {
            let function: &Basic = &e.args()[0];
            if let (Some(low), Some(high)) = (integer_class(lo), integer_class(hi)) {
                if high.saturating_sub(low) < UNROLL_LIMIT {
                    let terms: Vec<Basic> = (low..=high)
                        .map(|v| unrolled(&subs(function, i, &int(v))?))
                        .collect::<PolyResult<_>>()?;
                    return add(&terms);
                }
            }
            return crate::concrete::expr_with_limits::node(Head::Sum, &unrolled(function)?, &limits);
        }
    }
    let args: Vec<Basic> = e
        .args()
        .iter()
        .map(|a| {
            if crate::core::expr::is_expr(a) {
                unrolled(a)
            } else {
                Ok(a.clone())
            }
        })
        .collect::<PolyResult<_>>()?;
    Ok(e.rebuild(args))
}

/// The formal power series of a function: its formula of coefficients
/// `ak`, the powers `xk` and the independent terms `ind`. No computation is
/// done: [`fps`] computes the series (`FormalPowerSeries`).
#[derive(Clone, Debug)]
pub struct FormalPowerSeries {
    pub function: Basic,
    pub x: Basic,
    pub x0: Basic,
    /// SymPy's `dir`: `1` from the right, `-1` from the left.
    pub direction: Basic,
    pub ak: SeqFormula,
    pub xk: SeqFormula,
    pub ind: Basic,
}

use crate::series::series_class::SeriesBase;

impl SeriesBase for FormalPowerSeries {
    fn start(&self) -> R {
        Ok(Basic::zero())
    }
    fn stop(&self) -> R {
        Ok(Basic::oo())
    }
    fn length(&self) -> R {
        Ok(Basic::oo())
    }
    fn eval_term(&self, pt: &Basic) -> R {
        let mut term: Basic = match (
            Seq::Formula(self.xk.clone()).coeff(pt),
            Seq::Formula(self.ak.clone()).coeff(pt),
        ) {
            (Ok(pt_xk), Ok(pt_ak)) => {
                // the coefficients simplified
                let simplified: Basic = simplified_coefficient(&unrolled(&pt_ak)?)?;
                mul(&[simplified, pt_xk])?
            }
            (Err(PolyError::Index(_)), _) | (_, Err(PolyError::Index(_))) => Basic::zero(),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        if !is_zero(&self.ind) {
            let mut ind: Basic = Basic::zero();
            for t in self.terms(&self.ind)? {
                let pow_x: Basic = self.degree(&t)?;
                let next: Basic = add(&[pt.clone(), int(1)])?;
                if (*pt == Basic::zero() && lt(&pow_x, &int(1))?) || (!lt(&pow_x, pt)? && lt(&pow_x, &next)?) {
                    ind = add(&[ind, t.clone()])?;
                }
            }
            term = add(&[term, ind])?;
        }
        crate::simplify::radsimp::collect(&term, std::slice::from_ref(&self.x), None, Some(false))
    }
}

impl FormalPowerSeries {
    /// The free symbols of the series: those of its arguments but the
    /// bound variables of the sequences (`free_symbols`).
    pub fn free_symbols(&self) -> Vec<Basic> {
        let mut found: Vec<Basic> = Vec::new();
        let mut push = |e: &Basic, bound: Option<&Basic>| {
            for s in e.free_symbols() {
                if Some(&s) != bound && !found.contains(&s) {
                    found.push(s);
                }
            }
        };
        push(&self.function, None);
        push(&self.x, None);
        push(&self.x0, None);
        for s in [&self.ak, &self.xk] {
            push(&s.formula, Some(&s.variable));
            push(&s.start, None);
            push(&s.stop, None);
        }
        push(&self.ind, None);
        found.sort_by_key(crate::core::sorting::sort_key);
        found
    }

    fn k(&self) -> &Basic {
        &self.ak.variable
    }

    /// The coefficients from 1 on (`ak_seq`).
    pub fn ak_seq(&self) -> PolyResult<SeqFormula> {
        formula_from(&self.ak.formula, self.k(), &int(1), &Basic::oo())
    }

    /// `factorial(k)` from 1 on (`fact_seq`).
    pub fn fact_seq(&self) -> PolyResult<SeqFormula> {
        formula_from(
            &crate::functions::combinatorial::factorials::factorial(self.k())?,
            self.k(),
            &int(1),
            &Basic::oo(),
        )
    }

    /// `ak_seq * fact_seq` (`bell_coeff_seq`).
    pub fn bell_coeff_seq(&self) -> PolyResult<Seq> {
        Seq::Formula(self.ak_seq()?).times(&Seq::Formula(self.fact_seq()?))
    }

    /// The periodic signs `-1, 1, ...` from 1 on (`sign_seq`).
    pub fn sign_seq(&self) -> PolyResult<Seq> {
        crate::series::sequences::sequence(
            &SeqSource::Periodical(vec![int(-1), int(1)]),
            Some(&SeqLimits::Variable(self.k().clone(), int(1), Basic::oo())),
        )
    }

    /// The infinite representation of the series, a `Sum` (`infinite`).
    pub fn infinite(&self) -> R {
        let term: Basic = mul(&[self.ak.formula.clone(), self.xk.formula.clone()])?;
        // the class Sum, unevaluated (the function sum_ folds the Piecewise)
        let limits = (self.k().clone(), self.ak.start.clone(), self.ak.stop.clone());
        add(&[
            self.ind.clone(),
            crate::concrete::expr_with_limits::node(Head::Sum, &term, &[limits])?,
        ])
    }

    /// The series truncated before `x**n`, without the order term
    /// (`polynomial`).
    pub fn polynomial(&self, n: i64) -> R {
        let _evaluating = crate::core::parameters::evaluating();
        let offset: Basic = self.degree(&subs(&self.xk.formula, &self.xk.variable, &Basic::zero())?)?;
        let below = |i: i64, bound: i64| -> PolyResult<bool> { lt(&add(&[offset.clone(), int(i)])?, &int(bound)) };
        let mut terms: Vec<Basic> = Vec::new();
        let mut i: i64 = 0;
        loop {
            crate::timeout::check()?;
            if i > 0 && !below(i, n)? {
                break;
            }
            let term: Basic = self.eval_term(&int(i))?;
            if below(i + 1, n + 1)? && i > 0 {
                terms.push(term);
                i += 1;
                continue;
            }
            // (the term of index 0 has the independent terms of negative degrees; term by term, SymPy takes the
            // sum for one of degree 1, and truncate(1) of exp(x)/x**3 was O(x))
            let parts: Vec<Basic> = self.terms(&term)?;
            let mut kept: Vec<Basic> = Vec::new();
            for t in &parts {
                if lt(&self.degree(t)?, &int(n))? {
                    kept.push(t.clone());
                }
            }
            terms.push(if kept.len() == parts.len() { term } else { add(&kept)? });
            i += 1;
        }
        terms.retain(|t| !is_zero(t));
        add(&terms)
    }

    /// The variable which goes to 0 from the right at the point: `x - x0`,
    /// `x0 - x`, `1/x` or `-1/x` (`_local_variable`).
    fn local_variable(&self) -> R {
        match self.x0.head() {
            Head::Infinity => div(&int(1), &self.x),
            Head::NegativeInfinity => div(&int(-1), &self.x),
            _ if self.direction == int(1) => sub(&self.x, &self.x0),
            _ => sub(&self.x0, &self.x),
        }
    }

    /// The sign of the derivative of the local variable: 1 for `x - x0` and
    /// `-1/x`, -1 for `x0 - x` and `1/x` (`_orientation`).
    fn orientation(&self) -> i64 {
        let positive: bool = if self.infinite_point() {
            !matches!(self.x0.head(), Head::Infinity)
        } else {
            self.direction == int(1)
        };
        if positive {
            1
        } else {
            -1
        }
    }

    fn infinite_point(&self) -> bool {
        is_true(&self.x0, Predicate::infinite)
    }

    /// `e` in the local variable, called `w` (`_in_local_variable`).
    fn in_local_variable(&self, e: &Basic, w: &Basic) -> R {
        let way: Basic = match self.x0.head() {
            Head::Infinity => div(&int(1), w)?,
            Head::NegativeInfinity => div(&int(-1), w)?,
            _ if self.direction == int(1) => add(&[self.x0.clone(), w.clone()])?,
            _ => sub(&self.x0, w)?,
        };
        subs(e, &self.x, &way)
    }

    /// The terms of `e`, each of one power of the local variable: multiplied
    /// out where a factor is a sum (`x**n*(pi/2 - 1/x)`) (`_terms`).
    fn terms(&self, e: &Basic) -> PolyResult<Vec<Basic>> {
        let w: Basic = positive_dummy();
        let mut found: Vec<Basic> = Vec::new();
        for t in crate::core::expr::terms_of(e) {
            let moved: Basic = self.in_local_variable(&t, &w)?;
            if crate::core::expr::factors_of(&moved)
                .iter()
                .any(|f| f.is_add() && f.has(&w))
            {
                let way: Basic = self.local_variable()?;
                let expanded: Basic = crate::core::function::expand_mul(&moved, true)?;
                for p in crate::core::expr::terms_of(&expanded) {
                    found.push(subs(&p, &w, &way)?);
                }
            } else {
                found.push(t);
            }
        }
        Ok(found)
    }

    /// The exponent of the local variable in the term `t`, without its
    /// symbolic part (`x**(n + 2)` has the degree 2); a logarithm has the
    /// degree 0 (`_degree`).
    fn degree(&self, t: &Basic) -> R {
        let w: Basic = positive_dummy();
        let mut total: Vec<Basic> = Vec::new();
        for f in crate::core::expr::factors_of(&self.in_local_variable(t, &w)?) {
            if !f.has(&w) {
                continue;
            }
            for g in crate::core::expr::factors_of(&expand_power_base(&f)?) {
                let (base, exponent) = crate::core::expr::as_base_exp(&g)?;
                if base == w {
                    total.push(exponent);
                } else if base.has(&w) && !is_log(&base) {
                    return Err(PolyError::NotImplemented(format!("the degree of {} at {}", t, self.x0)));
                }
            }
        }
        let total: Basic = expand(&add(&total)?)?;
        let symbols: Vec<Basic> = total.free_symbols().into_iter().collect();
        if symbols.is_empty() {
            return Ok(total);
        }
        Ok(coeff_add(&total, &symbols)?.0)
    }

    /// The series truncated at `O(x**n)` (`truncate`).
    pub fn truncate(&self, n: i64) -> R {
        let _evaluating = crate::core::parameters::evaluating();
        let x0: Basic = if matches!(self.x0.head(), Head::NegativeInfinity) {
            Basic::oo()
        } else {
            self.x0.clone()
        };
        let at: [(Basic, Basic); 1] = [(self.x.clone(), x0)];
        let pt_xk: Basic = subs(&self.xk.formula, &self.xk.variable, &int(n))?;
        let mut o: Basic = crate::core::order::order(&pt_xk, &at)?;
        for t in self.terms(&self.ind)? {
            if has_log(&t) {
                let degree: Basic = self.degree(&t)?;
                if !lt(&degree, &int(n))? && lt(&degree, &int(n + 1))? {
                    // (x*log(x) is not of the order of x)
                    o = add(&[o, crate::core::order::order(&t, &at)?])?;
                }
            }
        }
        add(&[self.polynomial(n)?, o])
    }

    /// The term of index 0 (`zero_coeff`).
    pub fn zero_coeff(&self) -> R {
        self.eval_term(&Basic::zero())
    }

    /// The leading term in `x`, of the first nonzero term
    /// (`_eval_as_leading_term`).
    pub fn leading_term(&self, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
        let mut i: i64 = 0;
        loop {
            crate::timeout::check()?;
            let t: Basic = self.item(i)?;
            if !is_zero(&t) {
                if t.is_add() {
                    return crate::core::series::as_leading_term(&t, std::slice::from_ref(x), logx, cdir);
                }
                return Ok(t);
            }
            i += 1;
        }
    }

    /// `(w, ak, xk, ind)`: the series in the local variable `w` (`_local`).
    fn local(&self) -> PolyResult<(Basic, SeqFormula, SeqFormula, Basic)> {
        let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
        let moved = |s: &SeqFormula| -> PolyResult<SeqFormula> {
            formula_from(&self.in_local_variable(&s.formula, &w)?, &s.variable, &s.start, &s.stop)
        };
        let (ak, xk) = (moved(&self.ak)?, moved(&self.xk)?);
        let ind: Basic = self.in_local_variable(&self.ind, &w)?;
        Ok((w, ak, xk, ind))
    }

    /// The series of `function` from its terms in `w` (`_from_local`).
    fn from_local(
        &self,
        function: Basic,
        w: &Basic,
        ak: &SeqFormula,
        xk: &SeqFormula,
        ind: &Basic,
    ) -> PolyResult<FormalPowerSeries> {
        let way: Basic = self.local_variable()?;
        Ok(self.with(
            function,
            moved_seq(ak, w, &way)?,
            moved_seq(xk, w, &way)?,
            subs(ind, w, &way)?,
        ))
    }

    /// The derivative of the series in `x`, or in a parameter
    /// (`_eval_derivative`).
    pub fn derivative(&self, x: &Basic) -> PolyResult<Fps> {
        let f: Basic = diff(&self.function, x, 1)?;
        if *x != self.x {
            return self.parameter_derivative(f, x);
        }
        // in the local variable w, with the factor dw/dx: 1, -1, -w**2 (w = 1/x) or w**2 (w = -1/x). SymPy
        // differentiates the powers of w as powers of x, and 1/(1 + x) at oo had the derivative 1 - 2/x + ...
        let (w, ak, xk, ind) = self.local()?;
        let k: &Basic = &ak.variable;
        let sign: Basic = int(self.orientation());
        let times: Basic = with_exponents(&ak, &xk, &w, false)?;
        let new: SeqFormula = formula_from(
            &mul(&[sign.clone(), subs(&times, k, &add(&[k.clone(), int(1)])?)?])?,
            k,
            &sub(&ak.start, &int(1))?,
            &ak.stop,
        )?;
        let slope: Basic = mul(&[sign, diff(&ind, &w, 1)?])?;
        let found: FormalPowerSeries = if self.infinite_point() {
            let slope: Basic = expand(&mul(&[slope, pow(&w, &int(2))?])?)?;
            self.from_local(f, &w, &shifted(&new, 2)?, &xk, &slope)?
        } else {
            self.from_local(f, &w, &new, &xk, &slope)?
        };
        Ok(Fps::Series(found))
    }

    /// The derivative in a parameter `s` of the coefficients (SymPy
    /// multiplies them by the exponents of `x` whatever the variable)
    /// (`_parameter_derivative`).
    fn parameter_derivative(&self, f: Basic, s: &Basic) -> PolyResult<Fps> {
        if !self.free_symbols().contains(s) {
            return Ok(Fps::Expr(Basic::zero()));
        }
        if self.xk.formula.has(s) || self.x0.has(s) {
            return Ok(Fps::Expr(f));
        }
        let ak: &SeqFormula = &self.ak;
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        for (e, c) in ak_formula_pieces(ak) {
            pairs.push((diff(&e, s, 1)?, c));
        }
        let formula: Basic = crate::functions::elementary::piecewise::piecewise(&pairs)?;
        Ok(Fps::Series(self.with(
            f,
            formula_from(&formula, &ak.variable, &ak.start, &ak.stop)?,
            self.xk.clone(),
            diff(&self.ind, s, 1)?,
        )))
    }
}

/// `Dummy('w', positive=True)`.
fn positive_dummy() -> Basic {
    crate::core::symbol::Dummy::new("w", &[(Predicate::positive, true)]).0
}

fn expand_power_base(e: &Basic) -> R {
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    crate::core::function::expand_with(e, true, hints)
}

/// The power of `x` in a term (`_get_pow_x`).
fn get_pow_x(term: &Basic, x: &Basic) -> R {
    let mut total: Vec<Basic> = Vec::new();
    for f in crate::core::expr::factors_of(term) {
        let (base, exponent) = crate::core::expr::as_base_exp(&f)?;
        if base == *x {
            total.push(exponent);
        } else if f.has(x) {
            return Err(PolyError::NotImplemented(format!("{} is no power of {}", f, x)));
        }
    }
    add(&total)
}

/// The formula of the coefficients by cases (`_ak_formula_pieces`).
fn ak_formula_pieces(ak: &SeqFormula) -> Vec<(Basic, Basic)> {
    let formula: &Basic = &ak.formula;
    if matches!(formula.head(), Head::Piecewise) {
        return formula
            .args()
            .iter()
            .filter(|p| matches!(p.head(), Head::ExprCondPair))
            .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
            .collect();
    }
    vec![(formula.clone(), crate::core::logic::true_())]
}

/// The coefficients times the exponents of their powers of `w`, or divided
/// by the exponents plus 1 (`_with_exponents`).
fn with_exponents(ak: &SeqFormula, xk: &SeqFormula, w: &Basic, integral: bool) -> R {
    let power: Basic = subs(&xk.formula, &xk.variable, &ak.variable)?;
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (e, c) in ak_formula_pieces(ak) {
        let mut total: Vec<Basic> = Vec::new();
        for t in crate::core::expr::terms_of(&e) {
            let exponent: Basic = add(&[get_pow_x(&t, w)?, get_pow_x(&power, w)?])?;
            total.push(if integral {
                div(&t, &add(&[exponent, int(1)])?)?
            } else {
                mul(&[t, exponent])?
            });
        }
        pairs.push((add(&total)?, c));
    }
    crate::functions::elementary::piecewise::piecewise(&pairs)
}

/// What the operations on a series give: an expression (the function
/// when it does not depend on `x`), or a series.
#[derive(Clone, Debug)]
pub enum Fps {
    Expr(Basic),
    Series(FormalPowerSeries),
}

impl FormalPowerSeries {
    fn with(&self, function: Basic, ak: SeqFormula, xk: SeqFormula, ind: Basic) -> FormalPowerSeries {
        FormalPowerSeries {
            function,
            x: self.x.clone(),
            x0: self.x0.clone(),
            direction: self.direction.clone(),
            ak,
            xk,
            ind,
        }
    }

    /// The indefinite integral of the series in `x` (`integrate(x)`): the
    /// antiderivative of the function when the variable is another, or no
    /// series is found.
    pub fn integrate(&self, x: &Basic) -> PolyResult<Fps> {
        let f: Basic = integrate(&self.function, x)?;
        if *x != self.x {
            return Ok(Fps::Expr(f)); // (the integral in a parameter: no operation on the powers of x)
        }
        // in the local variable w, with the factor dx/dw: 1, -1, -1/w**2 (x = 1/w) or 1/w**2 (x = -1/w); SymPy
        // integrates the powers of w as powers of x, with the constant of the point 0
        let (w, mut ak, xk, mut ind) = self.local()?;
        let k: Basic = ak.variable.clone();
        let sign: Basic = int(self.orientation());
        if self.infinite_point() {
            // the terms of the degrees below 2 give the powers of x and its logarithm: apart
            let Some(start) = integer_class(&ak.start) else {
                return Ok(Fps::Expr(f));
            };
            let (coefficients, powers) = (Seq::Formula(ak.clone()), Seq::Formula(xk.clone()));
            let mut parts: Vec<Basic> = vec![ind];
            for j in start..2 {
                parts.push(mul(&[coefficients.coeff(&int(j))?, powers.coeff(&int(j))?])?);
            }
            ind = expand(&div(&add(&parts)?, &pow(&w, &int(2))?)?)?;
            ak = shifted(&formula_from(&ak.formula, &k, &int(start.max(2)), &ak.stop)?, -2)?;
        }
        ind = expand(&integrate(&expand(&mul(&[sign.clone(), ind])?)?, &w)?)?;
        let Some(constant) = limit_right(&sub(&self.in_local_variable(&f, &w)?, &ind)?, &w)? else {
            return Ok(Fps::Expr(f));
        };
        let divided: Basic = with_exponents(&ak, &xk, &w, true)?;
        let new: SeqFormula = formula_from(
            &mul(&[sign, subs(&divided, &k, &sub(&k, &int(1))?)?])?,
            &k,
            &add(&[ak.start.clone(), int(1)])?,
            &ak.stop,
        )?;
        let ind: Basic = add(&[ind, constant])?;
        self.from_local(f, &w, &new, &xk, &ind).map(Fps::Series)
    }

    /// The definite integral of the function over `(x, a, b)`
    /// (`integrate((x, a, b))`).
    pub fn integrate_definite(&self, x: &Basic, a: &Basic, b: &Basic) -> R {
        crate::integrals::definite::definite_integral(
            &self.function,
            x,
            a,
            b,
            &[],
            &crate::integrals::definite::Options::default(),
        )
    }

    /// The sum with another series (`__add__`).
    pub fn plus(&self, o: &FormalPowerSeries) -> PolyResult<Fps> {
        if self.direction != o.direction {
            return Err(PolyError::Value(
                "Both series should be calculated from the same direction.".to_string(),
            ));
        }
        if self.x0 != o.x0 {
            return Err(PolyError::Value(
                "Both series should be calculated about the same point.".to_string(),
            ));
        }
        let (x, y) = (&self.x, &o.x);
        let f: Basic = add(&[self.function.clone(), subs(&o.function, y, x)?])?;
        if !f.free_symbols().contains(x) {
            return Ok(Fps::Expr(f));
        }
        // on the same powers of x only (see compute_fps)
        let shift: Option<i64> = power_shift(&seq_subs(&o.xk, y, x)?, &self.xk, x)?;
        let shift: i64 = match shift {
            Some(s) if s >= 0 => s,
            Some(_) if y == x => return o.plus(self),
            // an unevaluated Add of the two series
            _ => return add(&[self.as_basic(), o.as_basic()]).map(Fps::Expr),
        };
        let other_ak: SeqFormula = shifted(&o.ak, shift)?;
        let ak: Seq = Seq::Formula(self.ak.clone()).plus(&Seq::Formula(other_ak.clone()))?;
        let (seq, s, e) = if lt(&other_ak.start, &self.ak.start)? {
            (other_ak.clone(), other_ak.start.clone(), self.ak.start.clone())
        } else {
            (self.ak.clone(), self.ak.start.clone(), other_ak.start.clone())
        };
        let (Some(si), Some(ei)) = (integer_class(&s), integer_class(&e)) else {
            return Err(PolyError::Value(
                "the series start at points which are not integers".to_string(),
            ));
        };
        let firsts: Vec<Basic> = Seq::Formula(seq).slice(Some(0), Some(ei - si), None)?;
        let powers: Vec<Basic> = Seq::Formula(self.xk.clone()).slice(Some(si), Some(ei), None)?;
        let products: Vec<Basic> = firsts
            .iter()
            .zip(&powers)
            .map(|(a, b)| mul(&[a.clone(), b.clone()]))
            .collect::<PolyResult<_>>()?;
        let ind: Basic = add(&[self.ind.clone(), o.ind.clone(), add(&products)?])?;
        Ok(Fps::Series(self.with(f, as_formula_seq(ak)?, self.xk.clone(), ind)))
    }

    /// The sum with an expression (`__add__`): a series when it is free of
    /// `x` or a series itself, the unevaluated sum otherwise.
    pub fn plus_expr(&self, o: &Basic) -> PolyResult<Fps> {
        if let Fps::Series(o) = Fps::from_basic(o)? {
            return self.plus(&o);
        }
        if o.has(&self.x) {
            return add(&[self.as_basic(), o.clone()]).map(Fps::Expr);
        }
        Ok(Fps::Series(self.with(
            add(&[self.function.clone(), o.clone()])?,
            self.ak.clone(),
            self.xk.clone(),
            add(&[self.ind.clone(), o.clone()])?,
        )))
    }

    /// `-self` (`__neg__`).
    pub fn neg(&self) -> PolyResult<FormalPowerSeries> {
        let ak: SeqFormula = as_formula_seq(Seq::Formula(self.ak.clone()).neg()?)?;
        Ok(self.with(neg(&self.function)?, ak, self.xk.clone(), neg(&self.ind)?))
    }

    /// `self - o` (`__sub__`).
    pub fn minus(&self, o: &FormalPowerSeries) -> PolyResult<Fps> {
        self.plus(&o.neg()?)
    }

    /// The series multiplied by an expression (`__mul__`): the unevaluated
    /// product when it has the variable `x`.
    pub fn scale(&self, o: &Basic) -> PolyResult<Fps> {
        if o.has(&self.x) {
            return mul(&[self.as_basic(), o.clone()]).map(Fps::Expr);
        }
        let ak: SeqFormula = as_formula_seq(Seq::Formula(self.ak.clone()).coeff_mul(o)?)?;
        Ok(Fps::Series(self.with(
            mul(&[self.function.clone(), o.clone()])?,
            ak,
            self.xk.clone(),
            mul(&[self.ind.clone(), o.clone()])?,
        )))
    }

    fn check_compatible(&self, b: &FormalPowerSeries) -> PolyResult<()> {
        if self.direction != b.direction {
            return Err(PolyError::Value(
                "Both series should be calculated from the same direction.".to_string(),
            ));
        }
        if self.x0 != b.x0 {
            return Err(PolyError::Value(
                "Both series should be calculated about the same point.".to_string(),
            ));
        }
        if self.x != b.x {
            return Err(PolyError::Value("Both series should have the same symbol.".to_string()));
        }
        Ok(())
    }

    /// The coefficients of the powers `0, ..., n - 1` of the local variable,
    /// with the independent terms; `ValueError` when the series has other
    /// terms (negative and fractional powers, logarithms)
    /// (`_coefficients`).
    fn coefficients(&self, n: usize) -> PolyResult<Vec<Basic>> {
        let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
        let mut found: Vec<Basic> = Vec::new();
        for j in 0..n as i64 {
            let term: Basic = self.in_local_variable(&self.eval_term(&int(j))?, &w)?;
            let mut c: Basic = div(&term, &pow(&w, &int(j))?)?;
            if c.has(&w) {
                c = expand(&c)?;
            }
            if c.has(&w) {
                return Err(PolyError::Value(format!(
                    "{} is not a power series at {}",
                    self.function, self.x0
                )));
            }
            found.push(c);
        }
        Ok(found)
    }

    /// The sequence of the incomplete Bell polynomials `B_{n,j}(b_1, b_2,
    /// ...)`, `j = 1, ..., n`, of the coefficients times the factorials
    /// (`coeff_bell`).
    pub fn coeff_bell(&self, n: usize) -> PolyResult<Seq> {
        // (from the terms: the formula of ak holds from its start on, and below it was nan)
        let values: Vec<Basic> = times_factorials(&self.coefficients(n + 1)?)?.split_off(1);
        let mut inner: Vec<Basic> = Vec::new();
        for j in 1..=n {
            inner.push(bell_incomplete(n, j, &values[..n - j + 1])?);
        }
        let k: Basic = crate::core::symbol::Dummy::new("k", &[]).0;
        crate::series::sequences::sequence(
            &SeqSource::Periodical(inner),
            Some(&SeqLimits::Variable(k, int(1), Basic::oo())),
        )
    }
}

/// `c_j*j!` for the coefficients `c_0, c_1, ...`.
fn times_factorials(coefficients: &[Basic]) -> PolyResult<Vec<Basic>> {
    coefficients
        .iter()
        .enumerate()
        .map(|(j, c)| {
            mul(&[
                c.clone(),
                crate::functions::combinatorial::factorials::factorial(&int(j as i64))?,
            ])
        })
        .collect()
}

/// The products, compositions and inverses of formal power series: their
/// terms up to an order, no formula (`FiniteFormalPowerSeries` and its
/// classes).
#[derive(Clone, Debug)]
pub enum FiniteFps {
    Product(FormalPowerSeries, FormalPowerSeries),
    Compose(FormalPowerSeries, FormalPowerSeries),
    Inverse(FormalPowerSeries),
}

impl FiniteFps {
    fn ffps(&self) -> &FormalPowerSeries {
        match self {
            FiniteFps::Product(f, _) | FiniteFps::Compose(f, _) | FiniteFps::Inverse(f) => f,
        }
    }

    /// The second series; an inverse has none (`gfps`).
    pub fn gfps(&self) -> PolyResult<&FormalPowerSeries> {
        match self {
            FiniteFps::Product(_, g) | FiniteFps::Compose(_, g) => Ok(g),
            FiniteFps::Inverse(_) => Err(PolyError::Value(
                "Only one function is considered while performing inverse of a formal power series.".to_string(),
            )),
        }
    }

    /// The coefficients of the two series from 0 on (`coeff1`, `coeff2`).
    pub fn both_coefficients(&self) -> PolyResult<(SeqFormula, SeqFormula)> {
        let from_zero = |s: &FormalPowerSeries| formula_from(&s.ak.formula, s.k(), &int(0), &Basic::oo());
        Ok((from_zero(self.ffps())?, from_zero(self.gfps()?)?))
    }

    /// There is no infinite form (`infinite`).
    pub fn infinite(&self) -> R {
        Err(PolyError::NotImplemented(
            "No infinite version for an object of FiniteFormalPowerSeries class.".to_string(),
        ))
    }

    /// The function of the series (`function`).
    pub fn function(&self) -> R {
        match self {
            FiniteFps::Product(f, g) => mul(&[f.function.clone(), g.function.clone()]),
            FiniteFps::Compose(f, g) => subs(&f.function, &f.x, &g.function),
            FiniteFps::Inverse(f) => div(&int(1), &f.function),
        }
    }

    /// The first `n` terms (`_eval_terms`, `polynomial`).
    pub fn polynomial(&self, n: usize) -> R {
        let _evaluating = crate::core::parameters::evaluating();
        match self {
            FiniteFps::Product(f, g) => {
                // the coefficient of x**j from the j-th term, which has the
                // independent terms and is zero before the start of ak (SymPy
                // reads ak.formula from 0: fps(cos(x))*fps(log(1 + x)) was nan)
                let w: Basic = positive_dummy();
                let local = |s: &FormalPowerSeries| -> PolyResult<Vec<Basic>> {
                    let mut c: Vec<Basic> = Vec::new();
                    for j in 0..n as i64 {
                        let term: Basic = s.in_local_variable(&s.eval_term(&int(j))?, &w)?;
                        c.push(cancel(&div(&term, &pow(&w, &int(j))?)?)?);
                    }
                    Ok(c)
                };
                // how far the degrees go below 0
                let lowest = |s: &FormalPowerSeries| -> PolyResult<i64> {
                    let mut below: i64 = 0;
                    for t in s.terms(&s.ind)? {
                        if t.has(&s.x) {
                            let d: Basic = crate::functions::elementary::integers::ceiling(&neg(&s.degree(&t)?)?)?;
                            below = below.max(integer_class(&d).unwrap_or(0));
                        }
                    }
                    Ok(below)
                };
                let order: i64 = n as i64;
                let (below_f, below_g) = (lowest(f)?, lowest(g)?);
                if below_f != 0 || below_g != 0 {
                    // (the terms of negative degrees of one with those from n on of the other)
                    let product: Basic = mul(&[f.polynomial(order + below_g)?, g.polynomial(order + below_f)?])?;
                    let mut kept: Vec<Basic> = Vec::new();
                    for t in f.terms(&product)? {
                        if lt(&f.degree(&t)?, &int(order))? {
                            kept.push(t);
                        }
                    }
                    return add(&kept);
                }
                let (a, b) = (local(f)?, local(g)?);
                let way: Basic = f.local_variable()?;
                let mut terms: Vec<Basic> = Vec::new();
                for i in 0..n {
                    let parts: Vec<Basic> = (0..=i)
                        .map(|j| mul(&[a[j].clone(), b[i - j].clone()]))
                        .collect::<PolyResult<_>>()?;
                    terms.push(mul(&[subs(&add(&parts)?, &w, &way)?, pow(&way, &int(i as i64))?])?);
                }
                add(&terms)
            }
            FiniteFps::Compose(f, g) => {
                let outer: Vec<Basic> = f.coefficients(n)?;
                // (at another point than 0 and from the left the local variable of f is +-(g - x0))
                let turned: bool = f.direction == int(-1) && is_true(&f.x0, Predicate::finite);
                let side: Basic = int(if turned { -1 } else { 1 });
                let inner: Vec<Basic> = g
                    .coefficients(n)?
                    .iter()
                    .map(|c| mul(&[side.clone(), c.clone()]))
                    .collect::<PolyResult<_>>()?;
                let first: Basic = outer.first().cloned().unwrap_or_else(Basic::zero);
                self.bell_terms(first, &times_factorials(&outer)?, &inner)
            }
            FiniteFps::Inverse(f) => {
                let found: Vec<Basic> = f.coefficients(n)?;
                let Some(first) = found.first() else {
                    return Ok(Basic::zero());
                };
                let mut aux: Vec<Basic> = Vec::new();
                for j in 0..n as i64 {
                    aux.push(mul(&[
                        int(if j % 2 == 0 { 1 } else { -1 }),
                        crate::functions::combinatorial::factorials::factorial(&int(j))?,
                        pow(first, &int(-(j + 1)))?,
                    ])?);
                }
                self.bell_terms(div(&int(1), first)?, &aux, &found)
            }
        }
    }

    /// The series truncated at `O(x**n)` (`truncate`).
    pub fn truncate(&self, n: usize) -> R {
        let _evaluating = crate::core::parameters::evaluating();
        let ffps: &FormalPowerSeries = self.ffps();
        let pt_xk: Basic = Seq::Formula(ffps.xk.clone()).coeff(&int(n as i64))?;
        let o: Basic = crate::core::order::order(&pt_xk, &[(ffps.x.clone(), ffps.x0.clone())])?;
        add(&[self.polynomial(n)?, o])
    }

    /// `sign_seq * fact_seq * inv**(-(k + 1))` (`aux_seq`).
    pub fn aux_seq(&self) -> PolyResult<Seq> {
        let ffps: &FormalPowerSeries = self.ffps();
        let k: &Basic = &ffps.xk.variable;
        let inv: Basic = ffps.zero_coeff()?;
        let inv_seq: SeqFormula = formula_from(
            &pow(&inv, &neg(&add(&[k.clone(), int(1)])?)?)?,
            k,
            &int(1),
            &Basic::oo(),
        )?;
        ffps.sign_seq()?
            .times(&Seq::Formula(ffps.fact_seq()?))?
            .times(&Seq::Formula(inv_seq))
    }

    /// `first + sum_i w**i/i! sum_j aux[j] B_{i,j}(1! inner[1], 2! inner[2],
    /// ...)` (`_bell_terms`).
    fn bell_terms(&self, first: Basic, aux: &[Basic], inner: &[Basic]) -> R {
        let w: Basic = self.ffps().local_variable()?;
        let mut terms: Vec<Basic> = vec![first];
        let values: Vec<Basic> = times_factorials(inner)?.into_iter().skip(1).collect();
        for i in 1..aux.len() {
            crate::timeout::check()?;
            let mut memo: std::collections::HashMap<(usize, usize), Basic> = std::collections::HashMap::new();
            let mut parts: Vec<Basic> = Vec::new();
            for j in 1..=i {
                let bell: Basic = bell_incomplete_poly(i, j, &values[..i - j + 1], &mut memo)?;
                parts.push(mul(&[aux[j].clone(), bell])?);
            }
            let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&int(i as i64))?;
            terms.push(mul(&[div(&add(&parts)?, &factorial)?, pow(&w, &int(i as i64))?])?);
        }
        add(&terms)
    }
}

impl FormalPowerSeries {
    /// The product with another series (`product`).
    pub fn product(&self, other: &FormalPowerSeries) -> PolyResult<FiniteFps> {
        self.check_compatible(other)?;
        Ok(FiniteFps::Product(self.clone(), other.clone()))
    }

    /// The composition `f(g(x))` with the series of `g`, whose constant term
    /// is the point of `f` (`compose`).
    pub fn compose(&self, other: &FormalPowerSeries) -> PolyResult<FiniteFps> {
        self.check_compatible(other)?;
        if other.coefficients(1)?.first() != Some(&self.x0) {
            // (the coefficients are those at x0, which g has to tend to)
            return Err(PolyError::Value(
                "The formal power series of the inner function should not have any constant coefficient term."
                    .to_string(),
            ));
        }
        Ok(FiniteFps::Compose(self.clone(), other.clone()))
    }

    /// The series of `1/f` (`inverse`).
    pub fn inverse(&self) -> PolyResult<FiniteFps> {
        if is_true(&self.eval_term(&Basic::zero())?, Predicate::zero) {
            return Err(PolyError::Value(
                "Constant coefficient should exist for an inverse of a formal power series to exist.".to_string(),
            ));
        }
        Ok(FiniteFps::Inverse(self.clone()))
    }
}

/// The formal power series of `f` in `x` about `x0`: a series with an
/// explicit formula of the coefficients (see [`compute_fps`]), `f` itself
/// when none is found (`fps`); `x` the only free symbol of `f` when not
/// given.
#[allow(clippy::too_many_arguments)]
pub fn fps(
    f: &Basic,
    x: Option<&Basic>,
    x0: &Basic,
    dir: i64,
    hyper: bool,
    order: usize,
    rational: bool,
    full: bool,
) -> PolyResult<Fps> {
    let _evaluating = crate::core::parameters::evaluating();
    let x: Basic = match x {
        Some(x) => x.clone(),
        None => {
            let free: Vec<Basic> = f.free_symbols().into_iter().collect();
            match free.len() {
                0 => return Ok(Fps::Expr(f.clone())),
                1 => free[0].clone(),
                _ => {
                    return Err(PolyError::NotImplemented(
                        "multivariate formal power series".to_string(),
                    ))
                }
            }
        }
    };
    let Some((ak, xk, ind)) = compute_fps(f, &x, x0, dir, hyper, order, rational, full)? else {
        return Ok(Fps::Expr(f.clone()));
    };
    Ok(Fps::Series(FormalPowerSeries {
        function: f.clone(),
        x,
        x0: x0.clone(),
        direction: int(dir),
        ak,
        xk,
        ind,
    }))
}
