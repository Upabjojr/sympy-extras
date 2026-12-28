//! Port of `sympy_extras/solvers/series_ode.py`: series solutions of
//! ordinary differential equations at a point (a number, a parameter, `oo`
//! or `-oo`), truncated with an order term.
//!
//! With the local variable `t = x - x0` (`t = 1/x` at `oo`, `t = -1/x` at
//! `-oo`) a linear equation takes the form `sum_j t**j P_j(theta) y = g(t)`,
//! `theta = t d/dt`; `P_0` is the indicial polynomial and its roots are the
//! exponents. A solution `t**rho sum_k sum_l c_{k,l} t**k log(t)**l/l!` is
//! substituted: `theta` acts on `t**s log(t)**l/l!` as `s + N`, `N` the shift `l
//! -> l - 1`, and the recurrence is
//! `P_0(rho + k + N) c_k = g_k - sum_{j >= 1} P_j(rho + k - j + N) c_{k - j}`.
//! Where `rho + k` is an exponent of multiplicity `mu` the components `l < mu`
//! are the new constants. The exponents are grouped in classes modulo the
//! integers, each computed from its least element: Frobenius' method with all
//! its cases at once, and the Taylor series at an ordinary point. A two-term
//! recurrence is summed as a hypergeometric function
//! ([`SeriesSolution::closed_form`], checked numerically).
//!
//! A nonlinear equation is solved for its highest derivative and the Taylor
//! coefficients come from the total derivatives; at a singular point the power
//! series solutions are found by undetermined coefficients. The truncation, the
//! constants, the cases of the parameters and the references (Frobenius, Ince,
//! Bender and Orszag, Poole, van der Hoeven) are those of the docstring of the
//! Python module.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{factors_of, is_integer_class, terms_of};
use crate::error::{value_error, PolyError, PolyResult};
use crate::numbers::{numer, Int, Rat};
use crate::solvers::dsolve::linear_coefficients;
use crate::solvers::kovacic::{coefficients as poly_coefficients, failure, replaced, roots as native_roots};
use crate::special_values::Point;

type R = PolyResult<Basic>;

/// The most isolated values of the parameters which get cases of their own
/// (each pole of the computed coefficients is one) (`_MAX_POINTS`).
const MAX_POINTS: usize = 12;

/// The kind of a point of a linear equation (`Ordinary` for the Taylor series
/// of a nonlinear one, `Singular` for its power series at a singular point)
/// (`PointKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointKind {
    Ordinary,
    RegularSingular,
    IrregularSingular,
    Singular,
}

impl PointKind {
    /// The name of the Python literal.
    pub fn name(self) -> &'static str {
        match self {
            PointKind::Ordinary => "ordinary",
            PointKind::RegularSingular => "regular singular",
            PointKind::IrregularSingular => "irregular singular",
            PointKind::Singular => "singular",
        }
    }
}

/// The initial values `{y(x0): v0, y'(x0): v1, ...}`, the derivatives written
/// `Subs(Derivative(y(x), x), x, x0)` (`InitialValues`).
pub type InitialValues = [(Basic, Basic)];

/// A vector of coefficients: the particular part first, then one entry for
/// each constant of the class (`_Vec`).
type Vector = Vec<Basic>;
/// A vector for each power `l` of the logarithm (the coefficient of `t**s
/// log(t)**l / l!`) (`_LogVec`).
type LogVector = Vec<Vector>;
/// A polynomial in theta, dense, lowest degree first (`_Dense`).
type Dense = Vec<Basic>;
/// A term `coefficient * t**exponent * log(t)**power`: `(exponent, power,
/// coefficient)` (`_Term`).
type Term = (Basic, usize, Basic);
/// The exponents with their multiplicities, in the order they were found.
type Roots = Vec<(Basic, usize)>;

// ---------------------------------------------------------------------------
// helpers

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn size(n: usize) -> Basic {
    Basic::int(n as i64)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn minus(e: &Basic) -> R {
    mul(&[int(-1), e.clone()])
}
/// `add(a, mul(-1, b))`.
fn less(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), minus(b)?])
}
/// `Pow(b, e).doit()`.
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::function::doit(&Basic::new(Head::Pow, vec![b.clone(), e.clone()]))
}
fn inverse(e: &Basic) -> R {
    pow(e, &int(-1))
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn sum(terms: &[Basic]) -> R {
    if terms.is_empty() {
        Ok(Basic::zero())
    } else {
        add(terms)
    }
}
fn is_expr(e: &Basic) -> bool {
    crate::core::expr::is_expr(e)
}
fn is_rational(e: &Basic) -> bool {
    matches!(e.head(), Head::Rational { .. })
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
/// The value of an `Integer` which fits.
fn integer_of(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) && !matches!(e.head(), Head::Rational { value, .. } if value.is_int()) {
        return None;
    }
    i64::try_from(&numer(e.as_rational()?)).ok()
}
fn factorial(n: usize) -> Int {
    (1..=n as i64).fold(Int::ONE, |f, i| f * Int::from(i))
}
fn factorial_expr(n: usize) -> Basic {
    Basic::integer(factorial(n))
}
fn inverse_factorial(n: usize) -> Basic {
    Basic::from_rational(Rat::from(1) / Rat::from(factorial(n)))
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn attempt<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout(), f)
}
/// The value, or `otherwise()` where Python catches `_FAILURES`.
fn unless_failure<T>(value: PolyResult<T>, otherwise: impl FnOnce() -> PolyResult<T>) -> PolyResult<T> {
    match value {
        Err(e) if failure(&e) => otherwise(),
        other => other,
    }
}
/// The value, `None` where Python catches a `ValueError`.
fn value_errors_as_none<T>(value: PolyResult<T>) -> PolyResult<Option<T>> {
    match value {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}
fn symbols_of(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect()
}
// WAVE17: owned by distributions (`dsolve::constants` is private: this copy goes
// when it is `pub(crate)`)
/// `n` constants `C1, C2, ...` not in `taken` (`dsolve._constants`).
fn new_constants(taken: &BTreeSet<Basic>, n: usize) -> Vec<Basic> {
    let names: BTreeSet<String> = taken.iter().map(|s| s.to_string()).collect();
    (1..)
        .map(|k| format!("C{}", k))
        .filter(|name| !names.contains(name))
        .take(n)
        .map(|name| crate::core::symbol::Symbol::new(&name, &[]).0)
        .collect()
}
fn has_derivative(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Derivative))
}

/// A normal form of a coefficient: rational functions of the parameters
/// cancelled, algebraic numbers expanded with rational denominators
/// (`_tidy`).
fn tidy(e: &Basic) -> R {
    if is_rational(e) {
        return Ok(e.clone());
    }
    if e.free_symbols().is_empty() {
        let simplified = (|| expand(&crate::simplify::radsimp::radsimp(&expand(e)?, true, 4)?))();
        return unless_failure(simplified, || expand(e));
    }
    unless_failure(crate::polys::polytools::cancel(e, &[]), || expand(e))
}

/// (`_quotient`).
fn quotient(a: &Basic, b: &Basic) -> R {
    tidy(&mul(&[a.clone(), inverse(b)?])?)
}

/// (`_undefined`).
fn undefined(e: &Basic) -> bool {
    [
        Basic::nan(),
        Basic::zoo(),
        Basic::atom(Head::Infinity),
        Basic::atom(Head::NegativeInfinity),
    ]
    .iter()
    .any(|v| e.has(v))
}

// ---------------------------------------------------------------------------
// polynomials in theta

/// The coefficients of `theta (theta - 1) ... (theta - i + 1)` (`_falling`).
fn falling(i: usize) -> Dense {
    let mut p: Vec<Int> = vec![Int::ONE];
    for j in 0..i {
        // p * (theta - j)
        let mut q: Vec<Int> = vec![Int::ZERO; p.len() + 1];
        for (d, c) in p.iter().enumerate() {
            q[d + 1] += c;
            q[d] -= Int::from(j) * c;
        }
        p = q;
    }
    p.into_iter().map(Basic::integer).collect()
}

/// (`_dense_expr`).
fn dense_expr(p: &[Basic], theta: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (d, c) in p.iter().enumerate() {
        if !is_zero(c) {
            terms.push(mul(&[c.clone(), crate::core::power::pow(theta, &size(d))?])?);
        }
    }
    sum(&terms)
}

/// (`_trimmed`).
fn trimmed(p: &[Basic]) -> &[Basic] {
    let length: usize = p.iter().rposition(|c| !is_zero(c)).map_or(0, |k| k + 1);
    &p[..length]
}

/// The coefficients of `p(s + u)` in `u`: `p^(i)(s)/i!` (`_taylor_shift`).
fn taylor_shift(p: &[Basic], s: &Basic) -> PolyResult<Dense> {
    let n: usize = p.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut powers: Vec<Basic> = vec![Basic::one()];
    for k in 0..n {
        powers.push(tidy(&mul(&[powers[k].clone(), s.clone()])?)?);
    }
    let mut result: Dense = Vec::new();
    for i in 0..n {
        let mut terms: Vec<Basic> = Vec::new();
        for d in i..n {
            if !is_zero(&p[d]) {
                terms.push(mul(&[
                    Basic::integer(binomial(d, i)),
                    p[d].clone(),
                    powers[d - i].clone(),
                ])?);
            }
        }
        result.push(tidy(&sum(&terms)?)?);
    }
    Ok(result)
}

/// (`_binomial`).
fn binomial(n: usize, k: usize) -> Int {
    factorial(n) / (factorial(k) * factorial(n - k))
}

// ---------------------------------------------------------------------------
// the local variable

/// The local variable `t` at the point: `x = x0 + t`, `x = 1/t` at `oo`, `x =
/// -1/t` at `-oo` (`_Chart`).
#[derive(Clone, Debug)]
struct Chart {
    x: Basic,
    x0: Basic,
    t: Basic,
    side: i64,
}

impl Chart {
    fn new(x: &Basic, x0: &Basic) -> Chart {
        Chart {
            x: x.clone(),
            x0: x0.clone(),
            t: dummy("t"),
            side: match x0.head() {
                Head::Infinity => 1,
                Head::NegativeInfinity => -1,
                _ => 0,
            },
        }
    }

    fn x_of_t(&self) -> R {
        if self.side == 0 {
            return add(&[self.x0.clone(), self.t.clone()]);
        }
        mul(&[int(self.side), inverse(&self.t)?])
    }

    fn t_of_x(&self) -> R {
        if self.side == 0 {
            return less(&self.x, &self.x0);
        }
        mul(&[int(self.side), inverse(&self.x)?])
    }

    /// `log(t)` in `x`.
    fn log_t(&self) -> R {
        if self.side == 0 {
            return log(&self.t_of_x()?);
        }
        minus(&log(&mul(&[int(self.side), self.x.clone()])?)?)
    }

    /// `t**e` in `x`.
    fn power(&self, e: &Basic) -> R {
        if self.side == 0 {
            return pow(&self.t_of_x()?, e);
        }
        pow(&mul(&[int(self.side), self.x.clone()])?, &minus(e)?)
    }

    /// `O(t**N log(t)**logs)` in `x`.
    fn order(&self, n: &Basic, logs: usize) -> R {
        let mut base: Basic = self.power(n)?;
        if logs > 0 {
            let argument: Basic = if self.side != 0 { self.x.clone() } else { self.t_of_x()? };
            base = mul(&[base, pow(&log(&argument)?, &size(logs))?])?;
        }
        Ok(crate::core::order::node(&base, &[(self.x.clone(), self.x0.clone())]))
    }

    /// `y, y', ..., y^(r)` in `u(t)` and its derivatives.
    fn derivatives(&self, u: &Basic, r: usize) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = vec![u.clone()];
        for k in 0..r {
            let mut d: Basic = diff(&found[k], &self.t, 1)?;
            if self.side != 0 {
                d = mul(&[int(-self.side), pow(&self.t, &int(2))?, d])?;
            }
            found.push(expand(&d)?);
        }
        Ok(found)
    }
}

/// (`_variable`).
fn variable(f: &Basic) -> PolyResult<Basic> {
    match f.args() {
        [x] if x.is_symbol() => Ok(x.clone()),
        _ => Err(value_error(format!("{} is not a function of one symbol", f))),
    }
}

/// (`_as_zero`).
fn as_zero(equation: &Basic) -> R {
    if matches!(equation.head(), Head::Relational(RelOp::Eq)) {
        let (lhs, rhs) = (&equation.args()[0], &equation.args()[1]);
        if is_expr(lhs) && is_expr(rhs) {
            return less(lhs, rhs);
        }
        return Err(PolyError::Type(format!(
            "{} is not an equation of expressions",
            equation
        )));
    }
    if !is_expr(equation) {
        return Err(PolyError::Type(format!("{} is not an equation", equation)));
    }
    Ok(equation.clone())
}

/// The order of differentiation in `x` of a `Derivative` node.
fn count_in(d: &Basic, x: &Basic) -> PolyResult<usize> {
    let mut total: usize = 0;
    for pair in &d.args()[1..] {
        if pair.args()[0] == *x {
            total += integer_of(&pair.args()[1])
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| PolyError::Type(format!("the order of {} is not a number", d)))?;
        }
    }
    Ok(total)
}

/// (`_order_of`).
fn order_of(e: &Basic, f: &Basic, x: &Basic) -> PolyResult<usize> {
    let mut n: usize = 0;
    for d in e.preorder() {
        if matches!(d.head(), Head::Derivative) && d.args()[0] == *f {
            n = n.max(count_in(&d, x)?);
        }
    }
    Ok(n)
}

/// The equation in the local variable, for the function `u(t)` (`_in_t`).
fn in_t(e: &Basic, f: &Basic, chart: &Chart, r: usize) -> PolyResult<(Basic, Basic)> {
    let u: Basic =
        std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("u", None, &[])).apply(vec![chart.t.clone()])?;
    let derivatives: Vec<Basic> = chart.derivatives(&u, r)?;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for i in (1..=r).rev() {
        rule.push((diff(f, &chart.x, i as u64)?, derivatives[i].clone()));
    }
    rule.push((f.clone(), u.clone()));
    let moved: Basic = replaced(e, &rule)?;
    let moved: Basic = replaced(&moved, &[(chart.x.clone(), chart.x_of_t()?)])?;
    if moved.has(&chart.x) {
        return Err(value_error(format!(
            "{} is not an ordinary differential equation in {}",
            e, f
        )));
    }
    Ok((moved, u))
}

// ---------------------------------------------------------------------------
// series of the coefficients

/// The terms of an expanded sum of `c t**e log(t)**l`, `None` for another
/// shape (`_terms`).
fn log_power_terms(e: &Basic, t: &Basic) -> PolyResult<Option<Vec<Term>>> {
    let is_log = |f: &Basic| f.is_function(Function::Log) && f.args()[0] == *t;
    let mut found: Vec<Term> = Vec::new();
    for term in terms_of(&expand(e)?) {
        if is_zero(&term) {
            continue;
        }
        let (coefficient, rest) = crate::core::expr::as_independent(&term, t, false)?;
        let mut exponent: Basic = Basic::zero();
        let mut logs: usize = 0;
        for factor in factors_of(&rest) {
            if factor == Basic::one() {
                continue;
            }
            if factor == *t {
                exponent = add(&[exponent, Basic::one()])?;
            } else if factor.is_pow() && factor.args()[0] == *t && !factor.args()[1].has(t) {
                exponent = add(&[exponent, factor.args()[1].clone()])?;
            } else if is_log(&factor) {
                logs += 1;
            } else if let Some(l) = Some(&factor)
                .filter(|f| f.is_pow() && is_log(&f.args()[0]))
                .and_then(|f| integer_of(&f.args()[1]))
                .and_then(|l| usize::try_from(l).ok())
                .filter(|l| *l > 0)
            {
                logs += l;
            } else {
                return Ok(None);
            }
        }
        found.push((exponent, logs, coefficient));
    }
    Ok(Some(found))
}

/// The terms of the series of `e` at `t = 0` below `t**order` (all of them for
/// a polynomial in `t`, `log(t)` and powers of `t`), `None` when it is not of
/// that form (`_series_terms`).
fn series_terms(e: &Basic, t: &Basic, order: i64) -> PolyResult<Option<Vec<Term>>> {
    if let Some(exact) = log_power_terms(e, t)? {
        return Ok(Some(exact));
    }
    let zero: Basic = Basic::zero();
    match attempt(|| crate::core::series::series(e, Some(t), &zero, order, "+", None, &zero))? {
        None => Ok(None),
        Some(found) => log_power_terms(&crate::core::order::remove_o(&found)?, t),
    }
}

/// The Laurent coefficients of `e` below `t**order`, `None` when the series
/// has other powers or logarithms (`_laurent`).
fn laurent(e: &Basic, t: &Basic, order: i64) -> PolyResult<Option<BTreeMap<i64, Basic>>> {
    let Some(found) = series_terms(e, t, order)? else {
        return Ok(None);
    };
    let mut result: BTreeMap<i64, Basic> = BTreeMap::new();
    for (exponent, logs, c) in found {
        let Some(k) = integer_of(&exponent).filter(|_| logs == 0) else {
            return Ok(None);
        };
        if k < order {
            let slot: &mut Basic = result.entry(k).or_insert_with(Basic::zero);
            *slot = add(&[slot.clone(), c])?;
        }
    }
    let mut tidied: BTreeMap<i64, Basic> = BTreeMap::new();
    for (k, c) in result {
        let c: Basic = tidy(&c)?;
        if !is_zero(&c) {
            tidied.insert(k, c);
        }
    }
    Ok(Some(tidied))
}

/// (`_polynomial`).
fn polynomial(e: &Basic, t: &Basic) -> PolyResult<Option<BTreeMap<i64, Basic>>> {
    value_errors_as_none(poly_coefficients(e, t))
}

// ---------------------------------------------------------------------------
// the operator sum_j t**j P_j(theta)

/// `sum_j t**j P_j(theta) y = g(t)`: the `P_j` (all of them when `exact`, the
/// first `polys.len()` otherwise), the forcing `g` and the order `r`
/// (`_ThetaForm`).
#[derive(Clone, Debug)]
struct ThetaForm {
    polys: Vec<Dense>,
    exact: bool,
    forcing: Basic,
    r: usize,
}

impl ThetaForm {
    fn p(&self, j: usize) -> &[Basic] {
        self.polys.get(j).map_or(&[], |p| p.as_slice())
    }

    /// The kind of the point (the valuations of the coefficients of `D**i` in
    /// `sum_j t**j P_j(theta)`).
    fn kind(&self) -> PolyResult<PointKind> {
        let r: usize = self.r;
        if trimmed(self.p(0)).len() < r + 1 {
            return Ok(PointKind::IrregularSingular);
        }
        // P_j = sum_i pi_{j,i} theta^(i falling): the coefficient of D**i is sum_j pi_{j,i} t**(i + j)
        let mut valuations: BTreeMap<usize, usize> = BTreeMap::new();
        for j in 0..self.polys.len().min(r + 1) {
            for (i, c) in in_falling_basis(self.p(j))?.iter().enumerate() {
                if !is_zero(c) {
                    valuations.entry(i).or_insert(i + j);
                }
            }
        }
        let top: usize = valuations.get(&r).copied().unwrap_or(r);
        Ok(if valuations.values().all(|v| *v >= top) {
            PointKind::Ordinary
        } else {
            PointKind::RegularSingular
        })
    }
}

/// The coefficients of `p` in the basis `theta^(i falling)`
/// (`_in_falling_basis`).
fn in_falling_basis(p: &[Basic]) -> PolyResult<Dense> {
    let mut q: Dense = trimmed(p).to_vec();
    let mut result: Dense = vec![Basic::zero(); q.len()];
    while !q.is_empty() {
        let d: usize = q.len() - 1;
        let c: Basic = q[d].clone();
        result[d] = c.clone();
        let mut next: Dense = Vec::new();
        for (a, f) in q.iter().zip(falling(d)) {
            next.push(tidy(&add(&[a.clone(), mul(&[int(-1), c.clone(), f])?])?)?);
        }
        q = trimmed(&next).to_vec();
        if q.len() > d {
            return Err(value_error("no reduction".to_string()));
        }
    }
    Ok(result)
}

/// `max(i - min(p))` over the expansions which are not zero.
fn shift_of(expansions: &[BTreeMap<i64, Basic>]) -> PolyResult<i64> {
    expansions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.keys().next().map(|low| i as i64 - low))
        .max()
        .ok_or_else(|| value_error("max() arg is an empty sequence".to_string()))
}

/// The polynomials `P_j`, `j < count`, of the operator `sum_i p_i(t) D**i`
/// multiplied by `t**shift`.
fn theta_polynomials(expansions: &[BTreeMap<i64, Basic>], shift: i64, count: i64) -> PolyResult<Vec<Dense>> {
    let mut polys: Vec<Dense> = Vec::new();
    for j in 0..count {
        let mut dense: Dense = Vec::new();
        for (i, p) in expansions.iter().enumerate() {
            if let Some(c) = p.get(&(j - shift + i as i64)).filter(|c| !is_zero(c)) {
                let scaled: Dense = falling(i)
                    .into_iter()
                    .map(|f| mul(&[c.clone(), f]))
                    .collect::<PolyResult<_>>()?;
                dense = added(&dense, &scaled)?;
            }
        }
        polys.push(dense.iter().map(tidy).collect::<PolyResult<_>>()?);
    }
    Ok(polys)
}

/// The operator of rational coefficients, cleared of denominators
/// (`_exact_theta_form`).
fn exact_theta_form(a: &[Basic], b: &Basic, t: &Basic) -> PolyResult<Option<ThetaForm>> {
    let r: usize = a.len() - 1;
    let mut denominators: Vec<Basic> = Vec::new();
    for c in a {
        if !is_zero(c) {
            let (num, den) = crate::core::expr::as_numer_denom(&tidy(c)?)?;
            if polynomial(&num, t)?.is_none() || polynomial(&den, t)?.is_none() {
                return Ok(None);
            }
            denominators.push(den);
        }
    }
    let multiple: Basic = match crate::solvers::linear_ode::lcm(&denominators) {
        Ok(m) => m,
        Err(e) if failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut polynomials: Vec<BTreeMap<i64, Basic>> = Vec::new();
    for c in a {
        match polynomial(&tidy(&mul(&[c.clone(), multiple.clone()])?)?, t)? {
            Some(p) => polynomials.push(p),
            None => return Ok(None),
        }
    }
    // w_i = p_i t**(-i): the exponents i - v_i
    let shift: i64 = shift_of(&polynomials)?;
    let top: i64 = polynomials
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.keys().next_back().map(|high| high - i as i64))
        .max()
        .unwrap_or(0)
        + shift;
    let polys: Vec<Dense> = theta_polynomials(&polynomials, shift, top + 1)?;
    let forcing: Basic = if is_zero(b) {
        Basic::zero()
    } else {
        tidy(&mul(&[b.clone(), multiple, pow(t, &int(shift))?])?)?
    };
    Ok(Some(ThetaForm {
        polys,
        exact: true,
        forcing,
        r,
    }))
}

/// (`_added`).
fn added(p: &[Basic], q: &[Basic]) -> PolyResult<Dense> {
    let at = |v: &[Basic], i: usize| v.get(i).cloned().unwrap_or_else(Basic::zero);
    (0..p.len().max(q.len())).map(|i| add(&[at(p, i), at(q, i)])).collect()
}

/// The first `terms` of the operator of analytic coefficients `a_i/a_n`
/// expanded in series (`None` when one has no Laurent series at the point)
/// (`_series_theta_form`).
fn series_theta_form(a: &[Basic], b: &Basic, t: &Basic, terms: usize) -> PolyResult<Option<ThetaForm>> {
    let r: usize = a.len() - 1;
    let order: i64 = (terms + r + 2) as i64;
    let mut expansions: Vec<BTreeMap<i64, Basic>> = Vec::new();
    for c in a {
        if is_zero(c) {
            expansions.push(BTreeMap::new());
            continue;
        }
        match laurent(&tidy(&mul(&[c.clone(), inverse(&a[r])?])?)?, t, order)? {
            Some(found) => expansions.push(found),
            None => return Ok(None),
        }
    }
    let shift: i64 = shift_of(&expansions)?;
    if shift > order {
        return Ok(None);
    }
    // the P_j known from the expansions: j - shift + i < order for every i
    let known: i64 = order + shift - r as i64;
    let polys: Vec<Dense> = theta_polynomials(&expansions, shift, known.max(1))?;
    let forcing: Basic = if is_zero(b) {
        Basic::zero()
    } else {
        tidy(&mul(&[b.clone(), inverse(&a[r])?, pow(t, &int(shift))?])?)?
    };
    Ok(Some(ThetaForm {
        polys,
        exact: false,
        forcing,
        r,
    }))
}

// ---------------------------------------------------------------------------
// the exponents and their classes

/// `a - b` when it is an integer, `None` when it is not (or not for generic
/// values of the parameters); `ValueError` when a numerical difference is too
/// close to an integer to be decided (`_integer_difference`).
fn integer_difference(a: &Basic, b: &Basic) -> PolyResult<Option<i64>> {
    let d: Basic = expand(&less(a, b)?)?;
    if let Some(k) = integer_of(&d) {
        return Ok(Some(k));
    }
    if !d.free_symbols().is_empty() {
        return Ok(None);
    }
    let d: Basic = tidy(&d)?;
    if let Some(k) = integer_of(&d) {
        return Ok(Some(k));
    }
    if is_rational(&d) {
        return Ok(None);
    }
    let undecided = || value_error(format!("the difference {} of two exponents is not decided", d));
    let Some((re, im)) = crate::numeric::reliable_complex(&d, 30, &[]) else {
        return Err(undecided());
    };
    let k: f64 = re.round();
    if im.abs() > 1e-20 || (re - k).abs() > 1e-20 {
        return Ok(None);
    }
    if crate::numeric::proved_zero(&add(&[d.clone(), int(-(k as i64))])?) {
        return Ok(Some(k as i64));
    }
    Err(undecided())
}

/// A class of exponents modulo the integers: the least one `base`, the
/// offsets of the exponents with their multiplicities, the forcing terms of
/// the class (offset -> coefficient of `t**s log(t)**l/l!` for each `l`) and
/// the number of terms computed (`_Class`).
#[derive(Clone, Debug)]
struct Class {
    base: Basic,
    roots: BTreeMap<i64, usize>,
    forcing: BTreeMap<i64, BTreeMap<usize, Basic>>,
    length: usize,
}

impl Class {
    fn new(base: &Basic) -> Class {
        Class {
            base: base.clone(),
            roots: BTreeMap::new(),
            forcing: BTreeMap::new(),
            length: 0,
        }
    }

    /// Move the base `by` (a negative integer) down.
    fn rebase(&mut self, by: i64) -> PolyResult<()> {
        self.base = tidy(&add(&[self.base.clone(), int(by)])?)?;
        self.roots = std::mem::take(&mut self.roots)
            .into_iter()
            .map(|(k, m)| (k - by, m))
            .collect();
        self.forcing = std::mem::take(&mut self.forcing)
            .into_iter()
            .map(|(k, v)| (k - by, v))
            .collect();
        Ok(())
    }

    /// The offset of `e` in the class (rebasing it when `e` is below the
    /// base), `None` when `e` is in another class.
    fn offset(&mut self, e: &Basic) -> PolyResult<Option<i64>> {
        let d: Option<i64> = integer_difference(e, &self.base)?;
        if let Some(by) = d.filter(|d| *d < 0) {
            self.rebase(by)?;
            return Ok(Some(0));
        }
        Ok(d)
    }

    fn multiplicity(&self) -> usize {
        self.roots.values().sum()
    }

    fn last_root(&self) -> i64 {
        self.roots.keys().next_back().copied().unwrap_or(-1)
    }

    /// The forcing term `coefficient t**(base + k) log(t)**logs` added
    /// (`t**s log(t)**l = l! * (t**s log(t)**l / l!)`).
    fn force(&mut self, k: i64, logs: usize, coefficient: &Basic) -> PolyResult<()> {
        let slot: &mut Basic = self
            .forcing
            .entry(k)
            .or_default()
            .entry(logs)
            .or_insert_with(Basic::zero);
        *slot = add(&[slot.clone(), mul(&[factorial_expr(logs), coefficient.clone()])?])?;
        Ok(())
    }
}

/// The class of `e` among the classes with its offset there, a new one when
/// there is none.
fn class_of(classes: &mut Vec<Class>, e: &Basic) -> PolyResult<(usize, i64)> {
    for (index, c) in classes.iter_mut().enumerate() {
        if let Some(k) = c.offset(e)? {
            return Ok((index, k));
        }
    }
    classes.push(Class::new(e));
    Ok((classes.len() - 1, 0))
}

/// (`_classes`).
fn classes_of(roots: &Roots, forcing: &[Term]) -> PolyResult<Vec<Class>> {
    let mut classes: Vec<Class> = Vec::new();
    for (rho, m) in roots {
        let (index, k) = class_of(&mut classes, rho)?;
        *classes[index].roots.entry(k).or_insert(0) += m;
    }
    for (exponent, logs, coefficient) in forcing {
        let (index, k) = class_of(&mut classes, exponent)?;
        classes[index].force(k, *logs, coefficient)?;
    }
    Ok(classes)
}

/// The value of a real number, `None` for a complex one or an expression with
/// parameters (`_real_number`).
fn real_number(e: &Basic) -> Option<f64> {
    if let Head::Rational { value, .. } = e.head() {
        return Some(crate::core::evalf::real_rat(value, 64).to_f64().value());
    }
    if !e.free_symbols().is_empty() || crate::core::expr::is(e, crate::core::assumptions::Predicate::real) != Some(true)
    {
        return None;
    }
    crate::numeric::reliable_complex(e, 20, &[])
        .filter(|(_, im)| *im == 0.0)
        .map(|(re, _)| re)
}

// ---------------------------------------------------------------------------
// Frobenius' recurrence

/// `(sum_i q_i N**i) c`, `(N c)_l = c_(l + 1)` (`_apply`).
fn apply(q: &[Basic], c: &LogVector) -> PolyResult<LogVector> {
    let width: usize = c[0].len();
    let mut result: LogVector = Vec::new();
    for l in 0..c.len() {
        let mut vector: Vector = Vec::new();
        for m in 0..width {
            let mut terms: Vec<Basic> = Vec::new();
            for (a, row) in q.iter().zip(&c[l..]) {
                if !is_zero(a) && !is_zero(&row[m]) {
                    terms.push(mul(&[a.clone(), row[m].clone()])?);
                }
            }
            vector.push(sum(&terms)?);
        }
        result.push(vector);
    }
    Ok(result)
}

/// The coefficients `c_k` of the class, `k < cls.length`, as vectors over the
/// particular part and the constants of the class, and the constants:
/// `(offset, power of the logarithm)` for each (`_class_coefficients`).
fn class_coefficients(op: &ThetaForm, cls: &Class, logs: usize) -> PolyResult<(Vec<LogVector>, Vec<(i64, usize)>)> {
    let too_many = || value_error("too many logarithms".to_string());
    let constants: Vec<(i64, usize)> = cls
        .roots
        .iter()
        .flat_map(|(k, mu)| (0..*mu).map(move |l| (*k, l)))
        .collect();
    let width: usize = 1 + constants.len();
    let rows: usize = logs + 1;
    let zero_vector: Vector = vec![Basic::zero(); width];
    let mut coefficients: Vec<LogVector> = Vec::new();
    for k in 0..cls.length {
        crate::timeout::check()?;
        let mut right: LogVector = vec![zero_vector.clone(); rows];
        if let Some(forcing) = cls.forcing.get(&(k as i64)) {
            for (l, value) in forcing {
                if *l >= rows {
                    return Err(too_many());
                }
                right[*l][0] = tidy(value)?;
            }
        }
        for j in 1..=k {
            if !op.exact && j >= op.polys.len() {
                return Err(value_error("the operator is not known to that order".to_string()));
            }
            let p: &[Basic] = op.p(j);
            if p.is_empty() {
                continue;
            }
            let at: Basic = tidy(&add(&[cls.base.clone(), size(k - j)])?)?;
            let shifted: LogVector = apply(&taylor_shift(p, &at)?, &coefficients[k - j])?;
            for (row, other) in right.iter_mut().zip(&shifted) {
                for (a, b) in row.iter_mut().zip(other) {
                    *a = less(a, b)?;
                }
            }
        }
        for a in right.iter_mut().flatten() {
            *a = tidy(a)?;
        }
        let q: Dense = taylor_shift(op.p(0), &tidy(&add(&[cls.base.clone(), size(k)])?)?)?;
        let mu: usize = cls.roots.get(&(k as i64)).copied().unwrap_or(0);
        let mut c: LogVector = vec![zero_vector.clone(); rows];
        // (mu = 0: every component is determined)
        for row in &right[rows - mu..] {
            if row.iter().any(|e| !is_zero(e)) {
                return Err(too_many());
            }
        }
        for l in (0..rows - mu).rev() {
            for m in 0..width {
                let mut terms: Vec<Basic> = vec![right[l][m].clone()];
                for (i, a) in q.iter().enumerate().skip(mu + 1) {
                    if l + i < rows {
                        terms.push(mul(&[int(-1), a.clone(), c[l + i][m].clone()])?);
                    }
                }
                c[l + mu][m] = quotient(&sum(&terms)?, &q[mu])?;
            }
        }
        for (l, row) in c.iter_mut().enumerate().take(mu) {
            let index: usize = constants
                .iter()
                .position(|v| *v == (k as i64, l))
                .expect("a constant of the class");
            row[1 + index] = Basic::one();
        }
        coefficients.push(c);
    }
    Ok((coefficients, constants))
}

// ---------------------------------------------------------------------------
// the recurrence of the coefficients

/// The recurrence `sum_j coefficients[j] a(s - j) = g(s)` of the coefficients
/// `a(s)` of `t**s` in the series solutions (`t = x - x0`, `1/x` at `oo`,
/// `-1/x` at `-oo`), with `coefficients[j] = P_j(s - j)` a polynomial in `s`;
/// `g(s)` is the coefficient of `t**s` in the right-hand side `forcing` of the
/// equation in the form `sum_j t**j P_j(theta) y = g(t)` (zero for a
/// homogeneous equation). The series of an exponent `rho` starts at `a(rho)`;
/// the coefficients of the logarithms satisfy the recurrences of the
/// derivatives in `s` (`CoefficientRecurrence`).
#[derive(Clone, Debug)]
pub struct CoefficientRecurrence {
    pub s: Basic,
    pub coefficients: Vec<Basic>,
    pub forcing: Basic,
    pub t: Basic,
}

impl CoefficientRecurrence {
    /// The largest shift `m`.
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// Whether only `a(s)` and `a(s - m)` occur (`m` the order): their ratio
    /// is a rational function of `s`.
    pub fn is_hypergeometric(&self) -> bool {
        self.order() >= 1 && self.coefficients[1..self.order()].iter().all(is_zero)
    }

    /// `a(s)/a(s - m)` for a hypergeometric recurrence, `None` otherwise.
    pub fn ratio(&self) -> PolyResult<Option<Basic>> {
        if !self.is_hypergeometric() {
            return Ok(None);
        }
        let last: Basic = self.coefficients[self.order()].clone();
        Ok(Some(tidy(&mul(&[int(-1), last, inverse(&self.coefficients[0])?])?)?))
    }

    /// `CoefficientRecurrence(s*(s - 1)*a(s) + a(s - 2) = 0)` (`__repr__`).
    pub fn repr(&self) -> PolyResult<String> {
        let applied = |name: &str, at: Basic| {
            std::sync::Arc::new(crate::core::basic::UndefinedFunction::new(name, None, &[])).apply(vec![at])
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (j, c) in self.coefficients.iter().enumerate() {
            if !is_zero(c) {
                let factored: Basic = crate::polys::polytools::factor(c, &[], false, true)?;
                let shifted: Basic = add(&[self.s.clone(), int(-(j as i64))])?;
                terms.push(mul(&[factored, applied("a", shifted)?])?);
            }
        }
        let rhs: Basic = if is_zero(&self.forcing) {
            Basic::zero()
        } else {
            applied("g", self.s.clone())?
        };
        Ok(format!("CoefficientRecurrence({} = {})", sum(&terms)?, rhs))
    }
}

// ---------------------------------------------------------------------------
// the result

/// The summation of a series solution, run when it is asked for.
type Summer = Rc<dyn Fn() -> PolyResult<Option<Basic>>>;

/// A solution of an ODE as a series at a point (`SeriesSolution`): the unknown
/// `function`; the `point`; its `kind`; the `series` with its order term (a
/// `Piecewise` of such when isolated values of the parameters have cases of
/// their own); `truncated`, the series without its order terms; the
/// `constants` which are left free; the `basis` series of a linear homogeneous
/// equation and the `particular` series, without the order term; the
/// `exponents` with their multiplicities; the `recurrence` of the coefficients
/// (polynomial coefficients only); `complete`: whether the series has as many
/// constants as the order.
#[derive(Clone)]
pub struct SeriesSolution {
    pub function: Basic,
    pub point: Basic,
    pub kind: PointKind,
    pub series: Basic,
    pub truncated: Basic,
    pub constants: Vec<Basic>,
    pub basis: Vec<Basic>,
    pub particular: Basic,
    pub exponents: Roots,
    pub recurrence: Option<CoefficientRecurrence>,
    pub complete: bool,
    summer: Option<Summer>,
    closed_cache: RefCell<Option<Option<Basic>>>,
}

impl SeriesSolution {
    /// The general solution summed, when every series sums (two-term
    /// recurrences: hypergeometric functions; terminating series), checked
    /// numerically; `None` otherwise (computed when it is first asked for).
    pub fn closed_form(&self) -> PolyResult<Option<Basic>> {
        if let Some(known) = self.closed_cache.borrow().as_ref() {
            return Ok(known.clone());
        }
        let found: Option<Basic> = match &self.summer {
            Some(summer) => summer()?,
            None => None,
        };
        *self.closed_cache.borrow_mut() = Some(found.clone());
        Ok(found)
    }

    /// `Eq(y(x), series)`.
    pub fn equation(&self) -> Basic {
        Basic::new(
            Head::Relational(RelOp::Eq),
            vec![self.function.clone(), self.series.clone()],
        )
    }

    /// `SeriesSolution(Eq(y(x), series))` (`__repr__`).
    pub fn repr(&self) -> String {
        format!("SeriesSolution({})", self.equation())
    }
}

// ---------------------------------------------------------------------------
// the public functions

/// The kind of the point `x0` for a linear equation; `ValueError` for a
/// nonlinear equation or coefficients with no Laurent series there
/// (`classify_point`).
pub fn classify_point(equation: &Basic, f: &Basic, x0: &Basic) -> PolyResult<PointKind> {
    let e: Basic = as_zero(equation)?;
    let x: Basic = variable(f)?;
    let r: usize = order_of(&e, f, &x)?;
    if r == 0 {
        return Err(value_error(format!(
            "{} is no differential equation in {}",
            equation, f
        )));
    }
    let chart: Chart = Chart::new(&x, x0);
    let (moved, u) = in_t(&e, f, &chart, r)?;
    let Some((a, b)) = linear_coefficients(&moved, &u)? else {
        return Err(value_error(format!("{} is not linear in {}", equation, f)));
    };
    let op: Option<ThetaForm> = match exact_theta_form(&a, &b, &chart.t)? {
        Some(op) => Some(op),
        None => series_theta_form(&a, &b, &chart.t, r + 1)?,
    };
    match op {
        Some(op) => op.kind(),
        None => Err(value_error(format!(
            "the coefficients of {} have no Laurent series at {}",
            equation, x0
        ))),
    }
}

/// Series solutions of an ordinary differential equation at `x0`: for a linear
/// equation the general solution at an ordinary, regular singular or irregular
/// singular point (Taylor and Frobenius series, with logarithms), for a
/// nonlinear one the Taylor series at an ordinary point, one for each branch
/// of the highest derivative, and its power series solutions at a singular
/// point. The series have the terms below `(x - x0)**n` (relative to the least
/// exponent); none when no series is found (`series_solution`).
///
/// `x0` `None` is the point of the initial values when they are given, else
/// `0`; `ics` are the initial values at an ordinary point, or at a singular
/// point where the solutions are power series (`ValueError` otherwise, and when
/// a value contradicts the equation); with `special_values` (Python's default)
/// the isolated values of the parameters at which the series is undefined or no
/// longer general get cases of their own. Python's default of `n` is 6.
pub fn series_solution(
    equation: &Basic,
    f: &Basic,
    x0: Option<&Basic>,
    n: i64,
    ics: &InitialValues,
    special_values: bool,
) -> PolyResult<Vec<SeriesSolution>> {
    let n: usize = match usize::try_from(n) {
        Ok(n) if n >= 1 => n,
        _ => return Err(value_error("the order n must be a positive integer".to_string())),
    };
    let e: Basic = as_zero(equation)?;
    let x: Basic = variable(f)?;
    let r: usize = order_of(&e, f, &x)?;
    if r == 0 {
        return Err(value_error(format!(
            "{} is no differential equation in {}",
            equation, f
        )));
    }
    let (point, values) = initial_values(ics, f, &x, r)?;
    let x0: Basic = match x0 {
        None => point.unwrap_or_else(Basic::zero),
        Some(x0) => {
            if let Some(point) = point {
                if !is_zero(&tidy(&less(&point, x0)?)?) {
                    return Err(value_error(format!(
                        "the initial values are given at {}, not at {}",
                        point, x0
                    )));
                }
            }
            x0.clone()
        }
    };
    if !values.is_empty() && (x0.has(&Basic::atom(Head::Infinity)) || x0.has(&Basic::atom(Head::NegativeInfinity))) {
        return Err(value_error(
            "initial values are taken at a finite ordinary point".to_string(),
        ));
    }
    let mut taken: BTreeSet<Basic> = symbols_of(&e);
    taken.extend(symbols_of(&x0));
    for v in values.values() {
        taken.extend(symbols_of(v));
    }
    let chart: Chart = Chart::new(&x, &x0);
    let (moved, u) = in_t(&e, f, &chart, r)?;
    let mut found: Vec<SeriesSolution> = Vec::new();
    if let Some((a, b)) = linear_coefficients(&moved, &u)? {
        found.extend(linear_series(&e, &a, &b, f, &chart, n, &taken)?);
    }
    if found.is_empty() {
        found = taylor_series(&moved, &u, f, &chart, r, n, &taken)?;
    }
    if !values.is_empty() {
        return found.iter().map(|s| with_initial_values(s, &values, n)).collect();
    }
    if special_values && found.first().is_some_and(|s| !s.basis.is_empty()) {
        return found.into_iter().map(|s| with_cases(s, &e, f, &x0, n)).collect();
    }
    Ok(found)
}

/// The point of the initial values and `{i: y^(i)(x0)}` (`_initial_values`).
fn initial_values(
    ics: &InitialValues,
    f: &Basic,
    x: &Basic,
    r: usize,
) -> PolyResult<(Option<Basic>, BTreeMap<usize, Basic>)> {
    let mut point: Option<Basic> = None;
    let mut values: BTreeMap<usize, Basic> = BTreeMap::new();
    for (key, value) in ics {
        let refused = || value_error(format!("{} is no initial value of {}", key, f));
        let same_function: bool = match (key.head(), f.head()) {
            (Head::Undefined(a), Head::Undefined(b)) => a == b,
            _ => false,
        };
        let (i, at) = if matches!(key.head(), Head::Subs) && key.args()[1].args() == std::slice::from_ref(x) {
            let inner: &Basic = &key.args()[0];
            if !matches!(inner.head(), Head::Derivative) || inner.args()[0] != *f {
                return Err(refused());
            }
            (count_in(inner, x)?, key.args()[2].args()[0].clone())
        } else if same_function && key.args().len() == 1 {
            (0, key.args()[0].clone())
        } else {
            return Err(refused());
        };
        if !is_expr(&at) {
            return Err(refused());
        }
        if i >= r {
            return Err(value_error(format!(
                "the initial value {} is of a derivative of order {} or more",
                key, r
            )));
        }
        if let Some(point) = &point {
            if !is_zero(&tidy(&less(point, &at)?)?) {
                return Err(value_error(
                    "the initial values are given at several points".to_string(),
                ));
            }
        }
        point = Some(at);
        values.insert(i, value.clone());
    }
    Ok((point, values))
}

/// The constants `C_(i+1) = y^(i)(x0)/i!` of the given values substituted; at
/// a singular point where the solution is a power series (a nonlinear
/// equation), the coefficient of `t**i` is set to `y^(i)(x0)/i!`: a constant
/// takes the value, a coefficient which the equation fixes must agree with it
/// (`_with_initial_values`).
fn with_initial_values(s: &SeriesSolution, values: &BTreeMap<usize, Basic>, n: usize) -> PolyResult<SeriesSolution> {
    let wanted = |i: usize, v: &Basic| tidy(&mul(&[v.clone(), inverse_factorial(i)])?);
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    if s.kind == PointKind::Ordinary {
        for (i, v) in values {
            rule.push((s.constants[*i].clone(), wanted(*i, v)?));
        }
    } else {
        let chart: Chart = Chart::new(&variable(&s.function)?, &s.point);
        let moved: Basic = replaced(&s.truncated, &[(chart.x.clone(), chart.x_of_t()?)])?;
        let coefficients = laurent(&moved, &chart.t, n as i64)?
            .filter(|found| found.keys().all(|k| *k >= 0) && values.keys().all(|i| *i < n));
        let Some(coefficients) = coefficients else {
            return Err(value_error(format!(
                "initial values are taken at an ordinary point or where the solutions are power series, {} is {}",
                s.point,
                s.kind.name()
            )));
        };
        for (i, v) in values {
            let c: Basic = coefficients.get(&(*i as i64)).cloned().unwrap_or_else(Basic::zero);
            let value: Basic = wanted(*i, v)?;
            if s.constants.contains(&c) {
                match rule.iter_mut().find(|(known, _)| *known == c) {
                    Some((_, present)) => *present = value,
                    None => rule.push((c, value)),
                }
                continue;
            }
            let free: BTreeSet<Basic> = c.free_symbols();
            if s.constants.iter().any(|k| free.contains(k)) || !is_zero(&tidy(&less(&c, &value)?)?) {
                return Err(value_error(format!(
                    "the initial value of the derivative of order {} is {} at the singular point {}",
                    i, c, s.point
                )));
            }
        }
    }
    let left: Vec<Basic> = s
        .constants
        .iter()
        .filter(|c| !rule.iter().any(|(known, _)| known == *c))
        .cloned()
        .collect();
    let (whole, substituted) = (s.clone(), rule.clone());
    let summer: Summer = Rc::new(move || match whole.closed_form()? {
        Some(closed) => Ok(Some(replaced(&closed, &substituted)?)),
        None => Ok(None),
    });
    Ok(SeriesSolution {
        series: replaced(&s.series, &rule)?,
        truncated: replaced(&s.truncated, &rule)?,
        constants: left,
        summer: Some(summer),
        closed_cache: RefCell::new(None),
        ..s.clone()
    })
}

// ---------------------------------------------------------------------------
// linear equations

/// (`_linear_series`).
fn linear_series(
    equation: &Basic,
    a: &[Basic],
    b: &Basic,
    f: &Basic,
    chart: &Chart,
    n: usize,
    taken: &BTreeSet<Basic>,
) -> PolyResult<Option<SeriesSolution>> {
    let t: &Basic = &chart.t;
    let r: usize = a.len() - 1;
    let first: Option<ThetaForm> = match exact_theta_form(a, b, t)? {
        Some(op) => Some(op),
        None => series_theta_form(a, b, t, n + r)?,
    };
    let Some(mut op) = first else {
        return Ok(None);
    };
    let p0: Dense = trimmed(op.p(0)).to_vec();
    if p0.is_empty() {
        return Ok(None);
    }
    let kind: PointKind = op.kind()?;
    let theta: Basic = dummy("theta");
    let roots: Roots = if kind == PointKind::Ordinary {
        (0..r).map(|i| (size(i), 1)).collect()
    } else {
        found_roots(&dense_expr(&p0, &theta)?, &theta)?
    };
    let complete: bool = roots.iter().map(|(_, m)| m).sum::<usize>() == r;
    // the classes of the exponents and of the forcing terms (the lowest
    // forcing terms first, all of them once the lengths are known)
    let nonzero = |found: Vec<Term>| -> Vec<Term> { found.into_iter().filter(|(_, _, c)| !is_zero(c)).collect() };
    let mut forcing_terms: Vec<Term> = Vec::new();
    if !is_zero(&op.forcing) {
        match series_terms(&op.forcing, t, (n + r + 2) as i64)? {
            Some(found) => forcing_terms = nonzero(found),
            None => return Ok(None),
        }
    }
    let Some(mut classes) = value_errors_as_none(classes_of(&roots, &forcing_terms))? else {
        return Ok(None);
    };
    if classes.is_empty() {
        return Ok(None);
    }
    let (absolute, truncation) = lengths(&mut classes, n)?;
    if !op.exact {
        let needed: usize = classes.iter().map(|c| c.length).max().unwrap_or(0);
        if needed > op.polys.len() {
            match series_theta_form(a, b, t, needed + r)? {
                Some(longer) if needed <= longer.polys.len() => op = longer,
                _ => return Ok(None),
            }
        }
    }
    if !forcing_terms.is_empty() {
        let top: i64 = classes.iter().map(class_top).max().unwrap_or(0) + 2;
        let Some(found) = series_terms(&op.forcing, t, top)? else {
            return Ok(None);
        };
        if value_errors_as_none(refill_forcing(&mut classes, &nonzero(found)))?.is_none() {
            return Ok(None);
        }
    }
    // the coefficients
    let mut computed: Vec<Computed> = Vec::new();
    for cls in classes {
        // (the highest power of the logarithm in the forcing, -1 for none)
        let forced: usize = cls
            .forcing
            .values()
            .filter_map(|v| v.keys().next_back())
            .max()
            .map_or(0, |l| l + 1);
        let logs: usize = cls.multiplicity() + forced + 1;
        let Some((coefficients, constants)) = value_errors_as_none(class_coefficients(&op, &cls, logs))? else {
            return Ok(None);
        };
        computed.push(Computed {
            cls,
            coefficients,
            constants,
            symbols: Vec::new(),
        });
    }
    let symbols: Vec<Basic> = new_constants(taken, computed.iter().map(|c| c.constants.len()).sum());
    // the series
    let mut basis: Vec<Basic> = Vec::new();
    let mut used: Vec<Basic> = Vec::new();
    let mut particular_parts: Vec<Basic> = Vec::new();
    let mut pieces: Vec<Basic> = Vec::new();
    let mut logs: usize = 0;
    for c in computed.iter_mut() {
        c.symbols = symbols[used.len()..used.len() + c.constants.len()].to_vec();
        used.extend(c.symbols.iter().cloned());
        let class_logs: usize = top_log(&c.coefficients);
        logs = logs.max(class_logs);
        let columns: Vec<Column> = (0..c.constants.len() + 1)
            .map(|m| column_of(&c.coefficients, m))
            .collect::<PolyResult<_>>()?;
        for column in &columns[1..] {
            basis.push(display(&c.cls.base, column, chart)?);
        }
        if !columns[0].is_empty() {
            particular_parts.push(display(&c.cls.base, &columns[0], chart)?);
        }
        if !absolute {
            let mut inner: Vec<Basic> = Vec::new();
            for (constant, column) in c.symbols.iter().zip(&columns[1..]) {
                inner.push(mul(&[constant.clone(), relative(column, chart)?])?);
            }
            if !columns[0].is_empty() {
                inner.push(relative(&columns[0], chart)?);
            }
            let truncated: Basic = add(&[sum(&inner)?, chart.order(&size(c.cls.length), class_logs)?])?;
            pieces.push(mul(&[chart.power(&c.cls.base)?, truncated])?);
        }
    }
    let particular: Basic = sum(&particular_parts)?;
    let mut general: Vec<Basic> = Vec::new();
    for (constant, e) in used.iter().zip(&basis) {
        general.push(mul(&[constant.clone(), e.clone()])?);
    }
    let truncated: Basic = add(&[sum(&general)?, particular.clone()])?;
    let series: Basic = if absolute {
        add(&[truncated.clone(), chart.order(&truncation, logs)?])?
    } else {
        sum(&pieces)?
    };
    let mut exponents: Roots = roots.clone();
    exponents.sort_by(|(a, _), (b, _)| compare_exponents(a, b));
    let recurrence: Option<CoefficientRecurrence> = if op.exact {
        Some(recurrence_of(&op, chart)?)
    } else {
        None
    };
    let summer: Option<Summer> = if op.exact && logs == 0 && kind != PointKind::IrregularSingular {
        let (equation, chart, f) = (equation.clone(), chart.clone(), f.clone());
        Some(Rc::new(move || {
            closed_form(&equation, &op, &computed, &roots, &chart, &f)
        }))
    } else {
        None
    };
    Ok(Some(SeriesSolution {
        function: f.clone(),
        point: chart.x0.clone(),
        kind,
        series,
        truncated,
        constants: used,
        basis,
        particular,
        exponents,
        recurrence,
        complete: complete && kind != PointKind::IrregularSingular,
        summer,
        closed_cache: RefCell::new(None),
    }))
}

/// The coefficients of a class of exponents, its constants (offset, power of
/// the logarithm) and their symbols (`_Computed`).
#[derive(Clone, Debug)]
struct Computed {
    cls: Class,
    coefficients: Vec<LogVector>,
    constants: Vec<(i64, usize)>,
    symbols: Vec<Basic>,
}

/// The order of the exponents: the real numbers by their value, then the
/// others, by their texts (`_sort_key`).
fn compare_exponents(a: &Basic, b: &Basic) -> std::cmp::Ordering {
    let key = |e: &Basic| {
        let value: Option<f64> = real_number(e);
        (u8::from(value.is_none()), value.unwrap_or(0.0), e.to_string())
    };
    let (ka, kb) = (key(a), key(b));
    ka.0.cmp(&kb.0)
        .then(ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
        .then(ka.2.cmp(&kb.2))
}

/// (`_found_roots`).
fn found_roots(p: &Basic, theta: &Basic) -> PolyResult<Roots> {
    let found: Roots = unless_failure(native_roots(p, theta), || Ok(Vec::new()))?;
    let mut result: Roots = Vec::new();
    for (root, m) in found {
        let value: Basic = tidy(&root)?;
        match result.iter_mut().find(|(known, _)| *known == value) {
            Some((_, count)) => *count += m,
            None => result.push((value, m)),
        }
    }
    Ok(result)
}

/// An integer above the real part of the last exponent computed
/// (`_class_top`).
fn class_top(cls: &Class) -> i64 {
    // (truncated towards zero, as Python's int)
    real_number(&cls.base).map_or(0, |v| v as i64) + cls.length as i64 + 1
}

/// (`_refill_forcing`).
fn refill_forcing(classes: &mut [Class], forcing: &[Term]) -> PolyResult<()> {
    for c in classes.iter_mut() {
        c.forcing.clear();
    }
    for (exponent, logs, coefficient) in forcing {
        let mut seen: bool = false;
        for c in classes.iter_mut() {
            if let Some(d) = integer_difference(exponent, &c.base)? {
                if d < 0 {
                    return Err(value_error("a forcing term below the class".to_string()));
                }
                if d < c.length as i64 {
                    c.force(d, *logs, coefficient)?;
                }
                seen = true;
                break;
            }
        }
        if !seen {
            return Err(value_error("a forcing term of a class not seen".to_string()));
        }
    }
    Ok(())
}

/// The number of terms of each class; whether the truncation is absolute
/// (real exponents) and its order `N` (`_lengths`).
fn lengths(classes: &mut [Class], n: usize) -> PolyResult<(bool, Basic)> {
    let reals: Vec<f64> = classes.iter().filter_map(|c| real_number(&c.base)).collect();
    if reals.len() == classes.len() {
        let mut least: usize = 0;
        for (i, v) in reals.iter().enumerate() {
            if *v < reals[least] {
                least = i;
            }
        }
        let mut order: Basic = tidy(&add(&[classes[least].base.clone(), size(n)])?)?;
        let mut bound: f64 = reals[least] + n as f64;
        for (c, v) in classes.iter().zip(&reals) {
            let last: i64 = c.last_root() + 1;
            if v + last as f64 > bound {
                bound = v + last as f64;
                order = tidy(&add(&[c.base.clone(), int(last)])?)?;
            }
        }
        for (c, v) in classes.iter_mut().zip(&reals) {
            let span: f64 = bound - v;
            let mut k: i64 = span as i64;
            if (k as f64) < span - 1e-9 {
                k += 1;
            }
            c.length = usize::try_from(k).unwrap_or(0);
        }
        return Ok((true, order));
    }
    for c in classes.iter_mut() {
        c.length = n.max(usize::try_from(c.last_root() + 1).unwrap_or(0));
    }
    Ok((false, size(n)))
}

/// (`_top_log`).
fn top_log(coefficients: &[LogVector]) -> usize {
    coefficients
        .iter()
        .filter_map(|c| c.iter().rposition(|vector| vector.iter().any(|e| !is_zero(e))))
        .max()
        .unwrap_or(0)
}

/// A series of a class: for each power `l` of `log(t)`, the coefficients of
/// `t**k log(t)**l` (the power `t**base` of the class left out) (`_Column`).
type Column = BTreeMap<usize, BTreeMap<usize, Basic>>;

/// (`_column`).
fn column_of(coefficients: &[LogVector], m: usize) -> PolyResult<Column> {
    let mut column: Column = BTreeMap::new();
    for (k, c) in coefficients.iter().enumerate() {
        for (l, vector) in c.iter().enumerate() {
            if !is_zero(&vector[m]) {
                let value: Basic = factored(&tidy(&mul(&[vector[m].clone(), inverse_factorial(l)])?)?)?;
                column.entry(l).or_default().insert(k, value);
            }
        }
    }
    Ok(column)
}

/// A coefficient with parameters with its numerator and denominator factored,
/// for display (`_factored`).
fn factored(c: &Basic) -> R {
    if c.free_symbols().is_empty() {
        return Ok(c.clone());
    }
    unless_failure(crate::polys::polytools::factor(c, &[], false, true), || Ok(c.clone()))
}

/// (`_polynomial_part`).
fn polynomial_part(part: &BTreeMap<usize, Basic>, chart: &Chart, shift: i64) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in part {
        terms.push(mul(&[c.clone(), chart.power(&int(*k as i64 - shift))?])?);
    }
    sum(&terms)
}

/// The terms of the column collected by the powers of the logarithm.
fn collected(column: &Column, chart: &Chart, shift: i64) -> R {
    let log_t: Basic = chart.log_t()?;
    let mut terms: Vec<Basic> = Vec::new();
    for (l, part) in column {
        let polynomial: Basic = polynomial_part(part, chart, shift)?;
        terms.push(if *l > 0 {
            mul(&[polynomial, pow(&log_t, &size(*l))?])?
        } else {
            polynomial
        });
    }
    sum(&terms)
}

/// `t**base` times the column in `x`: the powers expanded when `base` is an
/// integer, the least power taken out otherwise, the terms collected by the
/// powers of the logarithm (`_display`).
fn display(base: &Basic, column: &Column, chart: &Chart) -> R {
    let Some(low) = column.values().filter_map(|part| part.keys().next()).min() else {
        return Ok(Basic::zero());
    };
    if let Some(base) = integer_of(base) {
        return collected(column, chart, -base);
    }
    let lead: Basic = tidy(&add(&[base.clone(), size(*low)])?)?;
    mul(&[chart.power(&lead)?, collected(column, chart, *low as i64)?])
}

/// The column in `x` without the power of the base of the class
/// (`_relative`).
fn relative(column: &Column, chart: &Chart) -> R {
    collected(column, chart, 0)
}

/// (`_recurrence`).
fn recurrence_of(op: &ThetaForm, chart: &Chart) -> PolyResult<CoefficientRecurrence> {
    let s: Basic = crate::core::symbol::Symbol::new("s", &[]).0;
    let mut coefficients: Vec<Basic> = Vec::new();
    for j in 0..op.polys.len() {
        let shifted: Dense = taylor_shift(op.p(j), &int(-(j as i64)))?;
        coefficients.push(tidy(&dense_expr(&shifted, &s)?)?);
    }
    while coefficients.len() > 1 && coefficients.last().is_some_and(is_zero) {
        coefficients.pop();
    }
    Ok(CoefficientRecurrence {
        s,
        coefficients,
        forcing: op.forcing.clone(),
        t: chart.t_of_x()?,
    })
}

// ---------------------------------------------------------------------------
// closed forms

/// The general solution summed: each series terminating, or hypergeometric
/// for a two-term recurrence; `None` otherwise or when the sum is not checked
/// (`_closed_form`).
fn closed_form(
    equation: &Basic,
    op: &ThetaForm,
    computed: &[Computed],
    roots: &Roots,
    chart: &Chart,
    f: &Basic,
) -> PolyResult<Option<Basic>> {
    let mut m: usize = op.polys.len() - 1;
    while m > 0 && trimmed(op.p(m)).is_empty() {
        m -= 1;
    }
    if m < 1 {
        return Ok(None);
    }
    let two_terms: bool = (1..m).all(|j| trimmed(op.p(j)).is_empty());
    let mut forcing_terms: Vec<Term> = Vec::new();
    if !is_zero(&op.forcing) {
        match log_power_terms(&op.forcing, &chart.t)? {
            Some(found) => forcing_terms = found,
            None => return Ok(None),
        }
    }
    let mut parts: Vec<Basic> = Vec::new();
    let mut summed: Vec<(Basic, Basic)> = Vec::new();
    for c in computed {
        let cls: &Class = &c.cls;
        let mut start: i64 = cls.last_root();
        for (exponent, _, _) in &forcing_terms {
            if let Some(d) = integer_difference(exponent, &cls.base)? {
                start = start.max(d);
            }
        }
        for column in 0..c.constants.len() + 1 {
            let values: Column = column_of(&c.coefficients, column)?;
            if values.is_empty() {
                continue;
            }
            let total: Basic = if terminates(&c.coefficients, column, start, m) {
                display(&cls.base, &values, chart)?
            } else if column == 0 || !two_terms {
                return Ok(None);
            } else {
                let rho: Basic = tidy(&add(&[cls.base.clone(), int(c.constants[column - 1].0)])?)?;
                match hypergeometric(op, m, &rho, roots, chart, &mut summed)? {
                    Some(found) => found,
                    None => return Ok(None),
                }
            };
            parts.push(if column == 0 {
                total
            } else {
                mul(&[c.symbols[column - 1].clone(), total])?
            });
        }
    }
    let closed: Basic = sum(&parts)?;
    Ok(if checked(&closed, equation, f, &summed)? {
        Some(closed)
    } else {
        None
    })
}

/// Whether the series of a column terminates within the terms computed: `m`
/// zero coefficients in a row after the last exponent of the class and the
/// last forcing term (`start`), and none nonzero after them
/// (`_terminates`).
fn terminates(coefficients: &[LogVector], column: usize, start: i64, m: usize) -> bool {
    let zero: Vec<bool> = coefficients
        .iter()
        .map(|c| c.iter().all(|vector| is_zero(&vector[column])))
        .collect();
    let first: usize = usize::try_from(start + 1).unwrap_or(0);
    for k0 in first..(zero.len() + 1).saturating_sub(m) {
        if zero[k0..k0 + m].iter().all(|z| *z) {
            return zero[k0..].iter().all(|z| *z);
        }
    }
    false
}

/// `t**rho pFq(a; b; z t**m)`, the series of the exponent `rho` of a two-term
/// recurrence (`None` when an exponent is further on the lattice of `rho`, or
/// the roots of `P_m` are not all found) (`_hypergeometric`).
fn hypergeometric(
    op: &ThetaForm,
    m: usize,
    rho: &Basic,
    roots: &Roots,
    chart: &Chart,
    summed: &mut Vec<(Basic, Basic)>,
) -> PolyResult<Option<Basic>> {
    let theta: Basic = dummy("theta");
    let (pm, p0) = (trimmed(op.p(m)), trimmed(op.p(0)));
    let alphas: Roots = if pm.len() > 1 {
        found_roots(&dense_expr(pm, &theta)?, &theta)?
    } else {
        Vec::new()
    };
    let total = |found: &Roots| found.iter().map(|(_, k)| k).sum::<usize>();
    if total(&alphas) != pm.len() - 1 || total(roots) != p0.len() - 1 {
        return Ok(None);
    }
    let step: Basic = Basic::from_rational(Rat::from(1) / Rat::from(m as i64));
    let mut numerator: Vec<Basic> = Vec::new();
    for (alpha, k) in &alphas {
        let a: Basic = tidy(&mul(&[less(rho, alpha)?, step.clone()])?)?;
        numerator.extend(std::iter::repeat(a).take(*k));
    }
    let mut denominator: Vec<Basic> = Vec::new();
    let mut removed: bool = false;
    for (beta, k) in roots {
        let mut count: usize = *k;
        if !removed && is_zero(&tidy(&less(beta, rho)?)?) {
            count -= 1;
            removed = true;
        }
        let b: Basic = tidy(&add(&[Basic::one(), mul(&[less(rho, beta)?, step.clone()])?])?)?;
        if count > 0 && integer_of(&b).is_some_and(|b| b <= 0) {
            return Ok(None);
        }
        denominator.extend(std::iter::repeat(b).take(count));
    }
    if !removed {
        return Ok(None);
    }
    // a parameter in both lists cancels
    let mut kept: Vec<Basic> = Vec::new();
    for p in numerator {
        match denominator.iter().position(|q| *q == p) {
            Some(index) => {
                denominator.remove(index);
            }
            None => kept.push(p),
        }
    }
    let z: Basic = tidy(&mul(&[
        int(-1),
        pm[pm.len() - 1].clone(),
        inverse(&p0[p0.len() - 1])?,
        pow(&size(m), &int(pm.len() as i64 - p0.len() as i64))?,
    ])?)?;
    let argument: Basic = mul(&[z, chart.power(&size(m))?])?;
    let term: Basic = crate::functions::special::hyper::hyper(&kept, &denominator, &argument)?;
    let expanded: Basic = expanded_hyper(&term)?;
    summed.push((term, expanded.clone()));
    Ok(Some(mul(&[chart.power(rho)?, expanded])?))
}

/// `hyperexpand` of a hypergeometric function, kept as it is when the
/// expansion has polar numbers or takes too long (`_expanded_hyper`).
fn expanded_hyper(term: &Basic) -> R {
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    let limit: Option<f64> = timeout().map(|t| t / 4.0);
    let found: Option<Basic> =
        crate::timeout::attempt_within(limit, || hyperexpand(term, false, Rewrite::Default, None))?;
    let Some(found) = found else {
        return Ok(term.clone());
    };
    let found: Basic = crate::functions::elementary::polar::unpolarify(&found, false)?;
    let refused = |n: &Basic| n.is_function(Function::ExpPolar) || matches!(n.head(), Head::Hyper);
    Ok(if found.preorder().iter().any(refused) {
        term.clone()
    } else {
        found
    })
}

/// Whether the sum solves the equation and each hypergeometric function has
/// the value of its expansion, both negligible at sample points (with values
/// of the constants and the parameters; the numerical checks of the settings):
/// the sum is a theorem once the parameters are right, the check guards the
/// expansions. Without numerical checks the sum is not checked (`_checked`).
fn checked(closed: &Basic, equation: &Basic, f: &Basic, summed: &[(Basic, Basic)]) -> PolyResult<bool> {
    use crate::solvers::ode_cases::vanishes_numerically;
    if !crate::settings::settings().numerical_checks {
        return Ok(true);
    }
    let x: Basic = variable(f)?;
    let verdict = || -> PolyResult<bool> {
        for (term, expanded) in summed {
            if term != expanded && !vanishes_numerically(&less(term, expanded)?, &x)? {
                return Ok(false);
            }
        }
        let residual: Basic = crate::core::function::doit(&crate::core::subs::subs(equation, f, closed)?)?;
        Ok(!has_derivative(&residual) && vanishes_numerically(&residual, &x)?)
    };
    Ok(attempt(verdict)? == Some(true))
}

// ---------------------------------------------------------------------------
// the cases of the parameters

/// (`_without_orders`).
fn without_orders(e: &Basic) -> R {
    let rule: Vec<(Basic, Basic)> = e
        .preorder()
        .into_iter()
        .filter(|n| matches!(n.head(), Head::Order))
        .map(|o| (o, Basic::zero()))
        .collect();
    if rule.is_empty() {
        Ok(e.clone())
    } else {
        replaced(e, &rule)
    }
}

/// The isolated values of the parameters at which the series is undefined or
/// no longer general, with cases of their own (`_with_cases`).
fn with_cases(s: SeriesSolution, equation: &Basic, f: &Basic, x0: &Basic, n: usize) -> PolyResult<SeriesSolution> {
    let x: Basic = variable(f)?;
    let mut free: BTreeSet<Basic> = symbols_of(equation);
    free.extend(symbols_of(x0));
    free.remove(&x);
    if free.is_empty() {
        return Ok(s);
    }
    let mut parameters: Vec<Basic> = free.into_iter().collect();
    parameters.sort_by_cached_key(|p| p.to_string());
    let mut differences: Vec<Basic> = Vec::new();
    for (i, (first, _)) in s.exponents.iter().enumerate() {
        for (second, _) in &s.exponents[i + 1..] {
            let d: Basic = tidy(&less(first, second)?)?;
            if !d.free_symbols().is_empty() {
                differences.push(d);
            }
        }
    }
    let degenerate = |_: &Basic| -> PolyResult<Vec<Basic>> { Ok(differences.clone()) };
    let compute = |point: &Point, _: &[Basic]| -> PolyResult<Option<Basic>> {
        let solutions: Vec<SeriesSolution> = series_solution(
            &replaced(equation, point)?,
            f,
            Some(&replaced(x0, point)?),
            n as i64,
            &[],
            true,
        )?;
        Ok(match solutions.as_slice() {
            [one] if one.constants.len() == s.constants.len() => Some(one.series.clone()),
            _ => None,
        })
    };
    let order: usize = order_of(equation, f, &x)?;
    // (the callback cannot raise: an error there is raised after the call)
    let raised: RefCell<Option<PolyError>> = RefCell::new(None);
    let defined = |point: &Point| -> bool {
        let verdict = replaced(equation, point).and_then(|at| Ok(!undefined(&at) && order_of(&at, f, &x)? == order));
        verdict.unwrap_or_else(|e| {
            raised.borrow_mut().get_or_insert(e);
            false
        })
    };
    let cased: Option<Basic> = attempt(|| {
        let value: Basic = crate::special_values::with_special_values_up_to(
            &s.truncated,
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
            MAX_POINTS,
        )?;
        match raised.borrow_mut().take() {
            Some(e) => Err(e),
            None => Ok(value),
        }
    })?;
    let Some(cased) = cased.filter(|c| matches!(c.head(), Head::Piecewise)) else {
        return Ok(s);
    };
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for pair in cased.args() {
        let (value, condition) = (&pair.args()[0], &pair.args()[1]);
        if !is_expr(value) || !crate::core::logic::is_boolean(condition) {
            return Ok(s);
        }
        let value: &Basic = if *value == s.truncated { &s.series } else { value };
        branches.push((value.clone(), condition.clone()));
    }
    let series: Basic = crate::functions::elementary::piecewise::piecewise(&branches)?;
    Ok(SeriesSolution {
        truncated: without_orders(&series)?,
        series,
        closed_cache: RefCell::new(None),
        ..s
    })
}

// ---------------------------------------------------------------------------
// nonlinear equations: Taylor series by the equation

/// (`_taylor_series`).
fn taylor_series(
    e: &Basic,
    u: &Basic,
    f: &Basic,
    chart: &Chart,
    r: usize,
    n: usize,
    taken: &BTreeSet<Basic>,
) -> PolyResult<Vec<SeriesSolution>> {
    let t: &Basic = &chart.t;
    let jets: Vec<Basic> = (0..=r).map(|i| dummy(&format!("u{}", i))).collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for i in (1..=r).rev() {
        rule.push((diff(u, t, i as u64)?, jets[i].clone()));
    }
    rule.push((u.clone(), jets[0].clone()));
    let flat: Basic = replaced(e, &rule)?;
    if flat.has(u) || has_derivative(&flat) {
        return Ok(Vec::new());
    }
    let branches: Vec<Basic> = highest(&flat, &jets[r])?;
    if branches.is_empty() {
        return Ok(Vec::new());
    }
    let constants: Vec<Basic> = new_constants(taken, r);
    let mut found: Vec<SeriesSolution> = Vec::new();
    for right in &branches {
        let (terms, used, kind) = match taylor_terms(right, t, &jets, &constants, n.max(r))? {
            Some(terms) => (terms, constants.clone(), PointKind::Ordinary),
            // a singular point: the power series solutions, if any, by
            // undetermined coefficients
            None => match undetermined_terms(&less(&jets[r], right)?, t, &jets, &constants, n)? {
                Some((terms, used)) => (terms, used, PointKind::Singular),
                None => continue,
            },
        };
        let mut parts: Vec<Basic> = Vec::new();
        for (k, c) in terms.iter().enumerate() {
            parts.push(mul(&[c.clone(), chart.power(&size(k))?])?);
        }
        let series: Basic = add(&[sum(&parts)?, chart.order(&size(terms.len()), 0)?])?;
        found.push(SeriesSolution {
            function: f.clone(),
            point: chart.x0.clone(),
            kind,
            truncated: without_orders(&series)?,
            series,
            complete: used.len() == r,
            constants: used,
            basis: Vec::new(),
            particular: Basic::zero(),
            exponents: Vec::new(),
            recurrence: None,
            summer: None,
            closed_cache: RefCell::new(None),
        });
    }
    Ok(found)
}

/// The coefficients of a power series and the constants used in them.
type Undetermined = (Vec<Basic>, Vec<Basic>);

/// The power series solutions `sum c_k t**k` of `E(t, u, ..., u^(r)) = 0` at a
/// singular point, below `t**n`, the coefficients found one by one: with `s`
/// the shift of the linearised equation (the least `v(dE/du^(i)) - i` at `u =
/// c_0` is `-s`), the coefficient of `t**(k - s)` in `E(P + c t**k)`, `P` the
/// terms found, is `a + I(k) c` with `I` the indicial polynomial of the
/// linearised equation: `c_k = -a/I(k)`, or a new constant when both vanish
/// (the leading coefficient `c_0` when `E(c_0)` vanishes to that order for
/// every `c_0`); `None` when `a` does not vanish with `I(k)` (a logarithm, no
/// power series) or the shapes are not met (`_undetermined_terms`).
fn undetermined_terms(
    e: &Basic,
    t: &Basic,
    jets: &[Basic],
    constants: &[Basic],
    n: usize,
) -> PolyResult<Option<Undetermined>> {
    let r: usize = jets.len() - 1;
    let c: Basic = dummy("c");
    let mut at: Vec<(Basic, Basic)> = vec![(jets[0].clone(), c.clone())];
    at.extend(jets[1..].iter().map(|jet| (jet.clone(), Basic::zero())));
    let mut shifts: Vec<i64> = Vec::new();
    for (i, jet) in jets.iter().enumerate() {
        let derivative: Basic = replaced(&diff(e, jet, 1)?, &at)?;
        if is_zero(&derivative) {
            continue;
        }
        let found = laurent(&derivative, t, (n + r + 2) as i64)?;
        match found.and_then(|found| found.keys().next().copied()) {
            Some(low) => shifts.push(low - i as i64),
            None => return Ok(None),
        }
    }
    let Some(s) = shifts.iter().min().map(|least| -least) else {
        return Ok(None);
    };
    let mut terms: Vec<Basic> = Vec::new();
    let mut used: Vec<Basic> = Vec::new();
    for k in 0..n {
        let mut parts: Vec<Basic> = Vec::new();
        for (j, v) in terms.iter().chain(std::iter::once(&c)).enumerate() {
            parts.push(mul(&[v.clone(), pow(t, &size(j))?])?);
        }
        let mut derivative: Basic = sum(&parts)?;
        let mut rule: Vec<(Basic, Basic)> = Vec::new();
        for jet in jets {
            let next: Basic = diff(&derivative, t, 1)?;
            rule.push((jet.clone(), derivative));
            derivative = next;
        }
        let residual: Basic = replaced(e, &rule)?;
        let place: i64 = k as i64 - s;
        let Some(expansion) = laurent(&residual, t, place + 1)? else {
            return Ok(None);
        };
        if expansion.iter().any(|(e, v)| *e < place && !is_zero(v)) {
            return Ok(None);
        }
        let leading: Basic = expansion.get(&place).cloned().unwrap_or_else(Basic::zero);
        let Some(polynomial) = polynomial(&leading, &c)? else {
            return Ok(None);
        };
        let mut vanishes: bool = true;
        for v in polynomial.values() {
            if !is_zero(&tidy(v)?) {
                vanishes = false;
                break;
            }
        }
        if vanishes {
            let Some(constant) = constants.get(used.len()) else {
                return Ok(None);
            };
            used.push(constant.clone());
            terms.push(constant.clone());
            continue;
        }
        let slope: Option<&Basic> = polynomial
            .iter()
            .next_back()
            .filter(|(degree, _)| **degree == 1)
            .map(|(_, v)| v);
        let Some(slope) = slope.filter(|_| k != 0) else {
            return Ok(None);
        };
        let a: Basic = polynomial.get(&0).cloned().unwrap_or_else(Basic::zero);
        terms.push(tidy(&mul(&[int(-1), a, inverse(slope)?])?)?);
    }
    if used.is_empty() {
        return Ok(None);
    }
    Ok(Some((terms, used)))
}

/// The branches of the highest derivative `p` solved from `e = 0`
/// (`_highest`).
fn highest(e: &Basic, p: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(coefficients) = polynomial(e, p)? else {
        return Ok(Vec::new());
    };
    match coefficients.iter().next_back() {
        None | Some((0, _)) => Ok(Vec::new()),
        Some((1, slope)) => {
            let a: Basic = coefficients.get(&0).cloned().unwrap_or_else(Basic::zero);
            Ok(vec![tidy(&mul(&[int(-1), a, inverse(slope)?])?)?])
        }
        Some(_) => {
            let mut terms: Vec<Basic> = Vec::new();
            for (k, c) in &coefficients {
                terms.push(mul(&[c.clone(), pow(p, &int(*k))?])?);
            }
            Ok(found_roots(&sum(&terms)?, p)?
                .into_iter()
                .map(|(root, _)| root)
                .collect())
        }
    }
}

/// The Taylor coefficients below `t**N` of the solution of `u^(r) = F(t, u,
/// ..., u^(r-1))` with `u^(i)(0) = i! C_(i+1)`; `None` where `F` or one of its
/// total derivatives is undefined (`_taylor_terms`).
fn taylor_terms(
    right: &Basic,
    t: &Basic,
    jets: &[Basic],
    constants: &[Basic],
    n: usize,
) -> PolyResult<Option<Vec<Basic>>> {
    let r: usize = jets.len() - 1;
    let mut at: Vec<(Basic, Basic)> = vec![(t.clone(), Basic::zero())];
    for i in 0..r {
        at.push((jets[i].clone(), mul(&[factorial_expr(i), constants[i].clone()])?));
    }
    let mut terms: Vec<Basic> = constants[..r.min(n)].to_vec();
    let mut g: Basic = right.clone();
    for k in r..n {
        let value: Basic = tidy(&replaced(&g, &at)?)?;
        if undefined(&value) {
            return Ok(None);
        }
        terms.push(tidy(&mul(&[value, inverse_factorial(k)])?)?);
        if k + 1 < n {
            // the total derivative along the equation
            let mut parts: Vec<Basic> = vec![diff(&g, t, 1)?];
            for i in 0..r - 1 {
                parts.push(mul(&[jets[i + 1].clone(), diff(&g, &jets[i], 1)?])?);
            }
            parts.push(mul(&[right.clone(), diff(&g, &jets[r - 1], 1)?])?);
            g = sum(&parts)?;
        }
    }
    Ok(Some(terms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falling_factorials() {
        // theta (theta - 1) (theta - 2) = 2 theta - 3 theta**2 + theta**3
        assert_eq!(falling(3), vec![int(0), int(2), int(-3), int(1)]);
        let p: Dense = vec![int(0), int(2), int(-3), int(1)];
        assert_eq!(in_falling_basis(&p), Ok(vec![int(0), int(0), int(0), int(1)]));
    }

    #[test]
    fn shifted_polynomials() {
        // (s + u)**2 at s = 3
        assert_eq!(
            taylor_shift(&[int(0), int(0), int(1)], &int(3)),
            Ok(vec![int(9), int(6), int(1)])
        );
    }

    #[test]
    fn terminating_columns() {
        let coefficients: Vec<LogVector> = [1, 0, 2, 0, 0, 0].iter().map(|c| vec![vec![int(*c)]]).collect();
        assert!(terminates(&coefficients, 0, 0, 2));
        assert!(!terminates(&coefficients, 0, 0, 1));
        assert!(!terminates(&coefficients, 0, 0, 7));
    }

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    fn unknown(x: &Basic) -> Basic {
        std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]))
            .apply(vec![x.clone()])
            .unwrap()
    }

    /// The doctests of `series_solution`: the harmonic oscillator, and Bessel's
    /// equation of order 0 at its singular point.
    #[test]
    fn ordinary_and_regular_singular_points() {
        let x: Basic = symbol("x");
        let y: Basic = unknown(&x);
        let y2: Basic = diff(&y, &x, 2).unwrap();
        let oscillator: Basic = add(&[y2.clone(), y.clone()]).unwrap();
        let found = series_solution(&oscillator, &y, None, 6, &[], true).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].equation().to_string(),
            "Eq(y(x), C2*(x**5/120 - x**3/6 + x) + C1*(x**4/24 - x**2/2 + 1) + O(x**6))"
        );
        assert_eq!(
            found[0].recurrence.as_ref().unwrap().repr().unwrap(),
            "CoefficientRecurrence(s*(s - 1)*a(s) + a(s - 2) = 0)"
        );
        assert_eq!(
            found[0].closed_form().unwrap().unwrap().to_string(),
            "C1*cos(x) + C2*sin(x)"
        );
        let x2: Basic = pow(&x, &int(2)).unwrap();
        let bessel: Basic = add(&[
            mul(&[x2.clone(), y2]).unwrap(),
            mul(&[x.clone(), diff(&y, &x, 1).unwrap()]).unwrap(),
            mul(&[x2, y.clone()]).unwrap(),
        ])
        .unwrap();
        let found = series_solution(&bessel, &y, None, 6, &[], true).unwrap();
        assert_eq!(found[0].kind, PointKind::RegularSingular);
        assert_eq!(found[0].exponents, vec![(int(0), 2)]);
        assert_eq!(
            found[0].basis[1].to_string(),
            "-3*x**4/128 + x**2/4 + (x**4/64 - x**2/4 + 1)*log(x)"
        );
    }

    /// The Taylor series of `y' = y**2`, `y(0) = 1`.
    #[test]
    fn nonlinear_equation_with_an_initial_value() {
        let x: Basic = symbol("x");
        let y: Basic = unknown(&x);
        let equation: Basic = less(&diff(&y, &x, 1).unwrap(), &pow(&y, &int(2)).unwrap()).unwrap();
        let found = series_solution(&equation, &y, None, 6, &[(unknown(&int(0)), int(1))], true).unwrap();
        assert_eq!(
            found[0].series.to_string(),
            "1 + x + x**2 + x**3 + x**4 + x**5 + O(x**6)"
        );
    }

    /// `sum_i sum_k rows[i][k] x**k y^(i) / d`.
    fn equation_of(rows: &[&[i64]], d: i64, x: &Basic, y: &Basic) -> Basic {
        let mut terms: Vec<Basic> = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let derivative: Basic = if i == 0 {
                y.clone()
            } else {
                crate::core::function::diff(y, &[(x.clone(), i as u64)]).unwrap()
            };
            for (k, c) in row.iter().enumerate() {
                let c: Basic = Basic::from_rational(crate::numbers::Rat::from(*c) / crate::numbers::Rat::from(d));
                let power: Basic = crate::core::power::pow(x, &Basic::int(k as i64)).unwrap();
                let term: Basic = crate::core::mul::mul(&[c, power]).unwrap();
                terms.push(crate::core::mul::mul(&[term, derivative.clone()]).unwrap());
            }
        }
        crate::core::add::add(&terms).unwrap()
    }

    /// The values of the Python functions at ordinary and singular points:
    /// exponents which differ by an integer, logarithms, complex exponents, the
    /// points at infinity, and the sums of the two-term recurrences.
    #[test]
    fn series_of_the_reference() {
        type Case = (&'static [&'static [i64]], Basic, i64, &'static str, &'static str);
        let x: Basic = symbol("x");
        let y: Basic = unknown(&x);
        let cases: Vec<Case> = vec![
            (
                &[&[0, -1], &[], &[1]],
                int(1),
                4,
                "C2*(x + (x - 1)**3/6 - 1) + C1*((x - 1)**3/6 + (x - 1)**2/2 + 1) + O((x - 1)**4, (x, 1))",
                "None",
            ),
            (
                &[&[-1, 0, 4], &[0, 4], &[0, 0, 4]],
                int(0),
                6,
                "C2*sqrt(x)*(x**4/120 - x**2/6 + 1) + C1*(x**4/24 - x**2/2 + 1)/sqrt(x) + O(x**(11/2))",
                "C1*cos(x)/sqrt(x) + C2*sin(x)/sqrt(x)",
            ),
            (
                &[&[-1, 0, 1], &[0, 1], &[0, 0, 1]],
                int(0),
                6,
                "C2*(-x**3/8 + x) + C1*(-3*x**3/64 + (x**3/16 - x/2)*log(x) + 1/x) + O(x**5*log(x))",
                "None",
            ),
            (
                &[&[-1], &[0, 1], &[], &[0, 0, 0, 1]],
                int(0),
                5,
                "C3*x*log(x)**2/2 + C2*x*log(x) + C1*x + O(x**6*log(x)**2)",
                "None",
            ),
            (
                &[&[1], &[0, 1], &[0, 0, 1]],
                int(0),
                4,
                "x**I*(C2 + O(x**4)) + (C1 + O(x**4))/x**I",
                "None",
            ),
            (
                &[&[6], &[0, -2], &[1, 0, -1]],
                Basic::atom(Head::Infinity),
                5,
                "C2/x**3 + C1*(x**2 - 1/3) + O(x**(-4), (x, oo))",
                "C1*x**2*(1 - 1/(3*x**2)) + C2*(x**5*(45 - 15/x**2)*atanh(1/x)/4 - 45*x**4/4)/x**3",
            ),
            (
                &[&[2], &[0, -2], &[1, 0, -1]],
                Basic::atom(Head::NegativeInfinity),
                4,
                "C2/x**2 - C1*x + O(-1/x**3, (x, -oo))",
                "-C1*x + C2*(3*x**3*atanh(1/x) - 3*x**2)/x**2",
            ),
            (
                &[&[2], &[0, -2], &[1, 0, -1]],
                int(1),
                3,
                "C2*(x*log(x - 1) - 5*x/2 - 3*(x - 1)**2/8 + 5/2) + C1*x + O((x - 1)**3*log(x - 1), (x, 1))",
                "None",
            ),
            (
                &[&[-1], &[1, -2], &[0, 2]],
                int(0),
                4,
                "C2*(x**3/6 + x**2/2 + x + 1) + C1*sqrt(x)*(8*x**3/105 + 4*x**2/15 + 2*x/3 + 1) + O(x**4)",
                "sqrt(pi)*C1*exp(x)*erf(sqrt(x))/2 + C2*exp(x)",
            ),
        ];
        for (rows, x0, n, series, closed) in cases {
            let equation: Basic = equation_of(rows, 1, &x, &y);
            let found = series_solution(&equation, &y, Some(&x0), n, &[], true).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].series.to_string(), series);
            let summed: Option<Basic> = found[0].closed_form().unwrap();
            assert_eq!(summed.map_or("None".to_string(), |s| s.to_string()), closed);
        }
    }

    /// The values of the Python function: the cases of a parameter, a resonant
    /// forcing, an irregular point, and nonlinear equations at ordinary and
    /// singular points, with two branches of the derivative.
    #[test]
    fn parameters_forcing_and_nonlinear_equations() {
        let (x, nu) = (symbol("x"), symbol("nu"));
        let y: Basic = unknown(&x);
        let d = |k: u64| diff(&y, &x, k).unwrap();
        let power = |e: &Basic, k: i64| pow(e, &int(k)).unwrap();
        let times = |v: &[Basic]| mul(v).unwrap();
        let x2: Basic = power(&x, 2);
        let nu2: Basic = less(&x2, &power(&nu, 2)).unwrap();
        let sine: Basic = crate::functions::elementary::trigonometric::sin(&y).unwrap();
        let cases: [(Vec<Basic>, i64, &[&str]); 6] = [
            (
                vec![
                    times(&[x2.clone(), d(2)]),
                    times(&[x.clone(), d(1)]),
                    times(&[nu2, y.clone()]),
                ],
                4,
                &[
                    "Piecewise((C2*x + C1*(-x*log(x)/2 + 1/x) + O(x**3*log(x)), Eq(nu, -1) | Eq(nu, 1)), \
                   (C2*(x**2/4 + (1 - x**2/4)*log(x)) + C1*(1 - x**2/4) + O(x**4*log(x)), Eq(nu, 0)), \
                   (x**nu*(C2*(-x**2/(4*(nu + 1)) + 1) + O(x**4)) \
                   + (C1*(x**2/(4*(nu - 1)) + 1) + O(x**4))/x**nu, True))",
                ],
            ),
            (
                vec![d(2), times(&[int(2), d(1), power(&x, -1)]), power(&y, 5)],
                6,
                &["C1 - C1**5*x**2/6 + C1**9*x**4/24 + O(x**6)"],
            ),
            (
                vec![power(&d(1), 2), times(&[int(-4), y.clone()])],
                4,
                &[
                    "x**2 + C1 - 2*sqrt(C1)*x + O(x**4)",
                    "x**2 + C1 + 2*sqrt(C1)*x + O(x**4)",
                ],
            ),
            (
                vec![d(2), sine],
                5,
                &[
                    "-x**2*sin(C1)/2 + x**4*(C2**2*sin(C1)/24 + sin(C1)*cos(C1)/24) + C2*x - C2*x**3*cos(C1)/6 \
                   + C1 + O(x**5)",
                ],
            ),
            (
                vec![
                    times(&[x2.clone(), d(2)]),
                    times(&[int(3), x.clone(), d(1)]),
                    y.clone(),
                    times(&[int(-1), power(&x, -1)]),
                ],
                3,
                &["log(x)**2/(2*x) + C2*log(x)/x + C1/x + O(x**2*log(x)**2)"],
            ),
            (
                vec![times(&[x2, d(1)]), y.clone(), times(&[int(-1), x.clone()])],
                4,
                &["x - x**2 + 2*x**3 - 6*x**4 + O(x**5)"],
            ),
        ];
        for (terms, n, expected) in cases {
            let equation: Basic = add(&terms).unwrap();
            let found = series_solution(&equation, &y, None, n, &[], true).unwrap();
            let shown: Vec<String> = found.iter().map(|s| s.series.to_string()).collect();
            assert_eq!(shown, expected);
        }
    }
}
