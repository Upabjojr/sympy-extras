//! Port of `sympy_extras/solvers/rsolve.py`, whose documentation follows.
//!
//! Recurrence equations: SymPy's `rsolve` and beyond.
//!
//! `rsolve` takes a recurrence in `y(n + i)` as SymPy's `rsolve`
//! does and solves it by the first method which applies:
//!
//! * a **linear** recurrence with rational (or `c**n`) coefficients:
//!   `rsolve_linear` (polynomial,
//!   hypergeometric and d'Alembertian solutions, cases for the parameters);
//! * a **multiplicative** recurrence `y(n + m) =
//!   c*y(n)**e_0*...*y(n + m - 1)**e_(m-1)` with integer exponents and `c` free of `n`
//!   (`rsolve_multiplicative`): the solution is
//!   `y(0)**E_0(n)*...*y(m - 1)**E_(m-1)(n)*c**W(n)`, the exponents solving the linear recurrence
//!   `E(n + m) = e_0*E(n) + ... + e_(m-1)*E(n + m - 1)` (`W` with the
//!   right-hand side 1) from the initial values `E_j(i) = [i = j]`,
//!   `W(i) = 0`; no logarithm is taken, so that the values need not be positive;
//! * a **Riccati** (homographic) recurrence
//!   `y(n + 1) = (a*y(n) + b)/(c*y(n) + d)`, the coefficients functions of `n` (`rsolve_riccati`):
//!   `c(n)*y(n) + d(n) = u(n + 1)/u(n)` turns it into the linear recurrence
//!   `u(n + 2) - (d(n + 1) + a(n)*c(n + 1)/c(n))*u(n + 1) - c(n + 1)/c(n)*(b(n)*c(n) - a(n)*d(n))*u(n) = 0`, with `u(0) = 1`, `u(1) = c(0)*y(0) + d(0)`.
//!
//! `rsolve_system` solves the systems of linear recurrences with
//! coefficients rational in `n` (the right-hand sides sums of hypergeometric
//! terms) by `recurrence_systems`: a singular
//! leading matrix is made regular by the shuffle algorithm, each component
//! satisfies a scalar recurrence found with a cyclic vector, solved by
//! `rsolve_linear` from initial values computed by running the system from
//! `X(0)`, so that the constants of the components agree.
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * without initial values the free values are the constants `C0, C1,
//!   ...`: the values `y(0), ..., y(m - 1)` of a multiplicative recurrence,
//!   `y(0)` of a Riccati one, the components of `X(0)` (the values
//!   `y_j(0), ..., y_j(m_j - 1)` in the order of the functions) which no
//!   constraint of a system determines; `init` takes a dictionary `{y(0): ...}` or `{0: ...}`, or a
//!   list of the first values;
//! * the nonlinear recurrences hold for `n >= 0` with their least shift
//!   `y(n)` (a negative least shift moves the index up, as for the linear
//!   ones); a least shift above `y(n)` gives `None`;
//! * `None` when no method applies or the linear recurrence met is not
//!   solved (as SymPy's `rsolve`), never a partial answer.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::core::basic::{Basic, Head, UndefinedFunction};
use crate::core::expr::{polynomial_like, PolynomialKind};
use crate::core::function::{diff, expand_default as expand};
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyResult};
use crate::polys::polytools::Poly;
use crate::simplify::radsimp::{denom_of, numer_of};
use crate::solvers::recurr::{integer_value, rsolve_linear};
use crate::solvers::recurrence_systems::{
    difference, function_of, index_of, polynomial, rsolve_bivariate, rsolve_linear_system,
};

type R = PolyResult<Basic>;

/// The initial values by index.
type Values = BTreeMap<i64, Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn power(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}

/// The shifts `i` of the applications `y(n + i)` in `expr` (`_shifts`).
fn shifts_in(expr: &Basic, y: &Basic, n: &Basic) -> PolyResult<Vec<i64>> {
    let mut shifts: Vec<i64> = Vec::new();
    for t in super::recurr::applications(expr, y) {
        let offset: Option<i64> = match t.args() {
            [point] => integer_value(&expand(&sub(point, n)?)?),
            _ => None,
        };
        match offset {
            Some(shift) => shifts.push(shift),
            None => return Err(value_error(format!("{} is not a shift of {} by an integer", t, y))),
        }
    }
    if shifts.is_empty() {
        return Err(value_error(format!("no {} in the equation", y)));
    }
    shifts.sort_unstable();
    shifts.dedup();
    Ok(shifts)
}

/// The initial values by index: the keys are the values `y(k)` or the indices
/// `k` (`_init_values`).
fn init_values(init: &[(Basic, Basic)], y: &Basic) -> PolyResult<Values> {
    let head: Arc<UndefinedFunction> = function_of(y)?;
    let mut values: Values = Values::new();
    for (key, given) in init {
        let point: Option<i64> = match (key.head(), key.args()) {
            (Head::Undefined(function), [point]) if *function == head => integer_value(point),
            _ => integer_value(key),
        };
        match point {
            Some(k) => values.insert(k, given.clone()),
            None => return Err(value_error(format!("{} is not a value of {} at an integer", key, y))),
        };
    }
    Ok(values)
}

fn new_function(name: &str) -> Arc<UndefinedFunction> {
    Arc::new(UndefinedFunction::new(name, None, &[]))
}

/// The free value `y(i)`, or its initial value.
fn value_or_constant(values: &Values, i: i64) -> Basic {
    match values.get(&i) {
        Some(v) => v.clone(),
        None => Symbol::new(&format!("C{}", i), &[]).0,
    }
}

/// The solution of a recurrence in `y(n + i)` (SymPy's `rsolve`): linear
/// ([`rsolve_linear`]), multiplicative ([`rsolve_multiplicative`]) or Riccati
/// ([`rsolve_riccati`]); `None` when none of them solves it. The keys of `init`
/// are the values `y(k)` or the indices `k`. A function of two indices `a(n,
/// k)` with constant coefficients goes to [`rsolve_bivariate`], `init` giving
/// its boundary values (`rsolve`).
pub fn rsolve(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let _evaluating = crate::core::parameters::evaluating();
    if y.args().len() == 2 {
        // recurrences in two indices, init the boundary values
        if init.iter().any(|(key, _)| !matches!(key.head(), Head::Undefined(_))) {
            return Err(value_error(format!(
                "the boundary values of {} are given as {{{}(0, k): ...}}",
                y,
                function_of(y)?.name
            )));
        }
        return rsolve_bivariate(equation, y, init);
    }
    let values: Values = init_values(init, y)?;
    let expr: Basic = difference(equation)?;
    if is_linear(&expr, y)? {
        let head: Arc<UndefinedFunction> = function_of(y)?;
        let start: Vec<(Basic, Basic)> = values
            .iter()
            .map(|(k, v)| Ok((head.apply(vec![int(*k)])?, v.clone())))
            .collect::<PolyResult<_>>()?;
        return rsolve_linear(&expr, y, if start.is_empty() { None } else { Some(&start) });
    }
    if let Some(solution) = multiplicative(&expr, y, &values)? {
        return Ok(Some(solution));
    }
    riccati(&expr, y, &values)
}

/// `expr` with `y(n + s)` replaced by dummies, one for each shift
/// (`_unknowns`).
fn with_unknowns(expr: &Basic, y: &Basic, n: &Basic, shifts: &[i64]) -> PolyResult<(Basic, Vec<Basic>)> {
    let head: Arc<UndefinedFunction> = function_of(y)?;
    let unknowns: Vec<Basic> = (0..shifts.len())
        .map(|i| Dummy::new(&format!("u{}", i), &[]).0)
        .collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (s, u) in shifts.iter().zip(&unknowns) {
        rule.push((head.apply(vec![add(&[n.clone(), int(*s)])?])?, u.clone()));
    }
    Ok((subs_mapping(expr, &rule)?, unknowns))
}

/// Whether `expr` is linear in the applications of `y` (after its denominators
/// free of them are cleared) (`_is_linear`).
fn is_linear(expr: &Basic, y: &Basic) -> PolyResult<bool> {
    let n: Basic = index_of(y)?;
    let shifts: Vec<i64> = shifts_in(expr, y, &n)?;
    let (replaced, unknowns) = with_unknowns(expr, y, &n, &shifts)?;
    let fraction: Basic = together(&replaced)?;
    let denominator: Basic = denom_of(&fraction)?;
    if unknowns.iter().any(|u| denominator.has(u)) {
        return Ok(false);
    }
    // linear: no unknown left in the first derivatives; no Poly over the coefficients (the bug, sympy/sympy#32025
    // RH1: Poly of Gaussian coefficients raised CoercionFailed, ZZ_I not ported, so that y(n + 2) - 2*(1 + I)*y(n + 1)
    // + 2*I*y(n) was taken for nonlinear: None)
    let numerator: Basic = numer_of(&fraction)?;
    if polynomial_like(&numerator, &unknowns, PolynomialKind::Polynomial) != Some(true) {
        return Ok(false);
    }
    for u in &unknowns {
        let derivative: Basic = diff(&numerator, &[(u.clone(), 1)])?;
        if unknowns.iter().any(|v| derivative.has(v)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `(expr, order, n)` with the least shift moved to `y(n)`; `None` for a least
/// shift above `y(n)` (`_normalised`).
fn normalised(expr: &Basic, y: &Basic) -> PolyResult<Option<(Basic, i64, Basic)>> {
    let n: Basic = index_of(y)?;
    let shifts: Vec<i64> = shifts_in(expr, y, &n)?;
    let (least, last): (i64, i64) = (shifts[0], shifts[shifts.len() - 1]);
    if least > 0 {
        return Ok(None);
    }
    let shifted: Basic = if least != 0 {
        subs(expr, &n, &add(&[n.clone(), int(-least)])?)?
    } else {
        expr.clone()
    };
    Ok(Some((shifted, last - least, n)))
}

/// The solution of `y(n + m) = c*y(n)**e_0*...*y(n + m - 1)**e_(m-1)` with
/// integer exponents and `c` free of `n`: `y(0)**E_0(n)*...*c**W(n)` with the
/// exponents found by [`rsolve_linear`]; `None` for another equation
/// (`rsolve_multiplicative`): `C0**(3**n)*c**(3**n/2 - 1/2)` for `y(n + 1) =
/// c*y(n)**3`.
pub fn rsolve_multiplicative(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    multiplicative(&difference(equation)?, y, &init_values(init, y)?)
}

/// The only term of the polynomial, `None` when there are several (or none).
fn single_term(p: &Poly) -> PolyResult<Option<(Vec<i64>, Basic)>> {
    let mut terms = p.terms()?;
    if terms.len() != 1 {
        return Ok(None);
    }
    Ok(terms.pop().map(|(m, c)| (m.iter().map(|e| i64::from(*e)).collect(), c)))
}

fn multiplicative(expr: &Basic, y: &Basic, values: &Values) -> PolyResult<Option<Basic>> {
    let Some((expr, order, n)) = normalised(expr, y)? else {
        return Ok(None);
    };
    if order < 1 {
        return Ok(None);
    }
    let m: usize = order as usize;
    let (replaced, unknowns) = with_unknowns(&expr, y, &n, &(0..=order).collect::<Vec<i64>>())?;
    let (top, others): (&Basic, &[Basic]) = (&unknowns[m], &unknowns[..m]);
    let fraction: Basic = together(&replaced)?;
    let Some(poly) = polynomial(&numer_of(&fraction)?, std::slice::from_ref(top))? else {
        return Ok(None);
    };
    if poly.degree(0)? != 1 || denom_of(&fraction)?.has(top) {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = poly.all_coeffs()?;
    let right: Basic = cancel(&neg(&div(&coefficients[1], &coefficients[0])?)?)?;
    let (Some(numerator), Some(denominator)) = (
        polynomial(&numer_of(&right)?, others)?,
        polynomial(&denom_of(&right)?, others)?,
    ) else {
        return Ok(None);
    };
    let (Some((mn, cn)), Some((md, cd))) = (single_term(&numerator)?, single_term(&denominator)?) else {
        return Ok(None);
    };
    let exponents: Vec<i64> = mn.iter().zip(&md).map(|(a, b)| a - b).collect();
    let c: Basic = cancel(&div(&cn, &cd)?)?;
    let shift_only: bool = exponents.iter().enumerate().all(|(i, e)| *e == i64::from(i + 1 == m));
    if c.has(&n) || is_zero(&c) || shift_only {
        return Ok(None);
    }
    let z: Arc<UndefinedFunction> = new_function("_e");
    let zn: Basic = z.apply(vec![n.clone()])?;
    let mut terms: Vec<Basic> = vec![z.apply(vec![add(&[n.clone(), int(order)])?])?];
    for (i, e) in exponents.iter().enumerate() {
        terms.push(mul(&[int(-e), z.apply(vec![add(&[n.clone(), int(i as i64)])?])?])?);
    }
    let operator: Basic = add(&terms)?;
    // the exponent with the values [i = j] at the first indices (0 for none)
    let start = |j: Option<i64>| -> PolyResult<Vec<(Basic, Basic)>> {
        (0..order)
            .map(|i| Ok((z.apply(vec![int(i)])?, int(i64::from(Some(i) == j)))))
            .collect()
    };
    let mut factors: Vec<Basic> = Vec::new();
    for j in 0..order {
        let Some(exponent) = rsolve_linear(&operator, &zn, Some(&start(Some(j))?))? else {
            return Ok(None);
        };
        factors.push(power(&value_or_constant(values, j), &exponent)?);
    }
    if c != Basic::one() {
        let inhomogeneous: Basic = add(&[operator, int(-1)])?;
        let Some(exponent) = rsolve_linear(&inhomogeneous, &zn, Some(&start(None)?))? else {
            return Ok(None);
        };
        factors.push(power(&c, &exponent)?);
    }
    mul(&factors).map(Some)
}

/// The solution of `y(n + 1) = (a*y(n) + b)/(c*y(n) + d)`, `c != 0`, the
/// coefficients functions of `n`, by the linear recurrence of `u` with
/// `c(n)*y(n) + d(n) = u(n + 1)/u(n)` (see the module documentation); `None` for
/// another equation, or when the linear recurrence is not solved
/// (`rsolve_riccati`): `(3**n - 1)/(3**n + 1)` for `y(n + 1) = (2*y(n) +
/// 1)/(y(n) + 2)`, `y(0) = 0`.
pub fn rsolve_riccati(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    riccati(&difference(equation)?, y, &init_values(init, y)?)
}

fn riccati(expr: &Basic, y: &Basic, values: &Values) -> PolyResult<Option<Basic>> {
    let Some((expr, order, n)) = normalised(expr, y)? else {
        return Ok(None);
    };
    if order != 1 {
        return Ok(None);
    }
    let (replaced, unknowns) = with_unknowns(&expr, y, &n, &[0, 1])?;
    let Some(poly) = polynomial(&numer_of(&together(&replaced)?)?, &unknowns)? else {
        return Ok(None);
    };
    if poly.terms()?.iter().any(|(m, _)| m[0] > 1 || m[1] > 1) {
        return Ok(None);
    }
    let (alpha, beta): (Basic, Basic) = (poly.nth(&[1, 1])?, poly.nth(&[0, 1])?);
    let (gamma, delta): (Basic, Basic) = (poly.nth(&[1, 0])?, poly.nth(&[0, 0])?);
    let on_unknowns = |e: &Basic| unknowns.iter().any(|u| e.has(u));
    if is_zero(&alpha) || [&alpha, &beta, &gamma, &delta].into_iter().any(on_unknowns) {
        return Ok(None);
    }
    // y(n + 1) = (a*y + b)/(c*y + d)
    let (a, b, c, d): (Basic, Basic, Basic, Basic) = (neg(&gamma)?, neg(&delta)?, alpha, beta);
    let determinant: Basic = sub(&mul(&[a.clone(), d.clone()])?, &mul(&[b.clone(), c.clone()])?)?;
    if is_zero(&cancel(&determinant)?) {
        return Ok(None);
    }
    let following: Basic = add(&[n.clone(), int(1)])?;
    let ratio: Basic = cancel(&div(&subs(&c, &n, &following)?, &c)?)?;
    let u: Arc<UndefinedFunction> = new_function("_u");
    let un: Basic = u.apply(vec![n.clone()])?;
    let middle: Basic = add(&[subs(&d, &n, &following)?, mul(&[a, ratio.clone()])?])?;
    let linear: Basic = add(&[
        u.apply(vec![add(&[n.clone(), int(2)])?])?,
        mul(&[int(-1), middle, u.apply(vec![following.clone()])?])?,
        mul(&[ratio, determinant, un.clone()])?,
    ])?;
    let zero: Basic = Basic::zero();
    let first: Basic = add(&[
        mul(&[subs(&c, &n, &zero)?, value_or_constant(values, 0)])?,
        subs(&d, &n, &zero)?,
    ])?;
    let start: Vec<(Basic, Basic)> = vec![
        (u.apply(vec![int(0)])?, Basic::one()),
        (u.apply(vec![int(1)])?, expand(&first)?),
    ];
    let Some(solution) = rsolve_linear(&cancel(&linear)?, &un, Some(&start))? else {
        return Ok(None);
    };
    let quotient: Basic = div(&subs(&solution, &n, &following)?, &solution)?;
    tidy(&div(&sub(&quotient, &d)?, &c)?).map(Some)
}

/// A quotient of exponential sums brought to one fraction, the powers of a base
/// combined (`_tidy`).
fn tidy(e: &Basic) -> R {
    let combined: Basic = crate::simplify::powsimp::powsimp_default(&expand(&together(e)?)?)?;
    let fraction: Basic = together(&combined)?;
    if combined.has(&Symbol::new("C0", &[]).0) {
        Ok(fraction)
    } else {
        cancel(&fraction)
    }
}

/// The solution of a system of linear recurrences in the functions `y_j(n)` (as
/// many equations as functions), with coefficients rational in `n` and
/// right-hand sides sums of hypergeometric terms, in the order of the functions,
/// the free values `C0, C1, ...` (see the module documentation), cases for the
/// values of the parameters at which the structure of the system changes;
/// `None` when the system is not of this form or a component is not solved. It
/// is [`rsolve_linear_system`] (`rsolve_system`).
pub fn rsolve_system(
    equations: &[Basic],
    functions: &[Basic],
    init: &[(Basic, Basic)],
) -> PolyResult<Option<Vec<Basic>>> {
    rsolve_linear_system(equations, functions, init)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Basic {
        crate::core::parsing::parse(text, true).unwrap()
    }

    /// The solution as text, `None` when there is none.
    fn solved(equation: &str, init: &[(&str, &str)]) -> Option<String> {
        let start: Vec<(Basic, Basic)> = init.iter().map(|(k, v)| (read(k), read(v))).collect();
        rsolve(&read(equation), &read("y(n)"), &start)
            .unwrap()
            .map(|s| s.to_string())
    }

    #[test]
    fn nonlinear_recurrences_through_linear_ones() {
        let same = |found: Option<String>, expected: &str| assert_eq!(found, Some(read(expected).to_string()));
        same(solved("y(n + 1) - 2*y(n) - 1", &[("0", "0")]), "2**n - 1");
        same(solved("y(n + 1) - y(n)/(y(n) + 1)", &[("y(0)", "1")]), "1/(n + 1)");
        same(solved("y(n) - y(n - 1)/(y(n - 1) + 1)", &[("y(0)", "1")]), "1/(n + 1)");
        assert_eq!(solved("y(n + 1) - y(n)**2 - 1", &[]), None);
        assert_eq!(solved("y(n + 1) - n*y(n)**2", &[]), None);
        // y(n + 1) = 3*y(n)**2, y(0) = 2: 2, 12, 432
        let found: Basic = read(&solved("y(n + 1) - 3*y(n)**2", &[("0", "2")]).unwrap());
        assert_eq!(subs(&found, &read("n"), &int(2)).unwrap(), int(432));
    }

    #[test]
    fn gaussian_coefficients_are_linear() {
        // sympy/sympy#32025 RH1: Poly over ZZ_I raised, the recurrence was taken for nonlinear
        assert_eq!(
            solved("y(n + 2) - 2*(1 + I)*y(n + 1) + 2*I*y(n)", &[]).as_deref(),
            Some("C0*(1 + I)**n + C1*n*(1 + I)**n")
        );
        assert!(!is_linear(&read("y(n + 1)*y(n) - 1"), &read("y(n)")).unwrap());
    }

    #[test]
    fn a_system_with_initial_values() {
        let equations: [Basic; 2] = [read("y(n + 1) - y(n) - z(n)"), read("z(n + 1) - z(n)")];
        let functions: [Basic; 2] = [read("y(n)"), read("z(n)")];
        let init: [(Basic, Basic); 2] = [(read("y(0)"), int(0)), (read("z(0)"), int(1))];
        let found = rsolve_system(&equations, &functions, &init).unwrap();
        assert_eq!(found, Some(vec![read("n"), int(1)]));
    }

    #[test]
    fn pascals_triangle() {
        let equation: Basic = read("a(n + 1, k + 1) - a(n, k) - a(n, k + 1)");
        let boundary: [(Basic, Basic); 3] = [
            (read("a(n, 0)"), int(1)),
            (read("a(0, k)"), int(0)),
            (read("a(0, 0)"), int(1)),
        ];
        let found = rsolve(&equation, &read("a(n, k)"), &boundary).unwrap();
        assert_eq!(found, Some(read("binomial(n, k)")));
    }
}
