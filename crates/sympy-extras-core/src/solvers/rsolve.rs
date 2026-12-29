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
//! * the **nonlinear** methods of `nonlinear_recurrences`
//!   (`rsolve_nonlinear`):
//!   periodic autonomous recurrences (a `Piecewise` in `Mod(n, p)`),
//!   **multiplicative** ones `y(n + m) =
//!   c(n)*y(n)**e_0*...*y(n + m - 1)**e_(m-1)` (`rsolve_multiplicative`, the
//!   exponents by linear recurrences, no logarithm taken), **Riccati** ones
//!   `y(n + 1) = (a*y(n) + b)/(c*y(n) + d)`, the coefficients functions of `n`
//!   (`rsolve_riccati`, by a linear recurrence of the first or the
//!   second order), and autonomous maps `y(n + 1) = f(y(n))` conjugate to
//!   powers or Chebyshev polynomials (`rsolve_map`).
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
//!   ...`: the values `y(0), ..., y(m - 1)` of a nonlinear recurrence
//!   (those of `nonlinear_recurrences`), the components of `X(0)` (the values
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
use crate::core::subs::subs_mapping;
use crate::core::symbol::Dummy;
use crate::error::{value_error, PolyResult};
use crate::simplify::radsimp::{denom_of, numer_of};
use crate::solvers::nonlinear_recurrences::rsolve_nonlinear;
pub use crate::solvers::nonlinear_recurrences::{rsolve_multiplicative, rsolve_riccati};
use crate::solvers::recurr::{integer_value, rsolve_linear};
use crate::solvers::recurrence_systems::{difference, function_of, index_of, rsolve_bivariate, rsolve_linear_system};

type R = PolyResult<Basic>;

/// The initial values by index.
pub(crate) type Values = BTreeMap<i64, Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}

/// The shifts `i` of the applications `y(n + i)` in `expr` (`_shifts`).
pub(crate) fn shifts_in(expr: &Basic, y: &Basic, n: &Basic) -> PolyResult<Vec<i64>> {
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
pub(crate) fn init_values(init: &[(Basic, Basic)], y: &Basic) -> PolyResult<Values> {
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

/// The solution of a recurrence in `y(n + i)` (SymPy's `rsolve`): linear
/// ([`rsolve_linear`]) or nonlinear ([`rsolve_nonlinear`]: periodic,
/// multiplicative, Riccati, conjugate maps); `None` when none of them solves it.
/// The keys of `init` are the values `y(k)` or the indices `k`. A function of
/// two indices `a(n, k)` with constant coefficients goes to
/// [`rsolve_bivariate`], `init` giving its boundary values (`rsolve`).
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
    // task RB: the nonlinear methods (periodic, multiplicative, Riccati, conjugate maps)
    let by_index: Vec<(Basic, Basic)> = values.into_iter().map(|(k, v)| (int(k), v)).collect();
    rsolve_nonlinear(&expr, y, &by_index)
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
        // (the coefficient n in it: not solved before nonlinear_recurrences)
        assert!(solved("y(n + 1) - n*y(n)**2", &[]).is_some());
        // y(n + 1) = 3*y(n)**2, y(0) = 2: 2, 12, 432
        let found: Basic = read(&solved("y(n + 1) - 3*y(n)**2", &[("0", "2")]).unwrap());
        assert_eq!(crate::core::subs::subs(&found, &read("n"), &int(2)).unwrap(), int(432));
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
