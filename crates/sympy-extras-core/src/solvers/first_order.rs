//! Port of `sympy_extras/solvers/first_order.py`: first order equations
//! beyond the classical hints: Riccati equations through their linear
//! second order equation, Chini's and Abel's equations in their
//! integrable classes, the Prelle–Singer procedure, the parametric
//! solutions of d'Alembert–Lagrange equations, Bernoulli's equation with a
//! fractional power as a relation, Riccati equations rational in a new
//! variable, and the equations of higher degree in `y'` (Clairaut,
//! d'Alembert–Lagrange, solvable for `y` or for `x`) with their singular
//! solutions.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::{is, is_expr, terms_of};
use crate::error::{PolyError, PolyResult};
use crate::solvers::abel::{all_coeffs, degree, replace_any};
use crate::solvers::kovacic::{failure, replaced};
use crate::solvers::linear_ode::{has_integral, normal};
use crate::solvers::names::{free_name, is_constant_name, name_of, names_in, Aside};

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;
type Solutions = PolyResult<Option<Vec<Basic>>>;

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
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[]).0
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn eq(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
fn is_eq(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn attempt<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout(), f)
}
/// `attempt` within the share `1/divisor` of the time limit of the settings.
fn attempt_share<T>(divisor: f64, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout().map(|t| t / divisor), f)
}
fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::rational(crate::numbers::int(1), crate::numbers::int(2))?)
}
fn rational(p: i64, q: i64) -> R {
    Basic::rational(crate::numbers::int(p), crate::numbers::int(q))
}
/// Whether `e` has a `nan` or a `zoo` (`e.has(nan, zoo)`).
fn undefined(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}
fn not_an_integer(e: &Basic) -> bool {
    e.as_rational().is_some_and(|r| !crate::numbers::rat_is_integer(r))
}
fn function_of(name: &str, x: &Basic) -> R {
    Arc::new(UndefinedFunction::new(name, None, &[])).apply(vec![x.clone()])
}
fn is_rational_function(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(x), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}
fn powdenest(e: &Basic) -> R {
    crate::simplify::powsimp::powdenest(e, true, false)
}

fn as_zero(equation: &Basic) -> R {
    if is_eq(equation) {
        return sub(&equation.args()[0], &equation.args()[1]);
    }
    if crate::core::logic::is_boolean(equation) {
        return Err(PolyError::Type(format!("{} is not an equation", equation)));
    }
    Ok(equation.clone())
}

/// `F(x, y, p) = 0` with symbols for `f` and `f'`
/// (`_derivative_polynomial`).
pub(crate) fn derivative_polynomial(equation: &Basic, f: &Basic) -> PolyResult<(Basic, Basic, Basic, Basic)> {
    let x: Basic = match f.args().first() {
        Some(x) if x.is_symbol() => x.clone(),
        _ => return Err(PolyError::Value("the function must depend on a symbol".to_string())),
    };
    let lhs: Basic = as_zero(equation)?;
    let (u, p) = (dummy("y"), dummy("p"));
    let derivative: Basic = crate::core::function::derivative_node(f, &[(x.clone(), 1)]);
    let in_p: Basic = replaced(&lhs, &[(derivative, p.clone())])?;
    let has_derivative = |e: &Basic| e.preorder().iter().any(|n| matches!(n.head(), Head::Derivative));
    // the derivatives left are looked for before f is replaced
    if has_derivative(&in_p) {
        return Err(PolyError::Value(format!("a first order equation in {} is expected", f)));
    }
    let replaced_e: Basic = replaced(&in_p, &[(f.clone(), u.clone())])?;
    if has_derivative(&replaced_e) || replaced_e.has(f) {
        return Err(PolyError::Value(format!("a first order equation in {} is expected", f)));
    }
    Ok((replaced_e, x, u, p))
}

/// An antiderivative, the unevaluated `Integral` when none is found
/// (`_integrate`).
fn integrate(e: &Basic, v: &Basic) -> R {
    match crate::integrals::indefinite::closed_antiderivative(e, v, false, false, None)? {
        Some(found) => Ok(found),
        None => crate::integrals::integral::integral(e, v, None),
    }
}

/// `p` solved from `F = 0` when `F` is linear in `p` (`_explicit_rhs`).
fn explicit_rhs(big_f: &Basic, p: &Basic) -> R2 {
    let Some(c) = all_coeffs(big_f, p, true)?.filter(|c| degree(c) == 1) else {
        return Ok(None);
    };
    Ok(Some(normal(&neg(&div(&c[1], &c[0])?)?)?))
}

/// An implicit solution of Chini's equation when its invariant is constant
/// (`chini_ode`).
pub fn chini_ode(equation: &Basic, f: &Basic) -> R2 {
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        return aside.solve(chini_ode(&aside.out(equation)?, &aside.out(f)?)?);
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(rhs) = explicit_rhs(&big_f, &p)? else {
        return Ok(None);
    };
    chini(&rhs, &x, &u, f)
}

/// SymPy's `real_root(arg, n)` (`miscellaneous.real_root`).
fn real_root(a: &Basic, m: &Basic) -> R {
    use crate::core::relational::eq as eqv;
    let root = |b: &Basic| pow(b, &pow(m, &int(-1))?);
    let one: Basic = int(1);
    let first: Basic = crate::core::logic::or_(&[eqv(m, &one)?, eqv(m, &int(-1))?]);
    let second: Basic = crate::core::logic::and_(&[
        eqv(&crate::functions::elementary::complexes::im(a)?, &Basic::zero())?,
        eqv(&crate::core::modulo::modulo(m, &int(2))?, &one)?,
    ]);
    let sign: Basic = crate::functions::elementary::complexes::sign(a)?;
    let absolute: Basic = crate::functions::elementary::complexes::abs_(a)?;
    crate::functions::elementary::piecewise::piecewise(&[
        (root(a)?, first),
        (mul(&[sign, root(&absolute)?])?, second),
        (root(a)?, crate::core::logic::true_()),
    ])
}

fn chini(rhs: &Basic, x: &Basic, u: &Basic, f: &Basic) -> R2 {
    let mut terms: Vec<(Basic, Basic)> = Vec::new();
    let expanded: Basic = expand(rhs)?;
    let parts: Vec<Basic> = if expanded.is_add() {
        expanded.args().to_vec()
    } else {
        vec![expanded]
    };
    for term in parts {
        let (coefficient, part) = crate::core::expr::as_independent(&term, u, false)?;
        let exponent: Basic = if part == Basic::one() {
            Basic::zero()
        } else if part == *u {
            Basic::one()
        } else if part.is_pow() && part.args()[0] == *u && !part.args()[1].has(u) && !part.args()[1].has(x) {
            part.args()[1].clone()
        } else {
            return Ok(None);
        };
        match terms.iter_mut().find(|(e, _)| *e == exponent) {
            Some((_, c)) => *c = add(&[c.clone(), coefficient])?,
            None => terms.push((exponent, coefficient)),
        }
    }
    let exponents: Vec<Basic> = terms
        .iter()
        .map(|(e, _)| e.clone())
        .filter(|e| *e != Basic::zero() && *e != Basic::one())
        .collect();
    if exponents.len() != 1 {
        return Ok(None);
    }
    let n: Basic = exponents[0].clone();
    if !crate::core::assumptions::is_number(&n) || n == Basic::zero() {
        return Ok(None);
    }
    let get = |k: &Basic| {
        terms
            .iter()
            .find(|(e, _)| e == k)
            .map(|(_, c)| c.clone())
            .unwrap_or_else(Basic::zero)
    };
    let (fn_, g, h) = (get(&n), get(&Basic::one()), get(&Basic::zero()));
    if fn_ == Basic::zero() || h == Basic::zero() {
        return Ok(None);
    }
    // y = v exp(G), G = Integral(g): v' = fn exp((n-1)G) v**n + h exp(-G)
    let big_g: Basic = if g != Basic::zero() {
        integrate(&g, x)?
    } else {
        Basic::zero()
    };
    if has_integral(&big_g) {
        return Ok(None);
    }
    let fx: Basic = mul(&[fn_, exp(&mul(&[sub(&n, &int(1))?, big_g.clone()])?)?])?;
    let hx: Basic = mul(&[h, exp(&neg(&big_g)?)?])?;
    let ratio: Basic = normal(&div(&hx, &fx)?)?;
    let odd_integer: bool = crate::core::expr::is(&n, crate::core::assumptions::Predicate::integer) == Some(true)
        && crate::core::expr::is(&n, crate::core::assumptions::Predicate::odd) == Some(true);
    let s: Basic = if odd_integer {
        // the real n-th root (the principal root of a negative number is complex)
        powdenest(&real_root(&ratio, &n)?)?
    } else {
        powdenest(&pow(&ratio, &pow(&n, &int(-1))?)?)?
    };
    let c: Basic = simplify(&powdenest(&div(&diff(&s, x, 1)?, &hx)?)?)?;
    if c.has(x) {
        return Ok(None);
    }
    let w: Basic = dummy("w");
    let left: Basic = integrate(
        &pow(&add(&[pow(&w, &n)?, int(1), neg(&mul(&[c, w.clone()])?)?])?, &int(-1))?,
        &w,
    )?;
    let right: Basic = integrate(&normal(&div(&hx, &s)?)?, x)?;
    let c1: Basic = symbol("C1");
    let w_value: Basic = div(&mul(&[f.clone(), exp(&neg(&big_g)?)?])?, &s)?;
    Ok(Some(eq(
        &crate::core::subs::subs(&left, &w, &w_value)?,
        &add(&[right, c1])?,
    )))
}

/// Whether an implicit relation returned for an Abel equation defines
/// solutions of it (`_abel_relation_holds`).
fn abel_relation_holds(
    solution: &Basic,
    c: &crate::solvers::abel::Coefficients,
    x: &Basic,
    f: &Basic,
) -> PolyResult<bool> {
    if !is_eq(solution) {
        return Ok(true);
    }
    let relation: Basic = sub(&solution.args()[0], &solution.args()[1])?;
    crate::solvers::abel::defines_solution(&relation, c, x, f, &symbol("C1"))
}

/// An implicit solution of Abel's equations of the first and second kind
/// in the constant-invariant cases (`abel_ode`).
pub fn abel_ode(equation: &Basic, f: &Basic) -> R2 {
    use crate::solvers::abel::{abel_by_invariants, abel_coefficients, constant_invariant};
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        return aside.solve(abel_ode(&aside.out(equation)?, &aside.out(f)?)?);
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(in_p) = all_coeffs(&big_f, &p, true)?.filter(|c| degree(c) == 1) else {
        return Ok(None);
    };
    let (a1, a0) = (&in_p[0], &in_p[1]);
    // a1(x, y) y' + a0(x, y) = 0
    if !a1.has(&u) {
        let rhs: Basic = normal(&neg(&div(a0, a1)?)?)?;
        let first_kind: Basic = eq(&diff(f, &x, 1)?, &replaced(&rhs, &[(u.clone(), f.clone())])?);
        let coefficients = match abel_coefficients(&first_kind, f) {
            Ok((c, _)) => c,
            Err(PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        if constant_invariant(&coefficients, &x)? != Some(false) {
            let solution: Option<Basic> = abel_first_kind(&rhs, &x, &u, f, f)?;
            // the relation can lose x altogether and imply y' = 0
            if let Some(solution) = solution {
                if abel_relation_holds(&solution, &coefficients, &x, f)? {
                    return Ok(Some(solution));
                }
            }
        }
        // a non-constant invariant: the integrable classes recognised
        // through the invariants
        return abel_by_invariants(equation, f);
    }
    // second kind: a1 linear in y, a0 quadratic in y
    let p1: Option<Vec<Basic>> = all_coeffs(a1, &u, true)?;
    let p0: Option<Vec<Basic>> = all_coeffs(&neg(a0)?, &u, true)?;
    let (Some(p1), Some(p0)) = (p1, p0) else {
        return Ok(None);
    };
    if degree(&p1) != 1 || degree(&p0) > 2 {
        return Ok(None);
    }
    let lead: &Basic = &p1[0];
    let g: Basic = normal(&div(&p1[1], lead)?)?;
    let rhs: Basic = normal(&neg(&div(a0, lead)?)?)?;
    // y + g = 1/w: w' = -(y + g)' w**2 = -(rhs/(y + g) - g') w**2
    let w: Basic = dummy("w");
    let v: Basic = sub(&pow(&w, &int(-1))?, &g)?;
    let w_rhs: Basic = normal(&neg(&mul(&[
        sub(
            &mul(&[replaced(&rhs, &[(u.clone(), v)])?, w.clone()])?,
            &diff(&g, &x, 1)?,
        )?,
        pow(&w, &int(2))?,
    ])?)?)?;
    let big_w: Basic = function_of("W", &x)?;
    let w_equation: Basic = eq(&diff(&big_w, &x, 1)?, &replaced(&w_rhs, &[(w.clone(), big_w.clone())])?);
    let coefficients = match abel_coefficients(&w_equation, &big_w) {
        Ok((c, _)) => c,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let value: Basic = pow(&add(&[f.clone(), g.clone()])?, &int(-1))?;
    if constant_invariant(&coefficients, &x)? != Some(false) {
        if let Some(solution) = abel_first_kind(&w_rhs, &x, &w, &value, f)? {
            let back: Basic = replace_any(&solution, &[(f.clone(), sub(&pow(&big_w, &int(-1))?, &g)?)])?;
            if abel_relation_holds(&back, &coefficients, &x, &big_w)? {
                return Ok(Some(solution));
            }
        }
    }
    let Some(first_kind) = abel_by_invariants(&w_equation, &big_w)?.filter(is_eq) else {
        return Ok(None);
    };
    let back: Vec<(Basic, Basic)> = vec![(big_w, value)];
    Ok(Some(eq(
        &crate::core::subs::subs_mapping(&first_kind.args()[0], &back)?,
        &crate::core::subs::subs_mapping(&first_kind.args()[1], &back)?,
    )))
}

/// `u' = rhs(x, u)` cubic in `u`, `u` standing for `value`
/// (`_abel_first_kind`).
fn abel_first_kind(rhs: &Basic, x: &Basic, u: &Basic, value: &Basic, _f: &Basic) -> R2 {
    let Some(c) = all_coeffs(&expand(rhs)?, u, true)?.filter(|c| degree(c) == 3) else {
        return Ok(None);
    };
    let (f3, f2) = (&c[0], &c[1]);
    if *f2 == Basic::zero() {
        return chini_for(rhs, x, u, value);
    }
    let shift: Basic = normal(&div(f2, &mul(&[int(3), f3.clone()])?)?)?;
    let v: Basic = dummy("v");
    // u = v - shift: v' = rhs(x, v - shift) + shift'
    let new_rhs: Basic = expand(&add(&[
        replaced(rhs, &[(u.clone(), sub(&v, &shift)?)])?,
        diff(&shift, x, 1)?,
    ])?)?;
    chini_for(&new_rhs, x, &v, &add(&[value.clone(), shift])?)
}

fn chini_for(rhs: &Basic, x: &Basic, u: &Basic, value: &Basic) -> R2 {
    let placeholder: Basic = function_of("Y", x)?;
    let Some(solution) = chini(rhs, x, u, &placeholder)? else {
        return Ok(None);
    };
    Ok(Some(replace_any(&solution, &[(placeholder, value.clone())])?))
}

/// The parametric solution `[Eq(x, X(p)), Eq(y, Y(p))]` of a
/// d'Alembert–Lagrange equation (`lagrange_ode`).
pub fn lagrange_ode(equation: &Basic, f: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    // (the parameter of the solution is named p: with a coefficient p the two
    // were one symbol, and the solution Eq(x, C1/p**2 - 3*p**2/4) was wrong)
    let aside = Aside::new(&[equation.clone(), f.clone()], &["p"], 1);
    if aside.clashing() {
        return match lagrange_ode(&aside.out(equation)?, &aside.out(f)?)? {
            None => Ok(None),
            Some(solved_apart) => Ok(Some(aside.back(&solved_apart)?)),
        };
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(in_u) = all_coeffs(&big_f, &u, true)?.filter(|c| degree(c) == 1) else {
        return Ok(None);
    };
    let rhs: Basic = normal(&neg(&div(&in_u[1], &in_u[0])?)?)?; // y = rhs(x, p)
    let Some(in_x) = all_coeffs(&rhs, &x, true)?.filter(|c| degree(c) == 1) else {
        return Ok(None);
    };
    let (fp, gp) = (&in_x[0], &in_x[1]);
    if fp.has(&x) || gp.has(&x) {
        return Ok(None);
    }
    if normal(&sub(fp, &p)?)? == Basic::zero() {
        return Ok(None); // Clairaut: SymPy's hint
    }
    let parameter: Basic = symbol("p");
    let (fp, gp) = (
        replaced(fp, &[(p.clone(), parameter.clone())])?,
        replaced(gp, &[(p, parameter.clone())])?,
    );
    let big_x: Basic = function_of("X", &parameter)?;
    let denominator: Basic = sub(&parameter, &fp)?;
    let linear: Basic = eq(
        &sub(
            &diff(&big_x, &parameter, 1)?,
            &div(&mul(&[big_x.clone(), diff(&fp, &parameter, 1)?])?, &denominator)?,
        )?,
        &div(&diff(&gp, &parameter, 1)?, &denominator)?,
    );
    let found: Option<Vec<Basic>> = attempt(|| crate::solvers::dsolve::dsolve(&linear, &big_x))?;
    let Some(solved) = found.filter(|v| v.len() == 1).map(|mut v| v.remove(0)) else {
        return Ok(None);
    };
    if solved.args()[0] != big_x {
        return Ok(None);
    }
    let x_value: Basic = solved.args()[1].clone();
    if has_integral(&x_value) {
        return Ok(None);
    }
    Ok(Some(vec![
        eq(&x, &x_value),
        eq(f, &simplify(&add(&[mul(&[x_value, fp])?, gp])?)?),
    ]))
}

/// The general solution of a Riccati equation with rational coefficients
/// through its linear second order equation (`riccati_ode`).
pub fn riccati_ode(equation: &Basic, f: &Basic, special_values: bool) -> R2 {
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        return aside.solve(riccati_ode(&aside.out(equation)?, &aside.out(f)?, special_values)?);
    }
    let found: Option<Basic> = riccati(equation, f)?;
    if special_values {
        if let Some(found) = &found {
            let solve = |at: &Basic| -> PolyResult<Vec<Basic>> { solutions_at(at, f, riccati_ode, true) };
            if let Some(cased) =
                crate::solvers::ode_cases::solution_cases(std::slice::from_ref(found), equation, f, &solve)?
            {
                return Ok(cased.into_iter().next());
            }
        }
    }
    Ok(found)
}

type Solver = fn(&Basic, &Basic, bool) -> R2;

fn explicit(solutions: &[Basic], f: &Basic) -> bool {
    !solutions.is_empty()
        && solutions
            .iter()
            .all(|s| is_eq(s) && s.args()[0] == *f && !s.args()[1].has(f))
}

/// The solutions of the equation `at` (an equation with a point of its
/// parameters substituted) by `solver`, and when they are not explicit, or
/// not found, by the classical methods of [`crate::solvers::dsolve::dsolve`]
/// (separable, Bernoulli, linear, exact and homogeneous equations), then by
/// the other first order solvers (`others`: `solver` is not
/// [`dsolve_first_order`]): `y' = x*y**2 - 2*y + 1/(x + 1)` (the point `k =
/// -3` of `y' = x*y**2 + (k + 1)*y - (k + 2)/(x + 1)`) or the linear `y' = x
/// - y` (whose Prelle-Singer solution is implicit). The explicit solutions
/// first; the implicit ones are inverted by the caller (`_solutions_at`).
fn solutions_at(at: &Basic, f: &Basic, solver: Solver, others: bool) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = attempt(|| solver(at, f, true))?.flatten().into_iter().collect();
    if explicit(&found, f) {
        return Ok(found);
    }
    let classical: Vec<Basic> = attempt(|| crate::solvers::dsolve::dsolve(at, f))?.unwrap_or_default();
    if explicit(&classical, f) {
        return Ok(classical);
    }
    if others {
        let first: Vec<Basic> = attempt(|| dsolve_first_order(at, f, true))?
            .flatten()
            .into_iter()
            .collect();
        if explicit(&first, f) {
            return Ok(first);
        }
        if found.is_empty() {
            found = first;
        }
    }
    Ok(if found.is_empty() { classical } else { found })
}

fn riccati(equation: &Basic, f: &Basic) -> R2 {
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(rhs) = explicit_rhs(&big_f, &p)? else {
        return Ok(None);
    };
    let Some(c) = all_coeffs(&expand(&rhs)?, &u, true)?.filter(|c| degree(c) == 2) else {
        return Ok(None);
    };
    let (a, b, cc) = (&c[0], &c[1], &c[2]);
    if ![a, b, cc].iter().all(|e| is_rational_function(e, &x)) {
        return Ok(None);
    }
    let w: Basic = function_of("u", &x)?;
    let linear: Basic = add(&[
        diff(&w, &x, 2)?,
        neg(&mul(&[
            add(&[div(&diff(a, &x, 1)?, a)?, b.clone()])?,
            diff(&w, &x, 1)?,
        ])?)?,
        mul(&[a.clone(), cc.clone(), w.clone()])?,
    ])?;
    // the special functions are recognised at once; Kovacic's algorithm is
    // slow to fail on equations without Liouvillian solutions
    let mut solutions: Option<Vec<Basic>> = attempt(|| crate::solvers::special::special_solutions(&linear, &w))?
        .flatten()
        .filter(|v| !v.is_empty());
    if solutions.is_none() {
        // a single hyperexponential solution, found by an exhaustive search: the second solution is not
        // hyperexponential, it is u1 times an integral (Kovacic's first case), kept unevaluated when it has
        // no closed form. dsolve_linear tried that integral twice up to the time limit and gave up:
        // y' = y + 2*y**2 + c(x), with the rational solution -2*x - 2 - 1/(x - 2), gave no solution after
        // 274 s (sympy/sympy#32046 DR9)
        if let Some(single) = attempt(|| single_hyperexponential(&linear, &w))?.flatten() {
            if let Some(unevaluated) = riccati_with_integral(&single, a, b, &x)? {
                return Ok(Some(eq(f, &unevaluated)));
            }
        }
    }
    if solutions.as_ref().map_or(0, |v| v.len()) < 2 {
        // one special solution only: the basis of dsolve_linear when it has two (at k = -3, y' = x*y**2 -
        // 2*y + 1/(x + 1) has u'' - (1/x - 2)*u' + x*u/(x + 1) = 0, whose only special solution is a
        // hyper((2,), (), x + 1) which reduction of order does not integrate, while dsolve_linear finds (x +
        // 1)*exp(-x) and (x + 1)*(log(x + 1) + 1/(x + 1))*exp(-x))
        let basis: Option<Vec<Basic>> =
            attempt(|| crate::solvers::linear_ode::dsolve_linear(&linear, &w, true, true, false))?
                .filter(|v| !v.is_empty());
        if let Some(basis) = basis {
            if solutions.is_none() || basis.len() >= 2 {
                solutions = Some(basis);
            }
        }
    }
    let Some(solutions) = solutions else {
        return Ok(None);
    };
    let c1: Basic = symbol("C1");
    let u1: &Basic = &solutions[0];
    let u2: Basic = match solutions.get(1) {
        Some(u2) => u2.clone(),
        // a particular solution only: the second by reduction of order, u2 = u1*Integral(W/u1**2) with the
        // Wronskian W = a*exp(Integral(b)) (the particular y = -u1'/(a u1) alone, without a constant, was
        // returned as the general solution: y = 0 for y' = y**2/x - x*y)
        None => match second_solution(u1, a, b, &x)? {
            Some(u2) => u2,
            None => return Ok(None),
        },
    };
    let numerator: Basic = add(&[diff(u1, &x, 1)?, mul(&[c1.clone(), diff(&u2, &x, 1)?])?])?;
    let denominator: Basic = mul(&[a.clone(), add(&[u1.clone(), mul(&[c1, u2])?])?])?;
    let mut value: Basic = div(&neg(&numerator)?, &denominator)?;
    if is_rational_function(&value, &x) {
        value = normal(&value)?;
    }
    Ok(Some(eq(f, &value)))
}

/// A second solution of `u'' - (a'/a + b) u' + a c u = 0` from the solution
/// `u1` by reduction of order, `u1*Integral(W/u1**2)` with the Wronskian `W =
/// a*exp(Integral(b))`; `None` when an integral has no closed form
/// (`_second_solution`).
fn second_solution(u1: &Basic, a: &Basic, b: &Basic, x: &Basic) -> R2 {
    let closed = |e: &Basic| crate::integrals::indefinite::closed_antiderivative(e, x, false, false, None);
    let integral: Option<Basic> = if *b == Basic::zero() {
        Some(Basic::zero())
    } else {
        closed(b)?
    };
    let Some(integral) = integral else {
        return Ok(None);
    };
    let w: Basic = normal(&div(&mul(&[a.clone(), exp(&integral)?])?, &pow(u1, &int(2))?)?)?;
    match closed(&w)? {
        Some(v) if v != Basic::zero() => Ok(Some(mul(&[u1.clone(), v])?)),
        _ => Ok(None),
    }
}

/// The hyperexponential solution of the second order linear equation `linear`
/// in `w` when it has exactly one up to constant factors, found by an
/// exhaustive search ([`crate::solvers::linear_ode::hyperexponential_search`]);
/// `None` otherwise (none, two, or a search which may have missed one)
/// (`_single_hyperexponential`).
fn single_hyperexponential(linear: &Basic, w: &Basic) -> R2 {
    use crate::solvers::linear_ode::{hyperexponential_search, LinearOperator};
    let (found, complete) = hyperexponential_search(&LinearOperator::from_equation(linear, w)?, 200)?;
    if found.len() != 1 || !complete {
        return Ok(None);
    }
    Ok(found.into_iter().next())
}

/// `(R, E)` with `u = R*exp(E)` for a hyperexponential `u` written as a
/// product of a rational function and exponentials; `None` for another form
/// (`_rational_and_exponent`).
fn rational_and_exponent(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let is_exp = |e: &Basic| matches!(e.head(), Head::Function(Function::Exp));
    let mut rational: Vec<Basic> = Vec::new();
    let mut exponents: Vec<Basic> = Vec::new();
    let factors: Vec<Basic> = if u.is_mul() { u.args().to_vec() } else { vec![u.clone()] };
    for factor in factors {
        if is_exp(&factor) {
            exponents.push(factor.args()[0].clone());
        } else if factor.is_pow() && is_exp(&factor.args()[0]) && factor.args()[1].is_integer_value() {
            exponents.push(mul(&[factor.args()[1].clone(), factor.args()[0].args()[0].clone()])?);
        } else if is_rational_function(&factor, x) {
            rational.push(factor);
        } else {
            return Ok(None);
        }
    }
    Ok(Some((normal(&mul(&rational)?)?, expand(&add(&exponents)?)?)))
}

/// Whether Risch's algorithm proves that `f` has no elementary
/// antiderivative (a `NonElementaryIntegral` in its answer), within a tenth of
/// the time limit (`_proved_nonelementary`).
fn proved_nonelementary(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let seconds: Option<f64> = crate::settings::settings().timeout.map(|t| t / 10.0);
    let found: Option<Basic> = crate::timeout::attempt_within(seconds, || {
        crate::integrals::risch::risch::risch_integrate(f, x, None, "log", None, "piecewise")
    })?;
    Ok(found.is_some_and(|e| {
        e.preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NonElementaryIntegral))
    }))
}

/// The general solution `y1 - C1*w/(a*(1 + C1*V))` of the Riccati equation
/// whose linear equation has the single hyperexponential solution `u1`
/// ([`riccati`]): `y1 = -u1'/(a*u1)` is its rational solution, `w = W/u1**2`
/// with the Wronskian `W = a*exp(Integral(b))`, and `V = Integral(w)`, the
/// second solution `u1*V` of the linear equation by reduction of order. Only
/// when `V` has no closed form, kept unevaluated (with a closed form the basis
/// of [`riccati`] writes the solution); `None` otherwise
/// (`_riccati_with_integral`).
fn riccati_with_integral(u1: &Basic, a: &Basic, b: &Basic, x: &Basic) -> R2 {
    let closed = |e: &Basic, seconds: Option<f64>| {
        crate::integrals::indefinite::closed_antiderivative(e, x, false, false, seconds)
    };
    let parts: Option<(Basic, Basic)> = rational_and_exponent(u1, x)?;
    let integral: Option<Basic> = if *b == Basic::zero() {
        Some(Basic::zero())
    } else {
        closed(b, None)?
    };
    let (Some((r, e)), Some(integral)) = (parts, integral) else {
        return Ok(None);
    };
    let slope: Basic = add(&[diff(&r, x, 1)?, mul(&[r.clone(), diff(&e, x, 1)?])?])?;
    let y1: Basic = normal(&div(&neg(&slope)?, &mul(&[a.clone(), r.clone()])?)?)?;
    let exponent: Basic = expand(&sub(&integral, &mul(&[int(2), e])?)?)?;
    let w: Basic = div(
        &mul(&[a.clone(), exp(&exponent)?])?,
        &pow(&crate::polys::polytools::factor(&r, &[], false, true)?, &int(2))?,
    )?;
    // (a short attempt, a tenth of the time limit, at an integral which Risch's algorithm proves not elementary: only a
    // special function writes it, which the methods which are not heuristic find at once. The heuristic search ran to
    // the time limit twice for sympy/sympy#32046 DR9, whose integral has no closed form)
    let seconds: Option<f64> = match crate::settings::settings().timeout {
        Some(t) if proved_nonelementary(&w, x)? => Some(t / 10.0),
        _ => None,
    };
    if closed(&w, seconds)?.is_some() {
        return Ok(None);
    }
    let c1: Basic = symbol("C1");
    let v: Basic = crate::integrals::integral::integral(&w, x, None)?;
    let denominator: Basic = mul(&[a.clone(), add(&[int(1), mul(&[c1.clone(), v])?])?])?;
    Ok(Some(sub(&y1, &div(&mul(&[c1, w])?, &denominator)?)?))
}

/// The candidates `(g(x), h(t))` of a new variable `t = g(x)`, with `x =
/// h(t)`, for coefficients rational in `g`: the exponentials `exp(k*x)`, the
/// sine, cosine and tangent of `x`, `log(x)` and the roots `x**(1/q)` found in
/// the coefficients (`_kernels`; `h` in `t`, the real symbol of the caller,
/// where the Python has a placeholder).
fn kernels(coefficients: &[Basic], x: &Basic, t: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    use crate::functions::elementary::{exponential, inverse};
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    let mut push = |g: Basic, h: Basic| {
        if !found.iter().any(|(known, _)| *known == g) {
            found.push((g, h));
        }
    };
    for node in coefficients.iter().flat_map(|e| e.preorder()) {
        if !is_expr(&node) || !node.has(x) {
            continue;
        }
        match node.head() {
            Head::Function(Function::Exp) => {
                let slope: Basic = normal(&diff(&node.args()[0], x, 1)?)?;
                if slope != Basic::zero() && !slope.has(x) && crate::core::assumptions::is_number(&slope) {
                    push(exp(x)?, exponential::log(t)?);
                }
            }
            Head::Function(Function::Sin) if node.args()[0] == *x => push(node.clone(), inverse::asin(t)?),
            Head::Function(Function::Cos) if node.args()[0] == *x => push(node.clone(), inverse::acos(t)?),
            Head::Function(Function::Tan) if node.args()[0] == *x => push(node.clone(), inverse::atan(t)?),
            Head::Function(Function::Log) if node.args()[0] == *x => push(node.clone(), exp(t)?),
            Head::Pow if node.args()[0] == *x && not_an_integer(&node.args()[1]) => {
                if let Some(r) = node.args()[1].as_rational() {
                    let q: Basic = Basic::integer(crate::numbers::denom(r));
                    push(pow(x, &pow(&q, &int(-1))?)?, pow(t, &q)?);
                }
            }
            _ => {}
        }
    }
    Ok(found)
}

/// The general solution of a Riccati equation `y' = a y**2 + b y + c` whose
/// coefficients are not rational in `x` but become rational in a new variable
/// `t = g(x)` (`exp(x)`, `sin(x)`, `cos(x)`, `tan(x)`, `log(x)`,
/// `x**(1/q)`): `dy/dt = (a y**2 + b y + c)/g'(x)` with rational
/// coefficients in `t` is solved by [`riccati_ode`]; `None` otherwise
/// (`riccati_by_substitution`).
pub fn riccati_by_substitution(equation: &Basic, f: &Basic) -> R2 {
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        return aside.solve(riccati_by_substitution(&aside.out(equation)?, &aside.out(f)?)?);
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(rhs) = explicit_rhs(&big_f, &p)? else {
        return Ok(None);
    };
    let Some(c) = all_coeffs(&expand(&rhs)?, &u, true)?.filter(|c| degree(c) == 2) else {
        return Ok(None);
    };
    if c.iter().all(|e| is_rational_function(e, &x)) {
        return Ok(None);
    }
    riccati_transformed(&c, &x, f)
}

/// The general solution of `y' = a y**2 + b y + c` (`c`: the three
/// coefficients) whose coefficients divided by `g'(x)` are rational
/// functions of `t = g(x)` (one of [`kernels`]): `dy/dt = A y**2 + B y + C`
/// has rational coefficients and is solved by [`riccati`], its solution
/// written back in `x` (`y' + y**2*sin(x) = 2*sin(x)/cos(x)**2` is `dy/dt =
/// y**2 - 2/t**2` in `t = cos(x)`). `None` when no kernel makes them rational
/// or the equation in `t` is not solved (`_riccati_transformed`).
fn riccati_transformed(c: &[Basic], x: &Basic, f: &Basic) -> R2 {
    let mut given: Vec<Basic> = c.to_vec();
    given.push(f.clone());
    let taken: BTreeSet<String> = names_in(&given);
    let t: Basic = crate::core::symbol::Symbol::new(&free_name("t", &taken), &[(Predicate::real, true)]).0;
    let y: Basic = function_of(&free_name("Y", &taken), &t)?;
    for (g, inverse) in kernels(c, x, &t)? {
        let slope: Basic = diff(&g, x, 1)?;
        let mut transformed: Vec<Basic> = Vec::new();
        for coefficient in c {
            let moved: Basic = replaced(&div(coefficient, &slope)?, &[(x.clone(), inverse.clone())])?;
            let value: Basic = normal(&tidy(&without_compositions(&moved)?)?)?;
            if value.has(x) || !is_rational_function(&value, &t) {
                break;
            }
            transformed.push(value);
        }
        if transformed.len() != 3 {
            continue;
        }
        let equation: Basic = eq(
            &diff(&y, &t, 1)?,
            &add(&[
                mul(&[transformed[0].clone(), pow(&y, &int(2))?])?,
                mul(&[transformed[1].clone(), y.clone()])?,
                transformed[2].clone(),
            ])?,
        );
        let Some(found) = attempt(|| riccati(&equation, &y))?.flatten() else {
            continue;
        };
        if !is_eq(&found) || found.args()[0] != y || !is_expr(&found.args()[1]) {
            continue;
        }
        let mut value: Basic = replaced(&found.args()[1], &[(t.clone(), g.clone())])?;
        if g.is_function(Function::Exp) {
            // log(exp(x)) is x for the real x of the equation (the solution is checked by the callers)
            let logarithm: Basic = crate::functions::elementary::exponential::log(&g)?;
            value = replaced(&value, &[(logarithm, x.clone())])?;
        }
        return Ok(Some(eq(f, &tidy(&value)?)));
    }
    Ok(None)
}

/// The implicit solution `y**(1 - n) = v` of Bernoulli's equation
/// `y' = P(x) y + Q(x) y**n` with `n` a rational number which is no integer,
/// `v = (Integral((1 - n) Q mu) + C1)/mu` the solution of the linear
/// `v' = (1 - n)(P v + Q)`, `mu = exp(-(1 - n) Integral(P))`; `None` for
/// another equation or when the integrals have no closed form. The explicit
/// `y = v**(1/(1 - n))` solves the equation only where `v` is on the branch
/// of the root (`v >= 0` for `n = 1/2`): the relation says so
/// (`bernoulli_relation`).
pub fn bernoulli_relation(equation: &Basic, f: &Basic) -> R2 {
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        return aside.solve(bernoulli_relation(&aside.out(equation)?, &aside.out(f)?)?);
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(rhs) = explicit_rhs(&big_f, &p)? else {
        return Ok(None);
    };
    let (mut big_p, mut big_q): (Basic, Basic) = (Basic::zero(), Basic::zero());
    let mut n: Option<Basic> = None;
    for term in terms_of(&expand(&rhs)?) {
        let (coefficient, part) = crate::core::expr::as_independent(&term, &u, false)?;
        if part == u {
            big_p = add(&[big_p, coefficient])?;
        } else if part.is_pow()
            && part.args()[0] == u
            && not_an_integer(&part.args()[1])
            && n.as_ref().map_or(true, |n| *n == part.args()[1])
        {
            n = Some(part.args()[1].clone());
            big_q = add(&[big_q, coefficient])?;
        } else {
            return Ok(None);
        }
    }
    let Some(n) = n.filter(|_| big_q != Basic::zero()) else {
        return Ok(None);
    };
    let k: Basic = sub(&int(1), &n)?;
    let integrating: Basic = if big_p != Basic::zero() {
        integrate(&normal(&mul(&[neg(&k)?, big_p])?)?, &x)?
    } else {
        Basic::zero()
    };
    if has_integral(&integrating) {
        return Ok(None);
    }
    let mu: Basic = powdenest(&exp(&integrating)?)?;
    let quadrature: Basic = integrate(&normal(&mul(&[k.clone(), big_q, mu.clone()])?)?, &x)?;
    if has_integral(&quadrature) {
        return Ok(None);
    }
    let v: Basic = expand(&div(&add(&[quadrature, symbol("C1")])?, &mu)?)?;
    Ok(Some(eq(&pow(f, &k)?, &tidy(&v)?)))
}

/// The Prelle–Singer procedure (`darboux.prelle_singer`).
fn prelle_singer(equation: &Basic, f: &Basic) -> R2 {
    crate::solvers::darboux::prelle_singer(equation, f, 4, None)
}

type Method = fn(&Basic, &Basic) -> R2;

/// The Bernoulli relation, the Riccati, Chini/Abel, Prelle–Singer or
/// Lagrange solution of a first order equation, else `None`
/// (`dsolve_first_order`).
pub fn dsolve_first_order(equation: &Basic, f: &Basic, special_values: bool) -> R2 {
    let aside = Aside::new(&[equation.clone(), f.clone()], &["p"], 1);
    if aside.clashing() {
        return aside.solve(dsolve_first_order(
            &aside.out(equation)?,
            &aside.out(f)?,
            special_values,
        )?);
    }
    let methods: [Method; 6] = [
        bernoulli_relation,
        riccati,
        abel_ode,
        chini_ode,
        riccati_by_substitution,
        prelle_singer,
    ];
    for method in methods {
        if let Some(solution) = attempt(|| method(equation, f))?.flatten() {
            if special_values && is_eq(&solution) {
                let solve = |at: &Basic| -> PolyResult<Vec<Basic>> { solutions_at(at, f, dsolve_first_order, false) };
                if let Some(cased) =
                    crate::solvers::ode_cases::solution_cases(std::slice::from_ref(&solution), equation, f, &solve)?
                {
                    return Ok(cased.into_iter().next());
                }
            }
            return Ok(Some(solution));
        }
    }
    if let Some(parametric) = attempt(|| lagrange_ode(equation, f))?
        .flatten()
        .filter(|v| !v.is_empty())
    {
        return Ok(Some(Basic::new(Head::Tuple, parametric)));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// equations which are not solved for y': Clairaut, d'Alembert-Lagrange,
// solvable for y or for x, and their singular solutions

/// The solutions of `e = 0` for `v` by the port of SymPy's `solve` (every
/// branch it knows, without conditions), none when it gives up within the
/// share `1/divisor` of the time limit (`_solve`).
fn solve(e: &Basic, v: &Basic, divisor: f64) -> PolyResult<Vec<Basic>> {
    let found: Vec<Basic> = attempt_share(divisor, || crate::solvers::solvers::solve_equation_cases(e, v, false))?
        .flatten()
        .unwrap_or_default();
    Ok(found.into_iter().filter(|s| !s.has(v) && !undefined(s)).collect())
}

/// `v` from `F = 0` when `F` is a polynomial of degree one in `v` (its
/// coefficients any expressions free of `v`) (`_linear_solution`).
fn linear_solution(big_f: &Basic, v: &Basic) -> R2 {
    explicit_rhs(big_f, v)
}

/// Whether `F(x, y, p) = 0` is not an equation of degree one in `p = y'`
/// (degree two or more, or `p` under a function)
/// (`_not_solved_for_derivative`).
fn not_solved_for_derivative(big_f: &Basic, p: &Basic) -> PolyResult<bool> {
    Ok(big_f.has(p) && explicit_rhs(big_f, p)?.is_none())
}

/// `sin`, `cos` or `tan` of `asin`, `acos` or `atan` of `z` written without
/// them (SymPy's rules, identities of the principal branches which the core
/// does not apply yet) (`_composition`).
fn composition(outer: Function, inner: &Basic) -> R2 {
    let Head::Function(inverse) = inner.head() else {
        return Ok(None);
    };
    if !matches!(inverse, Function::Asin | Function::Acos | Function::Atan) {
        return Ok(None);
    }
    let z: &Basic = &inner.args()[0];
    let square: Basic = pow(z, &int(2))?;
    let root: Basic = if *inverse == Function::Atan {
        sqrt(&add(&[int(1), square])?)?
    } else {
        sqrt(&sub(&int(1), &square)?)?
    };
    Ok(Some(match (outer, inverse) {
        (Function::Sin, Function::Asin) | (Function::Cos, Function::Acos) | (Function::Tan, Function::Atan) => {
            z.clone()
        }
        (Function::Cos, Function::Asin) | (Function::Sin, Function::Acos) => root,
        (Function::Tan, Function::Asin) | (Function::Sin, Function::Atan) => div(z, &root)?,
        (Function::Tan, Function::Acos) => div(&root, z)?,
        (Function::Cos, Function::Atan) => pow(&root, &int(-1))?,
        _ => return Ok(None),
    }))
}

/// `e` with the trigonometric functions of inverse trigonometric functions
/// written out ([`composition`], `_without_compositions`).
fn without_compositions(e: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in e.preorder() {
        let Head::Function(outer) = node.head() else { continue };
        if !matches!(outer, Function::Sin | Function::Cos | Function::Tan) || rule.iter().any(|(k, _)| *k == node) {
            continue;
        }
        if let Some(value) = composition(*outer, &node.args()[0])? {
            rule.push((node.clone(), value));
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    replaced(e, &rule)
}

/// `e` simplified within a tenth of the time limit (`e` itself when that runs
/// out), the trigonometric functions of inverse ones written out first
/// (`_tidy`).
fn tidy(e: &Basic) -> R {
    let e: Basic = without_compositions(e)?;
    Ok(attempt_share(10.0, || simplify(&e))?.unwrap_or(e))
}

/// The points of the variable at which two forms of a solution are compared
/// (`_COMPARISON_POINTS`).
const COMPARISON_POINTS: [(i64, i64); 6] = [(3, 10), (7, 10), (13, 10), (21, 10), (-2, 5), (-17, 10)];

/// The values of `e` at the comparison points (the other symbols at fixed
/// positive values), `None` where it is not real and reliable
/// (`_real_values`).
fn real_values(e: &Basic, x: &Basic) -> PolyResult<Vec<Option<(f64, f64)>>> {
    let mut others: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s != x).collect();
    others.sort_by_key(|s| name_of(s).to_string());
    let mut values: Vec<Option<(f64, f64)>> = Vec::new();
    for (k, (p, q)) in COMPARISON_POINTS.iter().enumerate() {
        let mut assignment: Vec<(Basic, Basic)> = Vec::new();
        for (j, s) in others.iter().enumerate() {
            assignment.push((s.clone(), rational((5 + 2 * j + k) as i64, 4)?));
        }
        assignment.push((x.clone(), rational(*p, *q)?));
        values.push(
            crate::numeric::reliable_complex(e, 20, &assignment)
                .filter(|(re, im)| im.abs() <= 1e-12 * (1.0 + re.abs())),
        );
    }
    Ok(values)
}

/// Whether `a` and `b` agree at the comparison points where both are real
/// (two of them at least), and are real at the same ones: two forms of one
/// real solution (`2*sqrt(x)` and `2/sqrt(1/x)`) (`_same_real_function`).
fn same_real_function(a: &Basic, b: &Basic, x: &Basic) -> PolyResult<bool> {
    if a == b {
        return Ok(true);
    }
    let mut common: usize = 0;
    for (za, zb) in real_values(a, x)?.into_iter().zip(real_values(b, x)?) {
        match (za, zb) {
            (None, None) => {}
            (Some(za), Some(zb)) => {
                if (za.0 - zb.0).hypot(za.1 - zb.1) > 1e-10 * (1.0 + za.0.hypot(za.1)) {
                    return Ok(false);
                }
                common += 1;
            }
            _ => return Ok(false),
        }
    }
    Ok(common >= 2)
}

fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

/// `radsimp(e)` tidied, `None` when it cannot take `e`.
fn rationalised(e: &Basic) -> R2 {
    let found = crate::simplify::radsimp::radsimp(e, true, 4).and_then(|r| tidy(&r));
    match found {
        Ok(v) => Ok(Some(v)),
        Err(err) if failure(&err) => Ok(None),
        Err(err) => Err(err),
    }
}

/// `e` or a shorter form of it with the same real values: `+-sqrt` of its
/// square simplified (`sqrt(1 - x**2)` for `sqrt(-1/(x**2 - 1))*(1 -
/// x**2)`), the denominators rationalised (`_shorter_real_form`).
fn shorter_real_form(e: &Basic, x: &Basic) -> R {
    let mut candidates: Vec<Basic> = Vec::new();
    if e.preorder()
        .iter()
        .any(|n| n.is_pow() && is(&n.args()[1], Predicate::integer) != Some(true))
    {
        let square: Basic = tidy(&pow(e, &int(2))?)?;
        let root: Basic = sqrt(&square)?;
        candidates.push(root.clone());
        candidates.push(neg(&root)?);
        candidates.extend(rationalised(e)?);
    }
    let mut best: Basic = e.clone();
    for candidate in candidates {
        if undefined(&candidate) || ops(&candidate)? >= ops(&best)? {
            continue;
        }
        if same_real_function(&candidate, e, x)? {
            best = candidate;
        }
    }
    Ok(best)
}

/// The side of an implicit solution `relation = C1` in `x` and `y` (the
/// function or a symbol for it), shorter: the additive constants dropped
/// (`C1` absorbs them), the denominators rationalised when that is shorter
/// (`_tidy_relation`).
fn tidy_relation(relation: &Basic, x: &Basic, y: &Basic) -> R {
    let mut relation: Basic = relation.clone();
    let terms: Vec<Basic> = terms_of(&relation);
    let mut kept: Vec<Basic> = terms.iter().filter(|t| t.has(x) || t.has(y)).cloned().collect();
    if !kept.is_empty() && kept.len() < terms.len() {
        relation = if kept.len() > 1 {
            crate::core::add::raw_add(kept)
        } else {
            kept.remove(0)
        };
        relation = tidy(&relation)?;
    }
    if let Some(shorter) = rationalised(&relation)? {
        if !undefined(&shorter) && ops(&shorter)? < ops(&relation)? {
            return Ok(shorter);
        }
    }
    Ok(relation)
}

/// Whether a solution derived here solves the equation: an explicit one at
/// the real sample points where it is real
/// ([`crate::solvers::implicit_forms::holds_wherever_real`]: the singular `y
/// = sqrt(1 - x**2)` of `y = x*y' + sqrt(1 + y'**2)` is a solution on `(-1,
/// 1)`, not for complex values at `x > 1`), an implicit one when
/// `check_ode_solution_locally` does not refute it (`_holds`).
fn holds(equation: &Basic, solution: &Basic, f: &Basic) -> PolyResult<bool> {
    let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
    if lhs == f && is_expr(rhs) && !rhs.has(f) {
        return crate::solvers::implicit_forms::holds_wherever_real(equation, f, rhs);
    }
    if !is_expr(equation) && !is_eq(equation) {
        return Ok(false);
    }
    let limit: Option<f64> = timeout().map(|t| t / 4.0);
    Ok(crate::solvers::ode::check_ode_solution_locally(equation, solution, f, limit, true)? != Some(false))
}

/// Whether the explicit `f = candidate` is a member of one of the families
/// `general` (a value of its constant `C1`, free of the variable, gives it)
/// (`_member`).
fn member(general: &[Basic], candidate: &Basic, f: &Basic) -> PolyResult<bool> {
    let x: &Basic = &f.args()[0];
    for solution in general {
        if !is_eq(solution) || !solution.args().iter().all(is_expr) {
            continue;
        }
        let constants: Vec<Basic> = constants_of(solution);
        if constants.len() != 1 {
            continue;
        }
        let c: &Basic = &constants[0];
        let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
        let rule: [(Basic, Basic); 1] = [(f.clone(), candidate.clone())];
        let values: Vec<Basic> = if rhs == c && !lhs.has(c) {
            // a relation Eq(R, C1): the value of R on the candidate
            vec![replaced(lhs, &rule)?]
        } else {
            solve(&replaced(&sub(lhs, rhs)?, &rule)?, c, 10.0)?
        };
        for value in values {
            if !tidy(&value)?.has(x) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The integration constants `C1, C2, ...` in `e` (`_constants_of`).
fn constants_of(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|s| !matches!(s.head(), Head::Dummy(..)) && is_constant_name(name_of(s)))
        .collect();
    found.sort_by_key(|s| name_of(s).to_string());
    found
}

/// The general solution `y = C1*x + g(C1)` of Clairaut's equation `y = x*y' +
/// g(y')`, followed by its singular solutions, the envelope of the family: `y
/// = x*p + g(p)` with `x + g'(p) = 0` solved for `p` (each branch checked);
/// `None` for another equation (`clairaut_ode`).
pub fn clairaut_ode(equation: &Basic, f: &Basic) -> Solutions {
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        return match clairaut_ode(&aside.out(equation)?, &aside.out(f)?)? {
            None => Ok(None),
            Some(apart) => Ok(Some(aside.back(&apart)?)),
        };
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(g) = clairaut_function(&big_f, &x, &u, &p)? else {
        return Ok(None);
    };
    let c1: Basic = symbol("C1");
    let line: Basic = add(&[mul(&[c1.clone(), x])?, replaced(&g, &[(p, c1)])?])?;
    let mut found: Vec<Basic> = vec![eq(f, &line)];
    let singular: Vec<Basic> = singular_solutions(equation, f, &found)?;
    found.extend(singular);
    Ok(Some(found))
}

/// `g(p)` of Clairaut's equation `F = 0`, `y = x*p + g(p)` (`None` for
/// another equation) (`_clairaut_function`).
fn clairaut_function(big_f: &Basic, x: &Basic, u: &Basic, p: &Basic) -> R2 {
    let Some(phi) = linear_solution(big_f, u)? else {
        return Ok(None);
    };
    let Some(in_x) = all_coeffs(&phi, x, true)?.filter(|c| degree(c) == 1) else {
        return Ok(None);
    };
    let (slope, g) = (&in_x[0], &in_x[1]);
    if normal(&sub(slope, p)?)? != Basic::zero() || g.has(x) || !g.has(p) {
        return Ok(None);
    }
    Ok(Some(g.clone()))
}

/// The candidates `y = x*p + g(p)` with `x + g'(p) = 0` of the envelope of
/// the lines of Clairaut's equation (`_clairaut_envelope`).
fn clairaut_envelope(g: &Basic, x: &Basic, p: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for value in solve(&normal(&add(&[x.clone(), diff(g, p, 1)?])?)?, p, 1.0)? {
        let at: Basic = add(&[mul(&[x.clone(), value.clone()])?, replaced(g, &[(p.clone(), value)])?])?;
        let candidate: Basic = shorter_real_form(&tidy(&at)?, x)?;
        if !undefined(&candidate) && candidate.has(x) {
            found.push(candidate);
        }
    }
    Ok(found)
}

/// The lines `y = p0*x + G(p0)` of a d'Alembert-Lagrange equation `y =
/// x*F(y') + G(y')` for the constant roots `p0` of `p = F(p)` (the solutions
/// with `y'` constant, which the linear equation for `x(p)` loses)
/// (`_special_lines`).
fn special_lines(fp: &Basic, gp: &Basic, p: &Basic, x: &Basic, f: &Basic) -> PolyResult<Vec<Basic>> {
    let mut known: BTreeSet<Basic> = fp.free_symbols();
    known.extend(gp.free_symbols());
    let mut lines: Vec<Basic> = Vec::new();
    for p0 in solve(&normal(&sub(p, fp)?)?, p, 1.0)? {
        if p0.has(x) || p0.free_symbols().iter().any(|s| !known.contains(s)) {
            continue;
        }
        let value: Basic = replaced(gp, &[(p.clone(), p0.clone())])?;
        if undefined(&value) {
            continue;
        }
        let line: Basic = eq(f, &tidy(&add(&[mul(&[p0, x.clone()])?, value])?)?);
        if !lines.contains(&line) {
            lines.push(line);
        }
    }
    Ok(lines)
}

/// The implicit solutions `Phi(x, P_i(x, y)) = C1` from a first integral
/// `Phi(x, p) = C1` in the slope `p = y'` (in the symbol `slope`) of an
/// equation `F(x, y, p) = 0`, with the branches `p = P_i(x, y)` of `F = 0`
/// (one or two of them: three roots or more are not written out); `None` when
/// `F` is not solved for `p` (`_relations_through_slope`).
fn relations_through_slope(
    first_integral: &Basic,
    slope: &Basic,
    big_f: &Basic,
    p: &Basic,
    u: &Basic,
    f: &Basic,
    c1: &Basic,
) -> Solutions {
    let branches: Vec<Basic> = solve(big_f, p, 4.0)?;
    if branches.is_empty() || branches.len() > 2 {
        return Ok(None);
    }
    let mut relations: Vec<Basic> = Vec::new();
    for branch in branches {
        let relation: Basic = tidy(&replaced(first_integral, &[(slope.clone(), branch)])?)?;
        if undefined(&relation) || !relation.has(u) {
            continue;
        }
        let relation: Basic = tidy_relation(&relation, &f.args()[0], u)?;
        let new: Basic = eq(&replaced(&relation, &[(u.clone(), f.clone())])?, c1);
        if !relations.contains(&new) {
            relations.push(new);
        }
    }
    Ok(Some(relations).filter(|r| !r.is_empty()))
}

/// The solutions of a d'Alembert-Lagrange equation `y = x*F(y') + G(y')`
/// (`F(p) != p`) as implicit relations: the parametric solution `x = X(p,
/// C1)` of [`lagrange_ode`] solved for `C1`, the first integral `C1 = Phi(x,
/// p)`, with `p` the branches `P(x, y)` of `y = x*F(p) + G(p)` (`Eq(Phi(x,
/// P(x, y)), C1)`, one relation per branch), followed by the lines `y = p0*x +
/// G(p0)` for the constant roots of `p0 = F(p0)`, which the parametric
/// solution loses. `None` for another equation, or when the parametric
/// solution is not found or `y = x*F(p) + G(p)` is not solved for `p` (with
/// three roots or more: the parametric solution of [`lagrange_ode`] is the
/// answer then) (`dalembert_ode`).
pub fn dalembert_ode(equation: &Basic, f: &Basic) -> Solutions {
    let aside = Aside::new(&[equation.clone(), f.clone()], &["p"], 1);
    if aside.clashing() {
        return match dalembert_ode(&aside.out(equation)?, &aside.out(f)?)? {
            None => Ok(None),
            Some(apart) => Ok(Some(aside.back(&apart)?)),
        };
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(phi) = linear_solution(&big_f, &u)? else {
        return Ok(None);
    };
    let Some(in_x) = all_coeffs(&phi, &x, true)?.filter(|c| degree(c) == 1) else {
        return Ok(None);
    };
    let (fp, gp) = (&in_x[0], &in_x[1]);
    if fp.has(&x) || gp.has(&x) || normal(&sub(fp, &p)?)? == Basic::zero() {
        return Ok(None);
    }
    let Some(parametric) = lagrange_ode(equation, f)? else {
        return Ok(None);
    };
    let (parameter, c1) = (symbol("p"), symbol("C1"));
    let curve: &Basic = &parametric[0];
    if !is_eq(curve) || !is_expr(&curve.args()[1]) {
        return Ok(None);
    }
    let Some(first_integral) = linear_solution(&sub(&x, &curve.args()[1])?, &c1)? else {
        return Ok(None);
    };
    let Some(relations) = relations_through_slope(&first_integral, &parameter, &big_f, &p, &u, f, &c1)? else {
        return Ok(None);
    };
    let mut solutions: Vec<Basic> = Vec::new();
    for r in relations {
        if holds(equation, &r, f)? {
            solutions.push(r);
        }
    }
    if solutions.is_empty() {
        return Ok(None);
    }
    for line in special_lines(fp, gp, &p, &x, f)? {
        if !solutions.contains(&line) && !member(&solutions, &line.args()[1], f)? && holds(equation, &line, f)? {
            solutions.push(line);
        }
    }
    Ok(Some(solutions))
}

/// The solutions of the first order equation `P'(t) = rhs(t, P)` for the
/// slope with a new function `P` of `t` (by `solve_ode`, checked, without the
/// cases of the parameters), and `P(t)` (`_solved_slopes`, `_slope_ode`).
fn solved_slopes(
    rhs: &Basic,
    p: &Basic,
    t: &Basic,
    taken: &BTreeSet<String>,
) -> PolyResult<Option<(Vec<Basic>, Basic)>> {
    let big_p: Basic = function_of(&free_name("P", taken), t)?;
    let slope_equation: Basic = eq(&diff(&big_p, t, 1)?, &replaced(rhs, &[(p.clone(), big_p.clone())])?);
    let found: Vec<Basic> = attempt(|| solve_ode(&slope_equation, &big_p))?.unwrap_or_default();
    Ok(Some((found, big_p)).filter(|(v, _)| !v.is_empty()))
}

/// `solve_ode(ode, y, special_values=False)`.
fn solve_ode(ode: &Basic, y: &Basic) -> PolyResult<Vec<Basic>> {
    crate::solvers::ode::solve_ode(
        ode,
        y,
        2,
        true,
        crate::solvers::ode::default_timeout(),
        false,
        None,
        true,
    )
}

/// The general solution of an equation solvable for `y`, `y = phi(x, y')`,
/// which is neither Clairaut's nor d'Alembert's: its derivative is the first
/// order equation `p' = (p - phi_x)/phi_p` for the slope `p = y'`, solved by
/// `solve_ode`; an explicit slope `p = P(x, C1)` gives `y = phi(x, P(x,
/// C1))`, an implicit one `Phi(x, p) = C1` the relation `Phi(x, p(x, y)) =
/// C1` through the branches of `y = phi(x, p)` (one or two). `None` otherwise
/// (`solvable_for_y_ode`).
pub fn solvable_for_y_ode(equation: &Basic, f: &Basic) -> Solutions {
    let aside = Aside::new(&[equation.clone(), f.clone()], &["P"], 1);
    if aside.clashing() {
        return match solvable_for_y_ode(&aside.out(equation)?, &aside.out(f)?)? {
            None => Ok(None),
            Some(apart) => Ok(Some(aside.back(&apart)?)),
        };
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(phi) = linear_solution(&big_f, &u)?.filter(|phi| phi.has(&p)) else {
        return Ok(None);
    };
    if all_coeffs(&phi, &x, true)?.is_some_and(|c| degree(&c) == 1) {
        return Ok(None); // Clairaut's and d'Alembert's equations
    }
    let phi_p: Basic = normal(&diff(&phi, &p, 1)?)?;
    if phi_p == Basic::zero() {
        return Ok(None);
    }
    let taken: BTreeSet<String> = names_in(&[as_zero(equation)?, f.clone()]);
    let rhs: Basic = normal(&div(&sub(&p, &diff(&phi, &x, 1)?)?, &phi_p)?)?;
    let Some((slopes, big_p)) = solved_slopes(&rhs, &p, &x, &taken)? else {
        return Ok(None);
    };
    let c1: Basic = symbol("C1");
    let mut solutions: Vec<Basic> = Vec::new();
    for slope in slopes {
        let (lhs, rhs) = (&slope.args()[0], &slope.args()[1]);
        if !is_expr(lhs) || !is_expr(rhs) {
            continue;
        }
        if *lhs == big_p && !rhs.has(&big_p) {
            if !rhs.has(&c1) {
                continue;
            }
            let candidate: Basic = eq(f, &tidy(&replaced(&phi, &[(p.clone(), rhs.clone())])?)?);
            if !solutions.contains(&candidate) && holds(equation, &candidate, f)? {
                solutions.push(candidate);
            }
            continue;
        }
        let relation: Basic = replaced(&sub(lhs, rhs)?, &[(big_p.clone(), p.clone())])?;
        let Some(first_integral) = linear_solution(&relation, &c1)? else {
            continue;
        };
        for relation in relations_through_slope(&first_integral, &p, &big_f, &p, &u, f, &c1)?.unwrap_or_default() {
            if !solutions.contains(&relation) && holds(equation, &relation, f)? {
                solutions.push(relation);
            }
        }
    }
    Ok(Some(solutions).filter(|s| !s.is_empty()))
}

/// The general solution of an equation solvable for `x`, `x = psi(y, y')`:
/// its derivative with respect to `y` is the first order equation `dp/dy =
/// (1/p - psi_y)/psi_p` for the slope `p`, solved by `solve_ode`; an explicit
/// slope `p = P(y, C1)` gives the relation `x = psi(y, P(y, C1))`, an implicit
/// one `Phi(y, p) = C1` the relation `Phi(y, p(x, y)) = C1` through the
/// branches of `x = psi(y, p)` (one or two). `None` otherwise
/// (`solvable_for_x_ode`).
pub fn solvable_for_x_ode(equation: &Basic, f: &Basic) -> Solutions {
    let aside = Aside::new(&[equation.clone(), f.clone()], &["P", "t"], 1);
    if aside.clashing() {
        return match solvable_for_x_ode(&aside.out(equation)?, &aside.out(f)?)? {
            None => Ok(None),
            Some(apart) => Ok(Some(aside.back(&apart)?)),
        };
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    let Some(psi) = linear_solution(&big_f, &x)?.filter(|psi| psi.has(&p)) else {
        return Ok(None);
    };
    let psi_p: Basic = normal(&diff(&psi, &p, 1)?)?;
    if psi_p == Basic::zero() {
        return Ok(None);
    }
    let mut taken: BTreeSet<String> = names_in(&[as_zero(equation)?, f.clone()]);
    let t_name: String = free_name("t", &taken);
    let t: Basic = symbol(&t_name);
    let slope_rhs: Basic = normal(&div(&sub(&pow(&p, &int(-1))?, &diff(&psi, &u, 1)?)?, &psi_p)?)?;
    let rhs: Basic = replaced(&slope_rhs, &[(u.clone(), t.clone())])?;
    taken.insert(t_name);
    let Some((slopes, big_p)) = solved_slopes(&rhs, &p, &t, &taken)? else {
        return Ok(None);
    };
    let c1: Basic = symbol("C1");
    let mut solutions: Vec<Basic> = Vec::new();
    for slope in slopes {
        let (lhs, rhs) = (&slope.args()[0], &slope.args()[1]);
        if !is_expr(lhs) || !is_expr(rhs) {
            continue;
        }
        if *lhs == big_p && !rhs.has(&big_p) {
            if !rhs.has(&c1) {
                continue;
            }
            let at_u: Basic = replaced(rhs, &[(t.clone(), u.clone())])?;
            let value: Basic = replaced(&replaced(&psi, &[(p.clone(), at_u)])?, &[(u.clone(), f.clone())])?;
            let relation: Basic = eq(&x, &tidy(&value)?);
            if !solutions.contains(&relation) && holds(equation, &relation, f)? {
                solutions.push(relation);
            }
            continue;
        }
        let relation: Basic = replaced(&sub(lhs, rhs)?, &[(big_p.clone(), p.clone())])?;
        let Some(first_integral) = linear_solution(&relation, &c1)? else {
            continue;
        };
        let first_integral: Basic = replaced(&first_integral, &[(t.clone(), u.clone())])?;
        for relation in relations_through_slope(&first_integral, &p, &big_f, &p, &u, f, &c1)?.unwrap_or_default() {
            if !solutions.contains(&relation) && holds(equation, &relation, f)? {
                solutions.push(relation);
            }
        }
    }
    Ok(Some(solutions).filter(|s| !s.is_empty()))
}

/// The factors of the discriminant of `numerator` in `p`, none when the
/// polynomial routines cannot take it.
fn discriminant_factors(numerator: &Basic, p: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::polys::polytools::{factor_list, resultant_expr};
    let found = diff(numerator, p, 1)
        .and_then(|d| resultant_expr(numerator, &d, std::slice::from_ref(p)))
        .and_then(|discriminant| factor_list(&discriminant, &[]));
    match found {
        Ok((_, factors)) => Ok(factors.into_iter().map(|(g, _)| g).collect()),
        Err(err) if failure(&err) => Ok(Vec::new()),
        Err(err) => Err(err),
    }
}

/// The singular solutions of a first order equation `F(x, y, y') = 0` which
/// is not of degree one in `y'`: the curves of its `p`-discriminant (the
/// resultant of `F` and `dF/dp` in `p`, for `F` polynomial in `p`; for
/// Clairaut's equation `y = x*p + g(p)` with another `g` the envelope `x +
/// g'(p) = 0`), solved for `y`, which solve the equation where they are real
/// and are no member of the families `general` (no value of their constant
/// gives them). Every candidate is checked; none when there is none
/// (`singular_solutions`).
pub fn singular_solutions(equation: &Basic, f: &Basic, general: &[Basic]) -> PolyResult<Vec<Basic>> {
    let aside = Aside::new(&[equation.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        let out: Vec<Basic> = general.iter().map(|g| aside.out(g)).collect::<PolyResult<_>>()?;
        return aside.back(&singular_solutions(&aside.out(equation)?, &aside.out(f)?, &out)?);
    }
    let (big_f, x, u, p) = derivative_polynomial(equation, f)?;
    if !not_solved_for_derivative(&big_f, &p)? {
        return Ok(Vec::new());
    }
    let mut candidates: Vec<Basic> = Vec::new();
    let (numerator, _) = crate::core::expr::as_numer_denom(&normal(&big_f)?)?;
    if all_coeffs(&numerator, &p, true)?.is_some() {
        for factor in discriminant_factors(&numerator, &p)? {
            if factor.has(&u) {
                for value in solve(&factor, &u, 4.0)? {
                    candidates.push(shorter_real_form(&tidy(&value)?, &x)?);
                }
            }
        }
    } else if let Some(g) = clairaut_function(&big_f, &x, &u, &p)? {
        // not polynomial in p (y = x*p + sqrt(1 + p**2)): the envelope of Clairaut's lines
        candidates = clairaut_envelope(&g, &x, &p)?;
    }
    let mut found: Vec<Basic> = Vec::new();
    'candidates: for candidate in candidates {
        if undefined(&candidate) {
            continue;
        }
        let singular: Basic = eq(f, &candidate);
        for s in general.iter().chain(found.iter()) {
            if is_eq(s) && s.args()[0] == *f && is_expr(&s.args()[1]) {
                let known: &Basic = &s.args()[1];
                if constants_of(known).is_empty() && same_real_function(&candidate, known, &x)? {
                    continue 'candidates;
                }
            }
        }
        if member(general, &candidate, f)? || !holds(equation, &singular, f)? {
            continue;
        }
        found.push(singular);
    }
    Ok(found)
}

/// The solutions of a first order equation which is not of degree one in
/// `y'`: Clairaut's equation ([`clairaut_ode`], with the envelope),
/// d'Alembert-Lagrange equations ([`dalembert_ode`], with the lines), the
/// equations solvable for `y` ([`solvable_for_y_ode`]) or for `x`
/// ([`solvable_for_x_ode`]), then the singular solutions which these miss
/// ([`singular_solutions`]); `None` when none applies (`higher_degree_ode`).
pub fn higher_degree_ode(equation: &Basic, f: &Basic) -> Solutions {
    let (big_f, _, _, p) = derivative_polynomial(equation, f)?;
    if !not_solved_for_derivative(&big_f, &p)? {
        return Ok(None);
    }
    let methods: [fn(&Basic, &Basic) -> Solutions; 4] =
        [clairaut_ode, dalembert_ode, solvable_for_y_ode, solvable_for_x_ode];
    for method in methods {
        let found: Option<Vec<Basic>> = attempt(|| method(equation, f))?.flatten();
        if let Some(mut found) = found.filter(|v| !v.is_empty()) {
            for singular in singular_solutions(equation, f, &found)? {
                if !found.contains(&singular) {
                    found.push(singular);
                }
            }
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// The solutions of a first order equation by the solvers of this module:
/// [`higher_degree_ode`] for an equation not of degree one in `y'`, else
/// [`dsolve_first_order`] without its cases (a parametric solution is left
/// out: it is no `Eq`). `None` when none is found (`first_order_solutions`).
pub fn first_order_solutions(equation: &Basic, f: &Basic) -> Solutions {
    let (big_f, _, _, p) = derivative_polynomial(equation, f)?;
    if not_solved_for_derivative(&big_f, &p)? {
        return higher_degree_ode(equation, f);
    }
    Ok(dsolve_first_order(equation, f, false)?.filter(is_eq).map(|s| vec![s]))
}

/// The solutions of a first order equation as `solve_ode` returns them: the
/// implicit ones made explicit where every branch solves the equation
/// wherever it is defined
/// ([`crate::solvers::implicit_forms::explicit_forms`]; not without
/// `explicit`), and, for an equation not of degree one in `y'`, its singular
/// solutions after the general ones ([`singular_solutions`]). Solutions of
/// another order, and an empty list, are returned as they are
/// (`completed_solutions`).
pub fn completed_solutions(equation: &Basic, solutions: &[Basic], f: &Basic, explicit: bool) -> PolyResult<Vec<Basic>> {
    if solutions.is_empty() {
        return Ok(Vec::new());
    }
    let (big_f, _, _, p) = match derivative_polynomial(equation, f) {
        Ok(parts) => parts,
        Err(PolyError::Value(_)) => return Ok(solutions.to_vec()),
        Err(err) => return Err(err),
    };
    let mut found: Vec<Basic> = if explicit {
        crate::solvers::implicit_forms::explicit_forms(equation, solutions, f)?
    } else {
        solutions.to_vec()
    };
    // (the singular solutions are looked for once: the solvers of this module list them already)
    if not_solved_for_derivative(&big_f, &p)? && found.iter().all(|s| !constants_of(s).is_empty()) {
        for singular in singular_solutions(equation, f, &found)? {
            if !found.contains(&singular) {
                found.push(singular);
            }
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unknown() -> (Basic, Basic, Basic) {
        let x: Basic = symbol("x");
        let f: Basic = function_of("y", &x).unwrap();
        let slope: Basic = diff(&f, &x, 1).unwrap();
        (x, f, slope)
    }

    fn shown(found: &[Basic]) -> Vec<String> {
        found.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn integrals_proved_not_elementary() {
        let x: Basic = symbol("x");
        let proved = |text: &str| proved_nonelementary(&crate::core::parsing::parse(text, true).unwrap(), &x).unwrap();
        assert!(proved("2*exp(-4*x**2 - 7*x)/(x - 2)**4"));
        assert!(!proved("x*exp(x**2)"));
        assert!(!proved("1/(x**2 + 1)"));
    }

    #[test]
    fn compositions_of_the_principal_branches() {
        let z: Basic = symbol("z");
        let inverse: Basic = crate::functions::elementary::inverse::asin(&z).unwrap();
        let value = |f: Function| composition(f, &inverse).unwrap().unwrap().to_string();
        assert_eq!(value(Function::Sin), "z");
        assert_eq!(value(Function::Cos), "sqrt(1 - z**2)");
        assert_eq!(value(Function::Tan), "z/sqrt(1 - z**2)");
        assert_eq!(composition(Function::Sin, &z).unwrap(), None);
    }

    #[test]
    fn riccati_with_an_integral_without_closed_form() {
        // y' = y + 2*y**2 + c(x) with the rational solution -2*x - 2 - 1/(x - 2) (sympy/sympy#32046 DR9)
        let (x, f, p) = unknown();
        let polynomial = |c: &[i64]| {
            let terms: Vec<Basic> = (0i64..)
                .zip(c)
                .map(|(k, v)| mul(&[int(*v), pow(&x, &int(k)).unwrap()]).unwrap())
                .collect();
            add(&terms).unwrap()
        };
        let c: Basic = div(&polynomial(&[-19, -15, 8, 18, -8]), &polynomial(&[4, -4, 1])).unwrap();
        let square: Basic = mul(&[int(2), pow(&f, &int(2)).unwrap()]).unwrap();
        let equation: Basic = sub(&p, &add(&[f.clone(), square, c]).unwrap()).unwrap();
        let _guard = crate::settings::configure(&crate::settings::Changes {
            timeout: Some(3.0),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            riccati_ode(&equation, &f, true).unwrap().unwrap().to_string(),
            "Eq(y(x), -2*C1*exp(-4*x**2 - 7*x)/((x - 2)**4*(2*C1*Integral(2*exp(-4*x**2 - 7*x)/(x - 2)**4, x) + \
             2)) + (-2*x**2 + 2*x + 3)/(x - 2))"
        );
    }

    #[test]
    fn clairaut_with_its_envelope() {
        let (x, f, p) = unknown();
        let square: Basic = pow(&p, &int(2)).unwrap();
        let equation: Basic = eq(&f, &add(&[mul(&[x, p]).unwrap(), square]).unwrap());
        let found: Vec<Basic> = clairaut_ode(&equation, &f).unwrap().unwrap();
        assert_eq!(shown(&found), ["Eq(y(x), C1**2 + C1*x)", "Eq(y(x), -x**2/4)"]);
    }

    #[test]
    fn singular_solution_of_a_quadratic_equation() {
        // y'**2 = 4*y: the parabolas (x + C1)**2 and their envelope y = 0
        let (x, f, p) = unknown();
        let equation: Basic = sub(&pow(&p, &int(2)).unwrap(), &mul(&[int(4), f.clone()]).unwrap()).unwrap();
        let general: Basic = eq(&f, &pow(&add(&[symbol("C1"), x]).unwrap(), &int(2)).unwrap());
        let found: Vec<Basic> = singular_solutions(&equation, &f, &[general]).unwrap();
        assert_eq!(shown(&found), ["Eq(y(x), 0)"]);
    }

    #[test]
    fn bernoulli_with_a_root_is_a_relation() {
        // y' + y = x*sqrt(y)
        let (x, f, p) = unknown();
        let root: Basic = mul(&[x, sqrt(&f).unwrap()]).unwrap();
        let equation: Basic = sub(&add(&[p, f.clone()]).unwrap(), &root).unwrap();
        let found: Basic = bernoulli_relation(&equation, &f).unwrap().unwrap();
        assert_eq!(found.to_string(), "Eq(sqrt(y(x)), C1*exp(-x/2) + x - 2)");
    }
}
