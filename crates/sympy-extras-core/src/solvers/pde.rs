//! Port of `sympy_extras/solvers/pde.py`: partial differential equations: the
//! solver [`pdsolve`], point symmetries, similarity reductions in two
//! independent variables, and the group invariant solutions.
//!
//! [`pdsolve`] dispatches to the methods of the modules `pde_*`: the method of
//! characteristics for first order linear and quasilinear equations and their
//! Cauchy problems ([`crate::solvers::pde_first_order`]), Charpit's complete
//! integrals of nonlinear first order equations ([`crate::solvers::charpit`]),
//! the factorisation of linear operators with constant coefficients
//! ([`crate::solvers::pde_constant`]), the canonical forms of second order
//! equations in two variables ([`crate::solvers::pde_second_order`]); separation
//! of variables is [`crate::solvers::pde_separation`].

#![allow(clippy::mutable_key_type)]

use std::rc::Rc;
use std::sync::Arc;

use crate::core::basic::{Basic, Head, RelOp, UndefinedFunction};
use crate::error::{PolyError, PolyResult};
use crate::solvers::lie::{Jet, JetSpace, Symmetry};
use crate::solvers::names::{free_name, names_in, Aside};
use crate::solvers::undefinedpartials::UndefinedPartials;

type R = PolyResult<Basic>;
type Timeout = Option<f64>;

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
    crate::core::mul::div(a, b)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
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
fn undefined(name: &str) -> Arc<UndefinedFunction> {
    Arc::new(UndefinedFunction::new(name, None, &[]))
}
fn attempt<T>(timeout: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout, f)
}
fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}
/// A genuine `NotImplementedError` (not a part which is not ported yet).
fn is_genuine_not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(crate::error::NOT_PORTED_PREFIX))
}
fn as_zero(equation: &Basic) -> R {
    if is_eq(equation) {
        return sub(&equation.args()[0], &equation.args()[1]);
    }
    Ok(equation.clone())
}
fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    crate::core::function::xreplace_evaluated(e, &rule.iter().cloned().collect())
}

/// The time limit of the settings (`_limit` of the default marker).
pub fn default_timeout() -> Timeout {
    crate::settings::settings().timeout
}

/// The point symmetries of a partial differential equation, sorted by
/// the number of operations (`pde_symmetries`).
pub fn pde_symmetries(
    pde: &Basic,
    u: &Basic,
    degree: u32,
    basis: &[Basic],
    superposition: bool,
) -> PolyResult<Vec<Symmetry>> {
    let found: Vec<Symmetry> = crate::solvers::lie::symmetries(
        std::slice::from_ref(pde),
        std::slice::from_ref(u),
        degree,
        basis,
        superposition,
    )?;
    let mut keyed: Vec<((i64, String), Symmetry)> = Vec::new();
    for s in found {
        let all: Vec<Basic> = s.xi.iter().chain(&s.eta).cloned().collect();
        let ops: i64 = crate::core::function::count_ops(&Basic::new(Head::Tuple, all))?;
        keyed.push(((ops, crate::solvers::second_order::symmetry_repr(&s)), s));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(keyed.into_iter().map(|(_, s)| s).collect())
}

/// A similarity reduction (`Reduction`).
#[derive(Clone, Debug)]
pub struct Reduction {
    pub z: Basic,
    pub variable: Basic,
    pub f: Basic,
    pub solution: Basic,
    pub ode: Basic,
}

impl Reduction {
    /// (`__repr__`)
    pub fn repr(&self) -> String {
        format!("Reduction(z={}, solution={}, ode={})", self.z, self.solution, self.ode)
    }
}

fn dsolve(equation: &Basic, f: &Basic, timeout: Timeout) -> PolyResult<Option<Vec<Basic>>> {
    attempt(timeout, || crate::solvers::dsolve::dsolve(equation, f))
}

/// The solutions of `e = 0` for `v`, natively when linear (`_solve`).
fn solve(e: &Basic, v: &Basic, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    let a: Basic = diff(e, v)?;
    if a != Basic::zero() && !a.has(v) {
        let b: Basic = subs(e, v, &Basic::zero())?;
        if !b.has(v) && !crate::core::logic::is_boolean(&b) {
            return Ok(vec![div(&neg(&b)?, &a)?]);
        }
    }
    Ok(
        attempt(timeout, || crate::solvers::solvers::solve_equation_cases(e, v, false))?
            .flatten()
            .unwrap_or_default(),
    )
}

/// The integration constants `C1, C2, ...` (`_constants`).
fn constants(e: &Basic) -> Vec<Basic> {
    crate::solvers::names::constants_in(e)
}

/// An invariant `z(x)` of the flow on the two independent variables and
/// the parametrizing index (`_invariant_of_flow`).
fn invariant_of_flow(xi: &[Basic], x: &[Basic], timeout: Timeout) -> PolyResult<Option<(usize, Basic)>> {
    let nonzero: Vec<usize> = (0..xi.len()).filter(|i| xi[*i] != Basic::zero()).collect();
    if nonzero.is_empty() {
        return Ok(None);
    }
    if nonzero.len() == 1 {
        let i: usize = nonzero[0];
        return Ok(Some((i, x[1 - i].clone())));
    }
    // prefer a constant xi as the parametrizing direction
    let i: usize = *nonzero
        .iter()
        .min_by_key(|k| (!crate::core::assumptions::is_number(&xi[**k]), xi[**k].to_string()))
        .expect("a nonzero infinitesimal");
    let j: usize = 1 - i;
    let expressions: Vec<Basic> = xi.iter().chain(x).cloned().collect();
    let big_x: Basic = undefined(&free_name("X", &names_in(&expressions))).apply(vec![x[i].clone()])?;
    let rhs: Basic = subs(&div(&xi[j], &xi[i])?, &x[j], &big_x)?;
    let Some(sols) = dsolve(&eq(&diff(&big_x, &x[i])?, &rhs), &big_x, timeout)? else {
        return Ok(None);
    };
    for s in sols {
        let cs: Vec<Basic> = constants(&s);
        if cs.len() != 1 || !is_eq(&s) {
            continue;
        }
        let values: Vec<Basic> = solve(&sub(&s.args()[0], &s.args()[1])?, &cs[0], timeout)?;
        if let Some(first) = values.first() {
            let z: Basic = subs(first, &big_x, &x[j])?;
            return Ok(Some((i, simplify(&z)?)));
        }
    }
    Ok(None)
}

/// Reduce a partial differential equation in two independent variables
/// to an ordinary differential equation with a point symmetry
/// (`similarity_reduction`).
pub fn similarity_reduction(pde: &Basic, u: &Basic, symmetry: &Symmetry, timeout: Timeout) -> PolyResult<Reduction> {
    let jets: Rc<JetSpace> = JetSpace::new(std::slice::from_ref(u))?;
    if jets.q() != 1 {
        return Err(PolyError::Value("one dependent variable is expected".to_string()));
    }
    if jets.p() != 2 {
        return Err(not_implemented(
            "similarity reductions are implemented for two independent variables".to_string(),
        ));
    }
    let x: &[Basic] = &jets.x;
    let usym: Basic = jets.u[0].clone();
    let xi: &[Basic] = &symmetry.xi;
    let eta: &Basic = &symmetry.eta[0];
    if xi.iter().any(|e| e.has(&usym)) {
        return Err(not_implemented(format!(
            "the infinitesimals of the independent variables depend on {}",
            usym
        )));
    }
    if xi.iter().all(|e| *e == Basic::zero()) {
        return Err(not_implemented(
            "the symmetry moves no independent variable: no similarity variable".to_string(),
        ));
    }
    let Some((i, z)) = invariant_of_flow(xi, x, timeout)? else {
        return Err(not_implemented(format!(
            "no invariant of {} was found",
            crate::solvers::second_order::symmetry_repr(symmetry)
        )));
    };
    let j: usize = 1 - i;
    // (names which the equation does not use: with a variable z the invariant
    // and the variable were one symbol)
    let mut expressions: Vec<Basic> = vec![as_zero(pde)?, u.clone(), z.clone()];
    expressions.extend(xi.iter().cloned());
    expressions.push(eta.clone());
    let taken = names_in(&expressions);
    let zsym: Basic = symbol(&free_name("z", &taken));
    let f_function: Arc<UndefinedFunction> = undefined(&free_name("F", &taken));
    let fz: Basic = f_function.clone().apply(vec![zsym.clone()])?;
    // the invariant involving u: du/dx_i = eta/xi^i along the characteristics
    let fzx: Basic = f_function.clone().apply(vec![z.clone()])?;
    let phi: Basic = if *eta == Basic::zero() {
        fzx.clone()
    } else {
        let big_u: Basic = undefined(&free_name("U", &taken)).apply(vec![x[i].clone()])?;
        if xi[i] == Basic::zero() {
            return Err(not_implemented(
                "the characteristic direction has a vanishing infinitesimal".to_string(),
            ));
        }
        // x_j on the characteristic z = const: the root which is x_j again when
        // z is written in the variables (the bug: the first root,
        // -sqrt(x**2 + 8*z)/2 for z = t**2/2 - x**2/8, is -sqrt(t**2), so that
        // the invariant solution of u - u_t + 2*u_x = 0 with
        // t*d/dx + x/4*d/dt + u*x/4*d/du held for t < 0 only)
        let mut xj_found: Option<Basic> = None;
        for candidate in solve(&sub(&z, &zsym)?, &x[j], timeout)? {
            let back: Basic = subs(&candidate, &zsym, &z)?;
            let difference: Option<Basic> = attempt(timeout, || simplify(&sub(&back, &x[j])?))?;
            if difference == Some(Basic::zero()) {
                xj_found = Some(candidate);
                break;
            }
        }
        let Some(xj) = xj_found else {
            return Err(not_implemented(format!(
                "cannot solve the invariant {} for {}",
                z, x[j]
            )));
        };
        let rhs: Basic = crate::core::subs::subs_mapping(
            &div(eta, &xi[i])?,
            &[(usym.clone(), big_u.clone()), (x[j].clone(), xj.clone())],
        )?;
        let Some(sols) = dsolve(&eq(&diff(&big_u, &x[i])?, &rhs), &big_u, timeout)? else {
            return Err(not_implemented(format!(
                "cannot integrate the characteristic equation for {}",
                usym
            )));
        };
        let mut found: Option<Basic> = None;
        for s in sols {
            let cs: Vec<Basic> = constants(&s);
            if cs.len() != 1 || !is_eq(&s) {
                continue;
            }
            found = Some(subs(&subs(&subs(&s.args()[1], &cs[0], &fzx)?, &x[j], &xj)?, &zsym, &z)?);
            break;
        }
        match found {
            Some(p) => p,
            None => {
                return Err(not_implemented(format!(
                    "cannot integrate the characteristic equation for {}",
                    usym
                )));
            }
        }
    };
    // u = phi(x, F(z(x))) substituted, with F_k the derivatives of F
    let equation: Basic = jets.to_jet(&as_zero(pde)?)?;
    let order: usize = jets.order(&equation) as usize;
    let fk: Vec<Basic> = (0..=order).map(|k| dummy(&format!("F_{}", k))).collect();
    let ansatz: Basic = subs(&phi, &fzx, &fk[0])?;
    let dz: Vec<Basic> = x.iter().map(|v| diff(&z, v)).collect::<PolyResult<_>>()?;
    let total = |e: &Basic, m: usize| -> R {
        let mut result: Basic = diff(e, &x[m])?;
        for k in 0..order {
            result = add(&[result, mul(&[diff(e, &fk[k])?, fk[k + 1].clone(), dz[m].clone()])?])?;
        }
        Ok(result)
    };
    let mut values: Vec<(Basic, Basic)> = vec![(usym.clone(), ansatz.clone())];
    let jets_in: Vec<Jet> = jets.jets_in(&equation);
    for (a, multi) in jets_in {
        let mut e: Basic = ansatz.clone();
        for (m, count) in multi.iter().enumerate() {
            for _ in 0..*count {
                e = total(&e, m)?;
            }
        }
        values.push((jets.jet(a, &multi), e));
    }
    let reduced: Basic = replaced(&equation, &values)?;
    // the independent variables eliminated in favour of z
    let Some(mut ode) = eliminate(&reduced, &fk, x, &[j, i], &z, &zsym, timeout)? else {
        return Err(not_implemented(
            "the reduced equation still depends on the independent variables".to_string(),
        ));
    };
    let derivatives: Vec<(Basic, Basic)> = (0..=order)
        .map(|k| {
            let value: Basic = if k > 0 {
                crate::core::function::derivative_node(&fz, &[(zsym.clone(), k as u64)])
            } else {
                fz.clone()
            };
            (fk[k].clone(), value)
        })
        .collect();
    // an overall factor removed (SymPy's factor_list in the derivatives
    // of F, the highest first)
    let mut gens: Vec<Basic> = (1..=order).rev().map(|k| fk[k].clone()).collect();
    gens.push(fk[0].clone());
    match crate::polys::polytools::factor_list(&ode, &gens) {
        Ok((_, factors)) => {
            let relevant: Vec<Basic> = factors
                .iter()
                .filter(|(f, _)| fk.iter().any(|g| f.has(g)))
                .map(|(f, m)| pow(f, m))
                .collect::<PolyResult<_>>()?;
            if relevant.len() == 1 {
                ode = crate::core::function::expand_default(&relevant[0])?;
            }
        }
        Err(PolyError::Polys(..)) => {}
        Err(e) => return Err(e),
    }
    let ode: Basic = replaced(&ode, &derivatives)?;
    Ok(Reduction {
        z,
        variable: zsym,
        f: fz,
        solution: phi,
        ode,
    })
}

/// Whether an infinity or `nan` occurs in the expression.
fn is_undefined(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::ComplexInfinity | Head::NaN | Head::Infinity | Head::NegativeInfinity
        )
    })
}

/// One independent variable substituted by its value in terms of `z`,
/// the coefficients normalized by the leading one (`_eliminate`).
#[allow(clippy::too_many_arguments)]
fn eliminate(
    reduced: &Basic,
    fk: &[Basic],
    x: &[Basic],
    order: &[usize],
    z: &Basic,
    zsym: &Basic,
    timeout: Timeout,
) -> PolyResult<Option<Basic>> {
    let Some(terms) = crate::solvers::lie::polynomial_terms(reduced, fk)? else {
        return Ok(None);
    };
    if terms.is_empty() {
        // every F(z) solves the equation (the invariant of a symmetry along
        // the characteristics of a first order equation): the reduced
        // equation is 0 (the bug: an IndexError, raised out of pdsolve_lie
        // for u_t + x*u_x = 0)
        return Ok(Some(Basic::zero()));
    }
    for &k in order {
        for value in solve(&sub(z, zsym)?, &x[k], timeout)? {
            let coefficients: Vec<Basic> = terms
                .iter()
                .map(|(_, c)| subs(c, &x[k], &value))
                .collect::<PolyResult<_>>()?;
            let Some(leading) = coefficients.first().cloned() else {
                continue;
            };
            if leading == Basic::zero() {
                continue;
            }
            let mut normalized: Vec<Basic> = Vec::new();
            for c in &coefficients {
                let e: Option<Basic> = attempt(timeout, || simplify(&div(c, &leading)?))?;
                match e {
                    // (an infinite quotient: the leading coefficient is zero on
                    // that root, not written 0; the reduced equation of
                    // u - u_t + 2*u_x = 0 by t*d/dx + x/4*d/dt + u*x/4*d/du was
                    // F + zoo*F')
                    Some(e) if !e.free_symbols().iter().any(|s| x.contains(s)) && !is_undefined(&e) => {
                        normalized.push(e)
                    }
                    _ => {
                        normalized.clear();
                        break;
                    }
                }
            }
            if !normalized.is_empty() {
                let mut result: Vec<Basic> = Vec::new();
                for ((monomial, _), c) in terms.iter().zip(normalized) {
                    let mut term: Basic = c;
                    for (f, n) in fk.iter().zip(monomial) {
                        term = mul(&[term, pow(f, &Basic::int(i64::from(*n)))?])?;
                    }
                    result.push(term);
                }
                return Ok(Some(add(&result)?));
            }
        }
    }
    Ok(None)
}

/// Whether `u = value` solves the equation; the unknown at other arguments
/// (`u(x, 0)`) is replaced by `value` there (`check_pde_solution`).
pub fn check_pde_solution(pde: &Basic, u: &Basic, value: &Basic, timeout: Timeout) -> PolyResult<bool> {
    let equation: Basic = as_zero(pde)?;
    // (sympy/sympy#32046 DD5) the unknown at other arguments, u(x, 0), is the solution there (the bug:
    // F(y - x)*exp(-x) - u(0, 0) was found to solve u_x + u_y + u + u(0, 0) = 0, u(0, 0) left a coefficient)
    let mut replacements: Vec<(Basic, Basic)> = crate::solvers::ode::at_the_other_arguments(&equation, u, value)?;
    for d in equation.preorder() {
        if matches!(d.head(), Head::Derivative) && d.args()[0] == *u && !replacements.iter().any(|(k, _)| *k == d) {
            let variables: Vec<(Basic, u64)> = d.args()[1..]
                .iter()
                .map(|pair| {
                    let count: u64 = pair.args()[1].to_string().parse::<u64>().unwrap_or(1);
                    (pair.args()[0].clone(), count)
                })
                .collect();
            replacements.push((d.clone(), crate::core::function::diff(value, &variables)?));
        }
    }
    replacements.push((u.clone(), value.clone()));
    let substituted: Basic = replaced(&equation, &replacements)?;
    if substituted == Basic::zero() {
        return Ok(true);
    }
    // the partial derivatives of an undefined function at compound arguments
    // in one form
    let partials = UndefinedPartials::new();
    Ok(attempt(timeout, || simplify(&partials.forward(&substituted)?))? == Some(Basic::zero()))
}

/// Group invariant solutions of a partial differential equation; a
/// reduction to `0 = 0` (every function of the invariant is a solution, as
/// along the characteristics of a first order equation) gives the solution
/// with an arbitrary function `F` of the invariant. An equation with the
/// unknown at other arguments (`u(x, 0)`, `u(y, x)`: a functional equation)
/// gives `[]` (`pdsolve_lie`).
pub fn pdsolve_lie(
    pde: &Basic,
    u: &Basic,
    given: Option<&[Symmetry]>,
    degree: u32,
    check: bool,
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    // (sympy/sympy#32046 DD5) the unknown at other arguments, u(x, 0), u(y, x): no equation the reductions take
    // (the bug: C1 + Integral(-u(x, 0), x) for u_x + u_y + u(x, 0) = 0, the unknown taken for a source)
    if crate::solvers::ode::at_other_arguments(pde, u) {
        return Ok(Vec::new());
    }
    if given.is_none() {
        let aside = Aside::new(&[pde.clone(), u.clone()], &[], 1);
        if aside.clashing() {
            return aside.back(&pdsolve_lie(
                &aside.out(pde)?,
                &aside.out(u)?,
                None,
                degree,
                check,
                timeout,
            )?);
        }
    }
    let syms: Vec<Symmetry> = match given {
        Some(s) => s.to_vec(),
        None => pde_symmetries(pde, u, degree, &[], false)?,
    };
    let mut solutions: Vec<Basic> = Vec::new();
    let mut seen: Vec<Basic> = Vec::new();
    for sym in &syms {
        let reduction: Reduction = match similarity_reduction(pde, u, sym, timeout) {
            Ok(r) => r,
            Err(e) if is_genuine_not_implemented(&e) => continue,
            Err(e) => return Err(e),
        };
        let mut values: Vec<Basic> = Vec::new();
        if reduction.ode == Basic::zero() {
            // every F(z) gives a solution: the solution with the arbitrary
            // function F
            values.push(reduction.solution.clone());
        } else {
            let Some(ode_solutions) = dsolve(&reduction.ode, &reduction.f, timeout)? else {
                continue;
            };
            for s in ode_solutions {
                if !is_eq(&s) || s.args()[0] != reduction.f {
                    continue;
                }
                let f_value: Basic = subs(&s.args()[1], &reduction.variable, &reduction.z)?;
                let applied: Basic = match reduction.f.head() {
                    Head::Undefined(g) => g.clone().apply(vec![reduction.z.clone()])?,
                    _ => reduction.f.clone(),
                };
                values.push(subs(&reduction.solution, &applied, &f_value)?);
            }
        }
        for value in values {
            if seen.contains(&value) {
                continue;
            }
            seen.push(value.clone());
            if check && !check_pde_solution(pde, u, &value, timeout)? {
                continue;
            }
            solutions.push(eq(u, &value));
        }
    }
    Ok(solutions)
}

/// The general solution of a partial differential equation, empty when none of
/// the methods applies (an equation solved by no method is not an equation
/// without solutions) (`pdsolve`).
///
/// The methods, tried in this order:
///
/// * a first order quasilinear equation: the method of characteristics
///   ([`crate::solvers::pde_first_order::pdsolve_first_order`]), in any number of
///   variables, with an arbitrary function `F` of the first integrals; with
///   `ics` (`(u(x, 0), g(x))`, data on a manifold of dimension `n - 1`), the
///   solution of the Cauchy problem
///   ([`crate::solvers::pde_first_order::cauchy_problem`]);
/// * a nonlinear first order equation in two variables: a complete integral by
///   Charpit's method, with the constants `a`, `b`
///   ([`crate::solvers::charpit::complete_integral`]);
/// * a linear equation with constant coefficients whose operator is a product of
///   first order factors: the sum of their kernels plus a particular solution
///   ([`crate::solvers::pde_constant::pdsolve_constant`]);
/// * a linear second order equation in two variables whose canonical form is
///   factorable (a Laplace invariant zero) or an ordinary differential equation
///   ([`crate::solvers::pde_second_order::pdsolve_second_order`]).
///
/// Every solution is verified by substitution. Initial conditions are taken for
/// first order equations only (`NotImplemented` otherwise).
pub fn pdsolve(equation: &Basic, u: &Basic, ics: &[(Basic, Basic)], timeout: Timeout) -> PolyResult<Vec<Basic>> {
    use crate::solvers::pde_first_order::{cauchy_problem, pdsolve_first_order, quasilinear_equation};
    if crate::solvers::ode::at_other_arguments(equation, u) {
        return Ok(Vec::new());
    }
    let jet = crate::solvers::pde_common::JetEquation::new(equation, u)?;
    if jet.order == 1 {
        if quasilinear_equation(equation, u)?.is_some() {
            if !ics.is_empty() {
                return cauchy_problem(equation, u, ics, timeout);
            }
            return pdsolve_first_order(equation, u, timeout);
        }
        if !ics.is_empty() {
            return Err(not_implemented(
                "initial conditions of a nonlinear first order equation".to_string(),
            ));
        }
        if jet.variables.len() == 2 {
            let found: Option<Basic> = attempt(timeout, || {
                crate::solvers::charpit::complete_integral(equation, u, None)
            })?
            .flatten();
            return Ok(found.into_iter().collect());
        }
        return Ok(Vec::new());
    }
    if !ics.is_empty() {
        return Err(not_implemented(
            "initial conditions are taken for first order equations only".to_string(),
        ));
    }
    if crate::solvers::pde_constant::constant_coefficient_equation(equation, u)?.is_some() {
        let found: Vec<Basic> = crate::solvers::pde_constant::pdsolve_constant(equation, u)?;
        if !found.is_empty() {
            return Ok(found);
        }
    }
    if jet.order == 2 && jet.variables.len() == 2 {
        let found: Option<Vec<Basic>> = attempt(timeout, || {
            crate::solvers::pde_second_order::pdsolve_second_order(equation, u)
        })?;
        return Ok(found.unwrap_or_default());
    }
    Ok(Vec::new())
}
