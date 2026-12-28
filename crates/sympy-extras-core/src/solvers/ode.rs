//! Port of `sympy_extras/solvers/ode.py`: ordinary differential equations
//! through their point symmetries (canonical coordinates, the reduction
//! of the order), the check of a solution as SymPy's `checkodesol`
//! proves it, and `solve_ode`: the classical methods with the first order
//! solvers and the symmetry method as fallbacks.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::core::basic::{Basic, Head, RelOp, UndefinedFunction};
use crate::error::{PolyError, PolyResult};
use crate::solvers::ivp::{apply_conditions, Conditions};
use crate::solvers::kovacic::{failure, replaced};
use crate::solvers::lie::{JetSpace, Symmetry};
use crate::solvers::linear_ode::{has_integral, normal};
use crate::solvers::names::{free_name, is_constant_name, name_of, names_in, Aside};
use crate::solvers::second_order::ode_symmetries;
use crate::solvers::undefinedpartials::UndefinedPartials;

type R = PolyResult<Basic>;
type Timeout = Option<f64>;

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
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn trigsimp(e: &Basic) -> R {
    crate::simplify::trigsimp::trigsimp(e, crate::simplify::trigsimp::Method::Matching)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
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
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn function_of(name: &str, x: &Basic) -> R {
    Arc::new(UndefinedFunction::new(name, None, &[])).apply(vec![x.clone()])
}
fn has_head(e: &Basic, test: fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| test(n.head()))
}
fn has_derivative(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Derivative))
}
fn has_order(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Order))
}

/// The seconds of the quick proof that a residual is zero, before `simplify`
/// (`_QUICK_PROOF_SECONDS`).
const QUICK_PROOF_SECONDS: f64 = 1.0;

/// The time limit of the settings (`_limit` of the default marker).
pub fn default_timeout() -> Timeout {
    crate::settings::settings().timeout
}

fn attempt<T>(timeout: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout, f)
}

/// `f()` with the settings carrying the limit (`_with_limit`).
fn with_limit<T>(timeout: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    let changes = match timeout {
        None => crate::settings::Changes {
            no_timeout: true,
            ..Default::default()
        },
        Some(t) => crate::settings::Changes {
            timeout: Some(t),
            ..Default::default()
        },
    };
    let _guard = crate::settings::configure(&changes)?;
    attempt(timeout, f)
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

fn dsolve(equation: &Basic, f: &Basic, timeout: Timeout) -> PolyResult<Option<Vec<Basic>>> {
    attempt(timeout, || crate::solvers::dsolve::dsolve(equation, f))
}

fn solve(e: &Basic, v: &Basic, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    Ok(
        attempt(timeout, || crate::solvers::solvers::solve_equation_cases(e, v, false))?
            .flatten()
            .unwrap_or_default(),
    )
}

fn integral(e: &Basic, v: &Basic, timeout: Timeout) -> PolyResult<Option<Basic>> {
    Ok(with_limit(timeout, || {
        crate::integrals::indefinite::closed_antiderivative(e, v, true, false, None)
    })?
    .flatten())
}

fn quadrature(e: &Basic, v: &Basic, timeout: Timeout) -> R {
    match integral(e, v, timeout)? {
        Some(found) => Ok(found),
        None => crate::integrals::integral::integral(e, v, None),
    }
}

fn sorted_by_name(symbols: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = symbols.into_iter().collect();
    v.sort_by_key(|s| s.to_string());
    v.dedup();
    v
}

// ---------------------------------------------------------------------------
// the symmetries and the canonical coordinates

/// Functions appearing in the equation (`_natural_basis`).
fn natural_basis(e: &Basic, x: &Basic, ysym: &Basic) -> Vec<Basic> {
    let mut atoms: Vec<Basic> = e
        .preorder()
        .into_iter()
        .filter(|n| matches!(n.head(), Head::Function(_)))
        .collect();
    atoms.sort_by_key(|a| a.to_string());
    let mut found: Vec<Basic> = Vec::new();
    for f in atoms {
        let symbols = f.free_symbols();
        if !(symbols.contains(x) || symbols.contains(ysym)) {
            continue;
        }
        if !found.contains(&f) {
            found.push(f);
        }
    }
    found.truncate(4);
    found
}

fn constants(taken: &[Basic], n: usize) -> Vec<Basic> {
    let mut result: Vec<Basic> = Vec::new();
    let mut k: usize = 1;
    while result.len() < n {
        let c: Basic = symbol(&format!("C{}", k));
        if !taken.contains(&c) {
            result.push(c);
        }
        k += 1;
    }
    result
}

/// An invariant `r(x, y)` of `dy/dx = f(x, y)` (`_first_integral`).
fn first_integral(
    ode_rhs: &Basic,
    big_y: &Basic,
    x: &Basic,
    ysym: &Basic,
    timeout: Timeout,
) -> PolyResult<Option<Basic>> {
    let Some(sol) = dsolve(&eq(&diff(big_y, x, 1)?, ode_rhs), big_y, timeout)? else {
        return Ok(None);
    };
    for candidate in sol {
        let found: Vec<Basic> = candidate
            .free_symbols()
            .into_iter()
            .filter(|c| is_constant_name(name_of(c)))
            .collect();
        if found.len() != 1 || !is_eq(&candidate) {
            continue;
        }
        let values: Vec<Basic> = solve(&sub(&candidate.args()[0], &candidate.args()[1])?, &found[0], timeout)?;
        if let Some(first) = values.first() {
            return Ok(Some(simplify(&subs(first, big_y, ysym)?)?));
        }
    }
    Ok(None)
}

/// Canonical coordinates `(r, s)` of a symmetry (`canonical_coordinates`).
pub fn canonical_coordinates(symmetry: &Symmetry, timeout: Timeout) -> PolyResult<Option<(Basic, Basic)>> {
    let jets: &Rc<JetSpace> = &symmetry.jets;
    if jets.p() != 1 || jets.q() != 1 {
        return Err(PolyError::Value(
            "an ordinary differential equation with one unknown is expected".to_string(),
        ));
    }
    let (x, ysym) = (jets.x[0].clone(), jets.u[0].clone());
    let (xi, eta) = (&symmetry.xi[0], &symmetry.eta[0]);
    if is_zero(xi) && is_zero(eta) {
        return Ok(None);
    }
    let (r, s): (Option<Basic>, Option<Basic>) = if is_zero(xi) {
        (Some(x.clone()), integral(&pow(eta, &int(-1))?, &ysym, timeout)?)
    } else if is_zero(eta) {
        (Some(ysym.clone()), integral(&pow(xi, &int(-1))?, &x, timeout)?)
    } else {
        let big_y: Basic = function_of(&free_name("Y", &names_in(&[xi.clone(), eta.clone()])), &x)?;
        let Some(r) = first_integral(&subs(&div(eta, xi)?, &ysym, &big_y)?, &big_y, &x, &ysym, timeout)? else {
            return Ok(None);
        };
        let s: Option<Basic> = transversal(&r, xi, eta, &x, &ysym, timeout)?;
        (Some(r), s)
    };
    let (Some(r), Some(s)) = (r, s) else {
        return Ok(None);
    };
    if has_integral(&s) {
        return Ok(None);
    }
    let check = attempt(timeout, || -> PolyResult<(Basic, Basic)> {
        Ok((
            simplify(&add(&[
                mul(&[xi.clone(), diff(&r, &x, 1)?])?,
                mul(&[eta.clone(), diff(&r, &ysym, 1)?])?,
            ])?)?,
            simplify(&add(&[
                mul(&[xi.clone(), diff(&s, &x, 1)?])?,
                mul(&[eta.clone(), diff(&s, &ysym, 1)?])?,
                int(-1),
            ])?)?,
        ))
    })?;
    match check {
        Some((a, b)) if is_zero(&a) && is_zero(&b) => Ok(Some((r, s))),
        _ => Ok(None),
    }
}

/// `s` with `X s = 1` (`_transversal`).
fn transversal(
    r: &Basic,
    xi: &Basic,
    eta: &Basic,
    x: &Basic,
    ysym: &Basic,
    timeout: Timeout,
) -> PolyResult<Option<Basic>> {
    let rsym: Basic = dummy("r");
    for (solved, other, coefficient) in [(ysym, x, xi), (x, ysym, eta)] {
        for value in solve(&sub(r, &rsym)?, solved, timeout)? {
            let integrand: Basic = normal(&subs(&pow(coefficient, &int(-1))?, solved, &value)?)?;
            if let Some(s) = integral(&integrand, other, timeout)? {
                return Ok(Some(subs(&s, &rsym, r)?));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// the reduction of the order

/// The reduction of an ordinary differential equation by a symmetry
/// (`ReducedODE`).
#[derive(Clone, Debug)]
pub struct ReducedOde {
    pub r: Basic,
    pub s: Basic,
    pub variable: Basic,
    pub v: Basic,
    pub ode: Basic,
}

impl ReducedOde {
    /// (`__repr__`)
    pub fn repr(&self) -> String {
        format!("ReducedODE(r={}, s={}, ode={})", self.r, self.s, self.ode)
    }
}

/// `expr` simplified, if it does not depend on `symbols` (`_free_of`).
fn free_of(expr: &Basic, symbols: &[Basic], timeout: Timeout) -> PolyResult<Option<Basic>> {
    let depends = |e: &Basic| e.free_symbols().iter().any(|s| symbols.contains(s));
    let mut e: Basic = normal(expr)?;
    if depends(&e) {
        let Some(simplified) = attempt(timeout, || simplify(&e))? else {
            return Ok(None);
        };
        e = simplified;
    }
    Ok(if depends(&e) { None } else { Some(e) })
}

/// Reduce the order with a point symmetry (`reduce_order`).
pub fn reduce_order(ode: &Basic, y: &Basic, symmetry: &Symmetry, timeout: Timeout) -> PolyResult<Option<ReducedOde>> {
    let jets: Rc<JetSpace> = JetSpace::new(std::slice::from_ref(y))?;
    let (x, ysym) = (jets.x[0].clone(), jets.u[0].clone());
    let equation: Basic = jets.to_jet(&as_zero(ode)?)?;
    let n: u32 = jets.order(&equation);
    if n == 0 {
        return Ok(None);
    }
    let Some((r, s)) = canonical_coordinates(symmetry, timeout)? else {
        return Ok(None);
    };
    let leading: Vec<(Basic, Basic)> =
        crate::solvers::lie::leading_derivatives_branch(&jets, std::slice::from_ref(&equation))?;
    let y_n: Basic = jets.jet(0, &[n]);
    let Some(omega) = leading.iter().find(|(k, _)| *k == y_n).map(|(_, v)| v.clone()) else {
        return Ok(None);
    };
    let d_r: Basic = jets.total_derivative(&r, 0)?;
    if is_zero(&d_r) {
        return Ok(None);
    }
    let mut s_k: Vec<Basic> = vec![s.clone()];
    for _ in 0..n {
        let last: Basic = s_k.last().expect("nonempty").clone();
        s_k.push(normal(&div(&jets.total_derivative(&last, 0)?, &d_r)?)?);
    }
    // (names which the equation does not use: y' = r*y + x with a
    // parameter r mixed it with the canonical coordinate)
    let taken = names_in(&[as_zero(ode)?, y.clone(), r.clone(), s.clone()]);
    let rsym: Basic = symbol(&free_name("r", &taken));
    // v_k stands for s^{(k+1)}
    let v_k: Vec<Basic> = (0..n).map(|k| dummy(&format!("v_{}", k))).collect();
    let mut substitutions: Vec<(Basic, Basic)> = Vec::new();
    let mut eliminated: Option<Basic> = None;
    for candidate in [&ysym, &x] {
        let values: Vec<Basic> = solve(&sub(&r, &rsym)?, candidate, timeout)?;
        if let Some(first) = values.first() {
            substitutions.push((candidate.clone(), first.clone()));
            eliminated = Some(candidate.clone());
            break;
        }
    }
    let Some(eliminated) = eliminated else {
        return Ok(None);
    };
    let remaining: Vec<Basic> = [x.clone(), ysym.clone()]
        .into_iter()
        .filter(|s| *s != eliminated)
        .collect();
    for k in 1..n {
        let y_k: Basic = jets.jet(0, &[k]);
        let equation: Basic = sub(&replaced(&s_k[k as usize], &substitutions)?, &v_k[(k - 1) as usize])?;
        let solved: Vec<Basic> = solve(&equation, &y_k, timeout)?;
        let Some(first) = solved.first() else {
            return Ok(None);
        };
        substitutions.push((y_k, first.clone()));
    }
    let mut top: Basic = replaced(&s_k[n as usize], &[(y_n, omega)])?;
    for _ in 0..n {
        let new: Basic = replaced(&top, &substitutions)?;
        if new == top {
            break;
        }
        top = new;
    }
    let Some(mut g) = free_of(&top, &remaining, timeout)? else {
        return Ok(None);
    };
    let v: Basic = function_of(&free_name("v", &taken), &rsym)?;
    let reduced: Basic = if n == 1 {
        sub(&v, &g)?
    } else {
        for k in (1..n).rev() {
            let replacement: Basic = if k > 1 {
                crate::core::function::derivative_node(&v, &[(rsym.clone(), (k - 1) as u64)])
            } else {
                v.clone()
            };
            g = subs(&g, &v_k[(k - 1) as usize], &replacement)?;
        }
        sub(
            &crate::core::function::derivative_node(&v, &[(rsym.clone(), (n - 1) as u64)]),
            &g,
        )?
    };
    Ok(Some(ReducedOde {
        r,
        s,
        variable: rsym,
        v,
        ode: reduced,
    }))
}

// ---------------------------------------------------------------------------
// the check of a solution

/// The variables and counts of a derivative node.
fn variable_counts(d: &Basic) -> Vec<(Basic, u64)> {
    d.args()[1..]
        .iter()
        .map(|pair| {
            let count: u64 = pair.args()[1]
                .as_rational()
                .and_then(|r| u64::try_from(&crate::numbers::numer(r)).ok())
                .unwrap_or(1);
            (pair.args()[0].clone(), count)
        })
        .collect()
}

fn derivatives_in(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        if matches!(node.head(), Head::Derivative) && !found.contains(&node) {
            found.push(node);
        }
    }
    found
}

/// `eq` with `func` replaced by `new` and its derivatives by those of
/// `new` (SymPy's `sub_func_doit`); the function at other arguments, `f(1)`,
/// by `new` there (sympy/sympy#32046 DD4: `C1*sin(x) + C2*cos(x) + f(1)` was
/// found to solve `f'' + f = f(1)`, `f(1)` left as a coefficient)
/// (`_sub_func_doit`).
fn sub_func_doit(e: &Basic, func: &Basic, new: &Basic) -> R {
    let mut values: Vec<(Basic, Basic)> = vec![(func.clone(), new.clone())];
    values.extend(at_the_other_arguments(e, func, new)?);
    let mut reps: Vec<(Basic, Basic)> = values.clone();
    for d in derivatives_in(e) {
        let value: Basic = if d.args()[0] == *func {
            crate::core::function::diff(new, &variable_counts(&d))?
        } else {
            crate::core::function::doit(&replaced(&d, &values)?)?
        };
        if !reps.iter().any(|(k, _)| *k == d) {
            reps.push((d, value));
        }
    }
    replaced(e, &reps)
}

/// The applications in `e` of the undefined function of `func` at other
/// arguments, `f(1)`, each with the value there of the solution `func =
/// value`.
pub(crate) fn at_the_other_arguments(e: &Basic, func: &Basic, value: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for node in e.preorder() {
        if !same_function(&node, func)
            || node == *func
            || node.args().len() != func.args().len()
            || found.iter().any(|(k, _)| *k == node)
        {
            continue;
        }
        let there: HashMap<Basic, Basic> = func.args().iter().cloned().zip(node.args().iter().cloned()).collect();
        let at: Basic = crate::core::function::xreplace_evaluated(value, &there)?;
        found.push((node, at));
    }
    Ok(found)
}

/// Whether `e` is an application of the undefined function of `y`.
fn same_function(e: &Basic, y: &Basic) -> bool {
    match (e.head(), y.head()) {
        (Head::Undefined(f), Head::Undefined(g)) => f == g,
        _ => false,
    }
}

/// The solutions of `e = 0` for `target` (`_solved_for`).
fn solved_for(e: &Basic, target: &Basic, timeout: Timeout) -> PolyResult<Option<Vec<Basic>>> {
    let d: Basic = dummy("f");
    let in_d: Basic = replaced(e, &[(target.clone(), d.clone())])?;
    let found: Option<Vec<Basic>> = attempt(timeout, || {
        crate::solvers::solvers::solve_equation_cases(&in_d, &d, false)
    })?
    .flatten();
    match found {
        None => Ok(None),
        Some(values) => Ok(Some(
            values.iter().map(|v| subs(v, &d, target)).collect::<PolyResult<_>>()?,
        )),
    }
}

/// The solution of `e = 0` for `target` when `e` is linear in it
/// (`_linear_solution`).
fn linear_solution(e: &Basic, target: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let d: Basic = dummy("f");
    let linear: Basic = replaced(e, &[(target.clone(), d.clone())])?;
    let a: Basic = diff(&linear, &d, 1)?;
    if is_zero(&a) || a.has(&d) {
        return Ok(None);
    }
    let b: Basic = subs(&linear, &d, &Basic::zero())?;
    Ok(Some(vec![normal(&neg(&div(&b, &a)?)?)?]))
}

/// Whether `solution` solves the equation, as SymPy's `checkodesol` proves
/// it; `None` when it is not shown, or when the residual vanishes for the
/// positive `x` only (`y = x**2/2` for `y' = sqrt(x**2)`). A solution with
/// special functions is proved through their own differential equations
/// (`special_check`): `x*hyper((a + 1,), (2,), x)` solves Kummer's `x*y'' -
/// x*y' - a*y = 0` (`check_ode_solution`).
pub fn check_ode_solution(
    ode: &Basic,
    solution: &Basic,
    f: &Basic,
    timeout: Timeout,
    solve_for_func: bool,
) -> PolyResult<Option<bool>> {
    let found: Option<bool> = check_ode_solution_locally(ode, solution, f, timeout, solve_for_func)?;
    if found == Some(true) && attempt(timeout, || fails_for_negative(ode, solution, f))? == Some(true) {
        return Ok(None);
    }
    Ok(found)
}

/// [`check_ode_solution`] on the positive independent variables: the proofs
/// take the symbols positive (`sqrt(x**2)` for `x`), and `true` is not
/// withdrawn when the residual is nonzero at a negative one. This is what the
/// solvers ask of their candidates, whose roots and logarithms choose a
/// branch (`check_ode_solution_locally`).
pub fn check_ode_solution_locally(
    ode: &Basic,
    solution: &Basic,
    f: &Basic,
    timeout: Timeout,
    solve_for_func: bool,
) -> PolyResult<Option<bool>> {
    Ok(attempt(timeout, || checkodesol(ode, solution, f, timeout, solve_for_func))?.flatten())
}

/// Whether the residual of a solution proved for `x > 0` has a reliable
/// nonzero value at a negative `x` (the other symbols positive). (The bug:
/// `y = x**2/2` was said to solve `y' = sqrt(x**2)`, which it does for `x >=
/// 0` only.) (`_fails_for_negative`)
fn fails_for_negative(ode: &Basic, solution: &Basic, func: &Basic) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(false);
    }
    let equation: Basic = as_zero(ode)?;
    let x: Basic = match func.args().first() {
        Some(x) if x.is_symbol() => x.clone(),
        _ => return Ok(false),
    };
    if crate::core::expr::is(&x, crate::core::assumptions::Predicate::nonnegative) == Some(true) {
        return Ok(false);
    }
    let value: Basic = if !is_eq(solution) {
        solution.clone()
    } else {
        let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
        if lhs == func && !rhs.has(func) {
            rhs.clone()
        } else if rhs == func && !lhs.has(func) {
            lhs.clone()
        } else {
            let relation: Basic = sub(lhs, rhs)?;
            if has_order(&relation) {
                return Ok(false);
            }
            let order: usize = crate::solvers::ode_cases::ode_order(&equation, func);
            let implicit: Option<Basic> =
                derivatives_substituted(&equation, &Basic::zero(), &relation, func, &x, order, None)?;
            return match implicit {
                None => Ok(false),
                Some(implicit) => Ok(off_the_relation(&implicit, &relation, func, &x, true)? == Some(false)),
            };
        }
    };
    if has_order(&value) {
        return Ok(false);
    }
    let residual: Basic = sub_func_doit(&equation, func, &value)?;
    if has_derivative(&residual) || has_head(&residual, |h| matches!(h, Head::Undefined(_))) {
        return Ok(false);
    }
    let terms: Vec<Basic> = if residual.is_add() {
        residual.args().to_vec()
    } else {
        vec![residual.clone()]
    };
    let symbols: Vec<Basic> = sorted_by_name(residual.free_symbols().into_iter().filter(|s| s.is_symbol()));
    let mut rng = crate::random::PyRandom::from_string(&residual.to_string());
    for _ in 0..RELATION_SAMPLES {
        let point: Vec<(Basic, Basic)> = sample_point(&symbols, &mut rng, Some(&x))?;
        let value_at = |e: &Basic| crate::numeric::reliable_complex(e, 30, &point);
        let Some(r) = value_at(&residual) else { continue };
        let Some(sizes) = terms.iter().map(value_at).collect::<Option<Vec<(f64, f64)>>>() else {
            continue;
        };
        let scale: f64 = sizes.iter().fold(1.0, |m, z| z.0.hypot(z.1).max(m));
        if r.0.hypot(r.1) > 1e-12 * scale {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A random point for the symbols, multiples of `1/4` between `3/4` and
/// `19/4`, that of `negative` with the other sign.
fn sample_point(
    symbols: &[Basic],
    rng: &mut crate::random::PyRandom,
    negative: Option<&Basic>,
) -> PolyResult<Vec<(Basic, Basic)>> {
    symbols
        .iter()
        .map(|s| {
            let sign: i64 = if negative == Some(s) { -1 } else { 1 };
            let p: i64 = rng.randint(3, 19) * sign;
            Ok((
                s.clone(),
                Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(4))?,
            ))
        })
        .collect()
}

fn check_failure(e: &PolyError) -> bool {
    failure(e) || matches!(e, PolyError::Arithmetic(_))
}

/// `False` when the residual has a reliable nonzero value at a sample
/// point of `x > 0` (`_nonzero_residual`).
fn nonzero_residual(residual: &Basic, x: &Basic) -> PolyResult<Option<bool>> {
    if !crate::settings::settings().numerical_checks {
        return Ok(None);
    }
    let condition: Basic = crate::core::relational::gt(x, &Basic::zero())?;
    match crate::integrals::conditions::numerical_verdict(residual, &Basic::zero(), &[], &condition, 3) {
        Ok(Some(false)) => Ok(Some(false)),
        Ok(_) => Ok(None),
        Err(e) if check_failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn checkodesol(
    ode: &Basic,
    solution: &Basic,
    func: &Basic,
    timeout: Timeout,
    solve_for_func: bool,
) -> PolyResult<Option<bool>> {
    if func.args().len() != 1 || !func.args()[0].is_symbol() {
        return Err(PolyError::Value(format!(
            "func must be a function of one variable, not {}",
            func
        )));
    }
    let x: Basic = func.args()[0].clone();
    let (lhs_ode, rhs_ode) = if is_eq(ode) {
        (ode.args()[0].clone(), ode.args()[1].clone())
    } else {
        (ode.clone(), Basic::zero())
    };
    let (mut sol_lhs, mut sol_rhs) = if is_eq(solution) {
        (solution.args()[0].clone(), solution.args()[1].clone())
    } else {
        (func.clone(), solution.clone())
    };
    if is_eq(solution) && sol_rhs == *func {
        std::mem::swap(&mut sol_lhs, &mut sol_rhs);
    }
    let whole: Basic = sub(&lhs_ode, &rhs_ode)?;
    let order: usize = crate::solvers::ode_cases::ode_order(&whole, func);
    let solved: bool = sol_lhs == *func && !sol_rhs.has(func);
    if solved {
        if let Some(verdict) = piecewise_verdict(&whole, &sol_rhs, func, &x, timeout)? {
            return Ok(Some(verdict));
        }
        // (ODE round, task OC) an equation with jumps or point masses in x: the check in the sense of
        // distributions, across the jumps (the bug: a Piecewise solution which jumps where the equation
        // does not allow it was proved branch by branch)
        if has_steps(&whole, &x) {
            if let Some(verdict) = distributional_check(&whole, &sol_rhs, func, None)? {
                return Ok(Some(verdict));
            }
        }
    }
    let relation: Basic = sub(&sol_lhs, &sol_rhs)?;
    if !solved && !has_order(&relation) {
        if let Some(implicit) = derivatives_substituted(&lhs_ode, &rhs_ode, &relation, func, &x, order, timeout)? {
            if off_the_relation(&implicit, &relation, func, &x, false)? == Some(false) {
                return Ok(Some(false));
            }
            if zero_residual(&implicit, func)? {
                return Ok(Some(true));
            }
            if let Some(reduced) = modulo_relation(&implicit, &relation, func, &x, &whole)? {
                if zero_residual(&reduced, func)? {
                    return Ok(Some(true));
                }
            }
        }
    }
    if solve_for_func && !solved {
        if let Some(values) = solved_for(&relation, func, timeout)?.filter(|v| !v.is_empty()) {
            let mut verdicts: Vec<Option<bool>> = Vec::new();
            for value in &values {
                verdicts.push(checkodesol(ode, &eq(func, value), func, timeout, false)?);
            }
            if verdicts.contains(&Some(false)) {
                return Ok(Some(false));
            }
            if verdicts.iter().all(|v| *v == Some(true)) {
                return Ok(Some(true));
            }
        }
    }
    if has_order(&sol_lhs) || has_order(&sol_rhs) {
        return Ok(None);
    }
    let mut residual: Option<Basic> = None;
    // first pass: the solution substituted into the equation
    if sol_lhs == *func {
        let r: Basic = sub_func_doit(&whole, func, &sol_rhs)?;
        if !has_derivative(&r) {
            use crate::solvers::ode_cases::proved_identically_zero;
            // the normal forms first (the bug: the residual of the solution of an Euler equation at a
            // resonance of its parameters, x**2 times powers of x with symbolic exponents, took simplify 20
            // seconds, more than the budget of the cases, which were then missing)
            if proved_identically_zero(&r, QUICK_PROOF_SECONDS)? {
                return Ok(Some(true));
            }
            // and with the symbols positive, as the residual of the derivatives substituted is (the bug: y =
            // (C1 + exp(3*x/2)/3)**2*exp(-x), the Bernoulli solution of y' + y = sqrt(y)*exp(x) where C1 +
            // exp(3*x/2)/3 > 0, was not proved, sqrt((C1 + exp(3*x/2)/3)**2*exp(-x)) left as it is, and
            // solve_ode returned no solution)
            if proved_identically_zero(&crate::simplify::simplify::posify(&r)?.0, QUICK_PROOF_SECONDS)? {
                return Ok(Some(true));
            }
        }
        // (ODE round, task OD) the special functions differentiated by their own equations: the
        // derivatives of hyper, whitw, legendre, ... are functions of shifted parameters, which simplify
        // does not reduce (the solutions of Kummer's equation were all rejected)
        if solves_by_special_odes(&whole, func, &sol_rhs, QUICK_PROOF_SECONDS)? {
            return Ok(Some(true));
        }
        let substituted: Basic = crate::simplify::simplify::besselsimp(&r)?;
        let rewritten: Basic = crate::core::rewriting::rewrite(
            &substituted,
            &[],
            "exp",
            &crate::core::rewriting::RewriteHints::default(),
        )?;
        let simplified: Basic = simplify(&rewritten)?;
        let s: Basic = if !is_zero(&simplified) {
            crate::core::function::expand_with(
                &simplified,
                true,
                crate::core::function::Hints {
                    force: true,
                    ..crate::core::function::Hints::DEFAULT
                },
            )?
        } else {
            Basic::zero()
        };
        residual = Some(r);
        if is_zero(&s) {
            return Ok(Some(true));
        }
    }
    // second pass: the n-th derivatives equal
    let s: Basic = simplify(&add(&[
        trigsimp(&sub(
            &diff(&sol_lhs, &x, order as u64)?,
            &diff(&sol_rhs, &x, order as u64)?,
        )?)?,
        neg(&trigsimp(&lhs_ode)?)?,
        trigsimp(&rhs_ode)?,
    ])?)?;
    if is_zero(&s) {
        return Ok(Some(true));
    }
    if !solved {
        return Ok(None);
    }
    // third pass: the derivatives of the solution substituted
    if let Some(derived) = derivatives_substituted(&lhs_ode, &rhs_ode, &relation, func, &x, order, timeout)? {
        if zero_residual(&derived, func)? {
            return Ok(Some(true));
        }
    }
    match residual {
        None => Ok(None),
        Some(r) => nonzero_residual(&r, &x),
    }
}

/// The verdict on an explicit solution with cases in the parameters (a
/// `Piecewise` whose conditions are free of `x`), branch by branch. The
/// branches used on open sets of the parameters (up to the first whose
/// condition is `True` or made of `Ne` only) must solve the equation
/// identically; at each point named by a condition (`Eq(k, 3)`, or the `Ne(k,
/// 3)` which a later branch takes over), the branch whose condition holds
/// there first is checked against the equation at the point (the `True`
/// after `Ne(k, 3)` is the value at `k = 3`). `None` when the solution is not
/// such a set of cases or a branch is not proved (the residual of the whole
/// is tried then).
///
/// The residual of the whole `Piecewise` is not simplified to zero: the
/// valid `x**(3 - k)*(C1 + Piecewise((x**(k - 3)/(k - 3), Ne(k, 3)), (log(x),
/// True)))` of `x*y' + (k - 3)*y = 1` was not proved and `solve_ode` returned
/// an implicit solution undefined at `k = 3` (`_piecewise_verdict`).
fn piecewise_verdict(
    equation: &Basic,
    rhs: &Basic,
    func: &Basic,
    x: &Basic,
    timeout: Timeout,
) -> PolyResult<Option<bool>> {
    use crate::special_values::{condition_point, replaced as at_values, Point};
    if !has_head(rhs, |h| matches!(h, Head::Piecewise)) {
        return Ok(None);
    }
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(rhs, None)?;
    if !matches!(folded.head(), Head::Piecewise) {
        return Ok(None);
    }
    let pairs: Vec<(Basic, Basic)> = folded
        .args()
        .iter()
        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
        .collect();
    let parts_of = |condition: &Basic, conjunction: bool| -> Vec<Basic> {
        match condition.head() {
            Head::And if conjunction => condition.args().to_vec(),
            Head::Or if !conjunction => condition.args().to_vec(),
            _ => vec![condition.clone()],
        }
    };
    // (branch, point) to check; the empty point is the equation itself
    let mut checks: Vec<(Basic, Point)> = Vec::new();
    let mut points: Vec<Point> = Vec::new();
    let mut generic_full: bool = false;
    for (branch, condition) in &pairs {
        if condition.has(x) || condition.has(func) {
            return Ok(None);
        }
        let disjuncts: Vec<Basic> = parts_of(condition, false);
        let named: Vec<Option<Point>> = disjuncts.iter().map(condition_point).collect::<PolyResult<_>>()?;
        if named.iter().all(|p| p.as_ref().is_some_and(|p| !p.is_empty())) {
            for point in named.into_iter().flatten() {
                if !points.contains(&point) {
                    points.push(point);
                }
            }
            continue;
        }
        if disjuncts.len() > 1 {
            return Ok(None);
        }
        let mut only_ne: bool = true;
        for part in parts_of(condition, true) {
            if matches!(part.head(), Head::Relational(RelOp::Ne)) {
                let point: Option<Point> = condition_point(&crate::core::logic::not_(&part))?;
                let Some(point) = point.filter(|p| !p.is_empty()) else {
                    return Ok(None);
                };
                if !points.contains(&point) {
                    points.push(point);
                }
            } else if !matches!(part.head(), Head::BooleanTrue) {
                only_ne = false;
            }
        }
        if !generic_full {
            checks.push((branch.clone(), Vec::new()));
            generic_full = only_ne;
        }
    }
    if !generic_full {
        // the branches may leave an open set of the parameters out
        return Ok(None);
    }
    for point in points {
        let mut used: Option<Basic> = None;
        for (branch, condition) in &pairs {
            match at_values(condition, &point)?.head() {
                Head::BooleanTrue => {
                    used = Some(branch.clone());
                    break;
                }
                Head::BooleanFalse => {}
                _ => return Ok(None),
            }
        }
        let Some(used) = used else {
            return Ok(None);
        };
        checks.push((used, point));
    }
    let undefined = |e: &Basic| has_head(e, |h| matches!(h, Head::NaN | Head::ComplexInfinity));
    let mut verdicts: Vec<Option<bool>> = Vec::new();
    for (branch, point) in &checks {
        let (at, value) = if point.is_empty() {
            (equation.clone(), branch.clone())
        } else {
            (replaced(equation, point)?, replaced(branch, point)?)
        };
        if undefined(&at) || undefined(&value) {
            return Ok(None);
        }
        verdicts.push(checkodesol(&at, &eq(func, &value), func, timeout, false)?);
    }
    if verdicts.contains(&Some(false)) {
        return Ok(Some(false));
    }
    Ok((!verdicts.is_empty() && verdicts.iter().all(|v| *v == Some(true))).then_some(true))
}

/// The residual with the derivatives of `func` replaced by those of the
/// relation (`_derivatives_substituted`).
#[allow(clippy::too_many_arguments)]
fn derivatives_substituted(
    lhs_ode: &Basic,
    rhs_ode: &Basic,
    relation: &Basic,
    func: &Basic,
    x: &Basic,
    order: usize,
    timeout: Timeout,
) -> PolyResult<Option<Basic>> {
    let mut diffsols: Vec<Option<Basic>> = vec![None; order + 1];
    if relation.has(func) && !has_derivative(relation) {
        if let Some(explicit) = linear_solution(relation, func)? {
            if !explicit[0].has(func) {
                diffsols[0] = Some(explicit[0].clone());
            }
        }
    }
    for i in 1..=order {
        if i == 1 {
            let dr: Basic = diff(relation, x, 1)?;
            let df: Basic = diff(func, x, 1)?;
            let sdf: Option<Vec<Basic>> = match linear_solution(&dr, &df)? {
                Some(v) if !v.is_empty() => Some(v),
                _ => solved_for(&dr, &df, timeout)?,
            };
            let Some(first) = sdf.and_then(|v| v.into_iter().next()) else {
                return Ok(None);
            };
            diffsols[1] = Some(first);
        } else {
            let previous: Basic = diffsols[i - 1].clone().expect("the lower derivative");
            diffsols[i] = Some(diff(&previous, x, 1)?);
        }
    }
    let (mut lhs, mut rhs) = (lhs_ode.clone(), rhs_ode.clone());
    let lowest: usize = if diffsols[0].is_some() { 0 } else { 1 };
    for i in (lowest..=order).rev() {
        let target: Basic = if i > 0 { diff(func, x, i as u64)? } else { func.clone() };
        let value: Basic = diffsols[i].clone().expect("a value");
        lhs = sub_func_doit(&lhs, &target, &value)?;
        rhs = sub_func_doit(&rhs, &target, &value)?;
    }
    Ok(Some(sub(&lhs, &rhs)?))
}

/// Whether `simplify` proves the residual zero (`_zero_residual`).
fn zero_residual(residual: &Basic, func: &Basic) -> PolyResult<bool> {
    // the partial derivatives of undefined functions are written in one form
    if is_zero(&simplify(&UndefinedPartials::new().forward(residual)?)?) {
        return Ok(true);
    }
    let num: Basic = trigsimp(&crate::core::expr::as_numer_denom(residual)?.0)?;
    let d: Basic = dummy("func");
    let num: Basic = replaced(&num, &[(func.clone(), d.clone())])?;
    let (positive, reps) = crate::simplify::simplify::posify(&num)?;
    let reps: Vec<(Basic, Basic)> = reps.into_iter().collect();
    Ok(is_zero(&replaced(
        &replaced(&simplify(&positive)?, &reps)?,
        &[(d, func.clone())],
    )?))
}

/// The first candidate in which `relation` is linear, with its value
/// (`_linear_variable`).
fn linear_variable(relation: &Basic, candidates: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    for v in candidates {
        if !relation.has(v) {
            continue;
        }
        let a: Basic = diff(relation, v, 1)?;
        if is_zero(&a) || a.has(v) {
            continue;
        }
        return Ok(Some((
            v.clone(),
            normal(&div(&neg(&subs(relation, v, &Basic::zero())?)?, &a)?)?,
        )));
    }
    Ok(None)
}

/// The constants of the relation first, then the parameters, then `last`
/// (`_constants_first`).
fn constants_first(relation: &Basic, ode: &Basic, x: &Basic, last: &[Basic]) -> Vec<Basic> {
    let names: Vec<Basic> = sorted_by_name(
        relation
            .free_symbols()
            .into_iter()
            .filter(|s| s.is_symbol() && s != x && !last.contains(s)),
    );
    let taken = ode.free_symbols();
    let mut result: Vec<Basic> = names.iter().filter(|s| !taken.contains(*s)).cloned().collect();
    result.extend(names.iter().filter(|s| taken.contains(*s)).cloned());
    result.extend(last.iter().cloned());
    result
}

/// The residual with a constant of the relation replaced by its value
/// (`_modulo_relation`).
fn modulo_relation(
    residual: &Basic,
    relation: &Basic,
    func: &Basic,
    x: &Basic,
    ode: &Basic,
) -> PolyResult<Option<Basic>> {
    if has_derivative(relation) {
        return Ok(None);
    }
    let y: Basic = dummy("y");
    let big_f: Basic = replaced(relation, &[(func.clone(), y.clone())])?;
    let in_ode = ode.free_symbols();
    let candidates: Vec<Basic> = constants_first(&big_f, ode, x, &[])
        .into_iter()
        .filter(|s| !in_ode.contains(s))
        .collect();
    let Some((v, value)) = linear_variable(&big_f, &candidates)? else {
        return Ok(None);
    };
    if !residual.has(&v) {
        return Ok(None);
    }
    Ok(Some(replaced(
        residual,
        &[(v, replaced(&value, &[(y, func.clone())])?)],
    )?))
}

/// The points of the relation at which an implicit residual is evaluated
/// (`_RELATION_SAMPLES`).
const RELATION_SAMPLES: usize = 4;

/// `False` when the residual of an implicit solution has a reliable
/// nonzero value at a point of the relation (`x` is negative there instead
/// of positive with `negative`) (`_off_the_relation`).
fn off_the_relation(
    residual: &Basic,
    relation: &Basic,
    func: &Basic,
    x: &Basic,
    negative: bool,
) -> PolyResult<Option<bool>> {
    if !crate::settings::settings().numerical_checks || has_derivative(residual) || has_derivative(relation) {
        return Ok(None);
    }
    let y: Basic = dummy("y");
    let big_r: Basic = replaced(residual, &[(func.clone(), y.clone())])?;
    let big_f: Basic = replaced(relation, &[(func.clone(), y.clone())])?;
    if has_head(&big_r, |h| matches!(h, Head::Undefined(_))) {
        return Ok(None);
    }
    let Some((v, value)) = linear_variable(&big_f, &constants_first(&big_f, &big_r, x, &[x.clone(), y.clone()]))?
    else {
        return Ok(None);
    };
    let on_relation: Basic = replaced(&big_r, &[(v.clone(), value.clone())])?;
    let slope: Basic = replaced(&diff(&big_f, &y, 1)?, &[(v.clone(), value.clone())])?;
    let terms: Vec<Basic> = if on_relation.is_add() {
        on_relation.args().to_vec()
    } else {
        vec![on_relation.clone()]
    };
    let mut all_symbols = big_r.free_symbols();
    all_symbols.extend(big_f.free_symbols());
    let symbols: Vec<Basic> = sorted_by_name(all_symbols.into_iter().filter(|s| s.is_symbol() && *s != v));
    let mut rng = crate::random::PyRandom::from_string(&format!("({}, {})", residual, relation));
    let positive_variable: bool = v == *x || v == y;
    for _ in 0..RELATION_SAMPLES {
        let point: Vec<(Basic, Basic)> = sample_point(&symbols, &mut rng, negative.then_some(x))?;
        let value_at = |e: &Basic| crate::numeric::reliable_complex(e, 30, &point);
        let Some(v0) = value_at(&value) else {
            continue;
        };
        let towards: f64 = if negative && v == *x { -v0.0 } else { v0.0 };
        if v0.1 != 0.0 || (positive_variable && towards <= 0.0) {
            continue;
        }
        let d = value_at(&slope);
        let r = value_at(&on_relation);
        let (Some(d), Some(r)) = (d, r) else {
            continue;
        };
        if (d.0 == 0.0 && d.1 == 0.0) || d.1 != 0.0 {
            continue;
        }
        let mut scale: f64 = 1.0;
        for t in &terms {
            match value_at(t) {
                Some(z) if z.1 == 0.0 => scale = scale.max(z.0.abs()),
                _ => {
                    // a complex value: a branch of a logarithm or of a root
                    scale = 0.0;
                    break;
                }
            }
        }
        if scale > 0.0 && r.0.hypot(r.1) > 1e-12 * scale {
            return Ok(Some(false));
        }
    }
    Ok(None)
}

fn verified(ode: &Basic, candidate: &Basic, y: &Basic, timeout: Timeout) -> PolyResult<bool> {
    Ok(check_ode_solution_locally(ode, candidate, y, timeout, true)? == Some(true))
}

// ---------------------------------------------------------------------------
// the solvers

/// Solve the reduced equation and go back (`_solve_reduced`).
fn solve_reduced(
    ode: &Basic,
    y: &Basic,
    reduction: &ReducedOde,
    check: bool,
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    let jets: Rc<JetSpace> = JetSpace::new(std::slice::from_ref(y))?;
    let ysym: Basic = jets.u[0].clone();
    let (rsym, v) = (&reduction.variable, &reduction.v);
    let n: u32 = jets.order(&jets.to_jet(&as_zero(ode)?)?);
    let v_solutions: Vec<Basic> = if n == 1 {
        vec![sub(v, &reduction.ode)?]
    } else {
        let Some(sols) = dsolve(&reduction.ode, v, timeout)? else {
            return Ok(Vec::new());
        };
        sols.iter()
            .filter(|s| is_eq(s) && s.args()[0] == *v)
            .map(|s| s.args()[1].clone())
            .collect()
    };
    let mut results: Vec<Basic> = Vec::new();
    for big_v in v_solutions {
        let s_r: Basic = quadrature(&big_v, rsym, timeout)?;
        let mut taken: Vec<Basic> = s_r.free_symbols().into_iter().collect();
        taken.extend(as_zero(ode)?.free_symbols());
        let c: Basic = constants(&taken, 1).remove(0);
        let lhs: Basic = reduction.s.clone();
        let rhs: Basic = add(&[subs(&s_r, rsym, &reduction.r)?, c])?;
        let mut candidates: Vec<Basic> = Vec::new();
        for value in solve(&sub(&lhs, &rhs)?, &ysym, timeout)? {
            candidates.push(eq(y, &subs(&value, &ysym, y)?));
        }
        if candidates.is_empty() {
            candidates.push(eq(&subs(&lhs, &ysym, y)?, &subs(&rhs, &ysym, y)?));
        }
        for candidate in candidates {
            if check && !verified(ode, &candidate, y, timeout)? {
                continue;
            }
            results.push(candidate);
        }
    }
    Ok(results)
}

/// Whether `y` occurs inside an integral of the equation: a functional of
/// `y`, which the symmetries would take for a parameter (the bug,
/// sympy/sympy#32046 DF3: `y' = Integral(y, (x, 0, 1))` gave `x = C1 +
/// Integral(y'/Integral(y, (x, 0, 1)), x)`, a family of which only `C1 = -1/2`
/// solves the equation) (`_integro_differential`).
fn integro_differential(ode: &Basic, y: &Basic) -> PolyResult<bool> {
    Ok(as_zero(ode)?
        .preorder()
        .iter()
        .any(|i| matches!(i.head(), Head::Integral) && i.preorder().iter().any(|g| same_function(g, y))))
}

/// The free symbols of `e`, sorted by their names.
fn symbols_by_name(e: &Basic) -> Vec<Basic> {
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    symbols.sort_by(|a, b| name_of(a).cmp(name_of(b)));
    symbols
}

/// The branches `y^(n) - g_k = 0` of an equation which is not linear in its
/// leading derivative `y^(n)`, from its solutions `g_k` for it; `None` when it
/// is linear in it (a single branch) or when no solution for it is found
/// (`_branch_equations`).
fn branch_equations(ode: &Basic, y: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let jets: Rc<JetSpace> = JetSpace::new(std::slice::from_ref(y))?;
    let equation: Basic = jets.to_jet(&as_zero(ode)?)?;
    let n: u32 = jets.order(&equation);
    if n == 0 || crate::solvers::lie::linear_leading(&jets, &equation)?.is_some() {
        return Ok(None);
    }
    let leading: Basic = jets.jet(0, &[n]);
    if !equation.free_symbols().contains(&leading) {
        return Ok(None);
    }
    let values: Vec<Basic> = match crate::solvers::lie::solve_for(&equation, &leading) {
        Ok(values) => values,
        Err(e) if failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut branches: Vec<Basic> = Vec::new();
    for value in values {
        if !not_a_branch(&equation, &leading, &value)? {
            branches.push(jets.from_jet(&sub(&leading, &value)?)?);
        }
    }
    Ok(if branches.is_empty() { None } else { Some(branches) })
}

/// Whether `value` is shown not to solve `equation = 0` for `leading`: a
/// reliable nonzero residual at two points of positive coordinates (a
/// candidate of `solve` which squaring brought in) (`_not_a_branch`).
fn not_a_branch(equation: &Basic, leading: &Basic, value: &Basic) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(false);
    }
    let residual: Basic = replaced(equation, &[(leading.clone(), value.clone())])?;
    let symbols: Vec<Basic> = symbols_by_name(&residual);
    let mut rng = crate::random::PyRandom::from_string(&residual.to_string());
    for _ in 0..2 {
        let point: Vec<(Basic, Basic)> = sample_point(&symbols, &mut rng, None)?;
        match crate::numeric::reliable_complex(&residual, 30, &point) {
            Some(r) if r.0.hypot(r.1) >= 1e-12 => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Whether the `solution` of `ode` solves its `branch` on a region: a residual
/// reliably zero at three at least of twelve real sample points of the
/// variable, the constants and the parameters (an implicit solution through
/// its explicit forms, when it has them) (`_covers`).
fn covers(ode: &Basic, branch: &Basic, solution: &Basic, y: &Basic) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(false);
    }
    let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
    if lhs != y {
        for form in explicit_forms(ode, std::slice::from_ref(solution), y)? {
            if form != *solution && covers(ode, branch, &form, y)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if rhs.has(y) {
        return Ok(false);
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for d in derivatives_in(branch) {
        if d.args()[0] == *y {
            let value: Basic = crate::core::function::diff(rhs, &variable_counts(&d))?;
            rule.insert(d, value);
        }
    }
    let residual: Basic = subs(&branch.xreplace(&rule), y, rhs)?;
    let symbols: Vec<Basic> = symbols_by_name(&residual);
    let mut rng = crate::random::PyRandom::from_string(&residual.to_string());
    let mut zeros: usize = 0;
    for _ in 0..12 {
        let mut point: Vec<(Basic, Basic)> = Vec::new();
        for v in &symbols {
            let p: i64 = rng.randint(-19, 19);
            point.push((
                v.clone(),
                Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(4))?,
            ));
        }
        if crate::numeric::reliable_complex(&residual, 30, &point).is_some_and(|r| r.0.hypot(r.1) < 1e-12) {
            zeros += 1;
        }
    }
    Ok(zeros >= 3)
}

/// The solutions of an equation which is not linear in its leading
/// derivative: those of each of its branches ([`branch_equations`]) which
/// solve the equation, `[]` when a branch gives none; a branch which a
/// solution of another one solves is not solved again (the bug,
/// sympy/sympy#32046 DF4: the reduction kept the first root of the leading
/// derivative only, and `y'**(3/2) + 1 = 0` lost its family `C1 + x*(-1 +
/// sqrt(3)*I)/2`) (`_branch_solutions`).
fn branch_solutions(
    ode: &Basic,
    y: &Basic,
    branches: &[Basic],
    degree: u32,
    check: bool,
    timeout: Timeout,
    special_values: bool,
) -> PolyResult<Vec<Basic>> {
    let mut solutions: Vec<Basic> = Vec::new();
    for branch in branches {
        // a family of another branch which solves this one where it is real covers it (sin(C1 + x) for
        // y' = +-sqrt(1 - y**2): sin(C1 - x) would be the same family again)
        let mut covered: bool = false;
        for s in &solutions {
            if covers(ode, branch, s, y)? {
                covered = true;
                break;
            }
        }
        if covered {
            continue;
        }
        let mut found: Vec<Basic> = Vec::new();
        for s in solve_ode_inner(branch, y, degree, check, timeout, 0)? {
            if !check || verified(ode, &s, y, timeout)? {
                found.push(s);
            }
        }
        if found.is_empty() {
            return Ok(Vec::new());
        }
        for s in found {
            if !solutions.contains(&s) {
                solutions.push(s);
            }
        }
    }
    if special_values {
        let solve = |at: &Basic| dsolve_lie(at, y, degree, &[], None, check, timeout, true);
        if let Some(cased) = crate::solvers::ode_cases::solution_cases(&solutions, ode, y, &solve)? {
            return Ok(cased);
        }
    }
    Ok(solutions)
}

/// Solve an ordinary differential equation through its point symmetries.
///
/// An equation which is not linear in its leading derivative is solved for
/// it, and each branch `y^(n) = g_k` on its own: the solutions are those of
/// all the branches which solve the equation, `[]` when a branch has none, a
/// branch which a family of another one solves where it is real being left
/// out (`sin(C1 + x)` solves both branches of `y'**2 + y**2 = 1`; `y'**(3/2) +
/// 1 = 0` has the two families `y = C1 + x*(-1 -+ sqrt(3)*I)/2`; a single
/// branch would be an incomplete answer). An equation with `y` inside an
/// integral (an integro-differential equation) gives `[]`: the integral is no
/// parameter (`dsolve_lie`).
#[allow(clippy::too_many_arguments)]
pub fn dsolve_lie(
    ode: &Basic,
    y: &Basic,
    degree: u32,
    basis: &[Basic],
    given: Option<&[Symmetry]>,
    check: bool,
    timeout: Timeout,
    special_values: bool,
) -> PolyResult<Vec<Basic>> {
    if given.is_none() {
        let mut expressions: Vec<Basic> = vec![ode.clone(), y.clone()];
        expressions.extend(basis.iter().cloned());
        let aside: Aside = Aside::new(&expressions, &[], 1);
        if aside.clashing() {
            let basis: Vec<Basic> = basis.iter().map(|b| aside.out(b)).collect::<PolyResult<_>>()?;
            return aside.back(&dsolve_lie(
                &aside.out(ode)?,
                &aside.out(y)?,
                degree,
                &basis,
                None,
                check,
                timeout,
                special_values,
            )?);
        }
    }
    if integro_differential(ode, y)? {
        return Ok(Vec::new());
    }
    if given.is_none() {
        if let Some(branches) = branch_equations(ode, y)? {
            return branch_solutions(ode, y, &branches, degree, check, timeout, special_values);
        }
    }
    let syms: Vec<Symmetry> = match given {
        Some(given) => given.to_vec(),
        None => {
            let mut syms: Vec<Symmetry> = ode_symmetries(ode, y, degree, basis)?;
            if syms.is_empty() && basis.is_empty() {
                let jets: Rc<JetSpace> = JetSpace::new(std::slice::from_ref(y))?;
                let natural: Vec<Basic> = natural_basis(&jets.to_jet(&as_zero(ode)?)?, &jets.x[0], &jets.u[0]);
                if !natural.is_empty() {
                    syms = ode_symmetries(ode, y, degree, &natural)?;
                }
            }
            syms
        }
    };
    let mut solutions: Vec<Basic> = Vec::new();
    for sym in &syms {
        let Some(reduction) = reduce_order(ode, y, sym, timeout)? else {
            continue;
        };
        for sol in solve_reduced(ode, y, &reduction, check, timeout)? {
            if !solutions.contains(&sol) {
                solutions.push(sol);
            }
        }
        if !solutions.is_empty() {
            break;
        }
    }
    if special_values && given.is_none() {
        let solve = |at: &Basic| dsolve_lie(at, y, degree, basis, None, check, timeout, true);
        if let Some(cased) = crate::solvers::ode_cases::solution_cases(&solutions, ode, y, &solve)? {
            return Ok(cased);
        }
    }
    Ok(solutions)
}

/// Solve an ordinary differential equation: the classical methods (`dsolve`)
/// and, when they fail or take more than `timeout` seconds, the first order
/// solvers for an equation of first order, the reductions of a nonlinear
/// equation of order two or more (`nonlinear_ode::reduced_solutions`: the
/// variables missing, first integrals, inversion and scaling) and the point
/// symmetries ([`dsolve_lie`]).
///
/// `ics` gives initial or boundary conditions as SymPy's `dsolve` takes them,
/// the pairs of `{y(0): 1, y(x).diff(x).subs(x, 0): 0}` (a point may be `oo`):
/// the solutions which satisfy them are returned, with the cases of the
/// parameters, by [`apply_conditions`] (`[]` when none does;
/// `NotImplementedError` when they cannot be applied).
///
/// An implicit solution `F(x, y) = C1` of a first order equation is replaced
/// by its explicit branches when every branch solves the equation wherever it
/// is real (`implicit_forms::explicit_forms`); with `explicit` false the
/// relations are returned as they are (a first integral, as the orbits of
/// `solve_ode_system` want them).
///
/// An equation in which `y` appears at another argument than `x` (`y(1)`, `y(x
/// - 1)`, `Subs(y(x).diff(x), x, 0)`: a functional, delay or boundary value
/// equation) is not an ordinary differential equation the solvers take: `[]`
/// (no solution found) is returned, not a family in which `y(1)` stands for a
/// coefficient. A substitution which gives a derivative at `x`,
/// `Subs(Derivative(y(s), s), s, x)`, is done first (`solve_ode`).
#[allow(clippy::too_many_arguments)]
pub fn solve_ode(
    ode: &Basic,
    y: &Basic,
    degree: u32,
    check: bool,
    timeout: Timeout,
    special_values: bool,
    ics: Option<&Conditions>,
    explicit: bool,
) -> PolyResult<Vec<Basic>> {
    // (sympy/sympy#32046 DD9) a derivative written as a substitution, Subs(Derivative(y(s), s), s, x), done
    let done: Basic = substitutions_done(ode)?;
    let ode: &Basic = &done;
    if let Some(ics) = ics {
        let general: Vec<Basic> = solve_ode(ode, y, degree, check, timeout, special_values, None, explicit)?;
        return apply_conditions(&general, ode, y, ics, timeout, special_values);
    }
    // (sympy/sympy#32046 DD4) the unknown at another argument, y(1), y(x - 1), Subs(y', x, 0): a functional,
    // delay or boundary value equation, which the solvers took for an ODE with y(1) a coefficient (the bug:
    // C1*sin(x) + C2*cos(x) + y(1) for y'' + y = y(1), which solves it only where C1*sin(1) + C2*cos(1) = 0)
    if at_other_arguments(ode, y) {
        return Ok(Vec::new());
    }
    // (the bug: y' = C1*y + x lost its case C1 = 0, a symbol C1 being taken
    // for a constant of the solution)
    let aside: Aside = Aside::new(&[ode.clone(), y.clone()], &[], 1);
    if aside.clashing() {
        return aside.back(&solve_ode(
            &aside.out(ode)?,
            &aside.out(y)?,
            degree,
            check,
            timeout,
            special_values,
            None,
            explicit,
        )?);
    }
    let general: Vec<Basic> = solve_ode_inner(ode, y, degree, check, timeout, 0)?;
    let found: Vec<Basic> = completed_solutions(ode, &general, y, explicit)?;
    if special_values {
        let solve = |at: &Basic| solve_ode(at, y, degree, check, timeout, true, None, explicit);
        if let Some(cased) = crate::solvers::ode_cases::solution_cases(&found, ode, y, &solve)? {
            return Ok(cased);
        }
    }
    Ok(found)
}

/// The chain of the methods of [`solve_ode`]; `depth` is the nesting of the
/// reductions of nonlinear equations (`_solve_ode`).
pub(crate) fn solve_ode_inner(
    ode: &Basic,
    y: &Basic,
    degree: u32,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let found: Vec<Basic> = dsolve(ode, y, timeout)?.unwrap_or_default();
    let mut accepted: Vec<Basic> = Vec::new();
    for candidate in found {
        if accepted.contains(&candidate) || has_head(&candidate, |h| matches!(h, Head::Order | Head::NaN)) {
            continue;
        }
        if check && !verified(ode, &candidate, y, timeout)? {
            continue;
        }
        accepted.push(candidate);
    }
    if !accepted.is_empty() {
        return Ok(accepted);
    }
    let first: Vec<Basic> = verified_first_order_solutions(ode, y, check, timeout)?;
    if !first.is_empty() {
        return Ok(first);
    }
    // the reductions of nonlinear equations of order two and more (depth: their nesting)
    let reduced: Vec<Basic> = reduced_solutions(ode, y, check, timeout, depth)?;
    if !reduced.is_empty() {
        return Ok(reduced);
    }
    dsolve_lie(ode, y, degree, &[], None, check, timeout, false)
}

/// Whether the unknown function `y` appears in `e` at other arguments than its
/// own (`y(1)`, `y(x - 1)`, `Subs(y'(x), x, 0)`): then `e` is no ordinary
/// differential equation in `y` (`at_other_arguments`).
pub fn at_other_arguments(e: &Basic, y: &Basic) -> bool {
    e.preorder().iter().any(|node| {
        (same_function(node, y) && node != y)
            || (matches!(node.head(), Head::Subs) && node.args()[0].preorder().iter().any(|a| same_function(a, y)))
    })
}

/// The equation with every substitution `Subs` done which `doit` removes
/// (`Subs(Derivative(y(s), s), s, x)` is `y'(x)`; the bug: it was taken for a
/// function of order 0, and `[]` was returned for `Subs(Derivative(y(s), s), s,
/// x) - y(x)`) (`_substitutions_done`).
fn substitutions_done(ode: &Basic) -> R {
    let is_subs = |h: &Head| matches!(h, Head::Subs);
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in ode.preorder() {
        if !is_subs(node.head()) || rule.iter().any(|(k, _)| *k == node) {
            continue;
        }
        let done: Basic = crate::core::function::doit(&node)?;
        if !has_head(&done, is_subs) {
            rule.push((node, done));
        }
    }
    if rule.is_empty() {
        return Ok(ode.clone());
    }
    if is_eq(ode) {
        return Ok(eq(&replaced(&ode.args()[0], &rule)?, &replaced(&ode.args()[1], &rule)?));
    }
    replaced(ode, &rule)
}

/// The solutions of a first order equation by the first order solvers
/// (`first_order::first_order_solutions`: explicit or implicit equations; a
/// parametric solution is left to the symmetry method), verified when `check`
/// (`_first_order_solutions`).
fn verified_first_order_solutions(ode: &Basic, y: &Basic, check: bool, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    let equation: Basic = as_zero(ode)?;
    let orders: Vec<u64> = derivatives_in(&equation)
        .iter()
        .filter(|d| d.args()[0] == *y)
        .map(|d| variable_counts(d).iter().map(|(_, n)| *n).max().unwrap_or(0))
        .collect();
    if orders.iter().max() != Some(&1) {
        return Ok(Vec::new());
    }
    let found: Vec<Basic> = attempt(timeout, || first_order_solutions(ode, y))?
        .flatten()
        .unwrap_or_default();
    let mut kept: Vec<Basic> = Vec::new();
    for s in found {
        if !check || verified(ode, &s, y, timeout)? {
            kept.push(s);
        }
    }
    Ok(kept)
}

// ---------------------------------------------------------------------------
// the functions of the modules which the other areas of the wave port

// WAVE17: owned by first-order (crate::solvers::first_order::first_order_solutions)
fn first_order_solutions(equation: &Basic, f: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let found: Option<Basic> = crate::solvers::first_order::dsolve_first_order(equation, f, false)?;
    Ok(found.filter(is_eq).map(|s| vec![s]))
}

// WAVE17: owned by first-order (crate::solvers::first_order::completed_solutions)
fn completed_solutions(_equation: &Basic, solutions: &[Basic], _f: &Basic, _explicit: bool) -> PolyResult<Vec<Basic>> {
    Ok(solutions.to_vec())
}

// WAVE17: owned by first-order (crate::solvers::implicit_forms::explicit_forms)
fn explicit_forms(_equation: &Basic, solutions: &[Basic], _f: &Basic) -> PolyResult<Vec<Basic>> {
    Ok(solutions.to_vec())
}

// WAVE17: owned by first-order (crate::solvers::nonlinear_ode::reduced_solutions)
fn reduced_solutions(
    _ode: &Basic,
    _f: &Basic,
    _check: bool,
    _timeout: Timeout,
    _depth: usize,
) -> PolyResult<Vec<Basic>> {
    Ok(Vec::new())
}

// WAVE17: owned by distributions (crate::solvers::distributional::has_steps)
fn has_steps(_e: &Basic, _x: &Basic) -> bool {
    false
}

// WAVE17: owned by distributions (crate::solvers::distributional::distributional_check)
fn distributional_check(
    _equation: &Basic,
    _solution: &Basic,
    _f: &Basic,
    _after: Option<&Basic>,
) -> PolyResult<Option<bool>> {
    Ok(None)
}

// WAVE17: owned by linear (crate::solvers::special_check::solves_by_special_odes)
fn solves_by_special_odes(_equation: &Basic, _f: &Basic, _value: &Basic, _seconds: f64) -> PolyResult<bool> {
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::add::add;
    use crate::core::basic::UndefinedFunction;
    use crate::core::mul::mul;
    use std::sync::Arc;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    fn y_at(argument: &Basic) -> Basic {
        Arc::new(UndefinedFunction::new("y", None, &[]))
            .apply(vec![argument.clone()])
            .unwrap()
    }

    fn slope(y: &Basic, x: &Basic) -> Basic {
        crate::core::function::diff(y, &[(x.clone(), 1)]).unwrap()
    }

    #[test]
    fn unknown_at_another_argument() {
        // (sympy/sympy#32046 DD4) y' - y + x*y(0) = 0: C1*(x + 1) solves it, C1*exp(x) + (x + 1)*y(0) does not
        let (x, c1) = (symbol("x"), symbol("C1"));
        let (y, there) = (y_at(&x), y_at(&Basic::zero()));
        let ode: Basic = add(&[
            slope(&y, &x),
            crate::core::mul::neg(&y).unwrap(),
            mul(&[x.clone(), there.clone()]).unwrap(),
        ])
        .unwrap();
        assert!(at_other_arguments(&ode, &y));
        assert!(!at_other_arguments(&slope(&y, &x), &y));
        assert!(solve_ode(&ode, &y, 2, true, Some(10.0), true, None, true)
            .unwrap()
            .is_empty());
        let next: Basic = add(&[x.clone(), Basic::one()]).unwrap();
        let right: Basic = mul(&[c1.clone(), next.clone()]).unwrap();
        let exponential: Basic = crate::functions::elementary::exponential::exp(&x).unwrap();
        let wrong: Basic = add(&[mul(&[c1, exponential]).unwrap(), mul(&[next, there]).unwrap()]).unwrap();
        let verdict = |value: &Basic| check_ode_solution(&ode, &eq(&y, value), &y, Some(10.0), true).unwrap();
        assert_eq!(verdict(&right), Some(true));
        assert_eq!(verdict(&wrong), Some(false));
    }

    #[test]
    fn every_branch_of_the_leading_derivative() {
        // (sympy/sympy#32046 DF4) y'**(3/2) + 1 = 0 has two families; (DF3) an integral of y is no parameter
        let x: Basic = symbol("x");
        let y: Basic = y_at(&x);
        let power: Basic = crate::core::power::pow(
            &slope(&y, &x),
            &Basic::rational(crate::numbers::Int::from(3), crate::numbers::Int::from(2)).unwrap(),
        )
        .unwrap();
        let ode: Basic = add(&[power, Basic::one()]).unwrap();
        let found: Vec<Basic> = dsolve_lie(&ode, &y, 2, &[], None, true, Some(10.0), true).unwrap();
        assert_eq!(found.len(), 2);
        let area: Basic = crate::integrals::integral::integral(&y, &x, Some((&Basic::zero(), &Basic::one()))).unwrap();
        let ode: Basic = sub(&slope(&y, &x), &area).unwrap();
        assert!(integro_differential(&ode, &y).unwrap());
        assert!(dsolve_lie(&ode, &y, 2, &[], None, true, Some(10.0), true)
            .unwrap()
            .is_empty());
    }
}
