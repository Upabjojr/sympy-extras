//! Port of `sympy_extras/solvers/ode_systems.py`: systems of ordinary
//! differential equations written as equations (`solve_ode_system([Eq(x', y),
//! Eq(y', -x)], [x, y])`).
//!
//! The equations may have any orders and need not be solved for the
//! derivatives. The unknown functions and their derivatives are replaced by
//! the symbols of a jet space, and the system is handled by its structure:
//!
//! **Linear systems** (linear in the functions and their derivatives, any
//! coefficients). The highest derivative `f_i^(m_i)` of each function in the
//! system gives the *leading matrix* `L`, `L_ei` the coefficient of
//! `f_i^(m_i)` in the equation `e`. While `L` is singular the system is
//! reduced, each step an equivalence:
//!
//! * an equation in which a function `f_j` appears without derivatives gives
//!   `f_j` in terms of the others, which is substituted (with its derivatives)
//!   into the other equations: the function and the equation are removed (the
//!   algebraic constraints of a differential-algebraic system);
//! * otherwise a vector `v` with `v^T L = 0` combines the equations into one
//!   of lower order, which replaces the equation of highest order with `v_e !=
//!   0` (row reduction of the matrix of operators: Beckermann, Cheng and
//!   Labahn; Abramov and Bronstein for the ranks).
//!
//! When `L` is invertible the system is solved for the leading derivatives and
//! written as a first order system `Z' = A Z + b` in the jets below them,
//! which [`dsolve_system`] solves. The eliminated functions follow from the
//! solution; a system whose equations are dependent (an underdetermined
//! system) gives no solution.
//!
//! **Nonlinear systems** are solved for their leading derivatives (when they
//! appear linearly with an invertible matrix) and split into the strongly
//! connected components of the graph of their dependencies, solved in turn
//! with the solutions of the components before substituted:
//!
//! * a component of one function is a scalar equation
//!   ([`crate::solvers::ode::solve_ode`]);
//! * a component which is linear in its functions goes to the linear systems;
//! * an autonomous planar component which commutes with the rotations is
//!   solved in polar coordinates: `(r**2)' = 2 r P(r, 0)`, `theta' = Q(r,
//!   0)/r`;
//! * another autonomous planar component has the orbits of the scalar equation
//!   `dy/dx = Q/P` (or `dx/dy = P/Q`); an orbit `y = g(x, C1)` turns `x' =
//!   P(x, g)` into a quadrature;
//! * an autonomous polynomial component of `n` functions with `n - 1`
//!   independent polynomial first integrals ([`polynomial_first_integrals`])
//!   is reduced to a quadrature by solving the integrals for `n - 1` of the
//!   functions.
//!
//! A family whose orbits are found but not the motion along them is given by
//! its first integrals: the relations `Eq(F(x, y), C1)`. Every explicit family
//! is checked by substitution (the residuals proved zero, or zero at sample
//! points), every first integral by its derivative along the system.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::core::basic::{Basic, Head, RelOp, UndefinedFunction};
use crate::core::expr::{is_expr, polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::polys::polytools::Poly;
use crate::solvers::linear_ode::{inverse, nullspace};
use crate::solvers::linear_systems::{components, dsolve_system, LinearSystemSolution};
use crate::solvers::names::{is_constant_name, name_of, names_in};
use crate::solvers::ode_cases::{determinant, inverted, ode_order, solves_identically};
use crate::special_values::Point;

type R = PolyResult<Basic>;
/// A time limit in seconds, `None` for no limit.
type Timeout = Option<f64>;
/// A family of solutions: `Eq(f(x), expression)` for every function, or
/// relations between the functions and the constants (`Family`).
pub type Family = Vec<Basic>;
/// A linear form in the jets: `(function index, order)` to coefficient
/// (`LinearForm`).
type LinearForm = BTreeMap<(usize, usize), Basic>;

/// The number of families kept while the components are solved in turn
/// (`_MAX_FAMILIES`).
const MAX_FAMILIES: usize = 8;
/// The highest degree of the polynomial first integrals looked for
/// (`_FIRST_INTEGRAL_DEGREE`).
const FIRST_INTEGRAL_DEGREE: usize = 4;
/// The share of the time limit given to the quadrature of the motion on an
/// orbit (`_QUADRATURE_SHARE`).
const QUADRATURE_SHARE: f64 = 0.1;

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
    crate::core::mul::div(a, b)
}
fn product(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn doit(e: &Basic) -> R {
    crate::core::function::doit(e)
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn is_zero_node(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn eq(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
fn is_eq(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}
/// The sides of an equation.
fn sides(e: &Basic) -> (&Basic, &Basic) {
    (&e.args()[0], &e.args()[1])
}
fn is_unknown(e: &Basic) -> bool {
    matches!(e.head(), Head::Undefined(_))
}
/// The name of an undefined function applied to its arguments.
fn function_name(f: &Basic) -> &str {
    match f.head() {
        Head::Undefined(u) => &u.name,
        _ => "",
    }
}
fn function_of(name: &str, x: &Basic) -> R {
    Arc::new(UndefinedFunction::new(name, None, &[])).apply(vec![x.clone()])
}
fn has_any(e: &Basic, symbols: &[Basic]) -> bool {
    symbols.iter().any(|s| e.has(s))
}
fn settings_timeout() -> Timeout {
    crate::settings::settings().timeout
}
fn attempt<T>(timeout: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout, f)
}
/// The symbols sorted by their names.
fn sorted_by_name(symbols: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = symbols.into_iter().collect::<BTreeSet<Basic>>().into_iter().collect();
    found.sort_by(|a, b| name_of(a).cmp(name_of(b)));
    found
}
fn is_constant_symbol(c: &Basic) -> bool {
    c.is_symbol() && is_constant_name(name_of(c))
}

/// `solve_ode` with its option `explicit` (its `degree` and `check` the
/// default ones, no `special_values`): without it the implicit solutions are
/// not made explicit.
// WAVE17: owned by ivp (solvers/ode.rs): solve_ode(ode, y, degree, check, timeout, special_values, ics: Option<&[(Basic,
// Basic)]>, explicit: bool); until it has the option, no solution is made explicit there.
fn solve_ode(ode: &Basic, y: &Basic, timeout: Timeout, _explicit: bool) -> PolyResult<Vec<Basic>> {
    crate::solvers::ode::solve_ode(ode, y, 2, true, timeout, false)
}

/// The solutions which satisfy the conditions `ics`.
// WAVE17: owned by ivp (solvers/ivp.rs)
fn apply_system_conditions(
    _families: &[Family],
    _equations: &[Basic],
    _functions: &[Basic],
    _ics: &[(Basic, Basic)],
    _timeout: Timeout,
    _cases: bool,
) -> PolyResult<Vec<Family>> {
    Err(crate::error::not_ported("apply_system_conditions (solvers/ivp)"))
}

fn expr(e: &Basic) -> R {
    if !is_expr(e) {
        return Err(PolyError::Type(format!("an expression is expected, got {}", e)));
    }
    Ok(e.clone())
}

fn replaced(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    expr(&crate::core::function::xreplace_evaluated(e, rule)?)
}

/// [`replaced`] with one key.
fn replaced_one(e: &Basic, old: &Basic, new: &Basic) -> R {
    replaced(e, &HashMap::from([(old.clone(), new.clone())]))
}

/// Whether the error is one of Python's `ValueError`, `TypeError`,
/// `NotImplementedError` (the errors of `polys.polyerrors` are none of
/// these).
fn failure(e: &PolyError) -> bool {
    match e {
        PolyError::Value(_) | PolyError::Type(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// `e` in lowest terms, `e` itself when `cancel` fails on it (`_normal`).
fn normal(e: &Basic) -> R {
    match crate::polys::polytools::cancel(e, &[]) {
        Err(error) if failure(&error) || matches!(error, PolyError::ZeroDivision(_)) => Ok(e.clone()),
        found => found,
    }
}

fn sum(terms: &[Basic]) -> R {
    let mut total: Basic = Basic::zero();
    for term in terms {
        total = add(&[total, term.clone()])?;
    }
    Ok(total)
}

/// Whether `e` is zero: its normal form, or `simplify` within the time limit
/// for an expression which is not rational (`_is_zero`).
fn is_zero(e: &Basic) -> PolyResult<bool> {
    if is_zero_node(e) || is_zero_node(&normal(e)?) {
        return Ok(true);
    }
    Ok(attempt(settings_timeout(), || simplify(e))? == Some(Basic::zero()))
}

/// (`_tidied`)
fn tidied(e: &Basic) -> R {
    Ok(attempt(settings_timeout(), || simplify(e))?.unwrap_or_else(|| e.clone()))
}

/// (`_as_zero`)
fn as_zero(equation: &Basic) -> R {
    if is_eq(equation) {
        let (lhs, rhs) = sides(equation);
        return sub(&expr(lhs)?, &expr(rhs)?);
    }
    if !is_expr(equation) {
        return Err(PolyError::Type(format!(
            "an equation or an expression is expected, got {}",
            equation
        )));
    }
    Ok(equation.clone())
}

/// `lhs - rhs` of an equation.
fn difference(relation: &Basic) -> R {
    let (lhs, rhs) = sides(relation);
    sub(&expr(lhs)?, &expr(rhs)?)
}

/// (`_functions_of`)
fn functions_of(equations: &[Basic]) -> Vec<Basic> {
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    for e in equations {
        found.extend(e.atoms(Some(&is_unknown)));
    }
    let mut functions: Vec<Basic> = found.into_iter().collect();
    functions.sort_by(|a, b| function_name(a).cmp(function_name(b)));
    functions
}

/// (`_variable`)
fn variable(functions: &[Basic]) -> R {
    let mut variables: BTreeSet<Basic> = BTreeSet::new();
    for f in functions {
        if f.args().len() != 1 || !f.args()[0].is_symbol() {
            return Err(PolyError::Value(format!(
                "the unknown functions must be functions of one symbol, got {}",
                f
            )));
        }
        variables.insert(f.args()[0].clone());
    }
    match (variables.pop_first(), variables.is_empty()) {
        (Some(x), true) => Ok(x),
        _ => Err(PolyError::Value(
            "the unknown functions must be functions of the same symbol".to_string(),
        )),
    }
}

/// The `k`-th derivative of `e` (`_derivative`).
fn derivative(e: &Basic, x: &Basic, k: usize) -> R {
    if k == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), k as u64)])
}

/// The jet symbols `J[i][k]` standing for `f_i^(k)`, created as they are
/// needed (`_Jets`).
struct Jets {
    functions: Vec<Basic>,
    x: Basic,
    table: RefCell<Vec<Vec<Basic>>>,
}

impl Jets {
    fn new(functions: &[Basic], x: &Basic) -> Jets {
        Jets {
            functions: functions.to_vec(),
            x: x.clone(),
            table: RefCell::new(vec![Vec::new(); functions.len()]),
        }
    }

    fn symbol(&self, i: usize, k: usize) -> Basic {
        let mut table = self.table.borrow_mut();
        let row: &mut Vec<Basic> = &mut table[i];
        while row.len() <= k {
            row.push(dummy(&format!("{}_{}", function_name(&self.functions[i]), row.len())));
        }
        row[k].clone()
    }

    /// A copy of the symbols created so far, by function.
    fn rows(&self) -> Vec<Vec<Basic>> {
        self.table.borrow().clone()
    }

    fn all(&self) -> Vec<Basic> {
        self.table.borrow().iter().flatten().cloned().collect()
    }

    /// `e` with the functions and their derivatives as jets (`ValueError` for
    /// a derivative which is not one of them) (`into`).
    fn into_jets(&self, e: &Basic) -> R {
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for (i, f) in self.functions.iter().enumerate() {
            for k in (1..=ode_order(e, f)).rev() {
                rule.insert(derivative(f, &self.x, k)?, self.symbol(i, k));
            }
            rule.insert(f.clone(), self.symbol(i, 0));
        }
        let found: Basic = replaced(e, &rule)?;
        if has_any(&found, &self.functions) {
            return Err(PolyError::Value(format!(
                "{} is not an expression in the functions and their derivatives",
                e
            )));
        }
        Ok(found)
    }

    /// (`out`)
    fn out(&self, e: &Basic) -> R {
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for (f, row) in self.functions.iter().zip(self.rows()) {
            for (k, s) in row.into_iter().enumerate() {
                rule.insert(s, derivative(f, &self.x, k)?);
            }
        }
        replaced(e, &rule)
    }

    /// The highest `k` with `J[i][k]` in `e`, `None` for none (`order`).
    fn order(&self, e: &Basic, i: usize) -> Option<usize> {
        let free: BTreeSet<Basic> = e.free_symbols();
        self.table.borrow()[i].iter().rposition(|s| free.contains(s))
    }
}

/// (`_constants`)
fn constants(count: usize, taken: &BTreeSet<String>) -> Vec<Basic> {
    let mut result: Vec<Basic> = Vec::new();
    let mut k: usize = 1;
    while result.len() < count {
        let name: String = format!("C{}", k);
        if !taken.contains(&name) {
            result.push(crate::core::symbol::Symbol::new(&name, &[]).0);
        }
        k += 1;
    }
    result
}

/// The first constant which is not taken.
fn one_constant(taken: &BTreeSet<String>) -> Basic {
    constants(1, taken).remove(0)
}

fn union(a: &BTreeSet<String>, b: BTreeSet<String>) -> BTreeSet<String> {
    let mut all: BTreeSet<String> = b;
    all.extend(a.iter().cloned());
    all
}

// ---------------------------------------------------------------------------
// linear systems

/// `sum c[(i, k)] f_i^(k) = rhs` (`_LinearEquation`).
#[derive(Clone)]
struct LinearEquation {
    coefficients: LinearForm,
    rhs: Basic,
}

impl LinearEquation {
    fn new(coefficients: LinearForm, rhs: Basic) -> LinearEquation {
        LinearEquation {
            coefficients: coefficients.into_iter().filter(|(_, c)| !is_zero_node(c)).collect(),
            rhs,
        }
    }

    /// The order of the function `i`, `None` when it does not appear.
    fn order(&self, i: usize) -> Option<usize> {
        self.coefficients.keys().filter(|(j, _)| *j == i).map(|(_, k)| *k).max()
    }

    /// The highest order, `None` without functions.
    fn top(&self) -> Option<usize> {
        self.coefficients.keys().map(|(_, k)| *k).max()
    }
}

/// `coefficients[key] + term` stored in lowest terms.
fn accumulate(coefficients: &mut LinearForm, key: (usize, usize), term: Basic) -> PolyResult<()> {
    let before: Basic = coefficients.get(&key).cloned().unwrap_or_else(Basic::zero);
    coefficients.insert(key, normal(&add(&[before, term])?)?);
    Ok(())
}

/// The equation `e = 0` (in the jets) as a linear form, `None` when it is not
/// linear in the jets (`_linear_equation`).
fn linear_equation(e: &Basic, jets: &Jets) -> PolyResult<Option<LinearEquation>> {
    let symbols: Vec<Basic> = jets.all();
    let mut coefficients: LinearForm = BTreeMap::new();
    for (i, row) in jets.rows().iter().enumerate() {
        for (k, s) in row.iter().enumerate() {
            if !e.has(s) {
                continue;
            }
            let c: Basic = normal(&derivative(e, s, 1)?)?;
            if has_any(&c, &symbols) {
                return Ok(None);
            }
            coefficients.insert((i, k), c);
        }
    }
    let rest: Basic = replaced(e, &symbols.iter().map(|s| (s.clone(), Basic::zero())).collect())?;
    if has_any(&rest, &symbols) {
        return Ok(None);
    }
    Ok(Some(LinearEquation::new(coefficients, normal(&neg(&rest)?)?)))
}

/// The equations `es` as linear forms, `None` when one is not linear.
fn linear_equations(es: &[Basic], jets: &Jets) -> PolyResult<Option<Vec<LinearEquation>>> {
    let forms: Vec<Option<LinearEquation>> = es.iter().map(|e| linear_equation(e, jets)).collect::<PolyResult<_>>()?;
    Ok(forms.into_iter().collect())
}

/// The derivative of `sum c f_i^(k) + constant` (`_total_derivative`).
fn total_derivative(form: &LinearForm, constant: &Basic, x: &Basic) -> PolyResult<(LinearForm, Basic)> {
    let mut result: LinearForm = BTreeMap::new();
    for ((i, k), c) in form {
        let dc: Basic = normal(&derivative(c, x, 1)?)?;
        if !is_zero_node(&dc) {
            accumulate(&mut result, (*i, *k), dc)?;
        }
        accumulate(&mut result, (*i, k + 1), c.clone())?;
    }
    Ok((result, normal(&derivative(constant, x, 1)?)?))
}

/// `equation` with `f_j = form + constant` substituted (with its derivatives)
/// (`_substituted`).
fn substituted(
    equation: &LinearEquation,
    j: usize,
    form: &LinearForm,
    constant: &Basic,
    x: &Basic,
) -> PolyResult<LinearEquation> {
    let mut coefficients: LinearForm = equation
        .coefficients
        .iter()
        .filter(|((i, _), _)| *i != j)
        .map(|(key, c)| (*key, c.clone()))
        .collect();
    let mut rhs: Basic = equation.rhs.clone();
    let (mut of_f, mut value): (LinearForm, Basic) = (form.clone(), constant.clone());
    let count: usize = equation.order(j).map_or(0, |order| order + 1);
    for k in 0..count {
        if let Some(c) = equation.coefficients.get(&(j, k)) {
            for (key, d) in &of_f {
                accumulate(&mut coefficients, *key, product(c, d)?)?;
            }
            rhs = sub(&rhs, &product(c, &value)?)?;
        }
        (of_f, value) = total_derivative(&of_f, &value, x)?;
    }
    Ok(LinearEquation::new(coefficients, normal(&rhs)?))
}

/// `f_j = sum c f_i^(k) + constant`, removed from the system
/// (`_Eliminated`).
struct Eliminated {
    j: usize,
    form: LinearForm,
    constant: Basic,
}

/// An equation and a function which appears in it without derivatives, the
/// equation of the lowest order first (`_algebraic_pick`).
fn algebraic_pick(equations: &[LinearEquation], alive: &[usize]) -> Option<(usize, usize)> {
    let mut order: Vec<usize> = (0..equations.len()).collect();
    order.sort_by_key(|e| equations[*e].top());
    for e in order {
        for &j in alive {
            if equations[e].order(j) == Some(0) {
                return Some((e, j));
            }
        }
    }
    None
}

/// The orders of the functions `alive` (each in some equation) and the
/// leading matrix (`_leading`).
fn leading_matrix(equations: &[LinearEquation], alive: &[usize]) -> (Vec<usize>, Vec<Vec<Basic>>) {
    let orders: Vec<usize> = alive
        .iter()
        .map(|i| equations.iter().filter_map(|e| e.order(*i)).max().unwrap_or(0))
        .collect();
    let rows: Vec<Vec<Basic>> = equations
        .iter()
        .map(|equation| {
            alive
                .iter()
                .zip(&orders)
                .map(|(i, m)| {
                    equation
                        .coefficients
                        .get(&(*i, *m))
                        .cloned()
                        .unwrap_or_else(Basic::zero)
                })
                .collect()
        })
        .collect();
    (orders, rows)
}

/// (`_nonsingular`)
fn nonsingular(rows: &[Vec<Basic>]) -> PolyResult<bool> {
    Ok(!is_zero(&determinant(rows)?)?)
}

/// (`_left_kernel_vector`)
fn left_kernel_vector(rows: &[Vec<Basic>]) -> PolyResult<Option<Vec<Basic>>> {
    let n: usize = rows.len();
    let transposed: Vec<Vec<Basic>> = (0..rows[0].len())
        .map(|i| (0..n).map(|e| rows[e][i].clone()).collect())
        .collect();
    Ok(nullspace(&transposed, n)?.into_iter().next())
}

/// The reduction of a linear system: the remaining equations, the remaining
/// functions and the eliminated ones, in the order of elimination
/// (`_Reduced`).
type Reduced = (Vec<LinearEquation>, Vec<usize>, Vec<Eliminated>);

/// The equations reduced until their leading matrix is invertible; `None` for
/// an underdetermined or inconsistent system (`_reduce_linear`).
fn reduce_linear(equations: &[LinearEquation], n: usize, x: &Basic) -> PolyResult<Option<Reduced>> {
    let mut alive: Vec<usize> = (0..n).collect();
    let mut eliminated: Vec<Eliminated> = Vec::new();
    let mut current: Vec<LinearEquation> = equations.to_vec();
    let sizes: usize = equations.iter().map(|e| e.top().map_or(0, |top| top + 1)).sum();
    for _ in 0..4 * (n + sizes) + 4 {
        if alive.is_empty() {
            for e in &current {
                if !e.coefficients.is_empty() || !is_zero(&e.rhs)? {
                    return Ok(None);
                }
            }
            return Ok(Some((current, alive, eliminated)));
        }
        if current.len() != alive.len() || alive.iter().any(|i| current.iter().all(|e| e.order(*i).is_none())) {
            return Ok(None);
        }
        let (_, rows) = leading_matrix(&current, &alive);
        if nonsingular(&rows)? {
            return Ok(Some((current, alive, eliminated)));
        }
        if let Some((e, j)) = algebraic_pick(&current, &alive) {
            let equation: LinearEquation = current.remove(e);
            let c: Basic = equation.coefficients[&(j, 0)].clone();
            let mut form: LinearForm = BTreeMap::new();
            for (key, d) in &equation.coefficients {
                if *key != (j, 0) {
                    form.insert(*key, normal(&div(&neg(d)?, &c)?)?);
                }
            }
            let constant: Basic = normal(&div(&equation.rhs, &c)?)?;
            current = current
                .iter()
                .map(|other| substituted(other, j, &form, &constant, x))
                .collect::<PolyResult<_>>()?;
            eliminated.push(Eliminated { j, form, constant });
            alive.retain(|i| *i != j);
            continue;
        }
        let Some(v) = left_kernel_vector(&rows)? else {
            return Ok(None);
        };
        let candidates: Vec<usize> = (0..current.len()).filter(|e| !is_zero_node(&v[*e])).collect();
        let Some(r) = candidates.iter().copied().max_by_key(|e| (current[*e].top(), *e)) else {
            return Err(PolyError::Value("a zero vector in a null space".to_string()));
        };
        let mut coefficients: LinearForm = BTreeMap::new();
        let mut rhs: Basic = Basic::zero();
        for &e in &candidates {
            for (key, c) in &current[e].coefficients {
                let before: Basic = coefficients.get(key).cloned().unwrap_or_else(Basic::zero);
                coefficients.insert(*key, add(&[before, product(&v[e], c)?])?);
            }
            rhs = add(&[rhs, product(&v[e], &current[e].rhs)?])?;
        }
        for c in coefficients.values_mut() {
            *c = normal(c)?;
        }
        let combined: LinearEquation = LinearEquation::new(coefficients, normal(&rhs)?);
        if combined.coefficients.is_empty() {
            // dependent equations, or inconsistent ones
            return Ok(None);
        }
        current[r] = combined;
    }
    Ok(None)
}

/// The inverse of the leading matrix, `None` when it is singular.
fn inverse_rows(rows: &[Vec<Basic>]) -> PolyResult<Option<Vec<Vec<Basic>>>> {
    if let Some(found) = inverse(rows)? {
        return Ok(Some(found));
    }
    match ExprMatrix::from_rows(rows).and_then(|m| crate::matrices::linalg::inverse(&m)) {
        Ok(m) => Ok(Some((0..m.rows).map(|i| m.row(i).to_vec()).collect())),
        Err(PolyError::Value(_) | PolyError::ZeroDivision(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The general solution of a linear system: an expression for each function in
/// the constants `C1, C2, ...`; `None` when it is not found
/// (`_solve_linear`).
fn solve_linear(equations: &[LinearEquation], jets: &Jets, taken: &BTreeSet<String>) -> PolyResult<Option<Vec<Basic>>> {
    let x: &Basic = &jets.x;
    let n: usize = jets.functions.len();
    let Some((current, alive, eliminated)) = reduce_linear(equations, n, x)? else {
        return Ok(None);
    };
    let mut solution: BTreeMap<usize, Basic> = BTreeMap::new();
    if !alive.is_empty() {
        let (orders, rows) = leading_matrix(&current, &alive);
        let Some(of_leading) = inverse_rows(&rows)? else {
            return Ok(None);
        };
        let order_of: BTreeMap<usize, usize> = alive.iter().copied().zip(orders.iter().copied()).collect();
        // the state: the jets below the leading ones
        let state: Vec<(usize, usize)> = alive
            .iter()
            .zip(&orders)
            .flat_map(|(i, m)| (0..*m).map(move |k| (*i, k)))
            .collect();
        let position: BTreeMap<(usize, usize), usize> = state.iter().enumerate().map(|(p, key)| (*key, p)).collect();
        let size: usize = state.len();
        // the leading jets: sum_e inverse[i][e] (rhs_e - lower terms of e)
        let mut leading: BTreeMap<usize, (LinearForm, Basic)> = BTreeMap::new();
        for (a, i) in alive.iter().enumerate() {
            let mut form: LinearForm = BTreeMap::new();
            let mut constant: Basic = Basic::zero();
            for (e, equation) in current.iter().enumerate() {
                let w: &Basic = &of_leading[a][e];
                if is_zero_node(w) {
                    continue;
                }
                constant = add(&[constant, product(w, &equation.rhs)?])?;
                for (key, c) in &equation.coefficients {
                    if order_of.get(&key.0) == Some(&key.1) {
                        continue;
                    }
                    let before: Basic = form.get(key).cloned().unwrap_or_else(Basic::zero);
                    form.insert(*key, sub(&before, &product(w, c)?)?);
                }
            }
            let mut of_i: LinearForm = BTreeMap::new();
            for (key, c) in form {
                let c: Basic = normal(&c)?;
                if !is_zero_node(&c) {
                    of_i.insert(key, c);
                }
            }
            leading.insert(*i, (of_i, normal(&constant)?));
        }
        let mut of_state: BTreeMap<(usize, usize), Basic> = BTreeMap::new();
        if size > 0 {
            let mut a: Vec<Vec<Basic>> = vec![vec![Basic::zero(); size]; size];
            let mut b: Vec<Basic> = vec![Basic::zero(); size];
            for ((i, k), p) in &position {
                if let Some(following) = position.get(&(*i, k + 1)) {
                    a[*p][*following] = Basic::one();
                    continue;
                }
                let (form, constant) = &leading[i];
                for (key, c) in form {
                    let Some(q) = position.get(key) else {
                        return Ok(None);
                    };
                    a[*p][*q] = c.clone();
                }
                b[*p] = constant.clone();
            }
            let rhs: Option<ExprMatrix> = if b.iter().all(is_zero_node) {
                None
            } else {
                Some(ExprMatrix::column(b))
            };
            let s: LinearSystemSolution = dsolve_system(&ExprMatrix::from_rows(&a)?, x, rhs.as_ref())?;
            if s.complete != Some(true) {
                return Ok(None);
            }
            let general: ExprMatrix = s.general_solution(&constants(size, taken))?;
            for (key, p) in &position {
                of_state.insert(*key, general.at(*p, 0).clone());
            }
        }
        for (i, m) in &order_of {
            if *m > 0 {
                solution.insert(*i, of_state[&(*i, 0)].clone());
            }
        }
        for (i, m) in &order_of {
            if *m == 0 {
                let (form, constant) = &leading[i];
                let mut value: Basic = constant.clone();
                for ((j, k), c) in form {
                    let jet: Basic = match of_state.get(&(*j, *k)) {
                        Some(found) => found.clone(),
                        None => derivative(&solution[j], x, *k)?,
                    };
                    value = add(&[value, product(c, &jet)?])?;
                }
                solution.insert(*i, value);
            }
        }
    }
    for removed in eliminated.iter().rev() {
        let mut value: Basic = removed.constant.clone();
        for ((j, k), c) in &removed.form {
            let Some(of_j) = solution.get(j) else {
                return Ok(None);
            };
            value = add(&[value, product(c, &derivative(of_j, x, *k)?)?])?;
        }
        solution.insert(removed.j, tidied(&value)?);
    }
    if solution.len() != n {
        return Ok(None);
    }
    Ok(Some(solution.into_values().collect()))
}

// ---------------------------------------------------------------------------
// the normal form of a nonlinear system

/// `f_i^(m_i) = rhs_i` for each function, as `(m_i, rhs_i)`.
type NormalForm = Vec<(usize, Basic)>;

/// The normal form of the system, the equations being linear in the leading
/// jets with an invertible matrix; `None` otherwise (`_normal_form`).
fn normal_form(equations: &[Basic], jets: &Jets) -> PolyResult<Option<NormalForm>> {
    let n: usize = jets.functions.len();
    let mut orders: Vec<usize> = Vec::new();
    for i in 0..n {
        let Some(m) = equations.iter().filter_map(|e| jets.order(e, i)).max() else {
            return Ok(None);
        };
        orders.push(m);
    }
    let leading: Vec<Basic> = orders.iter().enumerate().map(|(i, m)| jets.symbol(i, *m)).collect();
    let zero: HashMap<Basic, Basic> = leading.iter().map(|s| (s.clone(), Basic::zero())).collect();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for e in equations {
        let row: Vec<Basic> = leading
            .iter()
            .map(|s| normal(&derivative(e, s, 1)?))
            .collect::<PolyResult<_>>()?;
        if row.iter().any(|c| has_any(c, &leading)) {
            return Ok(None);
        }
        let remainder: Basic = replaced(e, &zero)?;
        if has_any(&remainder, &leading) {
            return Ok(None);
        }
        rows.push(row);
        rest.push(remainder);
    }
    let Some(of_leading) = inverse_rows(&rows)? else {
        return Ok(None);
    };
    let mut found: NormalForm = Vec::new();
    for (row, m) in of_leading.iter().zip(orders) {
        let mut terms: Vec<Basic> = Vec::new();
        for (w, r) in row.iter().zip(&rest) {
            if !is_zero_node(w) {
                terms.push(product(&neg(w)?, r)?);
            }
        }
        found.push((m, normal(&sum(&terms)?)?));
    }
    Ok(Some(found))
}

// ---------------------------------------------------------------------------
// first integrals

/// The product of the powers of the variables.
fn monomial_of(variables: &[Basic], exponents: &[u32]) -> R {
    let mut monomial: Basic = Basic::one();
    for (v, e) in variables.iter().zip(exponents) {
        monomial = product(&monomial, &pow(v, &int(i64::from(*e)))?)?;
    }
    Ok(monomial)
}

/// A basis of the polynomial first integrals `F` of degree at most `degree`
/// (without constant term) of the autonomous system `variables' = field`:
/// `sum_i field_i dF/dvariables_i = 0`, a linear system for the coefficients
/// of `F` (undetermined coefficients over the field of the parameters)
/// (`polynomial_first_integrals`).
pub fn polynomial_first_integrals(field: &[Basic], variables: &[Basic], degree: usize) -> PolyResult<Vec<Basic>> {
    let mut monomials: Vec<Basic> = Vec::new();
    for total in 1..=degree {
        for e in exponents(variables.len(), total as u32) {
            monomials.push(monomial_of(variables, &e)?);
        }
    }
    let unknowns: Vec<Basic> = (0..monomials.len()).map(|k| dummy(&format!("c{}", k))).collect();
    let combination = |coefficients: &[Basic]| -> R {
        let terms: Vec<Basic> = coefficients
            .iter()
            .zip(&monomials)
            .map(|(c, m)| product(c, m))
            .collect::<PolyResult<_>>()?;
        sum(&terms)
    };
    let flow: Basic = expand(&flow_derivative(&combination(&unknowns)?, variables, field)?)?;
    let (numerator, _) = crate::core::expr::as_numer_denom(&normal(&flow)?)?;
    let terms = match Poly::new(&numerator, variables).and_then(|p| p.terms()) {
        Ok(terms) => terms,
        Err(error) if failure(&error) => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for (_, coefficient) in &terms {
        rows.push(
            unknowns
                .iter()
                .map(|c| normal(&derivative(coefficient, c, 1)?))
                .collect::<PolyResult<_>>()?,
        );
    }
    let mut integrals: Vec<Basic> = Vec::new();
    for vector in nullspace(&rows, unknowns.len())? {
        let integral: Basic = normal(&combination(&vector)?)?;
        let (numerator, _) = crate::core::expr::as_numer_denom(&integral)?;
        integrals.push(collected(&primitive(&expand(&numerator)?, variables)?, variables)?);
    }
    independent(&integrals, variables)
}

/// `sum_i field_i dF/dvariables_i`, the derivative of `F` along the field.
fn flow_derivative(f: &Basic, variables: &[Basic], field: &[Basic]) -> R {
    let terms: Vec<Basic> = variables
        .iter()
        .zip(field)
        .map(|(v, e)| product(&derivative(f, v, 1)?, e))
        .collect::<PolyResult<_>>()?;
    sum(&terms)
}

/// `p` as a sum of monomials in `variables` with factored coefficients
/// (`a*(a - c)*x**2`) (`_collected`).
fn collected(p: &Basic, variables: &[Basic]) -> R {
    let terms = match Poly::new(p, variables).and_then(|q| q.terms()) {
        Ok(terms) => terms,
        Err(error) if failure(&error) => return Ok(p.clone()),
        Err(error) => return Err(error),
    };
    let mut total: Basic = Basic::zero();
    for (e, coefficient) in &terms {
        let factored: Basic = crate::polys::polytools::factor(coefficient, &[], false, true)?;
        total = add(&[total, product(&factored, &monomial_of(variables, e)?)?])?;
    }
    Ok(total)
}

/// The exponent vectors of `n` variables of the given total degree, the first
/// variable's exponent highest first (`_exponents`).
fn exponents(n: usize, total: u32) -> Vec<Vec<u32>> {
    if n <= 1 {
        return vec![vec![total]];
    }
    let mut found: Vec<Vec<u32>> = Vec::new();
    for first in (0..=total).rev() {
        for rest in exponents(n - 1, total - first) {
            let mut e: Vec<u32> = vec![first];
            e.extend(rest);
            found.push(e);
        }
    }
    found
}

/// `p` without the content of its rational coefficients, its leading
/// coefficient positive (`_primitive`).
fn primitive(p: &Basic, variables: &[Basic]) -> R {
    let poly: Poly = match Poly::new(p, variables) {
        Ok(poly) => poly,
        Err(error) if failure(&error) => return Ok(p.clone()),
        Err(error) => return Err(error),
    };
    if !poly.coeffs()?.iter().all(Basic::is_rational_class) {
        return Ok(p.clone());
    }
    let (_, reduced) = poly.primitive()?;
    let result: Basic = reduced.as_expr()?;
    let negative: bool = reduced
        .coeffs()?
        .first()
        .and_then(|c| c.as_rational().map(crate::numbers::rat_is_negative))
        .unwrap_or(false);
    if negative {
        neg(&result)
    } else {
        Ok(result)
    }
}

/// The integrals whose gradients are independent at a sample point
/// (functionally independent ones), greedily (`_independent`).
fn independent(integrals: &[Basic], variables: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut generator = crate::random::PyRandom::from_int(&crate::numbers::Int::from(7));
    let mut sample = |a: i64, b: i64, c: i64, d: i64| -> R {
        let p: i64 = generator.randint(a, b);
        let q: i64 = generator.randint(c, d);
        Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(q))
    };
    let mut point: HashMap<Basic, Basic> = HashMap::new();
    for v in variables {
        point.insert(v.clone(), sample(2, 30, 31, 60)?);
    }
    let others: Vec<Basic> = sorted_by_name(
        integrals
            .iter()
            .flat_map(|f| f.free_symbols())
            .filter(|s| s.is_symbol() && !variables.contains(s)),
    );
    for s in others {
        point.insert(s, sample(61, 90, 91, 120)?);
    }
    let mut kept: Vec<Basic> = Vec::new();
    let mut gradients: Vec<Vec<Basic>> = Vec::new();
    for f in integrals {
        let gradient: Vec<Basic> = variables
            .iter()
            .map(|v| replaced(&derivative(f, v, 1)?, &point))
            .collect::<PolyResult<_>>()?;
        gradients.push(gradient);
        if crate::matrices::linalg::rank(&ExprMatrix::from_rows(&gradients)?)? == gradients.len() {
            kept.push(f.clone());
        } else {
            gradients.pop();
        }
    }
    Ok(kept)
}

// ---------------------------------------------------------------------------
// the solver

/// A system in the jets with its time limit (`_Problem`).
struct Problem<'a> {
    equations: &'a [Basic],
    jets: &'a Jets,
    timeout: Timeout,
    taken: BTreeSet<String>,
}

/// The solutions of a system of ordinary differential equations, given as
/// equations (`Eq` or expressions equal to zero) in the `functions` (all of
/// them when `None`) of one variable and their derivatives of any order.
///
/// The result is a list of families. A family is a list with an `Eq(f(x),
/// expression)` for each function, in the order of `functions`, with the
/// constants `C1, C2, ...`; or, when the solutions are found only implicitly,
/// a list of relations `Eq(F, G)` between the variable, the functions and the
/// constants (first integrals `Eq(F(x, y), C1)`, with the quadrature giving the
/// motion along the orbits when it is found). Several families are explicit
/// branches. An empty list: no solution was found, or the equations are
/// dependent (some function is free: `x'' + y' = 0, x' + y = 0`).
///
/// With `special_values`, an explicit family of a system with parameters gets
/// `Piecewise` cases at the isolated values of the parameters where it is
/// undefined or no longer general (the system solved again there and checked).
///
/// `ics` gives initial or boundary conditions, `{x(0): 1, y(t).diff(t).subs(t,
/// 0): 0}`: the members of the families which satisfy them are returned, with
/// the cases of the parameters (no family when none does;
/// `NotImplementedError` when they cannot be applied). (sympy/sympy#32046 DY1:
/// SymPy solves for the constants before the integrals of the solution are
/// done, and returns functions which violate the conditions.)
///
/// `ValueError` when the numbers of equations and functions differ, or the
/// functions are not of one variable (`solve_ode_system`).
pub fn solve_ode_system(
    equations: &[Basic],
    functions: Option<&[Basic]>,
    timeout: Timeout,
    special_values: bool,
    ics: Option<&[(Basic, Basic)]>,
) -> PolyResult<Vec<Family>> {
    let expressions: Vec<Basic> = equations.iter().map(as_zero).collect::<PolyResult<_>>()?;
    let found_functions: Vec<Basic> = functions.map_or_else(|| functions_of(&expressions), <[Basic]>::to_vec);
    if found_functions.is_empty() {
        return Err(PolyError::Value("no unknown function".to_string()));
    }
    if expressions.len() != found_functions.len() {
        return Err(PolyError::Value(format!(
            "{} equations for {} functions",
            expressions.len(),
            found_functions.len()
        )));
    }
    if let Some(ics) = ics {
        let general: Vec<Family> =
            solve_ode_system(&expressions, Some(&found_functions), timeout, special_values, None)?;
        return apply_system_conditions(&general, &expressions, &found_functions, ics, timeout, special_values);
    }
    let x: Basic = variable(&found_functions)?;
    let jets: Jets = Jets::new(&found_functions, &x);
    let in_jets: Vec<Basic> = expressions
        .iter()
        .map(|e| jets.into_jets(e))
        .collect::<PolyResult<_>>()?;
    let problem = Problem {
        equations: &in_jets,
        jets: &jets,
        timeout,
        taken: names_in(&expressions),
    };
    let families: Vec<Family> = solve(&problem)?;
    if special_values && families.len() == 1 && explicit(&families[0], &found_functions) {
        if let Some(cased) = family_cases(&families[0], &expressions, &found_functions, &x, timeout)? {
            return Ok(vec![cased]);
        }
    }
    Ok(families)
}

/// (`_explicit`)
fn explicit(family: &[Basic], functions: &[Basic]) -> bool {
    family.len() == functions.len()
        && family.iter().zip(functions).all(|(s, f)| {
            let (lhs, rhs) = sides(s);
            lhs == f && is_expr(rhs) && !has_any(rhs, functions)
        })
}

/// (`_solve`)
fn solve(problem: &Problem) -> PolyResult<Vec<Family>> {
    let jets: &Jets = problem.jets;
    if let Some(forms) = linear_equations(problem.equations, jets)? {
        let solution: Option<Vec<Basic>> =
            attempt(problem.timeout, || solve_linear(&forms, jets, &problem.taken))?.flatten();
        if let Some(solution) = solution {
            return Ok(vec![jets
                .functions
                .iter()
                .zip(&solution)
                .map(|(f, e)| eq(f, e))
                .collect()]);
        }
    }
    solve_nonlinear(problem)
}

/// The solutions of a block: the explicit ones by function, and the relations
/// of an implicit solution (`_BlockSolution`).
type BlockSolution = (BTreeMap<usize, Basic>, Vec<Basic>);

/// (`_solve_nonlinear`)
fn solve_nonlinear(problem: &Problem) -> PolyResult<Vec<Family>> {
    let jets: &Jets = problem.jets;
    let n: usize = jets.functions.len();
    let Some(normal) = normal_form(problem.equations, jets)? else {
        return Ok(Vec::new());
    };
    let dynamic: Vec<usize> = (0..n).filter(|i| normal[*i].0 > 0).collect();
    let algebraic: Vec<usize> = (0..n).filter(|i| normal[*i].0 == 0).collect();
    let successors: Vec<Vec<usize>> = dynamic
        .iter()
        .map(|i| {
            (0..dynamic.len())
                .filter(|q| dynamic[*q] != *i && jets.order(&normal[*i].1, dynamic[*q]).is_some())
                .collect()
        })
        .collect();
    let blocks: Vec<Vec<usize>> = components(&successors)
        .into_iter()
        .map(|block| block.into_iter().map(|k| dynamic[k]).collect())
        .collect();
    // the functions of the other blocks which the equations of a block need
    let needs = |block: &[usize]| -> BTreeSet<usize> {
        block
            .iter()
            .flat_map(|i| {
                dynamic
                    .iter()
                    .copied()
                    .filter(|j| !block.contains(j) && jets.order(&normal[*i].1, *j).is_some())
            })
            .collect()
    };
    let needed: BTreeSet<usize> = blocks.iter().flat_map(|block| needs(block)).collect();
    let mut families: Vec<BlockSolution> = vec![(BTreeMap::new(), Vec::new())];
    for block in &blocks {
        let mut following: Vec<BlockSolution> = Vec::new();
        for (known, relations) in &families {
            if !needs(block).iter().all(|j| known.contains_key(j)) {
                continue;
            }
            for (solved, implicit) in solve_block(problem, &normal, block, known)? {
                if !implicit.is_empty() && block.iter().any(|i| needed.contains(i)) {
                    continue;
                }
                let mut merged: BTreeMap<usize, Basic> = known.clone();
                merged.extend(solved);
                let mut all: Vec<Basic> = relations.clone();
                all.extend(implicit);
                following.push((merged, all));
            }
        }
        following.truncate(MAX_FAMILIES);
        families = following;
        if families.is_empty() {
            return Ok(Vec::new());
        }
    }
    let mut result: Vec<Family> = Vec::new();
    for (mut known, relations) in families {
        for &i in &algebraic {
            let value: Basic = substituted_jets(&normal[i].1, &known, jets)?;
            known.insert(i, tidied(&value)?);
        }
        let mut family: Family = known.iter().map(|(i, e)| eq(&jets.functions[*i], e)).collect();
        if relations.is_empty() && family.len() != n {
            continue;
        }
        let implicit: bool = !relations.is_empty();
        family.extend(relations);
        if implicit || verified_family(problem, &family)? {
            result.push(family);
        }
    }
    Ok(result)
}

/// `e` with the jets of the solved functions replaced by the derivatives of
/// their solutions (`_substituted_jets`).
fn substituted_jets(e: &Basic, known: &BTreeMap<usize, Basic>, jets: &Jets) -> R {
    let rows: Vec<Vec<Basic>> = jets.rows();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (i, value) in known {
        for (k, s) in rows[*i].iter().enumerate() {
            if e.has(s) {
                rule.insert(s.clone(), derivative(value, &jets.x, k)?);
            }
        }
    }
    replaced(e, &rule)
}

/// Whether the explicit family solves the system, by substitution
/// (`_verified_family`).
fn verified_family(problem: &Problem, family: &[Basic]) -> PolyResult<bool> {
    let jets: &Jets = problem.jets;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (s, row) in family.iter().zip(jets.rows()) {
        for (k, symbol) in row.into_iter().enumerate() {
            rule.insert(symbol, derivative(&expr(sides(s).1)?, &jets.x, k)?);
        }
    }
    for e in problem.equations {
        if !solves_identically(&doit(&replaced(e, &rule)?)?, &jets.x)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn values_of(map: &BTreeMap<usize, Basic>) -> Vec<Basic> {
    map.values().cloned().collect()
}

/// The solutions of the component `block` with the solutions `known` of the
/// components before it substituted, their new constants named apart from
/// those of `known` (`_solve_block`).
fn solve_block(
    problem: &Problem,
    normal: &NormalForm,
    block: &[usize],
    known: &BTreeMap<usize, Basic>,
) -> PolyResult<Vec<BlockSolution>> {
    let mut rhs: BTreeMap<usize, Basic> = BTreeMap::new();
    for &i in block {
        rhs.insert(i, substituted_jets(&normal[i].1, known, problem.jets)?);
    }
    let own: BTreeSet<String> = union(&problem.taken, names_in(&values_of(&rhs)));
    let used: BTreeSet<String> = union(&own, names_in(&values_of(known)));
    solve_component(problem, normal, block, known, &rhs)?
        .into_iter()
        .map(|solved| named_apart(solved, &own, &used))
        .collect()
}

/// The block solution with its constants which are not those of its equations
/// (`own`) renamed when another component uses their names (`_named_apart`).
fn named_apart(solved: BlockSolution, own: &BTreeSet<String>, used: &BTreeSet<String>) -> PolyResult<BlockSolution> {
    let mut parts: Vec<Basic> = values_of(&solved.0);
    for r in &solved.1 {
        parts.push(difference(r)?);
    }
    let found: Vec<Basic> = sorted_by_name(
        parts
            .iter()
            .flat_map(|e| e.free_symbols())
            .filter(|c| is_constant_symbol(c) && !own.contains(name_of(c))),
    );
    let clashing: Vec<Basic> = found.iter().filter(|c| used.contains(name_of(c))).cloned().collect();
    if clashing.is_empty() {
        return Ok(solved);
    }
    let taken: BTreeSet<String> = union(used, found.iter().map(|c| name_of(c).to_string()).collect());
    let fresh: Vec<Basic> = constants(clashing.len(), &taken);
    let rule: HashMap<Basic, Basic> = clashing.into_iter().zip(fresh).collect();
    let mut of_functions: BTreeMap<usize, Basic> = BTreeMap::new();
    for (i, e) in &solved.0 {
        of_functions.insert(*i, replaced(e, &rule)?);
    }
    let mut relations: Vec<Basic> = Vec::new();
    for r in &solved.1 {
        let (lhs, rhs) = sides(r);
        relations.push(eq(&replaced(&expr(lhs)?, &rule)?, &replaced(&expr(rhs)?, &rule)?));
    }
    Ok((of_functions, relations))
}

/// (`_solve_component`)
fn solve_component(
    problem: &Problem,
    normal: &NormalForm,
    block: &[usize],
    known: &BTreeMap<usize, Basic>,
    rhs: &BTreeMap<usize, Basic>,
) -> PolyResult<Vec<BlockSolution>> {
    let jets: &Jets = problem.jets;
    let x: &Basic = &jets.x;
    if let [i] = block {
        let f: &Basic = &jets.functions[*i];
        let equation: Basic = jets.out(&sub(&jets.symbol(*i, normal[*i].0), &rhs[i])?)?;
        let mut found: Vec<BlockSolution> = Vec::new();
        for s in solve_ode(&equation, f, problem.timeout, true)? {
            let (left, right) = sides(&s);
            if left == f && is_expr(right) && !right.has(f) {
                found.push((BTreeMap::from([(*i, right.clone())]), Vec::new()));
            } else {
                found.push((BTreeMap::new(), vec![s]));
            }
        }
        return Ok(found);
    }
    // a component of several functions: linear in them, or nonlinear
    let functions: Vec<Basic> = block.iter().map(|i| jets.functions[*i].clone()).collect();
    let sub_jets: Jets = Jets::new(&functions, x);
    let equations: Vec<Basic> = block
        .iter()
        .map(|i| sub(&jets.symbol(*i, normal[*i].0), &rhs[i]))
        .collect::<PolyResult<_>>()?;
    let rows: Vec<Vec<Basic>> = jets.rows();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (position, i) in block.iter().enumerate() {
        for (k, jet) in rows[*i].iter().enumerate() {
            rule.insert(jet.clone(), sub_jets.symbol(position, k));
        }
    }
    let local: Vec<Basic> = equations
        .iter()
        .map(|e| replaced(e, &rule))
        .collect::<PolyResult<_>>()?;
    let linear: Option<Vec<LinearEquation>> = linear_equations(&local, &sub_jets)?;
    let mut others: Vec<Basic> = values_of(known);
    others.extend(values_of(rhs));
    let taken: BTreeSet<String> = union(&problem.taken, names_in(&others));
    if let Some(forms) = linear {
        let Some(solution) = solve_linear(&forms, &sub_jets, &taken)? else {
            return Ok(Vec::new());
        };
        return Ok(vec![(block.iter().copied().zip(solution).collect(), Vec::new())]);
    }
    if block.iter().any(|i| normal[*i].0 != 1) {
        return Ok(Vec::new());
    }
    let fields: Vec<Basic> = block
        .iter()
        .map(|i| replaced(&rhs[i], &rule))
        .collect::<PolyResult<_>>()?;
    let states: Vec<Basic> = (0..block.len()).map(|position| sub_jets.symbol(position, 0)).collect();
    if fields.iter().any(|e| e.has(x)) {
        return Ok(Vec::new());
    }
    let sub_problem = Problem {
        equations: &local,
        jets: &sub_jets,
        timeout: problem.timeout,
        taken,
    };
    let solved: Vec<BlockSolution> = if block.len() == 2 {
        planar(&sub_problem, &fields[0], &fields[1], &states[0], &states[1])?
    } else {
        integrable(&sub_problem, &fields, &states)?
    };
    Ok(solved
        .into_iter()
        .map(|(of_functions, implicit)| (of_functions.into_iter().map(|(p, e)| (block[p], e)).collect(), implicit))
        .collect())
}

// ---------------------------------------------------------------------------
// autonomous components

/// The antiderivatives found (or not) for the motion on the orbits, kept so
/// that the branches whose fields differ by their sign (`x' = +-sqrt(...)`)
/// integrate once (`_Quadratures`).
struct Quadratures {
    found: Vec<(Basic, Option<Basic>)>,
}

impl Quadratures {
    fn new() -> Quadratures {
        Quadratures { found: Vec::new() }
    }

    /// (`antiderivative`)
    fn antiderivative(&mut self, integrand: &Basic, state: &Basic, timeout: Timeout) -> PolyResult<Option<Basic>> {
        for (known, g) in &self.found {
            if integrand == known || is_zero_node(&expand(&sub(integrand, known)?)?) {
                return Ok(g.clone());
            }
            if *integrand == neg(known)? || is_zero_node(&expand(&add(&[integrand.clone(), known.clone()])?)?) {
                return g.as_ref().map(neg).transpose();
            }
        }
        // (a share of the time limit: the motion on the orbits of the rigid body is an elliptic integral, which
        // the integrators look for in vain for minutes)
        let seconds: Timeout = timeout.map(|t| QUADRATURE_SHARE * t);
        let g: Option<Basic> = attempt(seconds, || {
            crate::integrals::indefinite::closed_antiderivative(integrand, state, false, true, seconds)
        })?
        .flatten();
        self.found.push((integrand.clone(), g.clone()));
        Ok(g)
    }
}

/// The motion along an orbit: `u' = field(u)` for the function at `position`,
/// by a quadrature `Integral(1/field, u) = x + constant`, inverted when it can
/// be (`_time_relations`).
fn time_relations(
    problem: &Problem,
    position: usize,
    field: &Basic,
    state: &Basic,
    constant: &Basic,
    quadratures: &mut Quadratures,
) -> PolyResult<Vec<BlockSolution>> {
    let jets: &Jets = problem.jets;
    let x: &Basic = &jets.x;
    let f: &Basic = &jets.functions[position];
    let explicit_at = |e: Basic| -> BlockSolution { (BTreeMap::from([(position, e)]), Vec::new()) };
    if is_zero_node(&normal(field)?) {
        return Ok(vec![explicit_at(constant.clone())]);
    }
    let integrand: Basic = normal(&div(&Basic::one(), field)?)?;
    let time: Basic = add(&[x.clone(), constant.clone()])?;
    let Some(g) = quadratures.antiderivative(&integrand, state, problem.timeout)? else {
        let motion: Basic = product(&replaced_one(&integrand, state, f)?, &derivative(f, x, 1)?)?;
        let quadrature: Basic = crate::integrals::integral::integral(&motion, x, None)?;
        return Ok(vec![(BTreeMap::new(), vec![eq(&time, &quadrature)])]);
    };
    let relation: Basic = eq(&replaced_one(&g, state, f)?, &time);
    let mut found: Vec<BlockSolution> = Vec::new();
    for branch in inverted(&relation, f)? {
        let residual: Basic = sub(&derivative(&branch, x, 1)?, &replaced_one(field, state, &branch)?)?;
        if solves_identically(&residual, x)? {
            found.push(explicit_at(branch));
        }
    }
    if found.is_empty() {
        found.push((BTreeMap::new(), vec![relation]));
    }
    Ok(found)
}

/// `u' = P(u, v), v' = Q(u, v)`: by polar coordinates when the field commutes
/// with the rotations, otherwise by the orbits `dv/du = Q/P` (`_planar`).
fn planar(problem: &Problem, p: &Basic, q: &Basic, u: &Basic, v: &Basic) -> PolyResult<Vec<BlockSolution>> {
    let by_radius: Vec<BlockSolution> = polar(problem, p, q, u, v)?;
    if !by_radius.is_empty() {
        return Ok(by_radius);
    }
    let found: Vec<BlockSolution> = orbits(problem, p, q, u, v, 0)?;
    if !found.is_empty() {
        return Ok(found);
    }
    orbits(problem, q, p, v, u, 1)
}

/// The planar field commuting with the rotations `-v d/du + u d/dv` (`P(r cos,
/// r sin)` and `Q` rotated with the point): `rho = u**2 + v**2` and the angle
/// satisfy `rho' = 2 sqrt(rho) P(sqrt(rho), 0)` and `theta' = Q(sqrt(rho),
/// 0)/sqrt(rho)` (`_polar`).
fn polar(problem: &Problem, p: &Basic, q: &Basic, u: &Basic, v: &Basic) -> PolyResult<Vec<BlockSolution>> {
    use crate::functions::elementary::trigonometric::{cos, sin};
    // -v df/du + u df/dv
    let rotated = |f: &Basic| -> R {
        add(&[
            product(&neg(v)?, &derivative(f, u, 1)?)?,
            product(u, &derivative(f, v, 1)?)?,
        ])
    };
    let first: Basic = add(&[rotated(p)?, q.clone()])?;
    let second: Basic = sub(&rotated(q)?, p)?;
    if !(is_zero(&first)? && is_zero(&second)?) {
        return Ok(Vec::new());
    }
    let x: &Basic = &problem.jets.x;
    let rho: Basic = crate::core::symbol::Dummy::new("rho", &[(crate::core::assumptions::Predicate::positive, true)]).0;
    let radius: Basic = pow(&rho, &Basic::half())?;
    let axis: HashMap<Basic, Basic> = HashMap::from([(u.clone(), radius.clone()), (v.clone(), Basic::zero())]);
    let radial_rate: Basic = tidied(&product(&product(&int(2), &radius)?, &replaced(p, &axis)?)?)?;
    let angular_rate: Basic = tidied(&div(&replaced(q, &axis)?, &radius)?)?;
    if is_zero(&radial_rate)? || angular_rate.has(u) || angular_rate.has(v) {
        return Ok(Vec::new());
    }
    let r: Basic = function_of("rho", x)?;
    let equation: Basic = sub(&derivative(&r, x, 1)?, &replaced_one(&radial_rate, &rho, &r)?)?;
    let radial: Vec<Basic> = solve_ode(&equation, &r, problem.timeout, true)?;
    let taken: BTreeSet<String> = union(&problem.taken, names_in(&[radial_rate, angular_rate.clone()]));
    let mut found: Vec<BlockSolution> = Vec::new();
    for s in &radial {
        let (lhs, squared) = sides(s);
        if *lhs != r || !is_expr(squared) || squared.has(&r) {
            continue;
        }
        let taken_here: BTreeSet<String> = union(&taken, names_in(std::slice::from_ref(squared)));
        let angle_rate: Basic = tidied(&replaced_one(&angular_rate, &rho, squared)?)?;
        let angle: Option<Basic> = attempt(problem.timeout, || {
            crate::integrals::indefinite::closed_antiderivative(&angle_rate, x, false, true, None)
        })?
        .flatten();
        let Some(angle) = angle else { continue };
        let theta: Basic = add(&[angle, one_constant(&taken_here)])?;
        let modulus: Basic = pow(squared, &Basic::half())?;
        found.push((
            BTreeMap::from([
                (0, tidied(&product(&modulus, &cos(&theta)?)?)?),
                (1, tidied(&product(&modulus, &sin(&theta)?)?)?),
            ]),
            Vec::new(),
        ));
    }
    Ok(found)
}

/// The orbits of `u' = P, v' = Q` (`u` the function at `first`): `dv/du =
/// Q/P`; an orbit `v = g(u, C1)` gives the motion by a quadrature, an implicit
/// one is a first integral (`_orbits`).
fn orbits(
    problem: &Problem,
    p: &Basic,
    q: &Basic,
    u: &Basic,
    v: &Basic,
    first: usize,
) -> PolyResult<Vec<BlockSolution>> {
    let jets: &Jets = problem.jets;
    if is_zero(p)? {
        return Ok(Vec::new());
    }
    let second: usize = 1 - first;
    let s: Basic = dummy("s");
    let g: Basic = function_of(function_name(&jets.functions[second]), &s)?;
    let slope: Basic = tidied(&replaced(
        &div(q, p)?,
        &HashMap::from([(u.clone(), s.clone()), (v.clone(), g.clone())]),
    )?)?;
    // (an implicit orbit is a first integral: kept as it is, not made explicit on branches)
    let of_slope: Vec<Basic> = solve_ode(&sub(&derivative(&g, &s, 1)?, &slope)?, &g, problem.timeout, false)?;
    let mut found: Vec<BlockSolution> = Vec::new();
    let (fu, fv): (&Basic, &Basic) = (&jets.functions[first], &jets.functions[second]);
    let mut quadratures: Quadratures = Quadratures::new();
    for orbit in &of_slope {
        let branches: Vec<Basic> = inverted(orbit, &g)?;
        if branches.is_empty() {
            let rule: HashMap<Basic, Basic> = HashMap::from([(g.clone(), fv.clone()), (s.clone(), fu.clone())]);
            let (lhs, rhs) = sides(orbit);
            let relation: Basic = constant_form(
                &eq(&replaced(&expr(lhs)?, &rule)?, &replaced(&expr(rhs)?, &rule)?),
                &problem.taken,
            )?;
            if first_integral_holds(
                &relation,
                &[fu.clone(), fv.clone()],
                &[p.clone(), q.clone()],
                &[u.clone(), v.clone()],
                &jets.x,
            )? {
                found.push((BTreeMap::new(), vec![relation]));
            }
            continue;
        }
        for branch in &branches {
            let mut taken: BTreeSet<String> = union(&problem.taken, names_in(std::slice::from_ref(branch)));
            let constant: Basic = one_constant(&taken);
            let field: Basic = tidied(&replaced_one(p, v, &replaced_one(branch, &s, u)?)?)?;
            taken.insert(name_of(&constant).to_string());
            let local = Problem {
                equations: problem.equations,
                jets,
                timeout: problem.timeout,
                taken,
            };
            for (of_functions, implicit) in time_relations(&local, first, &field, u, &constant, &mut quadratures)? {
                if let Some(motion) = of_functions.get(&first) {
                    let other: Basic = tidied(&replaced_one(branch, &s, motion)?)?;
                    found.push((BTreeMap::from([(first, motion.clone()), (second, other)]), Vec::new()));
                } else {
                    let mut relations: Vec<Basic> = vec![eq(fv, &replaced_one(branch, &s, fu)?)];
                    relations.extend(implicit);
                    found.push((BTreeMap::new(), relations));
                }
            }
        }
    }
    Ok(found)
}

/// `Eq(F, C)` for a relation `G = 0` linear in its one constant `C` (not one
/// of `taken`), with a numerical coefficient: the first integral `F` on the
/// left (`_constant_form`).
fn constant_form(relation: &Basic, taken: &BTreeSet<String>) -> R {
    let r: Basic = difference(relation)?;
    let of_relation: Vec<Basic> = r
        .free_symbols()
        .into_iter()
        .filter(|c| is_constant_symbol(c) && !taken.contains(name_of(c)))
        .collect();
    let [c] = of_relation.as_slice() else {
        return Ok(relation.clone());
    };
    let coefficient: Basic = normal(&derivative(&r, c, 1)?)?;
    if !crate::core::assumptions::is_number(&coefficient) || is_zero_node(&coefficient) {
        return Ok(relation.clone());
    }
    let rest: Basic = replaced_one(&r, c, &Basic::zero())?;
    Ok(eq(&tidied(&div(&neg(&rest)?, &coefficient)?)?, c))
}

/// Whether `lhs - rhs` of `relation`, a function of the states and a constant
/// alone, is constant along the field (`_first_integral_holds`).
fn first_integral_holds(
    relation: &Basic,
    functions: &[Basic],
    field: &[Basic],
    states: &[Basic],
    x: &Basic,
) -> PolyResult<bool> {
    let rule: HashMap<Basic, Basic> = functions.iter().cloned().zip(states.iter().cloned()).collect();
    let g: Basic = replaced(&difference(relation)?, &rule)?;
    if g.has(x) {
        return Ok(false);
    }
    solves_identically(&flow_derivative(&g, states, field)?, x)
}

/// The states of a branch replaced by its values.
fn on_branch(e: &Basic, states: &[Basic], branch: &BTreeMap<usize, Basic>) -> R {
    replaced(
        e,
        &branch
            .iter()
            .map(|(j, value)| (states[*j].clone(), value.clone()))
            .collect(),
    )
}

/// An autonomous polynomial system of `n` functions with `n - 1` independent
/// polynomial first integrals: the integrals solved for `n - 1` functions in
/// terms of the remaining one, whose motion is a quadrature (`_integrable`).
fn integrable(problem: &Problem, fields: &[Basic], states: &[Basic]) -> PolyResult<Vec<BlockSolution>> {
    let jets: &Jets = problem.jets;
    let n: usize = states.len();
    if fields
        .iter()
        .any(|e| polynomial_like(e, states, PolynomialKind::Polynomial) != Some(true))
    {
        return Ok(Vec::new());
    }
    let mut integrals: Vec<Basic> = Vec::new();
    for degree in 1..=FIRST_INTEGRAL_DEGREE {
        integrals = polynomial_first_integrals(fields, states, degree)?;
        if integrals.len() >= n - 1 {
            break;
        }
    }
    if integrals.len() < n - 1 {
        return Ok(Vec::new());
    }
    integrals.truncate(n - 1);
    let of_integrals: Vec<Basic> = constants(n - 1, &problem.taken);
    let rule: HashMap<Basic, Basic> = states.iter().cloned().zip(jets.functions.iter().cloned()).collect();
    let relations: Vec<Basic> = integrals
        .iter()
        .zip(&of_integrals)
        .map(|(f, c)| Ok(eq(&replaced(f, &rule)?, c)))
        .collect::<PolyResult<_>>()?;
    let taken: BTreeSet<String> = union(
        &problem.taken,
        of_integrals.iter().map(|c| name_of(c).to_string()).collect(),
    );
    for free in 0..n {
        let others: Vec<usize> = (0..n).filter(|k| *k != free).collect();
        let Some(branches) = solved_integrals(&integrals, &of_integrals, states, &others)? else {
            continue;
        };
        let mut found: Vec<BlockSolution> = Vec::new();
        let motion_of: &Basic = &jets.functions[free];
        let mut quadratures: Quadratures = Quadratures::new();
        for branch in branches.iter().take(MAX_FAMILIES) {
            let field: Basic = normal(&on_branch(&fields[free], states, branch)?)?;
            if others.iter().any(|j| field.has(&states[*j])) {
                continue;
            }
            let constant: Basic = one_constant(&taken);
            let mut of_local: BTreeSet<String> = taken.clone();
            of_local.insert(name_of(&constant).to_string());
            let local = Problem {
                equations: problem.equations,
                jets,
                timeout: problem.timeout,
                taken: of_local,
            };
            // the other functions on the branch, in terms of the free one
            let orbit: Vec<Basic> = branch
                .iter()
                .map(|(j, e)| Ok(eq(&jets.functions[*j], &replaced_one(e, &states[free], motion_of)?)))
                .collect::<PolyResult<_>>()?;
            for (of_functions, implicit) in
                time_relations(&local, free, &field, &states[free], &constant, &mut quadratures)?
            {
                if let Some(motion) = of_functions.get(&free) {
                    let mut values: BTreeMap<usize, Basic> = BTreeMap::from([(free, motion.clone())]);
                    for (j, e) in branch {
                        values.insert(*j, tidied(&replaced_one(e, &states[free], motion)?)?);
                    }
                    found.push((values, Vec::new()));
                } else {
                    let mut all: Vec<Basic> = orbit.clone();
                    all.extend(implicit);
                    found.push((BTreeMap::new(), all));
                }
            }
        }
        if !found.is_empty() {
            return Ok(found);
        }
    }
    Ok(vec![(BTreeMap::new(), relations)])
}

/// The branches of the functions `others`, each integral solved for one of
/// them in turn; `None` when an integral is not solved (the loop of
/// `_integrable`).
fn solved_integrals(
    integrals: &[Basic],
    of_integrals: &[Basic],
    states: &[Basic],
    others: &[usize],
) -> PolyResult<Option<Vec<BTreeMap<usize, Basic>>>> {
    let mut branches: Vec<BTreeMap<usize, Basic>> = vec![BTreeMap::new()];
    let mut remaining: Vec<usize> = (0..integrals.len()).collect();
    let mut progress: bool = true;
    while !remaining.is_empty() && progress {
        progress = false;
        'search: for index in remaining.clone() {
            for &k in others {
                if branches.iter().any(|branch| branch.contains_key(&k)) {
                    continue;
                }
                let f: Basic = sub(&integrals[index], &of_integrals[index])?;
                if !f.has(&states[k]) {
                    continue;
                }
                let mut extended: Vec<BTreeMap<usize, Basic>> = Vec::new();
                for branch in &branches {
                    let value: Basic = on_branch(&f, states, branch)?;
                    if others
                        .iter()
                        .any(|j| *j != k && !branch.contains_key(j) && value.has(&states[*j]))
                    {
                        extended.clear();
                        break;
                    }
                    let roots: Vec<Basic> =
                        crate::solvers::solvers::solve_equation_cases(&value, &states[k], false)?.unwrap_or_default();
                    if roots.is_empty() {
                        extended.clear();
                        break;
                    }
                    for root in roots {
                        let mut new: BTreeMap<usize, Basic> = branch.clone();
                        new.insert(k, root);
                        extended.push(new);
                    }
                }
                if !extended.is_empty() {
                    branches = extended;
                    remaining.retain(|i| *i != index);
                    progress = true;
                    break 'search;
                }
            }
        }
    }
    Ok(remaining.is_empty().then_some(branches))
}

// ---------------------------------------------------------------------------
// the cases of the parameters and the checks

/// The explicit family with its cases at the isolated values of the
/// parameters (those the linear solver did not make itself)
/// (`_family_cases`).
fn family_cases(
    family: &[Basic],
    equations: &[Basic],
    functions: &[Basic],
    x: &Basic,
    timeout: Timeout,
) -> PolyResult<Option<Family>> {
    use crate::solvers::ode_cases::{defined_equation, function_cases, generic, vector_solution_cases};
    let of_functions: Vec<Basic> = family.iter().map(|s| expr(sides(s).1)).collect::<PolyResult<_>>()?;
    let of_equations: BTreeSet<Basic> = equations.iter().flat_map(|e| e.free_symbols()).collect();
    let of_family: Vec<Basic> = sorted_by_name(
        of_functions
            .iter()
            .flat_map(|e| e.free_symbols())
            .filter(|c| is_constant_symbol(c) && !of_equations.contains(c)),
    );
    let parameters: Vec<Basic> = sorted_by_name(of_equations.into_iter().filter(|s| s.is_symbol() && s != x));
    if parameters.is_empty()
        || of_functions
            .iter()
            .any(crate::functions::elementary::piecewise::has_piecewise)
    {
        return Ok(None);
    }
    let at = |point: &Point| -> PolyResult<Vec<Basic>> {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        equations.iter().map(|e| replaced(e, &rule)).collect()
    };
    let defined = |point: &Point| -> bool {
        match at(point) {
            Ok(there) => there.iter().all(|e| defined_equation(e, x)),
            Err(_) => false,
        }
    };
    let solve_at = |point: &Point| -> PolyResult<Option<Vec<Basic>>> {
        let there: Vec<Basic> = at(point)?;
        let families: Vec<Family> = solve_ode_system(&there, Some(functions), timeout, false, None)?;
        let [only] = families.as_slice() else {
            return Ok(None);
        };
        if !explicit(only, functions) || check_ode_system(&there, only, Some(functions))? != Some(true) {
            return Ok(None);
        }
        let values: Vec<Basic> = only.iter().map(|s| sides(s).1.clone()).collect();
        let found: Vec<Basic> = sorted_by_name(values.iter().flat_map(|e| e.free_symbols()).filter(is_constant_symbol));
        if found.len() != of_family.len() {
            return Ok(None);
        }
        let rename: HashMap<Basic, Basic> = found.into_iter().zip(of_family.iter().cloned()).collect();
        Ok(Some(
            values
                .iter()
                .map(|e| Ok(generic(&replaced(e, &rename)?)))
                .collect::<PolyResult<_>>()?,
        ))
    };
    let cases: Vec<(Vec<Basic>, Basic)> =
        vector_solution_cases(&of_functions, &of_family, &parameters, &solve_at, &defined)?;
    if cases.len() == 1 {
        return Ok(None);
    }
    let mut cased: Family = Vec::new();
    for (i, f) in functions.iter().enumerate() {
        let of_f: Vec<(Basic, Basic)> = cases
            .iter()
            .map(|(values, condition)| (values[i].clone(), condition.clone()))
            .collect();
        cased.push(eq(f, &function_cases(of_f)?));
    }
    Ok(Some(cased))
}

/// Whether the explicit `family` (`Eq(f(x), expression)` for every function)
/// solves the system: `true` when every residual is proved zero or is zero at
/// the sample points, `false` when one is not, `None` for a family which is
/// not explicit.
///
/// `family` may hold several families one after the other, each with an
/// equation for every function (SymPy's `dsolve` flattens the families of a
/// nonlinear system so): every one is checked, and the answer is `false` when
/// one fails, `None` when one is not decided. An equation not solved for its
/// function (`Eq(2*x(t), ...)`) is solved for it when it is linear in it.
///
/// As [`crate::solvers::ode::check_ode_solution`], `None` (not `true`) when a
/// residual vanishes for the positive values of the variable only (`f =
/// 2*t*log(t) - 2*t` for `f' = log(t**2)`, which is wrong for `t < 0` by
/// `2*pi*I`; see `docs/conventions.md`, "Checking the families of a system")
/// (`check_ode_system`).
pub fn check_ode_system(
    equations: &[Basic],
    family: &[Basic],
    functions: Option<&[Basic]>,
) -> PolyResult<Option<bool>> {
    let expressions: Vec<Basic> = equations.iter().map(as_zero).collect::<PolyResult<_>>()?;
    if let Some(s) = family.iter().find(|s| !is_eq(s)) {
        return Err(PolyError::Type(format!("{} is not an equation", s)));
    }
    let found_functions: Vec<Basic> = match functions {
        Some(functions) => functions.to_vec(),
        None => family_functions(family, &expressions)?,
    };
    let mut solved: Vec<Basic> = Vec::new();
    for s in family {
        let Some(one) = solved_equation(s, &found_functions)? else {
            return Ok(None);
        };
        solved.push(one);
    }
    let Some(families) = split_families(&solved, &found_functions) else {
        return Ok(None);
    };
    let x: Basic = variable(&found_functions)?;
    let mut verdict: Option<bool> = Some(true);
    for one_family in &families {
        match check_family(&expressions, one_family, &x)? {
            Some(false) => return Ok(Some(false)),
            None => verdict = None,
            Some(true) => {}
        }
    }
    Ok(verdict)
}

/// The unknown functions of a family, in the order of their equations: the
/// left-hand sides, or the function of the system in an equation not solved
/// for its function (`_family_functions`).
fn family_functions(family: &[Basic], expressions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let system: Vec<Basic> = functions_of(expressions);
    let mut out: Vec<Basic> = Vec::new();
    for s in family {
        let lhs: &Basic = sides(s).0;
        let candidates: Vec<Basic> = if is_unknown(lhs) {
            vec![lhs.clone()]
        } else {
            system.iter().filter(|f| s.has(f)).cloned().collect()
        };
        if candidates.is_empty() {
            return Err(PolyError::Value(format!("{} is not an unknown function", lhs)));
        }
        for f in candidates {
            if !out.contains(&f) {
                out.push(f);
            }
        }
    }
    Ok(out)
}

/// `Eq(f, value)` for the equation `s` of one of the `functions`: `s` itself,
/// its sides exchanged, or `s` solved for the only function in it when it is
/// linear in it (`Eq(2*x(t), ...)`; the bug: `ValueError` for an equation not
/// solved for its function); `None` otherwise (`_solved_equation`).
fn solved_equation(s: &Basic, functions: &[Basic]) -> PolyResult<Option<Basic>> {
    let (lhs, rhs) = sides(s);
    let (lhs, rhs): (Basic, Basic) = (expr(lhs)?, expr(rhs)?);
    if functions.contains(&lhs) && !has_any(&rhs, functions) {
        return Ok(Some(eq(&lhs, &rhs)));
    }
    if functions.contains(&rhs) && !has_any(&lhs, functions) {
        return Ok(Some(eq(&rhs, &lhs)));
    }
    let relation: Basic = sub(&lhs, &rhs)?;
    let present: Vec<&Basic> = functions.iter().filter(|f| relation.has(f)).collect();
    let [f] = present.as_slice() else {
        return Ok(None);
    };
    if relation
        .preorder()
        .iter()
        .any(|d| matches!(d.head(), Head::Derivative) && d.has(f))
    {
        return Ok(None);
    }
    let d: Basic = dummy("f");
    let linear: Basic = replaced_one(&relation, f, &d)?;
    if linear.has(f) {
        return Ok(None);
    }
    let a: Basic = normal(&derivative(&linear, &d, 1)?)?;
    if is_zero_node(&a) || a.has(&d) {
        return Ok(None);
    }
    let b: Basic = replaced_one(&linear, &d, &Basic::zero())?;
    Ok(Some(eq(f, &normal(&div(&neg(&b)?, &a)?)?)))
}

/// The families of a list of solved equations: consecutive blocks with an
/// equation for every function (the bug: a list with two families was checked
/// by the first equation of each function only); `None` when it is not made of
/// such blocks (`_split_families`).
fn split_families(solved: &[Basic], functions: &[Basic]) -> Option<Vec<Family>> {
    let n: usize = functions.len();
    if n == 0 || solved.is_empty() || solved.len() % n != 0 {
        return None;
    }
    solved
        .chunks(n)
        .map(|block| {
            // (n equations of n functions, each of a function not seen before: every function has one)
            let mut by_function: HashMap<&Basic, &Basic> = HashMap::new();
            for s in block {
                let lhs: &Basic = sides(s).0;
                if !is_unknown(lhs) || !functions.contains(lhs) || by_function.insert(lhs, s).is_some() {
                    return None;
                }
            }
            functions
                .iter()
                .map(|f| by_function.get(f).map(|s| (*s).clone()))
                .collect()
        })
        .collect()
}

/// The verdict of [`check_ode_system`] on one explicit family
/// (`_check_family`).
fn check_family(expressions: &[Basic], family: &[Basic], x: &Basic) -> PolyResult<Option<bool>> {
    let mut positive_only: bool = false;
    for e in expressions {
        let mut residual: Basic = e.clone();
        for s in family {
            let (f, value) = sides(s);
            residual = expr(&crate::core::subs::subs(&residual, f, value)?)?;
        }
        residual = doit(&residual)?;
        if !solves_identically(&residual, x)? {
            return Ok(Some(false));
        }
        if !positive_only && nonzero_for_negative(&residual, x)? {
            positive_only = true;
        }
    }
    Ok(if positive_only { None } else { Some(true) })
}

/// The sample points of the negative axis at which a residual is evaluated
/// (`_NEGATIVE_SAMPLES`).
const NEGATIVE_SAMPLES: usize = 4;

/// Whether the residual (proved zero, or zero at the samples of the positive
/// axis) has a reliable nonzero value at a negative `x` (the other symbols
/// positive). (The bug: `f = 2*t*log(t) - 2*t` was said to solve `f' =
/// log(t**2)`, which it does for `t > 0` only.) (`_nonzero_for_negative`)
fn nonzero_for_negative(residual: &Basic, x: &Basic) -> PolyResult<bool> {
    let nonnegative: Option<bool> = crate::core::expr::is(x, crate::core::assumptions::Predicate::nonnegative);
    if !crate::settings::settings().numerical_checks || nonnegative == Some(true) || is_zero_node(residual) {
        return Ok(false);
    }
    let terms: Vec<Basic> = if residual.is_add() {
        residual.args().to_vec()
    } else {
        vec![residual.clone()]
    };
    let symbols: Vec<Basic> = sorted_by_name(residual.free_symbols().into_iter().filter(Basic::is_symbol));
    if !symbols.contains(x) {
        return Ok(false);
    }
    let mut rng = crate::random::PyRandom::from_string(&residual.to_string());
    for _ in 0..NEGATIVE_SAMPLES {
        let mut point: Vec<(Basic, Basic)> = Vec::new();
        for s in &symbols {
            let p: i64 = rng.randint(3, 19) * if s == x { -1 } else { 1 };
            point.push((
                s.clone(),
                Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(4))?,
            ));
        }
        let value_at = |e: &Basic| crate::numeric::reliable_complex(e, 30, &point);
        let Some(r) = value_at(residual) else { continue };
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

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn exponents_first_variable_highest_first() {
        assert_eq!(exponents(2, 2), vec![vec![2, 0], vec![1, 1], vec![0, 2]]);
        assert_eq!(exponents(3, 1), vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]]);
    }

    #[test]
    fn constants_not_taken() {
        let taken: BTreeSet<String> = BTreeSet::from(["C1".to_string(), "C3".to_string()]);
        assert_eq!(constants(2, &taken), vec![symbol("C2"), symbol("C4")]);
    }

    #[test]
    fn first_integrals_of_the_oscillator() {
        let (u, v) = (symbol("u"), symbol("v"));
        let field: Vec<Basic> = vec![v.clone(), neg(&u).unwrap()];
        let found: Vec<Basic> = polynomial_first_integrals(&field, &[u, v], 4).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].to_string(), "u**2 + v**2");
    }

    /// The solutions of `f' = e` for the functions of `t`, as text.
    fn shown(equations: &[Basic], functions: &[Basic]) -> Vec<Vec<String>> {
        solve_ode_system(equations, Some(functions), Some(10.0), true, None)
            .unwrap()
            .iter()
            .map(|family| family.iter().map(|s| s.to_string()).collect())
            .collect()
    }

    #[test]
    fn systems_of_the_docstring() {
        let t: Basic = symbol("t");
        let (x, y) = (function_of("x", &t).unwrap(), function_of("y", &t).unwrap());
        let of = |f: &Basic, e: Basic| eq(&derivative(f, &t, 1).unwrap(), &e);
        let functions: Vec<Basic> = vec![x.clone(), y.clone()];
        // the real form of exp(+-I*t)
        assert_eq!(
            shown(&[of(&x, y.clone()), of(&y, neg(&x).unwrap())], &functions),
            vec![vec![
                "Eq(x(t), C1*cos(t) - C2*sin(t))",
                "Eq(y(t), -C1*sin(t) - C2*cos(t))"
            ]]
        );
        // a differential-algebraic system
        let sine: Basic = crate::functions::elementary::trigonometric::sin(&t).unwrap();
        assert_eq!(
            shown(&[of(&x, y.clone()), eq(&x, &sine)], &functions),
            vec![vec!["Eq(x(t), sin(t))", "Eq(y(t), cos(t))"]]
        );
        // first integrals of the Lotka-Volterra equations
        let xy: Basic = product(&x, &y).unwrap();
        assert_eq!(
            shown(
                &[of(&x, sub(&x, &xy).unwrap()), of(&y, sub(&xy, &y).unwrap())],
                &functions
            ),
            vec![vec!["Eq(x(t) + y(t) - log(x(t)) - log(y(t)), C1)"]]
        );
        // two components, their constants apart
        let square = |f: &Basic| pow(f, &int(2)).unwrap();
        let found = shown(&[of(&x, square(&x)), of(&y, neg(&square(&y)).unwrap())], &functions);
        assert_eq!(found.len(), 1);
        assert!(found[0][0].contains("C1") && found[0][1].contains("C2"));
    }

    #[test]
    fn families_split_and_checked() {
        // sympy/sympy#32046 DY9: a wrong family after a right one was accepted
        let t: Basic = symbol("t");
        let (x, y) = (function_of("x", &t).unwrap(), function_of("y", &t).unwrap());
        let system: Vec<Basic> = vec![
            eq(&derivative(&x, &t, 1).unwrap(), &y),
            eq(&derivative(&y, &t, 1).unwrap(), &Basic::zero()),
        ];
        let right: Vec<Basic> = vec![eq(&x, &t), eq(&y, &Basic::one())];
        let wrong: Vec<Basic> = vec![eq(&x, &t), eq(&y, &int(2))];
        assert_eq!(check_ode_system(&system, &right, None).unwrap(), Some(true));
        let both: Vec<Basic> = right.iter().chain(&wrong).cloned().collect();
        assert_eq!(check_ode_system(&system, &both, None).unwrap(), Some(false));
        assert_eq!(check_ode_system(&system, &both[..3], None).unwrap(), None);
    }
}
