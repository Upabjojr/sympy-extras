//! Port of `sympy_extras/solvers/pde_first_order.py`: first order linear and
//! quasilinear partial differential equations by the method of
//! characteristics.
//!
//! A quasilinear equation `sum_i a_i(x, u) u_{x_i} = g(x, u)` has the
//! characteristic system `dx_i/ds = a_i`, `du/ds = g` on the space of `(x_1,
//! ..., x_n, u)`. Its `n` functionally independent first integrals `phi_1,
//! ..., phi_n` give the general solution `Phi(phi_1, ..., phi_n) = 0` with an
//! arbitrary function `Phi`; when `n - 1` of them are free of `u`, it is
//! solved for `u` and the solution is explicit, `u = psi(x, F(phi_1, ...,
//! phi_{n-1}))` (Courant-Hilbert II, ch. II; Zauderer, ch. 2).
//!
//! The first integrals ([`first_integrals`]) are found in two ways:
//!
//! * *along a variable*: a variable `x_k` whose coefficient does not vanish
//!   parametrizes the characteristics, `dx_j/dx_k = a_j/a_k`; an equation
//!   whose right side depends on `x_k`, `x_j` and the variables already
//!   integrated is an ordinary differential equation solved by
//!   [`crate::solvers::dsolve::dsolve`], and its constant, solved for, is a
//!   first integral;
//! * *polynomial first integrals*: for a field of rational functions, the
//!   first integrals which are polynomials of degree at most three are a
//!   linear space, computed exactly by an ansatz with undetermined
//!   coefficients (the multipliers of Lagrange's method).
//!
//! Every first integral is verified by substitution, and the functional
//! independence of those kept is certified by the rank of their Jacobian at a
//! rational point (a full rank at one point proves it; a smaller rank only
//! drops a candidate).
//!
//! The *Cauchy problem* ([`cauchy_problem`]), `u = g` on a manifold of
//! dimension `n - 1` parametrized by `s`, is solved with the general solution
//! `psi = F(phi_1, ..., phi_{n-1})`: on the data, `w_i = phi_i(gamma(s),
//! g(s))` is inverted for the parameters `s` (possible where the data are not
//! characteristic) and `F(w) = psi(gamma(s(w)), g(s(w)))`. The solution is
//! returned only when it is verified, the equation and the data both by
//! substitution: an inversion which holds on part of the manifold only (a
//! square root of `s^2`) gives nothing.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::core::basic::{Basic, UndefinedFunction};
use crate::error::PolyResult;
use crate::matrices::dense::ExprMatrix;
use crate::numbers::{rat, Rat};
use crate::polys::polytools::Poly;
use crate::solvers::names::{constants_in, name_of, names_in};
use crate::solvers::pde_common::{
    add, applied_functions, arbitrary_functions, as_zero, attempt, check_explicit, check_implicit, derivative_node, diff,
    diff_counts, div, dummy, eq, expand, free_of_any, has_any, int, is_zero, is_zero_node, isolated_root, limit, lookup,
    monomials_of_degree, mul, neg, polynomial, replaced, same_function, settings_timeout, simplified, simplify,
    sorted_by_name, sub, undefined, unit_index, value_error, JetEquation, Rule, Timeout, R,
};

/// A first order quasilinear equation `sum a_i u_{x_i} = g`
/// (`QuasilinearEquation`).
#[derive(Debug, Clone)]
pub struct QuasilinearEquation {
    /// The unknown.
    pub u: Basic,
    /// The independent variables.
    pub variables: Vec<Basic>,
    /// The symbol standing for `u` in the coefficients (`U`).
    pub unknown: Basic,
    /// The `a_i`, in the variables and the symbol of `u`.
    pub coefficients: Vec<Basic>,
    /// `g`, in the variables and the symbol of `u`.
    pub rhs: Basic,
    /// Whether the `a_i` are free of the unknown and `g` is linear in it (a
    /// linear equation).
    pub linear: bool,
}

impl QuasilinearEquation {
    pub fn new(
        u: Basic,
        variables: Vec<Basic>,
        unknown: Basic,
        coefficients: Vec<Basic>,
        rhs: Basic,
    ) -> PolyResult<QuasilinearEquation> {
        let linear: bool = !coefficients.iter().any(|a| a.has(&unknown))
            && is_zero_node(&diff_counts(&rhs, &[(unknown.clone(), 2)])?)
            && !diff(&rhs, &unknown)?.has(&unknown);
        Ok(QuasilinearEquation {
            u,
            variables,
            unknown,
            coefficients,
            rhs,
            linear,
        })
    }

    /// The characteristic field `(a_1, ..., a_n, g)` on the variables and the
    /// symbol of the unknown (`field`).
    pub fn field(&self) -> Vec<Basic> {
        let mut field: Vec<Basic> = self.coefficients.clone();
        field.push(self.rhs.clone());
        field
    }

    /// The variables and the symbol of the unknown.
    fn coordinates(&self) -> Vec<Basic> {
        let mut coordinates: Vec<Basic> = self.variables.clone();
        coordinates.push(self.unknown.clone());
        coordinates
    }

    /// (`__repr__`)
    pub fn repr(&self) -> String {
        let shown: Vec<String> = self.coefficients.iter().map(Basic::to_string).collect();
        format!("QuasilinearEquation([{}], {})", shown.join(", "), self.rhs)
    }
}

/// The coefficients of a first order equation linear in the first derivatives
/// of `u` (`None` for any other equation) (`quasilinear_equation`).
pub fn quasilinear_equation(equation: &Basic, u: &Basic) -> PolyResult<Option<QuasilinearEquation>> {
    let jet = JetEquation::new(equation, u)?;
    if jet.order != 1 {
        return Ok(None);
    }
    let n: usize = jet.variables.len();
    let derivatives: Vec<Basic> = (0..n)
        .map(|i| {
            jet.jet(&unit_index(n, i))
                .cloned()
                .unwrap_or_else(|| dummy("unused"))
        })
        .collect();
    let mut coefficients: Vec<Basic> = Vec::new();
    for d in &derivatives {
        let a: Basic = diff(&jet.expression, d)?;
        if has_any(&a, &derivatives) {
            return Ok(None);
        }
        coefficients.push(a);
    }
    let zeros: Rule = derivatives.iter().map(|s| (s.clone(), Basic::zero())).collect();
    let rest: Basic = replaced(&jet.expression, &zeros)?;
    if coefficients.iter().all(is_zero_node) {
        return Ok(None);
    }
    let unknown: Basic = jet.unknown().clone();
    QuasilinearEquation::new(u.clone(), jet.variables, unknown, coefficients, neg(&rest)?).map(Some)
}

// ---------------------------------------------------------------------------
// first integrals

/// A rational function in lowest terms, `e` itself otherwise (`_normal`).
fn normal(e: &Basic) -> R {
    Ok(attempt(settings_timeout(), || crate::polys::polytools::cancel(e, &[]))?.unwrap_or_else(|| e.clone()))
}

/// The solutions of an ordinary differential equation within the time limit
/// (`_dsolve`).
fn dsolve(equation: &Basic, f: &Basic, timeout: Timeout) -> PolyResult<Option<Vec<Basic>>> {
    attempt(timeout, || crate::solvers::dsolve::dsolve(equation, f))
}

/// The solutions of `e = 0` for `v` (linear ones natively; the others by the
/// native `solve`, every branch, as candidates; with `one`, the principal
/// branch of an isolated occurrence of `v` is enough: the caller verifies it
/// and needs no other) (`_solve_for`).
pub(crate) fn solve_for(e: &Basic, v: &Basic, timeout: Timeout, one: bool) -> PolyResult<Vec<Basic>> {
    let a: Basic = diff(e, v)?;
    if !is_zero_node(&a) && !a.has(v) {
        let b: Basic = replaced(e, &[(v.clone(), Basic::zero())])?;
        if !b.has(v) {
            return Ok(vec![normal(&div(&neg(&b)?, &a)?)?]);
        }
    }
    if one {
        if let Some(simple) = isolated_root(e, v, false)? {
            if !simple.has(v) {
                return Ok(vec![simple]);
            }
        }
    }
    Ok(
        attempt(timeout, || crate::solvers::solvers::solve_equation_cases(e, v, false))?
            .flatten()
            .unwrap_or_default(),
    )
}

/// Whether `phi` is proved constant along the field (`_is_first_integral`).
fn is_first_integral(phi: &Basic, field: &[Basic], variables: &[Basic], timeout: Timeout) -> PolyResult<bool> {
    if !free_of_any(phi, variables) {
        return Ok(false);
    }
    is_zero(&normal(&lie_derivative(phi, field, variables)?)?, timeout)
}

/// `sum_i a_i d(phi)/d(x_i)`.
fn lie_derivative(phi: &Basic, field: &[Basic], variables: &[Basic]) -> R {
    let terms: Vec<Basic> = field
        .iter()
        .zip(variables)
        .map(|(a, v)| mul(&[a.clone(), diff(phi, v)?]))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

/// The rank of the Jacobian of `functions` at rational points (the largest
/// found at a few points; a lower bound of the generic rank) (`_rank_at`).
fn rank_at(functions: &[Basic], variables: &[Basic]) -> PolyResult<usize> {
    let mut best: usize = 0;
    for k in 0..3_i64 {
        let point: Rule = variables
            .iter()
            .zip(0_i64..)
            .map(|(v, i)| {
                let value: Rat = rat(3 + 2 * k + 5 * i, 7 + 3 * i + k);
                (v.clone(), Basic::from_rational(value))
            })
            .collect();
        if let Some(rows) = jacobian_at(functions, variables, &point)? {
            best = best.max(fraction_rank(rows));
        }
    }
    Ok(best)
}

/// The Jacobian at a point, `None` when an entry is no rational number there.
fn jacobian_at(functions: &[Basic], variables: &[Basic], point: &Rule) -> PolyResult<Option<Vec<Vec<Rat>>>> {
    let mut rows: Vec<Vec<Rat>> = Vec::new();
    for f in functions {
        let mut row: Vec<Rat> = Vec::new();
        for v in variables {
            let value: Basic = simplify(&replaced(&diff(f, v)?, point)?)?;
            let Some(q) = value.as_rational() else {
                return Ok(None);
            };
            row.push(q.clone());
        }
        rows.push(row);
    }
    Ok(Some(rows))
}

/// The rank of a matrix of fractions by Gaussian elimination
/// (`_fraction_rank`).
fn fraction_rank(mut m: Vec<Vec<Rat>>) -> usize {
    let mut rank: usize = 0;
    let columns: usize = m.first().map_or(0, Vec::len);
    for c in 0..columns {
        let Some(pivot) = (rank..m.len()).find(|i| !m[*i][c].is_zero()) else {
            continue;
        };
        m.swap(rank, pivot);
        let head: Vec<Rat> = m[rank].clone();
        for (i, row) in m.iter_mut().enumerate() {
            if i != rank && !row[c].is_zero() {
                let factor: Rat = row[c].clone() / head[c].clone();
                for (a, b) in row.iter_mut().zip(&head) {
                    *a = a.clone() - factor.clone() * b.clone();
                }
            }
        }
        rank += 1;
    }
    rank
}

/// Whether `candidate` is certified independent of `found` (`_independent`).
fn independent(found: &[Basic], candidate: &Basic, variables: &[Basic]) -> PolyResult<bool> {
    let mut functions: Vec<Basic> = found.to_vec();
    functions.push(candidate.clone());
    Ok(rank_at(&functions, variables)? == found.len() + 1)
}

/// The numerator and the denominator over a common denominator.
fn fraction_of(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)
}

/// A basis of the polynomial first integrals of degree at most `degree`
/// (without constant term) of a field of rational functions with rational
/// coefficients, by undetermined coefficients (`polynomial_first_integrals`).
pub fn polynomial_first_integrals(
    field: &[Basic],
    variables: &[Basic],
    degree: usize,
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    let fractions: Vec<(Basic, Basic)> = field.iter().map(fraction_of).collect::<PolyResult<_>>()?;
    // (the field scaled by the common denominator has the same first integrals)
    let mut scaled: Vec<Basic> = Vec::new();
    for (i, (p, _)) in fractions.iter().enumerate() {
        let others: Vec<Basic> = fractions
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, (_, q))| q.clone())
            .collect();
        scaled.push(expand(&mul(&[p.clone(), mul(&others)?])?)?);
    }
    let mut monomials: Vec<Basic> = Vec::new();
    for d in 1..=degree {
        monomials.extend(monomials_of_degree(variables, d)?);
    }
    let unknowns: Vec<Basic> = (0..monomials.len()).map(|i| dummy(&format!("c{}", i))).collect();
    let ansatz: Basic = combination(&unknowns, &monomials)?;
    let condition: Basic = expand(&lie_derivative(&ansatz, &scaled, variables)?)?;
    let Some(poly) = polynomial(Poly::new(&condition, variables))? else {
        return Ok(Vec::new());
    };
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for coefficient in poly.coeffs()? {
        let row: Vec<Basic> = unknowns
            .iter()
            .map(|c| diff(&coefficient, c))
            .collect::<PolyResult<_>>()?;
        if row.iter().any(|r| has_any(r, &unknowns)) {
            return Ok(Vec::new());
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let found: Option<Vec<ExprMatrix>> = attempt(limit(timeout), || {
        crate::matrices::linalg::nullspace(&ExprMatrix::from_rows(&rows)?)
    })?;
    let mut result: Vec<Basic> = Vec::new();
    for vector in found.unwrap_or_default() {
        let integral: Basic = expand(&combination(&vector.entries, &monomials)?)?;
        if !is_zero_node(&integral) {
            result.push(integral);
        }
    }
    Ok(result)
}

/// The linear combination `sum c_i m_i`.
pub(crate) fn combination(coefficients: &[Basic], items: &[Basic]) -> R {
    let terms: Vec<Basic> = coefficients
        .iter()
        .zip(items)
        .map(|(c, m)| mul(&[c.clone(), m.clone()]))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

/// A variable integrated along the characteristics: its first integral in the
/// parameter, the variable and the constants of the earlier ones, and its
/// value in the parameter and the constants when the solution is explicit
/// (`_Integrated`).
struct Integrated {
    constant: Basic,
    integral: Basic,
    value: Option<Basic>,
}

/// A first integral of `dv/dt = ratio(t, v, constants)`: the constant of the
/// general solution solved for, and the explicit solution with that constant
/// written as `k` (when there is one) (`_integrate_variable`).
fn integrate_variable(
    ratio: &Basic,
    t: &Basic,
    v: &Basic,
    k: &Basic,
    timeout: Timeout,
) -> PolyResult<Option<(Basic, Option<Basic>)>> {
    if !ratio.has(v) {
        // a quadrature: v - integral of the ratio
        let primitive: Option<Basic> = if ratio.has(t) {
            attempt(timeout, || {
                crate::integrals::indefinite::closed_antiderivative(ratio, t, false, false, None)
            })?
            .flatten()
        } else {
            Some(mul(&[ratio.clone(), t.clone()])?)
        };
        if let Some(primitive) = primitive {
            return Ok(Some((sub(v, &primitive)?, Some(add(&[primitive, k.clone()])?))));
        }
    }
    let x: Basic = undefined("X_").apply(vec![t.clone()])?;
    let equation: Basic = eq(&diff(&x, t)?, &replaced(ratio, &[(v.clone(), x.clone())])?);
    for s in dsolve(&equation, &x, timeout)?.unwrap_or_default() {
        let constants: Vec<Basic> = constants_in(&s);
        if constants.len() != 1 {
            continue;
        }
        let c: &Basic = &constants[0];
        let (lhs, rhs) = (&s.args()[0], &s.args()[1]);
        let difference: Basic = replaced(&sub(lhs, rhs)?, &[(x.clone(), v.clone())])?;
        if difference.has(&x) {
            continue;
        }
        for value in solve_for(&difference, c, timeout, true)? {
            if value.has(c) || !value.has(v) {
                continue;
            }
            let explicit: Option<Basic> = if *lhs == x && !rhs.has(&x) {
                Some(replaced(rhs, &[(c.clone(), k.clone())])?)
            } else {
                None
            };
            return Ok(Some((value, explicit)));
        }
    }
    Ok(None)
}

/// First integrals of a characteristic field (`Characteristics`).
#[derive(Debug, Clone)]
pub struct Characteristics {
    /// The coordinates of the field.
    pub variables: Vec<Basic>,
    /// Functionally independent first integrals, in the coordinates.
    pub integrals: Vec<Basic>,
    /// The variable along which the characteristics were integrated.
    pub parameter: Option<Basic>,
    /// For each variable integrated explicitly, its value along the
    /// characteristic in the parameter and the integrals (as the placeholders
    /// of `constants`).
    pub explicit: Vec<(Basic, Basic)>,
    /// The placeholder of each integral (a dummy) with the integral.
    pub constants: Vec<(Basic, Basic)>,
}

/// The indices of the variables which may parametrize the characteristics, the
/// most convenient first: a nonzero constant coefficient, then one depending on
/// its own variable only (`_time_order`).
fn time_order(field: &[Basic], variables: &[Basic]) -> PolyResult<Vec<usize>> {
    let mut keyed: Vec<((u8, i64, String), usize)> = Vec::new();
    for (i, a) in field.iter().enumerate() {
        if is_zero_node(a) {
            continue;
        }
        let rank: u8 = if crate::core::assumptions::is_number(a) {
            0
        } else if a.free_symbols().iter().all(|s| *s == variables[i]) {
            1
        } else {
            2
        };
        keyed.push((
            (rank, crate::core::function::count_ops(a)?, variables[i].to_string()),
            i,
        ));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(keyed.into_iter().map(|(_, i)| i).collect())
}

/// `wanted` (by default one less than the number of variables) functionally
/// independent first integrals of the field, or `None`. `order` lists the
/// variables in the order in which they should be integrated (the unknown of a
/// linear equation last, so that its solution is explicit in the others)
/// (`characteristics`).
pub fn characteristics(
    field: &[Basic],
    variables: &[Basic],
    wanted: Option<usize>,
    order: Option<&[Basic]>,
    timeout: Timeout,
) -> PolyResult<Option<Characteristics>> {
    let timeout: Timeout = limit(timeout);
    let count: usize = wanted.unwrap_or_else(|| variables.len().saturating_sub(1));
    let field: Vec<Basic> = field.iter().map(normal).collect::<PolyResult<_>>()?;
    let mut candidates: Vec<usize> = time_order(&field, variables)?;
    if let Some(unknown) = order.filter(|o| o.len() > 1).and_then(<[Basic]>::last) {
        // (the last variable of the order, the unknown, parametrizes last)
        let last: Option<usize> = variables.iter().position(|v| v == unknown);
        candidates.sort_by_key(|k| Some(*k) == last);
    }
    for k in candidates.into_iter().take(2) {
        if let Some(found) = along(&field, variables, k, count, order, timeout, 0)? {
            return Ok(Some(found));
        }
    }
    let mut integrals: Vec<Basic> = polynomial_basis(&field, variables, count, &[], timeout)?;
    if integrals.len() < count {
        return Ok(None);
    }
    integrals.truncate(count);
    Ok(Some(Characteristics {
        variables: variables.to_vec(),
        integrals,
        parameter: None,
        explicit: Vec::new(),
        constants: Vec::new(),
    }))
}

/// `found` completed by polynomial first integrals of degree at most three to
/// `count` independent integrals, when the field has rational coefficients
/// (`_polynomial_basis`).
fn polynomial_basis(
    field: &[Basic],
    variables: &[Basic],
    count: usize,
    found: &[Basic],
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = found.to_vec();
    for degree in 1..=3 {
        if result.len() >= count {
            break;
        }
        for candidate in polynomial_first_integrals(field, variables, degree, timeout)? {
            if result.len() >= count {
                break;
            }
            if !is_first_integral(&candidate, field, variables, timeout)? {
                continue;
            }
            if independent(&result, &candidate, variables)? {
                result.push(candidate);
            }
        }
    }
    Ok(result)
}

/// The first integrals by integrating along the variable `k` (at most
/// `stop_after` of them when it is positive) (`_along`).
fn along(
    field: &[Basic],
    variables: &[Basic],
    k: usize,
    count: usize,
    order: Option<&[Basic]>,
    timeout: Timeout,
    stop_after: usize,
) -> PolyResult<Option<Characteristics>> {
    let t: &Basic = &variables[k];
    let mut ratios: Vec<(Basic, Basic)> = Vec::new();
    for (j, v) in variables.iter().enumerate() {
        if j != k {
            ratios.push((v.clone(), normal(&div(&field[j], &field[k])?)?));
        }
    }
    let sequence: &[Basic] = order.unwrap_or(variables);
    let mut pending: Vec<Basic> = sequence
        .iter()
        .filter(|v| *v != t && lookup(&ratios, v).is_some())
        .cloned()
        .collect();
    let mut done: Vec<(Basic, Integrated)> = Vec::new();
    let enough = |done: &Vec<(Basic, Integrated)>| stop_after > 0 && done.len() >= stop_after;
    let mut progress: bool = true;
    while !pending.is_empty() && progress && !enough(&done) {
        progress = false;
        for v in pending.clone() {
            if enough(&done) {
                break;
            }
            let Some(ratio) = lookup(&ratios, &v) else {
                continue;
            };
            // the values of the other variables in the ratio, when they are
            // all integrated explicitly
            let rule: Option<Rule> = ratio
                .free_symbols()
                .into_iter()
                .filter(|w| variables.contains(w) && w != t && *w != v)
                .map(|w| {
                    let value: Option<Basic> = lookup(&done, &w).and_then(|item| item.value.clone());
                    value.map(|value| (w, value))
                })
                .collect();
            let Some(rule) = rule else {
                continue;
            };
            let constant: Basic = dummy(&format!("K_{}", name_of(&v)));
            let along_t: Basic = normal(&replaced(ratio, &rule)?)?;
            let Some((integral, value)) = integrate_variable(&along_t, t, &v, &constant, timeout)? else {
                continue;
            };
            pending.retain(|w| *w != v);
            done.push((
                v,
                Integrated {
                    constant,
                    integral,
                    value,
                },
            ));
            progress = true;
        }
    }
    // the integrals in the variables (the constants of the earlier ones
    // replaced by their integrals)
    let mut constants: Vec<(Basic, Basic)> = Vec::new();
    let mut integrals: Vec<Basic> = Vec::new();
    for v in sequence {
        let Some(item) = lookup(&done, v) else {
            continue;
        };
        let integral: Basic = simplified(&replaced(&item.integral, &constants)?)?;
        constants.push((item.constant.clone(), integral.clone()));
        if !is_first_integral(&integral, field, variables, timeout)? {
            // (not proved: left out; the later integrals are verified on their
            // own)
            continue;
        }
        integrals.push(integral);
    }
    let explicit: Vec<(Basic, Basic)> = done
        .iter()
        .filter_map(|(v, item)| item.value.clone().map(|value| (v.clone(), value)))
        .collect();
    if integrals.len() < count {
        integrals = polynomial_basis(field, variables, count, &integrals, timeout)?;
        if integrals.len() < count {
            return Ok(None);
        }
    }
    // (the integrals along a variable are independent: each one has a variable
    // which the earlier ones do not have)
    if count > 0 {
        integrals.truncate(count);
    }
    Ok(Some(Characteristics {
        variables: variables.to_vec(),
        integrals,
        parameter: Some(t.clone()),
        explicit,
        constants,
    }))
}

/// The first integrals found by integrating along the two most convenient
/// variables (as many as are found, maybe none; at most `stop_after` along each
/// when it is positive), each verified (`some_first_integrals`).
pub fn some_first_integrals(
    field: &[Basic],
    variables: &[Basic],
    timeout: Timeout,
    stop_after: usize,
) -> PolyResult<Vec<Basic>> {
    let timeout: Timeout = limit(timeout);
    let field: Vec<Basic> = field.iter().map(normal).collect::<PolyResult<_>>()?;
    let mut found: Vec<Basic> = Vec::new();
    for k in time_order(&field, variables)?.into_iter().take(2) {
        let Some(result) = along(&field, variables, k, 0, None, timeout, stop_after)? else {
            continue;
        };
        for phi in result.integrals {
            if !found.contains(&phi) {
                found.push(phi);
            }
        }
    }
    Ok(found)
}

/// `n - 1` functionally independent first integrals of the field `sum a_i
/// d/dx_i` on `n` variables, or `None` (`first_integrals`).
pub fn first_integrals(field: &[Basic], variables: &[Basic], timeout: Timeout) -> PolyResult<Option<Vec<Basic>>> {
    Ok(characteristics(field, variables, None, None, timeout)?.map(|found| found.integrals))
}

// ---------------------------------------------------------------------------
// general solutions

/// The names of the equation and its unknown (`_taken`).
fn taken_names(equation: &Basic, u: &Basic) -> PolyResult<BTreeSet<String>> {
    Ok(names_in(&[as_zero(equation)?, u.clone()]))
}

/// The general solution of a first order quasilinear equation by the method of
/// characteristics, empty when the characteristic system is not integrated
/// (`pdsolve_first_order`).
///
/// The solution is `Eq(u, ...)` with an arbitrary function `F` of the first
/// integrals which are free of `u` when they are `n - 1` and the last integral
/// can be solved for `u` (an explicit solution), an implicit relation `Eq(psi,
/// F(phi_1, ...))` (`u` on both sides) otherwise. Every solution is verified by
/// substitution.
pub fn pdsolve_first_order(equation: &Basic, u: &Basic, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    let timeout: Timeout = limit(timeout);
    let Some(q) = quasilinear_equation(equation, u)? else {
        return Ok(Vec::new());
    };
    let f: Arc<UndefinedFunction> = arbitrary_functions(&mut taken_names(equation, u)?, 1).remove(0);
    let coordinates: Vec<Basic> = q.coordinates();
    let wanted: Option<usize> = Some(q.variables.len());
    let Some(found) = characteristics(&q.field(), &coordinates, wanted, Some(&coordinates), timeout)? else {
        return Ok(Vec::new());
    };
    // the explicit route: the unknown integrated last, explicitly, along
    // integrals of the variables which are free of it
    if let Some(explicit) = explicit_solution(&q, &found, &f, timeout)? {
        return Ok(vec![explicit]);
    }
    Ok(implicit_solution(&q, &found, &f, timeout)?.into_iter().collect())
}

/// The solution `u = psi(x, F(phi_1, ...))` (`_explicit_solution`).
fn explicit_solution(
    q: &QuasilinearEquation,
    found: &Characteristics,
    f: &Arc<UndefinedFunction>,
    timeout: Timeout,
) -> PolyResult<Option<Basic>> {
    let unknown: &Basic = &q.unknown;
    let Some(value) = lookup(&found.explicit, unknown).filter(|_| found.parameter.is_some()) else {
        return Ok(None);
    };
    let free: Vec<Basic> = found.integrals.iter().filter(|phi| !phi.has(unknown)).cloned().collect();
    if free.len() + 1 != q.variables.len() {
        return Ok(None);
    }
    // the placeholders: those of the free integrals become the integrals, the
    // one of U the arbitrary function of the free ones
    let mut own: Option<Basic> = None;
    let mut rule: Rule = Vec::new();
    for (k, phi) in &found.constants {
        if phi.has(unknown) {
            own = Some(k.clone());
        } else {
            rule.push((k.clone(), phi.clone()));
        }
    }
    let Some(own) = own else {
        return Ok(None);
    };
    let applied: Basic = f.apply(free)?;
    rule.push((own, applied.clone()));
    let solution: Basic = replaced(value, &rule)?;
    if solution.has(unknown) || !solution.has(&applied) {
        return Ok(None);
    }
    let solution: Basic = tidy_solution(&solution)?;
    if !check_explicit(&equation_of(q)?, &q.u, &solution, timeout)? {
        return Ok(None);
    }
    Ok(Some(eq(&q.u, &solution)))
}

/// The expanded solution when it has no more operations (`_tidy_solution`).
fn tidy_solution(e: &Basic) -> R {
    let Some(expanded) = attempt(settings_timeout(), || expand(e))? else {
        return Ok(e.clone());
    };
    let (before, after) = (
        crate::core::function::count_ops(e)?,
        crate::core::function::count_ops(&expanded)?,
    );
    Ok(if after <= before { expanded } else { e.clone() })
}

/// The equation `sum a_i u_{x_i} - g` (`_equation_of`).
fn equation_of(q: &QuasilinearEquation) -> R {
    let rule: Rule = vec![(q.unknown.clone(), q.u.clone())];
    let mut terms: Vec<Basic> = Vec::new();
    for (a, v) in q.coefficients.iter().zip(&q.variables) {
        terms.push(mul(&[replaced(a, &rule)?, diff(&q.u, v)?])?);
    }
    sub(&add(&terms)?, &replaced(&q.rhs, &rule)?)
}

/// The general solution `psi = F(phi_1, ...)`, solved for `u` when it has one
/// root (`_implicit_solution`).
fn implicit_solution(
    q: &QuasilinearEquation,
    found: &Characteristics,
    f: &Arc<UndefinedFunction>,
    timeout: Timeout,
) -> PolyResult<Option<Basic>> {
    let unknown: &Basic = &q.unknown;
    // the integral with the unknown of the fewest operations on the left
    let mut best: Option<(i64, usize)> = None;
    for (i, phi) in found.integrals.iter().enumerate() {
        if phi.has(unknown) {
            let ops: i64 = crate::core::function::count_ops(phi)?;
            if best.map_or(true, |(fewest, _)| ops < fewest) {
                best = Some((ops, i));
            }
        }
    }
    let Some((_, chosen)) = best else {
        return Ok(None);
    };
    let lhs: &Basic = &found.integrals[chosen];
    let args: Vec<Basic> = found
        .integrals
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != chosen)
        .map(|(_, phi)| phi.clone())
        .collect();
    let equation: Basic = equation_of(q)?;
    let rhs: Basic = f.apply(args.clone())?;
    // solved for U when the arguments are free of it and the root is unique
    if !args.iter().any(|a| a.has(unknown)) {
        let w: Basic = dummy("W");
        let roots: Vec<Basic> = solve_for(&sub(lhs, &w)?, unknown, timeout, false)?;
        if roots.len() == 1 && !roots[0].has(unknown) {
            let value: Basic = replaced(&roots[0], &[(w, rhs.clone())])?;
            if check_explicit(&equation, &q.u, &value, timeout)? {
                return Ok(Some(eq(&q.u, &value)));
            }
        }
    }
    let back: Rule = vec![(unknown.clone(), q.u.clone())];
    if lhs == unknown && !args.is_empty() {
        let relation: Basic = replaced(&sub(unknown, &rhs)?, &back)?;
        if check_implicit(&equation, &q.u, &relation, timeout)? {
            return Ok(Some(eq(&q.u, &replaced(&rhs, &back)?)));
        }
    }
    let relation: Basic = replaced(&sub(lhs, &rhs)?, &back)?;
    if check_implicit(&equation, &q.u, &relation, timeout)? {
        return Ok(Some(eq(&replaced(lhs, &back)?, &replaced(&rhs, &back)?)));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Cauchy problems

/// The parameters of the data manifold: the symbols of the arguments of `key`
/// which are no parameters of the equation (`_curve_parameters`).
fn curve_parameters(key: &Basic, equation: &Basic, u: &Basic) -> Vec<Basic> {
    let of_equation = equation.free_symbols();
    sorted_by_name(
        key.free_symbols()
            .into_iter()
            .filter(|s| !of_equation.contains(s) || u.args().contains(s))
            .collect(),
    )
}

/// The solution of a first order quasilinear equation with data on a manifold
/// of dimension `n - 1`, empty when it is not found (`cauchy_problem`).
///
/// `ics` has one item `(u(g_1, ..., g_n), h)`: the arguments are a
/// parametrization of the manifold by the symbols they contain which are no
/// parameters of the equation (`u(x, 0)`: the line `y = 0` parametrized by `x`;
/// `u(s, s**2)`: a parabola), `h` the value of `u` there. The solution is
/// returned when it is verified by substitution in the equation and in the
/// data; it is then the solution near the manifold wherever the data are not
/// characteristic.
pub fn cauchy_problem(
    equation: &Basic,
    u: &Basic,
    ics: &[(Basic, Basic)],
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    let timeout: Timeout = limit(timeout);
    let [(key, data)] = ics else {
        return Err(value_error(
            "one condition is expected, on a manifold of dimension n - 1".to_string(),
        ));
    };
    if !same_function(key, u) || key.args().len() != u.args().len() {
        return Err(value_error(format!(
            "the condition must be on {} at other arguments, got {}",
            crate::solvers::pde_common::function_name(u),
            key
        )));
    }
    let Some(q) = quasilinear_equation(equation, u)? else {
        return Ok(Vec::new());
    };
    let n: usize = q.variables.len();
    let parameters: Vec<Basic> = curve_parameters(key, &as_zero(equation)?, u);
    if parameters.len() + 1 != n {
        return Err(value_error(format!(
            "the data manifold {} must have {} parameters",
            key,
            n - 1
        )));
    }
    // (the parameters renamed: u(x, 0) uses the variable x as a parameter)
    let s: Vec<Basic> = (0..n - 1).map(|i| dummy(&format!("s{}", i))).collect();
    let rename: Rule = parameters.into_iter().zip(s.iter().cloned()).collect();
    let on_curve: Rule = q
        .variables
        .iter()
        .zip(key.args())
        .map(|(v, a)| Ok((v.clone(), replaced(a, &rename)?)))
        .collect::<PolyResult<_>>()?;
    let h: Basic = replaced(data, &rename)?;
    let mut on_data: Rule = on_curve.clone();
    on_data.push((q.unknown.clone(), h.clone()));
    let mut results: Vec<Basic> = Vec::new();
    for solution in pdsolve_first_order(equation, u, timeout)? {
        let Some((lhs, args)) = relation_of(&solution, u, &q.unknown)? else {
            continue;
        };
        let w: Vec<Basic> = args.iter().map(|a| replaced(a, &on_data)).collect::<PolyResult<_>>()?;
        let psi: Basic = replaced(&lhs, &on_data)?;
        let names: Vec<Basic> = (0..n - 1).map(|i| dummy(&format!("w{}", i))).collect();
        let back: Rule = names.iter().cloned().zip(args.iter().cloned()).collect();
        for inverse in inverses(&w, &s, &names, timeout)? {
            let value: Basic = normal(&replaced(&psi, &inverse)?)?;
            if has_any(&value, &s) {
                continue;
            }
            // F(W) = value: the relation lhs = F(args) with that F, solved for U
            for result in explicit_candidates(&lhs, &replaced(&value, &back)?, &q, timeout)? {
                if results.iter().any(|r| r.args()[1] == result) {
                    continue;
                }
                if !check_explicit(&equation_of(&q)?, &q.u, &result, timeout)? {
                    continue;
                }
                if !is_zero(&sub(&replaced(&result, &on_curve)?, &h)?, timeout)? {
                    continue;
                }
                results.push(eq(&q.u, &simplified(&result)?));
            }
        }
    }
    Ok(results)
}

/// The general solution as `psi(x, U) = F(args)`: the left side and the
/// arguments of the arbitrary function (`U` for `u`) (`_relation`, whose
/// arbitrary function itself no caller uses).
fn relation_of(solution: &Basic, u: &Basic, unknown: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let rule: Rule = vec![(u.clone(), unknown.clone())];
    let lhs: Basic = replaced(&solution.args()[0], &rule)?;
    let rhs: Basic = replaced(&solution.args()[1], &rule)?;
    let mut functions: Vec<Basic> = Vec::new();
    for f in applied_functions(&lhs).into_iter().chain(applied_functions(&rhs)) {
        if !same_function(&f, u) && !functions.contains(&f) {
            functions.push(f);
        }
    }
    let [f] = functions.as_slice() else {
        return Ok(None);
    };
    let args: Vec<Basic> = f.args().to_vec();
    if lhs.has(f) {
        return Ok(None);
    }
    if rhs == *f {
        return Ok(Some((lhs, args)));
    }
    // an explicit solution U = phi(x, F(args)): solved for F
    let w: Basic = dummy("W");
    let equation: Basic = sub(&replaced(&rhs, &[(f.clone(), w.clone())])?, &lhs)?;
    let mut roots: Vec<Basic> = solve_for(&equation, &w, settings_timeout(), false)?;
    if roots.len() != 1 {
        return Ok(None);
    }
    Ok(Some((roots.remove(0), args)))
}

/// The solutions of `w_i(s) = W_i` for `s` (equation by equation)
/// (`_inverses`).
fn inverses(w: &[Basic], s: &[Basic], names: &[Basic], timeout: Timeout) -> PolyResult<Vec<Rule>> {
    let mut results: Vec<Rule> = vec![Vec::new()];
    for i in 0..s.len() {
        let mut extended: Vec<Rule> = Vec::new();
        for partial in &results {
            let equation: Basic = sub(&replaced(&w[i], partial)?, &names[i])?;
            let target: &Basic = if equation.has(&s[i]) {
                &s[i]
            } else {
                // another parameter may occur: take the first one there is
                let other = s.iter().find(|p| equation.has(p) && lookup(partial, p).is_none());
                match other {
                    Some(p) => p,
                    None => continue,
                }
            };
            for root in solve_for(&fraction_of(&equation)?.0, target, timeout, false)? {
                if has_any(&root, s) {
                    continue;
                }
                let solved: Rule = vec![(target.clone(), root.clone())];
                let mut rule: Rule = Vec::new();
                for (k, v) in partial {
                    if k != target {
                        rule.push((k.clone(), replaced(v, &solved)?));
                    }
                }
                rule.push((target.clone(), root));
                extended.push(rule);
            }
        }
        results = extended;
    }
    Ok(results.into_iter().filter(|r| r.len() == s.len()).collect())
}

/// The values of `U` with `lhs = rhs` (`_explicit_candidates`).
fn explicit_candidates(
    lhs: &Basic,
    rhs: &Basic,
    q: &QuasilinearEquation,
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    let numerator: Basic = fraction_of(&normal(&sub(lhs, rhs)?)?)?.0;
    let mut found: Vec<Basic> = solve_for(&numerator, &q.unknown, timeout, false)?;
    found.retain(|r| !r.has(&q.unknown));
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvers::pde_common::symbol;

    #[test]
    fn ranks_of_fractions() {
        let row = |values: [i64; 3]| values.iter().map(|v| rat(*v, 2)).collect::<Vec<Rat>>();
        assert_eq!(fraction_rank(vec![row([1, 2, 3]), row([2, 4, 6])]), 1);
        assert_eq!(fraction_rank(vec![row([0, 2, 3]), row([2, 4, 6])]), 2);
        assert_eq!(fraction_rank(vec![row([0, 0, 0])]), 0);
        assert_eq!(fraction_rank(Vec::new()), 0);
    }

    #[test]
    fn rotation_has_the_square_of_the_radius() {
        let (x, y) = (symbol("x"), symbol("y"));
        let field: [Basic; 2] = [y.clone(), neg(&x).unwrap()];
        let found: Vec<Basic> = polynomial_first_integrals(&field, &[x.clone(), y.clone()], 2, None).unwrap();
        let two: Basic = int(2);
        let square = |v: &Basic| crate::solvers::pde_common::pow(v, &two).unwrap();
        assert_eq!(found, vec![add(&[square(&x), square(&y)]).unwrap()]);
        // the derivative of an unknown is a node of its own
        let u: Basic = undefined("u").apply(vec![x.clone(), y]).unwrap();
        assert_eq!(diff(&u, &x).unwrap(), derivative_node(&u, &[(x, 1)]));
    }
}
