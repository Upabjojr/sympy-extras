//! Port of `sympy_extras/solvers/laplace_ode.py`: the Laplace transform method
//! for linear ordinary differential equations and systems with constant
//! coefficients, whose right-hand sides may jump or have point masses.
//!
//! For `sum_i p_i y^(i)(t) = b(t)` the transform `Y(s) = Integral(y*exp(-s*t),
//! (t, 0-, oo))` satisfies (G. Doetsch, *Introduction to the Theory and
//! Application of the Laplace Transformation*, 1974, chapter 14)
//!
//! `P(s) Y(s) = B(s) + sum_i p_i sum_{j < i} s^(i-1-j) y^(j)(0-)`, `P(s) = sum_i
//! p_i s^i`,
//!
//! and a system `sum_f A_{ef}(D) y_f = b_e` the linear system `A(s) Y = B(s) +
//! (initial terms)`, solved over the field of rational functions in `s`. The
//! right-hand side on `t > 0` is a step form of
//! [`crate::solvers::distributional`]: its pieces are shifted to the origin,
//! `L[g(t - a) theta(t - a)] = exp(-a s) L[g]`, and a mass `c delta^(j)(t - a)`
//! has the transform `c s^j exp(-a s)`. The transforms of the pieces which are
//! exponential polynomials `t^k exp(sigma t) cos(omega t + phi)` are written down
//! (`k! Re[exp(i phi) (s - sigma + i omega)^(k+1)] / ((s - sigma)^2 +
//! omega^2)^(k+1)`), the others are asked of
//! [`crate::integrals::laplace::laplace_rules`] (they must be rational in `s`).
//! So `Y = sum_a exp(-a s) R_a(s)` with rational `R_a`, and
//!
//! `y(t) = r_0(t) + sum_{a > 0} r_a(t - a) theta(t - a)`,
//!
//! where `r = L^-1[R]` ([`inverse_laplace_rational`]): the polynomial part `sum
//! q_k s^k` of `R = N/Q` gives `sum q_k delta^(k)`, and the proper part `r_p/Q`
//! is the solution of `Q(D) r = 0` whose initial values `r^(l)(0)` are the
//! coefficients of `s^(-l-1)` in the expansion of `r_p/Q` at infinity (the basis
//! of `Q(D) r = 0` by [`crate::solvers::dsolve::linear_basis`]: no partial
//! fractions, real forms for the complex roots).
//!
//! **Conventions.** The initial values are those at `0-` (`y(0)`,
//! `Subs(Derivative(y(t), t), t, 0)`, ... in `ics`; the constants `C1, C2, ...`
//! are `y(0-), y'(0-), ...` when not given), so that a delta at `t = 0` acts on
//! them, and the solution is the one of `t > 0` (at `t = 0` too when the
//! right-hand side has no mass there). It is written in the family of the
//! right-hand side ([`crate::solvers::distributional::family`]). The solution is
//! the generic one in the parameters, as SymPy's `inverse_laplace_transform`
//! gives it, with a case of its own, first, at each isolated real value of the
//! parameters where it is undefined, solved again there (`a = 0` in `y'' +
//! a**2*y = Heaviside(t - 1)`). A mass `DiracDelta(t - a)` of the solution is not
//! cut by the step `Heaviside(t - a)` of its smooth part.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::error::{PolyError, PolyResult};
use crate::functions::special::delta_functions::{dirac_delta, heaviside};
use crate::integrals::antiderivative::symbol_name;
use crate::solvers::distributional::{compare, failure, family, step_form, tidy, written, Family, Mass, StepForm};
use crate::solvers::dsolve::{forcing_term, linear_basis, placeholders};
use crate::solvers::kovacic::{coefficients as poly_coefficients, replaced};
use crate::solvers::linsolve::solve_linear_unique;

type R = PolyResult<Basic>;

/// `exp(-a s) R(s)` as `(a, R)` (`Shifted`).
pub type Shifted = (Basic, Basic);
/// The coefficients of the derivatives of a function, by their orders.
type ByOrder = BTreeMap<u64, Basic>;
/// For each function its coefficients, and the rest of the equation.
type LinearParts = (Vec<ByOrder>, Basic);
/// The initial values at `0-`, by their keys (`ics`).
type InitialConditions = [(Basic, Basic)];

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn integer(n: u64) -> Basic {
    Basic::integer(n.into())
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
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn coeff(e: &Basic, x: &Basic) -> R {
    crate::core::expr::coeff(e, x)
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn eq(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
/// `e` at `x = value`, evaluated.
fn at(e: &Basic, x: &Basic, value: &Basic) -> R {
    replaced(e, &[(x.clone(), value.clone())])
}

/// `cancel(e)`, `e` itself when it fails (`_cancel`).
fn cancel(e: &Basic) -> R {
    match crate::polys::polytools::cancel(e, &[]) {
        Ok(c) => Ok(c),
        Err(err) if failure(&err) => Ok(e.clone()),
        Err(err) => Err(err),
    }
}

/// The coefficients of the polynomial `e` in `x`, `None` when it is none (a
/// `ValueError`).
fn polynomial_in(e: &Basic, x: &Basic) -> PolyResult<Option<BTreeMap<i64, Basic>>> {
    match poly_coefficients(e, x) {
        Ok(c) => Ok(Some(c)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

/// The unique solution of the linear system, `None` when there is none or the
/// algebra fails.
fn unique_solution(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    match solve_linear_unique(equations, unknowns) {
        Err(e) if failure(&e) => Ok(None),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// the forward transform

/// The transform of a sum of `c t**k exp(sigma t) cos(w t + phi)` (or `sin`),
/// written down; `None` for another `g` (`_exponential_polynomial_transform`).
fn exponential_polynomial_transform(g: &Basic, t: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let i_unit: Basic = Basic::imaginary_unit();
    let mut parts: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(g)?) {
        if !term.has(t) {
            parts.push(div(&term, s)?);
            continue;
        }
        let factored: Basic = crate::core::exprtools::factor_terms(&term, false, false, false, true)?;
        let Some(found) = forcing_term(&factored, t, false)? else {
            return Ok(None);
        };
        let z: Basic = sub(s, &found.s)?;
        let power: Basic = integer(found.j as u64 + 1);
        let factorial: Basic = Basic::integer(crate::functions::combinatorial::exact::factorial(found.j as u64)?);
        let scale: Basic = mul(&[found.c.clone(), factorial])?;
        if is_zero(&found.w) {
            parts.push(div(&scale, &pow(&z, &power)?)?);
            continue;
        }
        // k! Re[e^{i phi} (z + i w)^{k+1}] / (z**2 + w**2)**(k+1), and Re[-i ...] for the sine
        let phase: Basic = add(&[cos(&found.phi)?, mul(&[i_unit.clone(), sin(&found.phi)?])?])?;
        let shifted: Basic = add(&[z.clone(), mul(&[i_unit.clone(), found.w.clone()])?])?;
        let numerator: Basic = expand(&mul(&[phase, pow(&shifted, &power)?])?)?;
        let imaginary: Basic = coeff(&numerator, &i_unit)?;
        let real: Basic = expand(&sub(&numerator, &mul(&[i_unit.clone(), imaginary.clone()])?)?)?;
        if real.has(&i_unit) || imaginary.has(&i_unit) {
            return Ok(None);
        }
        let modulus: Basic = add(&[pow(&z, &int(2))?, pow(&found.w, &int(2))?])?;
        let part: Basic = if found.is_sin { imaginary } else { real };
        parts.push(div(&mul(&[scale, part])?, &pow(&modulus, &power)?)?);
    }
    if parts.is_empty() {
        return Ok(Some(Basic::zero()));
    }
    Ok(Some(cancel(&add(&parts)?)?))
}

/// `L[g](s)`, rational in `s`: written down for an exponential polynomial, by
/// [`crate::integrals::laplace::laplace_rules`] otherwise; `None` when not found
/// or not rational in `s` (`_piece_transform`).
fn piece_transform(g: &Basic, t: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    if let Some(found) = exponential_polynomial_transform(g, t, s)? {
        return Ok(Some(found));
    }
    let positive: Basic = crate::core::symbol::Dummy::new("s", &[(Predicate::positive, true)]).0;
    let value = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::integrals::laplace::laplace_rules(g, t, &positive, &[])
    })?
    .flatten();
    let Some(value) = value else {
        return Ok(None);
    };
    let transformed: Basic = cancel(&at(&value.value, &positive, s)?)?;
    Ok(if rational(&transformed, s)? {
        Some(transformed)
    } else {
        None
    })
}

/// Whether `e` is a rational function of `s` (`_rational`).
fn rational(e: &Basic, s: &Basic) -> PolyResult<bool> {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(e)?;
    Ok(polynomial_in(&numerator, s)?.is_some() && polynomial_in(&denominator, s)?.is_some())
}

/// The step form on `t > 0` (and the masses at `0`): the points which are not
/// positive dropped (`_restricted`).
fn restricted(form: &StepForm) -> PolyResult<Option<StepForm>> {
    let mut start: usize = 0;
    while start < form.points.len() {
        match compare(&form.points[start], &Basic::zero())? {
            None => return Ok(None),
            Some(c) if c > 0 => break,
            Some(_) => start += 1,
        }
    }
    let mut masses: Vec<Mass> = Vec::new();
    for m in &form.masses {
        match compare(&m.point, &Basic::zero())? {
            None => return Ok(None),
            Some(c) if c >= 0 => masses.push(m.clone()),
            Some(_) => {}
        }
    }
    Ok(Some(StepForm {
        x: form.x.clone(),
        points: form.points[start..].to_vec(),
        pieces: form.pieces[start..].to_vec(),
        masses,
    }))
}

/// `exp(-a s) value` added to the terms (`put`).
fn put(terms: &mut Vec<Shifted>, a: &Basic, value: Basic) -> PolyResult<()> {
    for (b, known) in terms.iter_mut() {
        if compare(a, b)? == Some(0) {
            *known = cancel(&add(&[known.clone(), value])?)?;
            return Ok(());
        }
    }
    terms.push((a.clone(), value));
    Ok(())
}

/// The Laplace transform (from `0-`) of `e` on `t > 0` as a sum `sum exp(-a s)
/// R_a(s)`: the pairs `(a, R_a)` with rational `R_a`; `None` when `e` has no step
/// form on `t > 0` or a piece has no rational transform
/// (`laplace_transform_steps`).
pub fn laplace_transform_steps(e: &Basic, t: &Basic, s: &Basic) -> PolyResult<Option<Vec<Shifted>>> {
    let Some(whole) = step_form(e, t)? else {
        return Ok(None);
    };
    let Some(form) = restricted(&whole)? else {
        return Ok(None);
    };
    let mut terms: Vec<Shifted> = Vec::new();
    let Some(first) = piece_transform(&form.pieces[0], t, s)? else {
        return Ok(None);
    };
    put(&mut terms, &Basic::zero(), first)?;
    for (k, a) in form.points.iter().enumerate() {
        let difference: Basic = sub(&form.pieces[k + 1], &form.pieces[k])?;
        let shifted: Basic = at(&difference, t, &add(&[t.clone(), a.clone()])?)?;
        let Some(transformed) = piece_transform(&shifted, t, s)? else {
            return Ok(None);
        };
        put(&mut terms, a, transformed)?;
    }
    for m in &form.masses {
        let value: Basic = if m.order > 0 {
            mul(&[m.weight.clone(), pow(s, &integer(m.order))?])?
        } else {
            m.weight.clone()
        };
        put(&mut terms, &m.point, value)?;
    }
    Ok(Some(terms.into_iter().filter(|(_, r)| !is_zero(r)).collect()))
}

// ---------------------------------------------------------------------------
// the inverse transform

/// The inverse Laplace transform of the rational function `r` of `s` on `t > 0`:
/// `sum q_k DiracDelta(t, k)` for its polynomial part, the solution of `Q(D) r =
/// 0` with the initial values read from the expansion at infinity for the proper
/// part (see the module); `None` when the roots of the denominator are not found
/// (`inverse_laplace_rational`).
pub fn inverse_laplace_rational(r: &Basic, s: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&cancel(r)?)?;
    let Some(mut remainder) = polynomial_in(&numerator, s)? else {
        return Ok(None);
    };
    let Some(q) = polynomial_in(&denominator, s)? else {
        return Ok(None);
    };
    let q_at = |i: i64| -> Basic { q.get(&i).cloned().unwrap_or_else(Basic::zero) };
    let m: i64 = q.keys().next_back().copied().unwrap_or(0);
    let mut terms: Vec<Basic> = Vec::new();
    // the polynomial part, by the division N = q Q + r
    let leading: Basic = q_at(m);
    if is_zero(&leading) {
        return Ok(None);
    }
    let top: i64 = remainder.keys().next_back().copied().unwrap_or(-1);
    for degree in (m..=top).rev() {
        let c: Basic = remainder.get(&degree).cloned().unwrap_or_else(Basic::zero);
        if is_zero(&c) {
            continue;
        }
        let quotient: Basic = cancel(&div(&c, &leading)?)?;
        let k: i64 = degree - m;
        let delta: Basic = if k > 0 {
            dirac_delta(t, Some(&int(k)))?
        } else {
            dirac_delta(t, None)?
        };
        terms.push(mul(&[quotient.clone(), delta])?);
        for (i, qi) in &q {
            let known: Basic = remainder.get(&(i + k)).cloned().unwrap_or_else(Basic::zero);
            let value: Basic = cancel(&sub(&known, &mul(&[quotient.clone(), qi.clone()])?)?)?;
            remainder.insert(i + k, value);
        }
    }
    if m == 0 || remainder.values().all(is_zero) {
        return Ok(Some(add(&terms)?));
    }
    // the initial values: r_{m-1-k} = sum_{l <= k} q_{m-k+l} rho_l
    let mut rho: Vec<Basic> = Vec::new();
    for k in 0..m {
        let mut value: Basic = remainder.get(&(m - 1 - k)).cloned().unwrap_or_else(Basic::zero);
        for (l, known) in rho.iter().enumerate() {
            value = sub(&value, &mul(&[q_at(m - k + l as i64), known.clone()])?)?;
        }
        rho.push(cancel(&div(&value, &leading)?)?);
    }
    let coefficients: Vec<Basic> = (0..=m).map(q_at).collect();
    let Some(basis) = linear_basis(&coefficients, t, false)?.filter(|b| b.len() == rho.len()) else {
        return Ok(None);
    };
    let unknowns: Vec<Basic> = (0..rho.len()).map(|i| dummy(&format!("c{}", i))).collect();
    let mut equations: Vec<Basic> = Vec::new();
    for (l, value) in rho.iter().enumerate() {
        let mut row: Vec<Basic> = Vec::new();
        for (c, b) in unknowns.iter().zip(&basis) {
            row.push(mul(&[c.clone(), at(&diff(b, t, l as u64)?, t, &Basic::zero())?])?);
        }
        equations.push(sub(&add(&row)?, value)?);
    }
    let (generic, back) = placeholders(&equations, &unknowns)?;
    let Some(solution) = unique_solution(&generic, &unknowns)? else {
        return Ok(None);
    };
    for (c, b) in solution.iter().zip(&basis) {
        let value: Basic = cancel(&replaced(c, &back)?)?;
        if !is_zero(&value) {
            terms.push(mul(&[value, b.clone()])?);
        }
    }
    Ok(Some(add(&terms)?))
}

/// `sum exp(-a s) R_a(s)` inverted: `r_0(t) + sum r_a(t - a) Heaviside(t - a)`
/// (`_inverse`).
fn inverse(terms: &[Shifted], s: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for (a, r_a) in terms {
        let Some(r) = inverse_laplace_rational(r_a, s, t)? else {
            return Ok(None);
        };
        if is_zero(a) {
            parts.push(r);
            continue;
        }
        let moved: Basic = sub(t, a)?;
        // (a mass delta^(k)(t - a) is not cut by the step at its own point: the bug, the transform s*exp(-s)/(s + 1)
        // gave DiracDelta(t - 1)*Heaviside(t - 1), for DiracDelta(t - 1) - exp(1 - t)*Heaviside(t - 1))
        let mut smooth: Vec<Basic> = Vec::new();
        for term in crate::core::expr::terms_of(&r) {
            let shifted: Basic = at(&term, t, &moved)?;
            if term.preorder().iter().any(|n| n.is_function(Function::DiracDelta)) {
                parts.push(shifted);
            } else {
                smooth.push(shifted);
            }
        }
        if !smooth.is_empty() {
            parts.push(mul(&[add(&smooth)?, heaviside(&moved, None)?])?);
        }
    }
    Ok(Some(add(&parts)?))
}

// ---------------------------------------------------------------------------
// the equations

/// The key of the value of the `j`-th derivative at `0` (`_initial_key`).
fn initial_key(f: &Basic, t: &Basic, j: u64) -> R {
    crate::core::subs::subs(&diff(f, t, j)?, t, &Basic::zero())
}

/// `n` symbols `C1, C2, ...` whose names are not taken (`_constant_names`).
fn constant_names(taken: &BTreeSet<String>, n: usize) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    let mut k: usize = 1;
    while found.len() < n {
        let name: String = format!("C{}", k);
        if !taken.contains(&name) {
            found.push(crate::core::symbol::Symbol::new(&name, &[]).0);
        }
        k += 1;
    }
    found
}

/// The order of the highest derivative of `f` in `t` in `e`.
fn order_of(e: &Basic, f: &Basic, t: &Basic) -> PolyResult<u64> {
    let mut order: u64 = 0;
    for d in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Derivative))) {
        if d.args()[0] != *f {
            continue;
        }
        let mut count: u64 = 0;
        for (v, n) in crate::core::function::derivative_orders(&d) {
            if v == *t {
                count += n
                    .as_rational()
                    .filter(|_| n.is_integer_value())
                    .and_then(|r| u64::try_from(&crate::numbers::numer(r)).ok())
                    .ok_or_else(|| PolyError::Type(format!("cannot convert {} to int", n)))?;
            }
        }
        order = order.max(count);
    }
    Ok(order)
}

/// For each function, `{i: p_i}` with `p_i` the constant coefficient of its
/// `i`-th derivative in `e`, and the rest of `e` (`-b`); `None` when `e` is not
/// linear with constant coefficients (`_linear_parts`).
fn linear_parts(e: &Basic, functions: &[Basic], t: &Basic) -> PolyResult<Option<LinearParts>> {
    let mut jets: Vec<(Basic, Basic)> = Vec::new();
    let mut symbols: Vec<Vec<Basic>> = Vec::new();
    for f in functions {
        let order: u64 = order_of(e, f, t)?;
        let row: Vec<Basic> = (0..=order).map(|i| dummy(&format!("j{}", i))).collect();
        jets.push((f.clone(), row[0].clone()));
        for (i, j) in (0..=order).zip(&row).skip(1) {
            jets.push((crate::core::function::derivative_node(f, &[(t.clone(), i)]), j.clone()));
        }
        symbols.push(row);
    }
    let has_jet = |c: &Basic| symbols.iter().flatten().any(|k| c.has(k));
    let mut rest: Basic = expand(&replaced(e, &jets)?)?;
    let mut coefficients: Vec<ByOrder> = Vec::new();
    for row in &symbols {
        let mut found: ByOrder = BTreeMap::new();
        for (i, j) in (0u64..).zip(row) {
            let c: Basic = coeff(&rest, j)?;
            if is_zero(&c) {
                continue;
            }
            if c.has(t) || has_jet(&c) {
                return Ok(None);
            }
            rest = expand(&sub(&rest, &mul(&[c.clone(), j.clone()])?)?)?;
            found.insert(i, c);
        }
        coefficients.push(found);
    }
    if has_jet(&rest) || functions.iter().any(|f| rest.has(f)) {
        return Ok(None);
    }
    Ok(Some((coefficients, rest)))
}

/// The initial values of the derivatives of each function, the given ones and the
/// constants `C1, C2, ...` for the missing ones (`_initial_values`).
fn initial_values(
    functions: &[Basic],
    orders: &[u64],
    t: &Basic,
    ics: &InitialConditions,
    taken: &BTreeSet<String>,
) -> PolyResult<Vec<Vec<Basic>>> {
    let mut found: Vec<Vec<Option<Basic>>> = Vec::new();
    for (f, n) in functions.iter().zip(orders) {
        let mut row: Vec<Option<Basic>> = Vec::new();
        for j in 0..*n {
            let key: Basic = initial_key(f, t, j)?;
            row.push(ics.iter().rev().find(|(k, _)| *k == key).map(|(_, v)| v.clone()));
        }
        found.push(row);
    }
    let missing: usize = found.iter().flatten().filter(|v| v.is_none()).count();
    let mut constants = constant_names(taken, missing).into_iter();
    Ok(found
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|v| v.unwrap_or_else(|| constants.next().expect("a constant for each missing value")))
                .collect()
        })
        .collect())
}

/// The solutions on `t > 0` of the linear system with constant coefficients, in
/// the order of `functions` (`_solved_system`).
fn solved_system(
    equations: &[Basic],
    functions: &[Basic],
    t: &Basic,
    ics: &InitialConditions,
) -> PolyResult<Option<Vec<Basic>>> {
    let s: Basic = dummy("s");
    let mut parsed: Vec<LinearParts> = Vec::new();
    for e in equations {
        let Some(found) = linear_parts(e, functions, t)? else {
            return Ok(None);
        };
        parsed.push(found);
    }
    let orders: Vec<u64> = (0..functions.len())
        .map(|i| {
            parsed
                .iter()
                .filter_map(|p| p.0[i].keys().next_back().copied())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let taken: BTreeSet<String> = equations
        .iter()
        .chain(ics.iter().map(|(_, v)| v))
        .flat_map(|e| e.free_symbols())
        .map(|symbol| symbol.to_string())
        .collect();
    let initial: Vec<Vec<Basic>> = initial_values(functions, &orders, t, ics, &taken)?;
    // the shifts of the right-hand sides, and the matrix A(s)
    let mut shifted: Vec<Vec<Shifted>> = Vec::new();
    for (_, rest) in &parsed {
        let found: Option<Vec<Shifted>> = if is_zero(rest) {
            Some(Vec::new())
        } else {
            laplace_transform_steps(&neg(rest)?, t, &s)?
        };
        let Some(found) = found else {
            return Ok(None);
        };
        shifted.push(found);
    }
    let mut shifts: Vec<Basic> = Vec::new();
    for (a, _) in shifted.iter().flatten() {
        let mut known: bool = false;
        for b in &shifts {
            if compare(a, b)? == Some(0) {
                known = true;
                break;
            }
        }
        if !known {
            shifts.push(a.clone());
        }
    }
    if !shifts.iter().any(is_zero) {
        shifts.insert(0, Basic::zero());
    }
    let unknowns: Vec<Basic> = (0..functions.len()).map(|i| dummy(&format!("Y{}", i))).collect();
    let mut matrix: Vec<Vec<Basic>> = Vec::new();
    let mut initial_terms: Vec<Basic> = Vec::new();
    for (coefficients, _) in &parsed {
        let mut row: Vec<Basic> = Vec::new();
        let mut extra: Vec<Basic> = Vec::new();
        for (by_order, values) in coefficients.iter().zip(&initial) {
            let mut entry: Vec<Basic> = Vec::new();
            for (i, p) in by_order {
                entry.push(if *i > 0 {
                    mul(&[p.clone(), pow(&s, &integer(*i))?])?
                } else {
                    p.clone()
                });
            }
            row.push(add(&entry)?);
            for (i, p) in by_order {
                for (j, value) in (0..*i).zip(values) {
                    extra.push(mul(&[p.clone(), pow(&s, &integer(i - 1 - j))?, value.clone()])?);
                }
            }
        }
        matrix.push(row);
        initial_terms.push(add(&extra)?);
    }
    // a normal system: the degree of det A(s) is the number of initial values
    let det: Basic = cancel(&crate::solvers::ode_cases::determinant(&matrix)?)?;
    let Some(det_terms) = polynomial_in(&det, &s)? else {
        return Ok(None);
    };
    let degree: i64 = det_terms.keys().next_back().copied().unwrap_or(-1);
    if degree != orders.iter().sum::<u64>() as i64 {
        return Ok(None);
    }
    let mut kept: Vec<Basic> = unknowns.clone();
    kept.push(s.clone());
    let mut per_function: Vec<Vec<Shifted>> = vec![Vec::new(); functions.len()];
    for a in &shifts {
        let mut vector: Vec<Basic> = Vec::new();
        for (terms, initial_term) in shifted.iter().zip(&initial_terms) {
            let mut parts: Vec<Basic> = Vec::new();
            for (b, r) in terms {
                if compare(a, b)? == Some(0) {
                    parts.push(r.clone());
                }
            }
            let value: Basic = add(&parts)?;
            vector.push(if is_zero(a) {
                add(&[value, initial_term.clone()])?
            } else {
                value
            });
        }
        if vector.iter().all(is_zero) {
            continue;
        }
        let mut system: Vec<Basic> = Vec::new();
        for (row, value) in matrix.iter().zip(&vector) {
            let products: Vec<Basic> = row
                .iter()
                .zip(&unknowns)
                .map(|(c, u)| mul(&[c.clone(), u.clone()]))
                .collect::<PolyResult<_>>()?;
            system.push(sub(&add(&products)?, value)?);
        }
        let (generic, back) = placeholders(&system, &kept)?;
        let Some(solution) = unique_solution(&generic, &unknowns)? else {
            return Ok(None);
        };
        for (terms, value) in per_function.iter_mut().zip(&solution) {
            let restored: Basic = cancel(&replaced(value, &back)?)?;
            if !is_zero(&restored) {
                terms.push((a.clone(), restored));
            }
        }
    }
    let mut results: Vec<Basic> = Vec::new();
    for terms in &per_function {
        let Some(found) = inverse(terms, &s, t)? else {
            return Ok(None);
        };
        results.push(found);
    }
    Ok(Some(results))
}

/// `e`, linear in the `constants`, as `sum C_i*tidy(c_i) + tidy(rest)`
/// (`_collected`).
fn collected(e: &Basic, constants: &[Basic]) -> R {
    let expanded: Basic = expand(e)?;
    let mut rest: Basic = expanded.clone();
    let mut terms: Vec<Basic> = Vec::new();
    for c in constants {
        let coefficient: Basic = coeff(&expanded, c)?;
        if is_zero(&coefficient) || constants.iter().any(|k| coefficient.has(k)) {
            continue;
        }
        terms.push(mul(&[c.clone(), tidy(&coefficient)?])?);
        rest = sub(&rest, &mul(&[c.clone(), coefficient])?)?;
    }
    if terms.is_empty() {
        return tidy(e);
    }
    terms.push(tidy(&expand(&rest)?)?);
    add(&terms)
}

/// The solution with its pieces simplified (the terms of each initial value
/// apart), in the family of `like` (`_presented`).
fn presented(value: &Basic, t: &Basic, like: &Basic, constants: &[Basic]) -> R {
    let Some(form) = step_form(value, t)? else {
        return collected(value, constants);
    };
    let kind: Family = if is_zero(like) {
        Family::Heaviside
    } else {
        family(like, t)
    };
    let pieces: Vec<Basic> = form
        .pieces
        .iter()
        .map(|p| collected(p, constants))
        .collect::<PolyResult<_>>()?;
    written(&StepForm { pieces, ..form }, kind)
}

/// The symbols `C...` of the values which the equations did not have
/// (`_new_constants`).
fn new_constants(values: &[Basic], equations: &[Basic]) -> Vec<Basic> {
    let before: BTreeSet<String> = equations
        .iter()
        .flat_map(|e| e.free_symbols())
        .filter(|s| s.is_symbol())
        .map(|s| symbol_name(&s))
        .collect();
    let mut found: Vec<Basic> = values
        .iter()
        .flat_map(|v| v.free_symbols())
        .collect::<BTreeSet<Basic>>()
        .into_iter()
        .filter(|c| c.is_symbol() && !before.contains(&symbol_name(c)) && symbol_name(c).starts_with('C'))
        .collect();
    found.sort_by_key(symbol_name);
    found
}

/// The expression which is zero (`_equation`).
fn equation_of(e: &Basic) -> R {
    let checked = |part: &Basic| -> R {
        if crate::core::expr::is_expr(part) {
            Ok(part.clone())
        } else {
            Err(PolyError::Type(format!("{} is not an expression", part)))
        }
    };
    if matches!(e.head(), Head::Relational(RelOp::Eq)) {
        return sub(&checked(&e.args()[0])?, &checked(&e.args()[1])?);
    }
    checked(e)
}

/// The solution on `t > 0` of a linear ODE with constant coefficients by the
/// Laplace transform (see the module), `None` when the equation is not such or a
/// transform is not found (`dsolve_laplace`).
///
/// `ics` are the initial values at `0-`, by the keys `y(0)`,
/// `Subs(Derivative(y(t), t), t, 0)`, ...; the missing ones are the constants
/// `C1, C2, ...` in the order of the derivatives.
pub fn dsolve_laplace(equation: &Basic, f: &Basic, ics: &InitialConditions) -> PolyResult<Option<Basic>> {
    if f.args().len() != 1 || !f.args()[0].is_symbol() {
        return Err(PolyError::Value(format!("{} is not a function of one symbol", f)));
    }
    let t: &Basic = &f.args()[0];
    let equations: [Basic; 1] = [equation_of(equation)?];
    let functions: &[Basic] = std::slice::from_ref(f);
    let Some(found) = solved_system(&equations, functions, t, ics)? else {
        return Ok(None);
    };
    let like: Basic = match linear_parts(&equations[0], functions, t)? {
        None => Basic::zero(),
        Some((_, rest)) => neg(&rest)?,
    };
    let constants: Vec<Basic> = new_constants(&found, &equations);
    let value: Basic = presented(&found[0], t, &like, &constants)?;
    let cased: Vec<Basic> = parameter_cases(vec![value], &equations, ics, t, &constants, &|es, at_ics| {
        Ok(dsolve_laplace(&es[0], f, at_ics)?.and_then(|found| values_of(&[found])))
    })?;
    Ok(Some(eq(f, &cased[0])))
}

/// The right-hand sides of a solution or of a family (`_values_of`).
fn values_of(found: &[Basic]) -> Option<Vec<Basic>> {
    found
        .iter()
        .map(|q| Some(q.args()[1].clone()).filter(crate::core::expr::is_expr))
        .collect()
}

/// The problem solved again at a point of the parameters.
type Again<'a> = &'a dyn Fn(&[Basic], &InitialConditions) -> PolyResult<Option<Vec<Basic>>>;

/// The solution with a case of its own, first, for each isolated real value of
/// the parameters (of the equations and of the initial values) where it is
/// undefined (`(1 - cos(a*(t - 1)))/a**2` at `a = 0`), solved again there
/// ([`crate::special_values::special_points`]); the generic solution alone when
/// there is none, or when a case is not solved (`_parameter_cases`).
fn parameter_cases(
    values: Vec<Basic>,
    equations: &[Basic],
    ics: &InitialConditions,
    t: &Basic,
    constants: &[Basic],
    again: Again<'_>,
) -> PolyResult<Vec<Basic>> {
    use crate::special_values::{point_condition, special_points, undefined_at, Point};
    let names: BTreeSet<String> = constants.iter().map(symbol_name).collect();
    let mut parameters: Vec<Basic> = equations
        .iter()
        .chain(ics.iter().map(|(_, v)| v))
        .flat_map(|e| e.free_symbols())
        .filter(|s| s.is_symbol() && s != t && !names.contains(&symbol_name(s)))
        .collect::<BTreeSet<Basic>>()
        .into_iter()
        .collect();
    parameters.sort_by_key(symbol_name);
    if parameters.is_empty() {
        return Ok(values);
    }
    let seconds: Option<f64> = crate::settings::settings()
        .timeout
        .filter(|s| *s != 0.0)
        .map(|s| s / 10.0);
    let rule_of = |point: &Point| -> HashMap<Basic, Basic> { point.iter().cloned().collect() };
    let mut points: Vec<Point> = Vec::new();
    for value in &values {
        for point in special_points(value, &parameters, &[], seconds)? {
            let rule: HashMap<Basic, Basic> = rule_of(&point);
            if point.iter().any(|(_, v)| v.has(t)) || points.iter().any(|p| rule_of(p) == rule) {
                continue;
            }
            if undefined_at(value, &point)? {
                points.push(point);
            }
        }
    }
    if points.is_empty() {
        return Ok(values);
    }
    let mut cases: Vec<(Vec<Basic>, Basic)> = Vec::new();
    for point in &points {
        let at_equations: Vec<Basic> = equations
            .iter()
            .map(|e| replaced(e, point))
            .collect::<PolyResult<_>>()?;
        let at_ics: Vec<(Basic, Basic)> = ics
            .iter()
            .map(|(k, v)| Ok((k.clone(), replaced(v, point)?)))
            .collect::<PolyResult<_>>()?;
        let Some(found) = again(&at_equations, &at_ics)?.filter(|found| found.len() == values.len()) else {
            return Ok(values);
        };
        cases.push((found, point_condition(point)?));
    }
    let mut out: Vec<Basic> = Vec::new();
    for (j, value) in values.into_iter().enumerate() {
        let mut pairs: Vec<(Basic, Basic)> = cases
            .iter()
            .map(|(found, condition)| (found[j].clone(), condition.clone()))
            .collect();
        pairs.push((value, crate::core::logic::true_()));
        out.push(crate::functions::elementary::piecewise::piecewise(&pairs)?);
    }
    Ok(out)
}

/// The solutions on `t > 0` of a linear system of ODEs with constant
/// coefficients by the Laplace transform (see the module): a list of `Eq(f,
/// ...)` in the order of `functions`, `None` when the system is not such, not
/// normal (the degree of `det A(s)` less than the number of initial values) or a
/// transform is not found. `ics` as in [`dsolve_laplace`], for every function
/// (`dsolve_laplace_system`).
pub fn dsolve_laplace_system(
    equations: &[Basic],
    functions: &[Basic],
    ics: &InitialConditions,
) -> PolyResult<Option<Vec<Basic>>> {
    let Some(first) = functions.first() else {
        return Ok(None);
    };
    let t: Basic = match first.args().first() {
        Some(t) if t.is_symbol() && functions.iter().all(|f| f.args().len() == 1 && f.args()[0] == *t) => t.clone(),
        _ => {
            return Err(PolyError::Value(
                "the functions must be of one and the same symbol".to_string(),
            ))
        }
    };
    let es: Vec<Basic> = equations.iter().map(equation_of).collect::<PolyResult<_>>()?;
    if es.len() != functions.len() {
        return Ok(None);
    }
    let Some(found) = solved_system(&es, functions, &t, ics)? else {
        return Ok(None);
    };
    let mut rests: Vec<Basic> = Vec::new();
    for e in &es {
        if let Some((_, rest)) = linear_parts(e, functions, &t)? {
            rests.push(neg(&rest)?);
        }
    }
    let like: Basic = add(&rests)?;
    let constants: Vec<Basic> = new_constants(&found, &es);
    let values: Vec<Basic> = found
        .iter()
        .map(|value| presented(value, &t, &like, &constants))
        .collect::<PolyResult<_>>()?;
    let cased: Vec<Basic> = parameter_cases(values, &es, ics, &t, &constants, &|at, at_ics| {
        Ok(dsolve_laplace_system(at, functions, at_ics)?.and_then(|found| values_of(&found)))
    })?;
    Ok(Some(
        functions.iter().zip(&cased).map(|(f, value)| eq(f, value)).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    fn e(text: &str) -> Basic {
        parse(text, true).expect("an expression")
    }

    #[test]
    fn transforms_of_the_docstrings() {
        let (t, s) = (e("t"), e("s"));
        let found: Vec<Shifted> =
            laplace_transform_steps(&e("Heaviside(t - 1)*t + DiracDelta(t - 2, 1) + sin(t)"), &t, &s)
                .expect("no error")
                .expect("a transform");
        assert_eq!(
            found,
            vec![
                (e("0"), e("1/(s**2 + 1)")),
                (e("1"), e("(s + 1)/s**2")),
                (e("2"), s.clone())
            ]
        );
        let back = |r: &str| inverse_laplace_rational(&e(r), &s, &t).unwrap().map(|v| v.to_string());
        assert_eq!(
            back("(s + 3)/((s + 1)*(s**2 + 1))"),
            Some("2*sin(t) - cos(t) + exp(-t)".to_string())
        );
        // the polynomial part: s**2/(s + 1) = s - 1 + 1/(s + 1)
        assert_eq!(
            inverse_laplace_rational(&e("s**2/(s + 1)"), &s, &t).unwrap(),
            Some(e("DiracDelta(t, 1) - DiracDelta(t) + exp(-t)"))
        );
        assert_eq!(back("1/s**3"), Some("t**2/2".to_string()));
    }
}
