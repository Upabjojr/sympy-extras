//! Port of `sympy_extras/solvers/implicit_forms.py`: explicit forms of the
//! implicit solutions of first order ordinary differential equations.
//!
//! A first order solver often ends with a relation `F(x, y) = C1`: the
//! separable `y' = cos(y)**2` with `tan(y) = C1 + x`, Chini's `y' =
//! exp(-x)*y**2 + y + exp(x)` with `atan(y*exp(-x)) = C1 + x`, `y' = y/(x*(1 +
//! y))` with `y + log(y) = C1 + log(x)`. The relation is solved for `y` (by
//! `solve_equation`, which gives every branch it knows: both signs of a
//! square root, `asin(v)` and `pi - asin(v)`, Lambert's function), the
//! constants are tidied (`exp(C1)` becomes `C1`) and the explicit solutions
//! replace the relation **only when every branch solves the equation wherever
//! it is defined**:
//!
//! * each branch is substituted into the equation at real sample points of
//!   the variable, the constant and the parameters, of both signs and not only
//!   in the principal range of the inverse functions used (twelve real values
//!   of the branch, at least three): a real value at which the residual is
//!   reliably not zero (`reliable_complex`) refuses the inversion. `asin(y) =
//!   C1 + x` from `y' = sqrt(1 - y**2)` stays implicit: `sin(C1 + x)` solves
//!   the equation only where `cos(C1 + x) >= 0`, and the relation says so
//!   while the formula would not;
//! * each branch must not be refuted by `check_ode_solution_locally` within a
//!   tenth of the time limit (two seconds at least): a proof is not required,
//!   as the proofs of `LambertW` forms take minutes.
//!
//! The inversion is a numerical decision: with the `numerical_checks` of the
//! settings off, the relations stay as they are. Solving the relation takes a
//! sixth of the time limit at most, the whole inversion of a relation a third
//! of it.
//!
//! The branches of Lambert's function: when a branch has the principal
//! `LambertW(z)`, the branch `LambertW(z, -1)` is a solution too where `-1/e <
//! z < 0` (`y = -x - 1 - LambertW(C1*exp(-x))` for `y' = 1/(x + y)`: the
//! relation `log(x + y + 1) - y = C1` holds on both), and it is listed when it
//! passes the same checks (on up to 240 sample points, as it is real on a
//! narrow region only); when it fails at a real point it is no solution and
//! the principal branch is listed alone, and when fewer than three sample
//! points make it real it was not checked and the relation stays implicit. The
//! translates of a branch by the period of a periodic function are not listed:
//! `tan(y) = C1 + x` gives `y = atan(C1 + x)`, whose translates `atan(C1 + x) +
//! k*pi` solve the equation as well, as SymPy's `solve` gives the principal
//! branch of `atan` alone. A relation polynomial in `y` of degree three or
//! more stays implicit (the formulas of its roots are longer than it).

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is_expr, is_true, terms_of};
use crate::error::{PolyError, PolyResult};
use crate::random::PyRandom;
use crate::solvers::kovacic::{failure, replaced};
use crate::solvers::linear_ode::normal;
use crate::solvers::names::{is_constant_name, name_of};

type R = PolyResult<Basic>;

/// The sample points of the numerical check of a branch at most (`_SAMPLES`).
pub const SAMPLES: usize = 60;
/// How many of them must be real (`_REAL_SAMPLES`).
const REAL_SAMPLES: usize = 3;
/// How many real ones are enough (`_ENOUGH`).
const ENOUGH: usize = 12;
/// The sample points at most of the branch -1 of Lambert's function, real on
/// a narrow region only (`_LOWER_SAMPLES`).
pub const LOWER_SAMPLES: usize = 240;
/// The least seconds of the symbolic check of a branch (`_CHECK_SECONDS`).
const CHECK_SECONDS: f64 = 2.0;
/// The digits of the numerical check (`_DIGITS`).
const DIGITS: usize = 20;

fn int(n: i64) -> Basic {
    Basic::int(n)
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
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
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
fn has_head(e: &Basic, test: fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| test(n.head()))
}
fn has_derivative(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Derivative))
}
fn has_piecewise(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Piecewise))
}

/// A share of the time limit of the settings, `None` without one (`_share`).
fn share(divisor: f64) -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / divisor)
}

fn as_zero(equation: &Basic) -> R {
    let not_an_equation = || PolyError::Type(format!("{} is not an equation", equation));
    if is_eq(equation) {
        let (lhs, rhs) = (&equation.args()[0], &equation.args()[1]);
        if !is_expr(lhs) || !is_expr(rhs) {
            return Err(not_an_equation());
        }
        return sub(lhs, rhs);
    }
    if !is_expr(equation) {
        return Err(not_an_equation());
    }
    Ok(equation.clone())
}

/// The variables and counts of a derivative node (`variable_count`); a
/// `TypeError` for a symbolic order, as Python's `int` raises.
pub(crate) fn variable_counts(d: &Basic) -> PolyResult<Vec<(Basic, u64)>> {
    d.args()[1..]
        .iter()
        .map(|pair| {
            let count: Option<u64> = pair.args()[1]
                .as_rational()
                .and_then(|r| u64::try_from(&crate::numbers::numer(r)).ok());
            match count {
                Some(n) => Ok((pair.args()[0].clone(), n)),
                None => Err(PolyError::Type(format!("{} has a symbolic order", d))),
            }
        })
        .collect()
}

/// The derivatives in `e` (`e.atoms(Derivative)`).
pub(crate) fn derivatives_in(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Derivative)))
}

/// Whether `f'` is the highest derivative of `f` in `equation`
/// (`_order_one`).
fn order_one(equation: &Basic, f: &Basic) -> PolyResult<bool> {
    let mut highest: u64 = 0;
    for d in derivatives_in(equation) {
        if d.args()[0] == *f {
            highest = highest.max(variable_counts(&d)?.iter().map(|(_, n)| *n).sum());
        }
    }
    Ok(highest == 1)
}

fn sorted_by_name(symbols: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut sorted: Vec<Basic> = symbols.into_iter().collect();
    sorted.sort_by_key(|s| name_of(s).to_string());
    sorted
}

/// The constants `C1, C2, ...` of a solution which the equation does not have
/// (`_constants`).
fn constants(relation: &Basic, equation: &Basic) -> Vec<Basic> {
    let taken: BTreeSet<String> = equation.free_symbols().iter().map(|s| name_of(s).to_string()).collect();
    sorted_by_name(
        relation
            .free_symbols()
            .into_iter()
            .filter(|s| is_constant_name(name_of(s)) && !taken.contains(name_of(s))),
    )
}

/// `g` with the exponentials of the constant `C` absorbed into it: `exp(A)`
/// with `A = k*C + B` (or `k*log(C) + B`) is `exp(k*C)*exp(B)`
/// (`C**k*exp(B)`), and when `C` is then only in `exp(k*C)` for one `k`,
/// `exp(k*C)` becomes `C` (`LambertW(x*exp(C1))` is `LambertW(C1*x)`); the sign
/// of `C` is changed when that makes `g` shorter. The caller checks the
/// result: the new family has the members `C <= 0` too (`_absorbed`).
fn absorbed(g: &Basic, c: &Basic) -> R {
    let mut g: Basic = g.clone();
    let nonzero_number = |e: &Basic| e.is_number_class() && *e != Basic::zero();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in g.preorder() {
        if !node.is_function(Function::Exp) || rule.iter().any(|(k, _)| *k == node) {
            continue;
        }
        let a: &Basic = &node.args()[0];
        if !a.has(c) {
            continue;
        }
        let slope: Basic = normal(&crate::core::function::diff(a, &[(c.clone(), 1)])?)?;
        if nonzero_number(&slope) {
            let linear: Basic = mul(&[slope, c.clone()])?;
            let rest: Basic = normal(&sub(a, &linear)?)?;
            if !rest.has(c) {
                let value: Basic = mul(&[exp(&linear)?, exp(&rest)?])?;
                rule.push((node.clone(), value));
            }
            continue;
        }
        let power: Basic = normal(&mul(&[slope, c.clone()])?)?;
        if nonzero_number(&power) {
            let logarithm: Basic = crate::functions::elementary::exponential::log(c)?;
            let rest: Basic = normal(&sub(a, &mul(&[power.clone(), logarithm])?)?)?;
            if !rest.has(c) {
                let value: Basic = mul(&[pow(c, &power)?, exp(&rest)?])?;
                rule.push((node.clone(), value));
            }
        }
    }
    if !rule.is_empty() {
        g = replaced(&g, &rule)?;
    }
    // the exponentials exp(k*C) themselves (exp(1 - LambertW(x*exp(C1))) holds one inside)
    let mut exponentials: Vec<Basic> = Vec::new();
    for node in g.atoms(Some(&|n: &Basic| n.is_function(Function::Exp))) {
        let a: &Basic = &node.args()[0];
        if a.has(c) && normal(&mul(&[a.clone(), pow(c, &int(-1))?])?)?.is_number_class() {
            exponentials.push(node);
        }
    }
    if exponentials.len() == 1 {
        let t: Basic = dummy("T");
        let without: Basic = replaced(&g, &[(exponentials.remove(0), t.clone())])?;
        if !without.has(c) {
            g = replaced(&without, &[(t, c.clone())])?;
        }
    }
    let flipped: Basic = replaced(&g, &[(c.clone(), crate::core::mul::neg(c)?)])?;
    if crate::core::function::count_ops(&flipped)? < crate::core::function::count_ops(&g)? {
        g = flipped;
    }
    Ok(g)
}

/// `g` with its principal `LambertW(z)` replaced by the branch `LambertW(z,
/// -1)`, `None` when it has none (`_lower_branches`).
fn lower_branches(g: &Basic) -> PolyResult<Option<Basic>> {
    let rule: Vec<(Basic, Basic)> = g
        .atoms(Some(&|n: &Basic| {
            n.is_function(Function::LambertW) && n.args().len() == 1
        }))
        .into_iter()
        .map(|node| {
            let lower: Basic =
                crate::functions::elementary::exponential::lambertw_node(vec![node.args()[0].clone(), int(-1)]);
            (node, lower)
        })
        .collect();
    if rule.is_empty() {
        return Ok(None);
    }
    replaced(g, &rule).map(Some)
}

/// `equation` with `f = g` and `f' = g'` (`_residual`).
fn residual_of(equation: &Basic, f: &Basic, g: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for d in derivatives_in(equation) {
        if d.args()[0] == *f {
            let value: Basic = crate::core::function::diff(g, &variable_counts(&d)?)?;
            rule.push((d, value));
        }
    }
    replaced(&replaced(equation, &rule)?, &[(f.clone(), g.clone())])
}

/// A real value of `s` respecting its sign (for the parameters declared
/// positive) (`_sample`).
fn sample(s: &Basic, rng: &mut PyRandom) -> R {
    let (p, q): (i64, i64) = (rng.randint(1, 20), rng.randint(1, 20));
    let value = |sign: i64| Basic::rational(crate::numbers::int(sign * p), crate::numbers::int(q));
    if is_true(s, Predicate::positive) || is_true(s, Predicate::nonnegative) {
        return value(1);
    }
    if is_true(s, Predicate::negative) || is_true(s, Predicate::nonpositive) {
        return value(-1);
    }
    value(if rng.random() < 0.5 { 1 } else { -1 })
}

/// Whether `f = g` solves `equation` at every real sample point (the
/// variable, the constants and the parameters real, of both signs unless
/// declared otherwise, twelve points at most) where `g` is real and the values
/// reliable; `false` when it fails at one, or when fewer than three points are
/// real (a branch which is complex for real values tells nothing)
/// (`holds_wherever_real`).
pub fn holds_wherever_real(equation: &Basic, f: &Basic, g: &Basic) -> PolyResult<bool> {
    Ok(real_verdict(equation, f, g, SAMPLES)? == Some(true))
}

/// [`holds_wherever_real`] with three answers: `Some(true)` when `f = g`
/// solves `equation` at the real sample points (three at least),
/// `Some(false)` when it fails at one of them (or cannot be substituted, or
/// numerical checks are off), `None` when fewer than three of the `samples`
/// points are real: the branch was not checked (`real_verdict`).
pub fn real_verdict(equation: &Basic, f: &Basic, g: &Basic, samples: usize) -> PolyResult<Option<bool>> {
    let symbol: bool = f.args().first().is_some_and(|x| x.is_symbol());
    if !symbol || !crate::settings::settings().numerical_checks {
        return Ok(Some(false));
    }
    let residual: Basic = match as_zero(equation).and_then(|e| residual_of(&e, f, g)) {
        Ok(r) => r,
        Err(err) if failure(&err) => return Ok(Some(false)),
        Err(err) => return Err(err),
    };
    if has_head(&residual, |h| matches!(h, Head::Derivative | Head::Undefined(_))) {
        return Ok(Some(false));
    }
    let terms: Vec<Basic> = terms_of(&residual);
    let mut free: BTreeSet<Basic> = residual.free_symbols();
    free.extend(g.free_symbols());
    let symbols: Vec<Basic> = sorted_by_name(free);
    let mut rng: PyRandom = PyRandom::from_string(&g.to_string());
    let mut real: usize = 0;
    for _ in 0..samples {
        crate::timeout::check()?;
        let mut point: Vec<(Basic, Basic)> = Vec::new();
        for s in &symbols {
            point.push((s.clone(), sample(s, &mut rng)?));
        }
        let value = crate::numeric::reliable_complex(g, DIGITS, &point);
        let Some(value) = value.filter(|z| z.1.abs() <= 1e-12 * (1.0 + z.0.abs())) else {
            continue;
        };
        let values: Option<Vec<(f64, f64)>> = terms
            .iter()
            .map(|t| crate::numeric::reliable_complex(t, DIGITS, &point))
            .collect();
        let Some(values) = values else { continue };
        real += 1;
        // (the terms at 20 digits: their sum is the residual to 15 at least, enough for the tolerance)
        let sum: (f64, f64) = values.iter().fold((0.0, 0.0), |s, z| (s.0 + z.0, s.1 + z.1));
        let scale: f64 = values
            .iter()
            .map(|z| z.0.hypot(z.1))
            .fold(value.0.hypot(value.1).max(1.0), f64::max);
        if sum.0.hypot(sum.1) > 1e-12 * scale {
            return Ok(Some(false));
        }
        if real >= ENOUGH {
            break;
        }
    }
    Ok((real >= REAL_SAMPLES).then_some(true))
}

/// Whether `check_ode_solution_locally` does not refute `f = g` within a
/// tenth of the time limit (its proofs of branches of Lambert's function take
/// minutes, and the branch comes from a relation already checked)
/// (`_not_refuted`).
fn not_refuted(equation: &Basic, f: &Basic, g: &Basic) -> PolyResult<bool> {
    let limit: Option<f64> = share(10.0).map(|t| t.max(CHECK_SECONDS));
    let verdict = crate::solvers::ode::check_ode_solution_locally(equation, &eq(f, g), f, limit, true)?;
    Ok(verdict != Some(false))
}

/// The total degree of the numerator of `e` as a polynomial in `u` and the
/// radicals of expressions in `u` in it (`(x - 2*s)*(x + s)**2` with `s =
/// sqrt(x**2 + u)` has degree three), `None` when it is no such polynomial
/// (`u**(3/2)` is none) (`_degree_in`).
fn degree_in(e: &Basic, u: &Basic) -> PolyResult<Option<i64>> {
    let t: Basic = dummy("T");
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let radicals: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        n.is_pow()
            && n.args()[0].has(u)
            && n.args()[0] != *u
            && n.args()[1]
                .as_rational()
                .is_some_and(|r| !crate::numbers::rat_is_integer(r))
    }));
    for radical in radicals {
        if let Some(r) = radical.args()[1].as_rational() {
            // the radical r = b**(p/q) is a power of b**(1/q), a polynomial of degree p in it
            let power: Basic = pow(&t, &Basic::integer(crate::numbers::numer(r)))?;
            rule.push((radical.clone(), power));
        }
    }
    let without: Basic = if rule.is_empty() {
        e.clone()
    } else {
        replaced(e, &rule)?
    };
    let (numerator, _) = crate::core::expr::as_numer_denom(&normal(&without)?)?;
    let mut variables: Vec<&Basic> = vec![u];
    if !rule.is_empty() {
        variables.push(&t);
    }
    let mut total: i64 = 0;
    for v in variables {
        match crate::solvers::kovacic::coefficients(&numerator, v) {
            Ok(terms) => total += terms.keys().next_back().copied().unwrap_or(0),
            Err(PolyError::Value(_)) => return Ok(None),
            Err(err) => return Err(err),
        }
    }
    Ok(Some(total))
}

/// The explicit solutions `f = g_i` of the first order `equation` equivalent
/// to the implicit solution `relation = 0`, or `None` when the relation is not
/// solved for `f` with branches which solve the equation wherever they are
/// defined (see the module) (`explicit_branches`). `lower_samples`: the sample
/// points at most of the branch -1 of Lambert's function ([`LOWER_SAMPLES`]).
pub fn explicit_branches(
    relation: &Basic,
    equation: &Basic,
    f: &Basic,
    lower_samples: usize,
) -> PolyResult<Option<Vec<Basic>>> {
    let e: Basic = as_zero(equation)?;
    if has_derivative(relation) || has_piecewise(relation) || !relation.has(f) {
        return Ok(None);
    }
    let u: Basic = dummy("y");
    let value: Basic = replaced(relation, &[(f.clone(), u.clone())])?;
    if value.has(f) || degree_in(&value, &u)?.is_some_and(|d| d >= 3) {
        return Ok(None);
    }
    let found: Option<Vec<Basic>> = crate::timeout::attempt_within(share(6.0), || {
        crate::solvers::solvers::solve_equation_cases(&value, &u, false)
    })?
    .flatten();
    let Some(found) = found.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let constants: Vec<Basic> = constants(relation, &e);
    let mut branches: Vec<Basic> = Vec::new();
    for candidate in found {
        let undefined: bool = has_head(&candidate, |h| {
            matches!(h, Head::NaN | Head::ComplexInfinity | Head::Piecewise)
        });
        if candidate.has(&u) || undefined || candidate.has(f) {
            return Ok(None);
        }
        let mut tidy: Basic = candidate.clone();
        for c in &constants {
            tidy = absorbed(&tidy, c)?;
        }
        let forms: Vec<Basic> = if tidy != candidate {
            vec![tidy, candidate]
        } else {
            vec![candidate]
        };
        let mut chosen: Option<Basic> = None;
        for form in forms {
            if holds_wherever_real(&e, f, &form)? && not_refuted(&e, f, &form)? {
                chosen = Some(form);
                break;
            }
        }
        let Some(chosen) = chosen else {
            return Ok(None);
        };
        if !branches.contains(&chosen) {
            branches.push(chosen);
        }
    }
    for branch in branches.clone() {
        let Some(lower) = lower_branches(&branch)?.filter(|l| !branches.contains(l)) else {
            continue;
        };
        match real_verdict(&e, f, &lower, lower_samples)? {
            // a branch which may be a real family but was not checked: the principal one alone would not be
            // the general solution, the relation stays
            None => return Ok(None),
            Some(true) if not_refuted(&e, f, &lower)? => branches.push(lower),
            Some(_) => {}
        }
    }
    Ok(Some(branches))
}

/// `solutions` of the first order `equation` with each implicit one replaced
/// by its explicit branches when [`explicit_branches`] finds them, in place
/// (the solutions of an equation of another order, and those already explicit,
/// as they are) (`explicit_forms`).
pub fn explicit_forms(equation: &Basic, solutions: &[Basic], f: &Basic) -> PolyResult<Vec<Basic>> {
    let e: Basic = as_zero(equation)?;
    if !order_one(&e, f)? {
        return Ok(solutions.to_vec());
    }
    let mut result: Vec<Basic> = Vec::new();
    for solution in solutions {
        let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
        let explicit: bool = lhs == f && is_expr(rhs) && !rhs.has(f);
        let mut branches: Vec<Basic> = Vec::new();
        if !explicit && is_expr(lhs) && is_expr(rhs) {
            let relation: Basic = sub(lhs, rhs)?;
            branches =
                crate::timeout::attempt_within(share(3.0), || explicit_branches(&relation, &e, f, LOWER_SAMPLES))?
                    .flatten()
                    .unwrap_or_default();
        }
        if branches.is_empty() {
            if !result.contains(solution) {
                result.push(solution.clone());
            }
            continue;
        }
        for branch in branches {
            let new: Basic = eq(f, &branch);
            if !result.contains(&new) {
                result.push(new);
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn exponentials_of_the_constant_absorbed() {
        // LambertW(x*exp(C1)) is LambertW(C1*x)
        let (x, c) = (symbol("x"), symbol("C1"));
        let argument: Basic = mul(&[x, exp(&c).unwrap()]).unwrap();
        let g: Basic = crate::functions::elementary::exponential::lambertw(&argument, None).unwrap();
        let tidy: Basic = absorbed(&g, &c).unwrap();
        assert_eq!(tidy.to_string(), "LambertW(C1*x)");
        assert_eq!(
            lower_branches(&tidy).unwrap().unwrap().to_string(),
            "LambertW(C1*x, -1)"
        );
    }

    #[test]
    fn degree_with_a_radical() {
        // (x - 2*s)*(x + s)**2 with s = sqrt(x**2 + u) has degree three, u**(3/2) none
        let (x, u) = (symbol("x"), symbol("u"));
        let half: Basic = Basic::rational(crate::numbers::int(1), crate::numbers::int(2)).unwrap();
        let add = crate::core::add::add;
        let square: Basic = pow(&x, &int(2)).unwrap();
        let s: Basic = pow(&add(&[square, u.clone()]).unwrap(), &half).unwrap();
        let first: Basic = add(&[x.clone(), mul(&[int(-2), s.clone()]).unwrap()]).unwrap();
        let second: Basic = pow(&add(&[x, s]).unwrap(), &int(2)).unwrap();
        assert_eq!(degree_in(&mul(&[first, second]).unwrap(), &u).unwrap(), Some(3));
        let three_halves: Basic = Basic::rational(crate::numbers::int(3), crate::numbers::int(2)).unwrap();
        assert_eq!(degree_in(&pow(&u, &three_halves).unwrap(), &u).unwrap(), None);
    }

    #[test]
    fn relation_inverted_only_where_every_value_solves() {
        use crate::functions::elementary::{inverse, trigonometric};
        let (x, c) = (symbol("x"), symbol("C1"));
        let y: std::sync::Arc<crate::core::basic::UndefinedFunction> =
            std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]));
        let f: Basic = y.apply(vec![x.clone()]).unwrap();
        let slope: Basic = crate::core::function::diff(&f, &[(x.clone(), 1)]).unwrap();
        let shifted: Basic = crate::core::add::add(&[c, x]).unwrap();
        // y' = cos(y)**2: tan(y) = C1 + x
        let square: Basic = pow(&trigonometric::cos(&f).unwrap(), &int(2)).unwrap();
        let equation: Basic = sub(&slope, &square).unwrap();
        let relation: Basic = eq(&trigonometric::tan(&f).unwrap(), &shifted);
        let found: Vec<Basic> = explicit_forms(&equation, &[relation], &f).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].to_string(), "Eq(y(x), atan(C1 + x))");
        // y' = sqrt(1 - y**2): asin(y) = C1 + x stays
        let half: Basic = Basic::rational(crate::numbers::int(1), crate::numbers::int(2)).unwrap();
        let rest: Basic = sub(&int(1), &pow(&f, &int(2)).unwrap()).unwrap();
        let equation: Basic = sub(&slope, &pow(&rest, &half).unwrap()).unwrap();
        let relation: Basic = eq(&inverse::asin(&f).unwrap(), &shifted);
        let found: Vec<Basic> = explicit_forms(&equation, std::slice::from_ref(&relation), &f).unwrap();
        assert_eq!(found, vec![relation]);
    }
}
