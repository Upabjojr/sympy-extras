//! Port of `sympy_extras/solvers/charpit.py`: complete integrals of first
//! order partial differential equations `F(x, y, u, p, q) = 0` through
//! the standard first integrals of Charpit's method (Clairaut's form,
//! `F(p, q) = 0`, `F(u, p, q) = 0`, the separable form, `p = a` or `q = a`
//! as a first integral), then through a first integral of the characteristic
//! system restricted to `F = 0`, `du = p dx + q dy` integrated by Mayer's method
//! when `p, q` depend on `u`, and last through the polynomial first integrals of
//! degree one and two of the whole system (`p + q - x/2` for `p^2 + x q = u`), with
//! `du = p dx + q dy` integrated through the radicand `w` of `p, q` when `dw` is a
//! function of `w` times an exact differential. Every complete integral returned is
//! verified by substitution.

#![allow(clippy::mutable_key_type)]

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, gcd, Int, Rat};
use crate::solvers::names::{constants_in, free_name, name_of, names_in};
use crate::solvers::pde_common::undefined;

type R = PolyResult<Basic>;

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
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &int(-1))?])
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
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
fn has_any(e: &Basic, symbols: &[&Basic]) -> bool {
    symbols.iter().any(|s| e.has(s))
}
fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn factors_of(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}

/// `F` with `u`, `p`, `q` replaced by symbols (`_Equation`).
pub struct Equation {
    pub f: Basic,
    pub x: Basic,
    pub y: Basic,
    pub u: Basic,
    pub p: Basic,
    pub q: Basic,
}

/// `lhs - rhs` of an equation, or the expression itself (`_difference`).
fn difference(equation: &Basic) -> R {
    if is_eq(equation) {
        return sub(&equation.args()[0], &equation.args()[1]);
    }
    if crate::core::logic::is_boolean(equation) || matches!(equation.head(), Head::Tuple) {
        return Err(PolyError::Type(format!(
            "an equation or an expression is expected, got {}",
            equation
        )));
    }
    Ok(equation.clone())
}

/// `e` with the keys of `rule` replaced, evaluated (`_replaced`).
pub(crate) fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let result: Basic = crate::core::function::xreplace_evaluated(e, &rule.iter().cloned().collect())?;
    if crate::core::logic::is_boolean(&result) || matches!(result.head(), Head::Tuple) {
        return Err(PolyError::Type(format!("expected an expression, got {}", result)));
    }
    Ok(result)
}

/// `F` with `u`, `p`, `q` as symbols (`_as_symbols`).
fn as_symbols(equation: &Basic, f: &Basic) -> PolyResult<Equation> {
    if f.args().len() != 2 || !f.args().iter().all(|a| a.is_symbol()) {
        return Err(PolyError::Value(format!(
            "a function of two symbols is expected, got {}",
            f
        )));
    }
    let (x, y) = (f.args()[0].clone(), f.args()[1].clone());
    let lhs: Basic = difference(equation)?;
    let (u, p, q) = (dummy("u"), dummy("p"), dummy("q"));
    let derivatives: Vec<(Basic, Basic)> = vec![(diff(f, &x)?, p.clone()), (diff(f, &y)?, q.clone())];
    let first: Basic = replaced(&lhs, &derivatives)?;
    let has_derivative = |e: &Basic| e.preorder().iter().any(|n| matches!(n.head(), Head::Derivative));
    if has_derivative(&first) {
        return Err(PolyError::Value(format!(
            "only first order derivatives of {} are allowed",
            f
        )));
    }
    let second: Basic = replaced(&first, &[(f.clone(), u.clone())])?;
    if second.has(f) {
        return Err(PolyError::Value(format!(
            "only first order derivatives of {} are allowed",
            f
        )));
    }
    Ok(Equation {
        f: second,
        x,
        y,
        u,
        p,
        q,
    })
}

/// Whether `solution` satisfies the equation (`check_complete_integral`).
pub fn check_complete_integral(equation: &Basic, f: &Basic, solution: &Basic) -> PolyResult<bool> {
    let expression: Basic = if is_eq(solution) {
        solution.args()[1].clone()
    } else {
        solution.clone()
    };
    if crate::core::logic::is_boolean(&expression) || matches!(expression.head(), Head::Tuple) {
        return Err(PolyError::Type(format!(
            "an equation or an expression is expected, got {}",
            solution
        )));
    }
    satisfies(&as_symbols(equation, f)?, &expression)
}

fn satisfies(e: &Equation, expression: &Basic) -> PolyResult<bool> {
    let value: Basic = replaced(
        &replaced(
            &e.f,
            &[
                (e.p.clone(), diff(expression, &e.x)?),
                (e.q.clone(), diff(expression, &e.y)?),
            ],
        )?,
        &[(e.u.clone(), expression.clone())],
    )?;
    Ok(simplify(&value)? == Basic::zero())
}

/// A complete integral through the standard first integrals
/// (`_first_integral`).
fn first_integral(e: &Equation, a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    let (f, x, y, u, p, q) = (&e.f, &e.x, &e.y, &e.u, &e.p, &e.q);
    let mut candidates: Vec<Basic> = Vec::new();
    // Clairaut: u = p x + q y + g(p, q)
    if is_clairaut(f, e)? {
        candidates.push(add(&[
            mul(&[a.clone(), x.clone()])?,
            mul(&[b.clone(), y.clone()])?,
            clairaut_term(f, e, a, b)?,
        ])?);
    }
    // F(p, q) = 0
    if !has_any(f, &[x, y, u]) {
        for q_value in solutions(&replaced(f, &[(p.clone(), a.clone())])?, q)? {
            candidates.push(add(&[
                mul(&[a.clone(), x.clone()])?,
                mul(&[q_value, y.clone()])?,
                b.clone(),
            ])?);
        }
    }
    // F(u, p, q) = 0: q = a p
    if !has_any(f, &[x, y]) && f.has(u) {
        for p_value in solutions(&replaced(f, &[(q.clone(), mul(&[a.clone(), p.clone()])?)])?, p)? {
            if p_value == Basic::zero() {
                continue;
            }
            let Some(integral) = antiderivative(&pow(&p_value, &int(-1))?, u)? else {
                continue;
            };
            // integral(u) = x + a y + b: solved for u when possible
            let relation: Basic = add(&[
                integral,
                crate::core::mul::neg(x)?,
                crate::core::mul::neg(&mul(&[a.clone(), y.clone()])?)?,
                crate::core::mul::neg(b)?,
            ])?;
            candidates.extend(solutions(&relation, u)?);
        }
    }
    // separable F = A(x, p) - B(y, q)
    if let Some((big_a, big_b)) = separable(f, e)? {
        for p_value in solutions(&sub(&big_a, a)?, p)? {
            for q_value in solutions(&sub(&big_b, a)?, q)? {
                if has_any(&p_value, &[y, q, u]) || has_any(&q_value, &[x, p, u]) {
                    continue;
                }
                let first = antiderivative(&p_value, x)?;
                let second = antiderivative(&q_value, y)?;
                let (Some(first), Some(second)) = (first, second) else {
                    continue;
                };
                candidates.push(add(&[first, second, b.clone()])?);
            }
        }
    }
    // p = a or q = a as a first integral
    for (variable, other) in [(p, q), (q, p)] {
        let along: &Basic = if variable == p { x } else { y };
        let derivative: Basic = add(&[diff(f, along)?, mul(&[variable.clone(), diff(f, u)?])?])?;
        if simplify(&derivative)? != Basic::zero() {
            continue;
        }
        for other_value in solutions(&replaced(f, &[(variable.clone(), a.clone())])?, other)? {
            let (p_value, q_value) = if variable == p {
                (a.clone(), other_value)
            } else {
                (other_value, a.clone())
            };
            match integrate_exact(&p_value, &q_value, e, b)? {
                Some(solution) => candidates.push(solution),
                None => candidates.extend(mayer(&p_value, &q_value, e, b)?),
            }
        }
    }
    for candidate in candidates {
        if satisfies(e, &candidate)? {
            return Ok(Some(candidate));
        }
    }
    // Charpit's general method: a first integral of the characteristic system
    // on F = 0 which involves p (or q)
    for candidate in charpit_candidates(e, a, b)? {
        if satisfies(e, &candidate)? {
            return Ok(Some(candidate));
        }
    }
    // a polynomial first integral of the whole characteristic system (p + q - x/2 for p**2 + x*q = u)
    for candidate in polynomial_charpit_candidates(e, a, b)? {
        if satisfies(e, &candidate)? {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

/// Complete integrals from the polynomial first integrals `G` of degree one or two
/// of Charpit's system in the five variables `x, y, u, p, q`
/// ([`crate::solvers::pde_first_order::polynomial_first_integrals`]) which involve
/// `p` or `q` and are not functions of `F`: `F = 0` and `G = a` solved for `p, q`,
/// and `du = p dx + q dy` integrated (as a total differential, or by the
/// substitution of [`by_substitution`] when `p, q` depend on `u`)
/// (`_polynomial_charpit_candidates`).
fn polynomial_charpit_candidates(e: &Equation, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    let (f, x, y, u, p, q) = (&e.f, &e.x, &e.y, &e.u, &e.p, &e.q);
    let variables: [Basic; 5] = [x.clone(), y.clone(), u.clone(), p.clone(), q.clone()];
    if !polynomial_in(f, &variables)? {
        return Ok(Vec::new());
    }
    let (fp, fq, fu) = (diff(f, p)?, diff(f, q)?, diff(f, u)?);
    let along = |slope: &Basic, v: &Basic| -> R {
        crate::core::mul::neg(&add(&[diff(f, v)?, mul(&[slope.clone(), fu.clone()])?])?)
    };
    let field: [Basic; 5] = [
        fp.clone(),
        fq.clone(),
        add(&[mul(&[p.clone(), fp])?, mul(&[q.clone(), fq])?])?,
        along(p, x)?,
        along(q, y)?,
    ];
    let mut candidates: Vec<Basic> = Vec::new();
    for degree in [1, 2] {
        let integrals: Option<Vec<Basic>> = crate::timeout::attempt_within(timeout(), || {
            crate::solvers::pde_first_order::polynomial_first_integrals(&field, &variables, degree, None)
        })?;
        for g in integrals.unwrap_or_default() {
            if !has_any(&g, &[p, q]) || function_of_f(&g, f, &variables)? {
                continue;
            }
            for (eliminated, kept) in [(q, p), (p, q)] {
                if !f.has(eliminated) {
                    continue;
                }
                for value in solutions(f, eliminated)? {
                    if value.has(eliminated) {
                        continue;
                    }
                    let reduced: Basic = replaced(&g, &[(eliminated.clone(), value.clone())])?;
                    if !reduced.has(kept) {
                        continue;
                    }
                    for kept_value in solutions(&sub(&reduced, a)?, kept)? {
                        if kept_value.has(kept) {
                            continue;
                        }
                        let other_value: Basic = simplify(&replaced(&value, &[(kept.clone(), kept_value.clone())])?)?;
                        let (p_value, q_value) = if kept == p {
                            (kept_value, other_value)
                        } else {
                            (other_value, kept_value)
                        };
                        match integrate_exact(&p_value, &q_value, e, b)? {
                            Some(exact) => candidates.push(exact),
                            None => candidates.extend(by_substitution(&p_value, &q_value, e, b)?),
                        }
                    }
                }
                if !candidates.is_empty() {
                    return Ok(candidates);
                }
            }
        }
    }
    Ok(candidates)
}

/// Whether `f` is a polynomial in the variables (`_polynomial_in`).
fn polynomial_in(f: &Basic, variables: &[Basic]) -> PolyResult<bool> {
    match crate::polys::polytools::Poly::new(f, variables) {
        Ok(_) => Ok(true),
        Err(PolyError::Polys(..)) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Whether the first integral `g` is a function of `f` (its gradient proportional to
/// that of `f` in the five variables): such a `g = a` says nothing beyond `f = 0`
/// (`_function_of_F`).
fn function_of_f(g: &Basic, f: &Basic, variables: &[Basic]) -> PolyResult<bool> {
    let gradient =
        |h: &Basic| -> PolyResult<Vec<Basic>> { variables.iter().map(|v| diff(h, v)).collect::<PolyResult<_>>() };
    let (of_g, of_f): (Vec<Basic>, Vec<Basic>) = (gradient(g)?, gradient(f)?);
    for i in 0..variables.len() {
        for j in (i + 1)..variables.len() {
            let minor: Basic = sub(
                &mul(&[of_g[i].clone(), of_f[j].clone()])?,
                &mul(&[of_g[j].clone(), of_f[i].clone()])?,
            )?;
            if !crate::solvers::pde_common::is_zero(&expand(&minor)?, None)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether the node is a rational number which is not an integer
/// (`isinstance(e, Rational) and not isinstance(e, Integer)`).
fn is_fraction(e: &Basic) -> bool {
    e.is_rational_class() && !crate::core::expr::is_integer_class(e)
}

/// The solutions of `du = P dx + Q dy` when `P, Q` depend on `u` through a radicand
/// `w = alpha u + beta(x, y)` (`alpha` a constant) only and `dw = f(w) (r dx + s dy)`
/// with `r dx + s dy = dg` exact: then `int dw/f(w) = g(x, y) + b`, solved for `w`
/// (through `w = t**d` when `w` occurs in its roots of index `d` only), and `u = (w -
/// beta)/alpha` (candidates: the caller verifies them). For `p**2 + x q = u` and the
/// first integral `p + q - x/2 = a`, `w = 4u - x**2 - 4a x` and `dw = (2 sqrt(w) - 4a)
/// (dx - dy)`, up to the sign of the root (`_by_substitution`).
fn by_substitution(big_p: &Basic, big_q: &Basic, e: &Equation, b: &Basic) -> PolyResult<Vec<Basic>> {
    let (x, y, u) = (&e.x, &e.y, &e.u);
    let is_power = |n: &Basic| n.is_pow();
    let mut radicands: Vec<Basic> = Vec::new();
    for side in [big_p, big_q] {
        for atom in side.atoms(Some(&is_power)) {
            let (base, exponent): (&Basic, &Basic) = (&atom.args()[0], &atom.args()[1]);
            if base.has(u) && is_fraction(exponent) && !radicands.contains(base) {
                radicands.push(base.clone());
            }
        }
    }
    let mut results: Vec<Basic> = Vec::new();
    for phi in radicands {
        let alpha: Basic = diff(&phi, u)?;
        if !alpha.free_symbols().is_empty() || alpha == Basic::zero() {
            continue;
        }
        let beta: Basic = expand(&sub(&phi, &mul(&[alpha.clone(), u.clone()])?)?)?;
        if beta.has(u) {
            continue;
        }
        let w: Basic = dummy("w");
        let back: [(Basic, Basic); 1] = [(u.clone(), div(&sub(&w, &beta)?, &alpha)?)];
        let rate = |v: &Basic, slope: &Basic| -> R {
            let change: Basic = add(&[diff(&phi, v)?, mul(&[alpha.clone(), slope.clone()])?])?;
            simplify(&replaced(&change, &back)?)
        };
        let (big_r, big_s): (Basic, Basic) = (rate(x, big_p)?, rate(y, big_q)?);
        // f(w): R at a point where it is finite and depends on w
        let infinite = |n: &Basic| matches!(n.head(), Head::Infinity | Head::ComplexInfinity | Head::NaN);
        let mut f: Option<Basic> = None;
        for (x0, y0) in [(0, 0), (1, 1), (2, 3), (3, 2)] {
            let at: Basic = simplify(&replaced(&big_r, &[(x.clone(), int(x0)), (y.clone(), int(y0))])?)?;
            if at.has(&w) && !at.preorder().iter().any(infinite) {
                f = Some(at);
                break;
            }
        }
        let Some(f) = f else { continue };
        let (r, s): (Basic, Basic) = (simplify(&div(&big_r, &f)?)?, simplify(&div(&big_s, &f)?)?);
        if r.has(&w) || s.has(&w) || simplify(&sub(&diff(&r, y)?, &diff(&s, x)?)?)? != Basic::zero() {
            continue;
        }
        let Some(first) = antiderivative(&r, x)? else {
            continue;
        };
        let second: Option<Basic> = antiderivative(&simplify(&sub(&s, &diff(&first, y)?)?)?, y)?;
        let inverse: Option<Basic> = antiderivative(&div(&Basic::one(), &f)?, &w)?;
        let (Some(second), Some(h)) = (second, inverse) else {
            continue;
        };
        let mut index: Int = Int::ONE;
        for atom in h.atoms(Some(&is_power)) {
            if atom.args()[0] == w {
                if let Some(exponent) = atom.args()[1].as_rational() {
                    let root: Int = denom(exponent);
                    let common: Int = gcd(&index, &root);
                    index = index * root / common;
                }
            }
        }
        let through_root: bool = index > Int::ONE;
        let index: Basic = Basic::integer(index);
        let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
        let (left, variable): (Basic, &Basic) = if through_root {
            (replaced(&h, &[(w.clone(), pow(&t, &index)?)])?, &t)
        } else {
            (h, &w)
        };
        let relation: Basic = add(&[
            left,
            crate::core::mul::neg(&add(&[first, second])?)?,
            crate::core::mul::neg(b)?,
        ])?;
        for value in solutions(&relation, variable)? {
            if value.has(variable) {
                continue;
            }
            let w_value: Basic = if through_root { pow(&value, &index)? } else { value };
            let found: Basic = expand(&div(&sub(&w_value, &beta)?, &alpha)?)?;
            results.extend(with_plain_constant(found, e, b)?);
        }
    }
    Ok(results)
}

/// `found`, preceded by the same solution with the argument `z = C(b) exp(alpha x +
/// beta y)` of each Lambert function written `b exp(alpha x + beta y)` (the constant
/// `C(b)` is arbitrary with `b`; `-sqrt(exp(b/a) exp(x/a) exp(-y/a))/(2 a e)` becomes `b
/// exp((x - y)/(2 a))`) when that is a solution too (checked here)
/// (`_with_plain_constant`).
fn with_plain_constant(found: Basic, e: &Equation, b: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::functions::elementary::exponential::{exp, lambertw};
    let (x, y) = (&e.x, &e.y);
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for atom in found.atoms(Some(&|n: &Basic| n.is_function(Function::LambertW))) {
        let z: &Basic = &atom.args()[0];
        if !z.has(b) || !has_any(z, &[x, y]) {
            continue;
        }
        let rate = |v: &Basic| -> R { simplify(&div(&diff(z, v)?, z)?) };
        let (along_x, along_y): (Basic, Basic) = (rate(x)?, rate(y)?);
        if has_any(&along_x, &[x, y, b]) || has_any(&along_y, &[x, y, b]) {
            return Ok(vec![found]);
        }
        let exponent: Basic = expand(&add(&[
            mul(&[along_x, x.clone()])?,
            mul(&[along_y, y.clone()])?,
        ])?)?;
        rule.push((atom.clone(), lambertw(&mul(&[b.clone(), exp(&exponent)?])?, None)?));
    }
    if rule.is_empty() {
        return Ok(vec![found]);
    }
    let plain: Basic = expand(&replaced(&found, &rule)?)?;
    Ok(if satisfies(e, &plain)? {
        vec![plain, found]
    } else {
        vec![found]
    })
}

/// Complete integrals from a first integral `G` of Charpit's system with `q`
/// (or `p`) eliminated by `F = 0`: `G = a` and `F = 0` solved for `p, q`, and
/// `du = p dx + q dy` integrated (as a total differential, or by Mayer's method
/// when `p, q` depend on `u`) (`_charpit_candidates`).
fn charpit_candidates(e: &Equation, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    let (f, x, y, u, p, q) = (&e.f, &e.x, &e.y, &e.u, &e.p, &e.q);
    let (fp, fq, fu) = (diff(f, p)?, diff(f, q)?, diff(f, u)?);
    let along = |slope: &Basic, v: &Basic| -> R {
        crate::core::mul::neg(&add(&[diff(f, v)?, mul(&[slope.clone(), fu.clone()])?])?)
    };
    let field: [Basic; 5] = [
        fp.clone(),
        fq.clone(),
        add(&[mul(&[p.clone(), fp])?, mul(&[q.clone(), fq])?])?,
        along(p, x)?,
        along(q, y)?,
    ];
    let coordinates: [&Basic; 5] = [x, y, u, p, q];
    let mut candidates: Vec<Basic> = Vec::new();
    for (eliminated, kept) in [(q, p), (p, q)] {
        if !f.has(eliminated) {
            continue;
        }
        for value in solutions(f, eliminated)? {
            if value.has(eliminated) {
                continue;
            }
            let rule: [(Basic, Basic); 1] = [(eliminated.clone(), value.clone())];
            let mut reduced: Vec<Basic> = Vec::new();
            let mut variables: Vec<Basic> = Vec::new();
            for (component, coordinate) in field.iter().zip(coordinates) {
                if coordinate != eliminated {
                    reduced.push(replaced(component, &rule)?);
                    variables.push(coordinate.clone());
                }
            }
            let integrals: Option<Vec<Basic>> = crate::timeout::attempt_within(timeout(), || {
                crate::solvers::pde_first_order::some_first_integrals(&reduced, &variables, None, 2)
            })?;
            for g in integrals.unwrap_or_default() {
                if !g.has(kept) {
                    continue;
                }
                for kept_value in solutions(&sub(&g, a)?, kept)? {
                    if kept_value.has(kept) {
                        continue;
                    }
                    let other_value: Basic = simplify(&replaced(&value, &[(kept.clone(), kept_value.clone())])?)?;
                    let (p_value, q_value) = if kept == p {
                        (kept_value, other_value)
                    } else {
                        (other_value, kept_value)
                    };
                    match integrate_exact(&p_value, &q_value, e, b)? {
                        Some(exact) => candidates.push(exact),
                        None => candidates.extend(mayer(&p_value, &q_value, e, b)?),
                    }
                }
            }
            if !candidates.is_empty() {
                return Ok(candidates);
            }
        }
    }
    Ok(candidates)
}

/// `e` written without `x` when its derivative in `x` is proved zero (its value
/// at the first of `x = 1, 2, 3` where it is finite), `None` otherwise
/// (`_free_of`).
fn free_of(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !crate::solvers::pde_common::is_zero(&diff(e, x)?, None)? {
        return Ok(None);
    }
    for point in 1..=3 {
        let value: Basic = simplify(&replaced(e, &[(x.clone(), int(point))])?)?;
        let infinite = |n: &Basic| matches!(n.head(), Head::ComplexInfinity | Head::NaN);
        if !value.preorder().iter().any(infinite) {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

/// The integration constants of `solution` which are no symbols of the
/// equation.
fn new_constants(solution: &Basic, e: &Equation) -> Vec<Basic> {
    let of_equation = e.f.free_symbols();
    let mut constants: Vec<Basic> = constants_in(solution);
    constants.retain(|c| !of_equation.contains(c));
    constants
}

/// The powers of products split without regard to the assumptions
/// (`expand_power_base(e, force=True)`).
fn split_powers(e: &Basic) -> R {
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: true,
        ..crate::core::function::Hints::DEFAULT
    };
    crate::core::function::expand_with(e, true, hints)
}

/// The solutions of the completely integrable `du = P dx + Q dy` by Mayer's
/// method: `du/dx = P` with `y` a parameter gives `u = phi(x, y, C)`, and `C(y)`
/// solves `phi_y + phi_C C' = Q`, an ordinary differential equation in `y` when
/// the integrability holds (candidates: the caller verifies them) (`_mayer`).
fn mayer(big_p: &Basic, big_q: &Basic, e: &Equation, b: &Basic) -> PolyResult<Vec<Basic>> {
    let (x, y, u) = (&e.x, &e.y, &e.u);
    let dsolve = |equation: &Basic, f: &Basic| -> PolyResult<Vec<Basic>> {
        let found: Option<Vec<Basic>> =
            crate::timeout::attempt_within(timeout(), || crate::solvers::dsolve::dsolve(equation, f))?;
        Ok(found.unwrap_or_default())
    };
    let big_u: Basic = undefined("U_").apply(vec![x.clone()])?;
    let mut results: Vec<Basic> = Vec::new();
    let first_equation: Basic = eq(&diff(&big_u, x)?, &replaced(big_p, &[(u.clone(), big_u.clone())])?);
    for solution in dsolve(&first_equation, &big_u)? {
        let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
        if *lhs != big_u || rhs.has(&big_u) {
            continue;
        }
        let constants: Vec<Basic> = new_constants(rhs, e);
        if constants.len() != 1 {
            continue;
        }
        // (the constant renamed: the second solution has a C1 of its own)
        let c: Basic = dummy("K");
        let phi: Basic = replaced(rhs, &[(constants[0].clone(), c.clone())])?;
        let derivative: Basic = diff(&phi, &c)?;
        if derivative == Basic::zero() {
            continue;
        }
        let change: Basic = sub(&replaced(big_q, &[(u.clone(), phi.clone())])?, &diff(&phi, y)?)?;
        let mut rate: Basic = simplify(&crate::core::mul::div(&change, &derivative)?)?;
        if rate.has(x) {
            // (free of x though not so written, sqrt((C - a - x + x)/y)): its
            // value at a point where it is defined (the candidate is verified)
            match free_of(&rate, x)? {
                Some(found) => rate = found,
                None => continue,
            }
        }
        let cy: Basic = undefined("C_").apply(vec![y.clone()])?;
        // (the powers of products split as well, sqrt((C - a)/y) as
        // sqrt(C - a)*sqrt(1/y): not an identity everywhere, a way to a separable
        // equation; the candidate is verified)
        let mut rates: Vec<Basic> = vec![rate.clone()];
        let split: Basic = split_powers(&rate)?;
        if split != rate {
            rates.push(split);
        }
        for r in rates {
            let ode: Basic = eq(&diff(&cy, y)?, &replaced(&r, &[(c.clone(), cy.clone())])?);
            for c_solution in dsolve(&ode, &cy)? {
                for value in values_of(&c_solution, &cy)? {
                    let new: Vec<Basic> = new_constants(&value, e);
                    if new.len() != 1 {
                        continue;
                    }
                    let constant: Basic = replaced(&value, &[(new[0].clone(), b.clone())])?;
                    results.push(replaced(&phi, &[(c.clone(), constant)])?);
                }
            }
            if !results.is_empty() {
                break;
            }
        }
    }
    Ok(results)
}

/// The values of the unknown `f` by an explicit or an implicit solution.
fn values_of(solution: &Basic, f: &Basic) -> PolyResult<Vec<Basic>> {
    let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
    if lhs == f && !rhs.has(f) {
        return Ok(vec![rhs.clone()]);
    }
    let z: Basic = dummy("Z");
    let implicit: Basic = replaced(&sub(lhs, rhs)?, &[(f.clone(), z.clone())])?;
    if implicit.has(f) {
        return Ok(Vec::new());
    }
    let mut values: Vec<Basic> = solutions(&implicit, &z)?;
    values.retain(|v| !v.has(&z));
    Ok(values)
}

/// `u` with `du = p dx + q dy` (`_integrate_exact`).
fn integrate_exact(p_value: &Basic, q_value: &Basic, e: &Equation, b: &Basic) -> PolyResult<Option<Basic>> {
    let (x, y, u) = (&e.x, &e.y, &e.u);
    if p_value.has(u) || q_value.has(u) {
        return Ok(None);
    }
    if simplify(&sub(&diff(p_value, y)?, &diff(q_value, x)?)?)? != Basic::zero() {
        return Ok(None);
    }
    let Some(first) = antiderivative(p_value, x)? else {
        return Ok(None);
    };
    let rest: Basic = simplify(&sub(q_value, &diff(&first, y)?)?)?;
    let Some(second) = antiderivative(&rest, y)? else {
        return Ok(None);
    };
    Ok(Some(add(&[first, second, b.clone()])?))
}

/// An antiderivative of `e` in `x`, term by term for a sum of powers,
/// else the native one (`_antiderivative`).
fn antiderivative(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if let Some(native) = power_antiderivative(e, x)? {
        return Ok(Some(native));
    }
    crate::integrals::indefinite::closed_antiderivative(e, x, false, false, None)
}

/// `e` integrated term by term when it is a sum of terms `c*x**n`
/// (`_power_antiderivative`).
pub(crate) fn power_antiderivative(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !e.has(x) {
        return Ok(Some(mul(&[e.clone(), x.clone()])?));
    }
    let (constant, e) = crate::core::expr::as_independent(e, x, false)?;
    let expanded: Basic = expand(&e)?;
    let mut pieces: Vec<Basic> = Vec::new();
    for term in terms_of(&expanded) {
        let (c, dependent) = crate::core::expr::as_independent(&term, x, false)?;
        let mut n: Rat = Rat::from(0);
        for factor in factors_of(&dependent) {
            if factor == *x {
                n += Rat::from(1);
            } else if factor.is_pow() && factor.args()[0] == *x && factor.args()[1].as_rational().is_some() {
                n += factor.args()[1].as_rational().expect("a rational exponent").clone();
            } else if factor != Basic::one() {
                return Ok(None);
            }
        }
        if n == Rat::from(-1) {
            pieces.push(mul(&[c, crate::functions::elementary::exponential::log(x)?])?);
        } else {
            let m: Basic = Basic::from_rational(n + Rat::from(1));
            pieces.push(mul(&[c, pow(x, &m)?, pow(&m, &int(-1))?])?);
        }
    }
    Ok(Some(mul(&[constant, add(&pieces)?])?))
}

/// The solutions of `expression = 0` for `variable` (`_solutions`).
fn solutions(expression: &Basic, variable: &Basic) -> PolyResult<Vec<Basic>> {
    if let Some(native) =
        crate::timeout::attempt_within(timeout(), || polynomial_solutions(expression, variable))?.flatten()
    {
        return Ok(native);
    }
    // (the variable once, under one to one functions: its only real root, at
    // once; the native solve took a minute and a half on log(u)*sqrt(a**2 + 1) =
    // x + a*y + b)
    if let Some(single) = crate::solvers::pde_common::isolated_root(expression, variable, true)? {
        if !single.has(variable) {
            return Ok(vec![single]);
        }
    }
    Ok(crate::timeout::attempt_within(timeout(), || {
        crate::solvers::solvers::solve_equation_cases(expression, variable, false)
    })?
    .flatten()
    .unwrap_or_default())
}

/// The roots of the numerator which do not cancel the denominator, when
/// the numerator is a polynomial with all its roots found
/// (`_polynomial_solutions`).
fn polynomial_solutions(expression: &Basic, variable: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(expression, false, true)?)?;
    if !numerator.has(variable) {
        return Ok(None);
    }
    let polynomial = match crate::polys::polytools::Poly::new(&numerator, std::slice::from_ref(variable)) {
        Ok(p) => p,
        Err(PolyError::Polys(..)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let degree: i64 = polynomial.degree(0)?;
    if degree < 1 || polynomial.all_coeffs()?.iter().any(|c| c.has(variable)) {
        return Ok(None);
    }
    let found = crate::polys::polyroots::roots(&numerator, std::slice::from_ref(variable), true, true, None)?;
    if found.values().sum::<usize>() as i64 != degree {
        return Ok(None);
    }
    let count: usize = found.len();
    let mut values: Vec<Basic> = Vec::new();
    for (root, _) in found.iter() {
        if denominator.has(variable)
            && simplify(&replaced(&denominator, &[(variable.clone(), root.clone())])?)? == Basic::zero()
        {
            continue;
        }
        // as SymPy's solve: more than two roots are not simplified
        let value: Basic = if count <= 2 { simplify(root)? } else { root.clone() };
        if !values.contains(&value) {
            values.push(value);
        }
    }
    values.sort_by_key(crate::core::sorting::sort_key);
    Ok(Some(values))
}

fn is_clairaut(f: &Basic, e: &Equation) -> PolyResult<bool> {
    let (x, y, u, p, q) = (&e.x, &e.y, &e.u, &e.p, &e.q);
    let linear: Basic = expand(f)?;
    let coefficient: Basic = diff(&linear, u)?;
    let free = coefficient.free_symbols();
    if [x, y, u, p, q].iter().any(|s| free.contains(*s)) {
        return Ok(false);
    }
    if simplify(&add(&[diff(&linear, x)?, mul(&[coefficient.clone(), p.clone()])?])?)? != Basic::zero() {
        return Ok(false);
    }
    if simplify(&add(&[diff(&linear, y)?, mul(&[coefficient.clone(), q.clone()])?])?)? != Basic::zero() {
        return Ok(false);
    }
    Ok(coefficient != Basic::zero())
}

/// `f(a, b)` with `F = c*(u - p x - q y - f(p, q))` (`_clairaut_term`).
fn clairaut_term(f: &Basic, e: &Equation, a: &Basic, b: &Basic) -> R {
    let (x, y, u, p, q) = (&e.x, &e.y, &e.u, &e.p, &e.q);
    let c: Basic = diff(&expand(f)?, u)?;
    let rest: Basic = expand(&add(&[
        div(f, &c)?,
        crate::core::mul::neg(u)?,
        mul(&[p.clone(), x.clone()])?,
        mul(&[q.clone(), y.clone()])?,
    ])?)?;
    crate::core::mul::neg(&replaced(&rest, &[(p.clone(), a.clone()), (q.clone(), b.clone())])?)
}

/// `(A(x, p), B(y, q))` with `F = A - B` (`_separable`).
fn separable(f: &Basic, e: &Equation) -> PolyResult<Option<(Basic, Basic)>> {
    let (x, y, u, p, q) = (&e.x, &e.y, &e.u, &e.p, &e.q);
    if f.has(u) {
        return Ok(None);
    }
    let mut a_terms: Vec<Basic> = Vec::new();
    let mut b_terms: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(f)?) {
        if !has_any(&term, &[y, q]) {
            a_terms.push(term);
        } else if !has_any(&term, &[x, p]) {
            b_terms.push(crate::core::mul::neg(&term)?);
        } else {
            return Ok(None);
        }
    }
    if a_terms.is_empty() || b_terms.is_empty() {
        return Ok(None);
    }
    Ok(Some((add(&a_terms)?, add(&b_terms)?)))
}

/// A complete integral `Eq(f, phi(x, y, a, b))`; a constant whose name occurs
/// in the equation gets another one (`complete_integral`).
///
/// A complete integral which needs Lambert's function is written with its principal
/// branch, the constant factor of its argument taken as `b` (`p**2 + x*q = u`; the
/// branch `-1` gives another complete integral, not returned: docs/conventions.md,
/// "Complete integrals with Lambert's function").
pub fn complete_integral(
    equation: &Basic,
    f: &Basic,
    constants: Option<(&Basic, &Basic)>,
) -> PolyResult<Option<Basic>> {
    let e: Equation = as_symbols(equation, f)?;
    let default_a: Basic = crate::core::symbol::Symbol::new("a", &[]).0;
    let default_b: Basic = crate::core::symbol::Symbol::new("b", &[]).0;
    let (a, b) = constants.unwrap_or((&default_a, &default_b));
    // (a symbol of the equation is no constant of the solution: a*u_x + u_y
    // = 0 has a parameter a)
    let mut taken = names_in(&[equation.clone(), f.clone()]);
    let free = |c: &Basic, taken: &std::collections::BTreeSet<String>| -> Basic {
        if taken.contains(name_of(c)) {
            crate::core::symbol::Symbol::new(&free_name(name_of(c), taken), &[]).0
        } else {
            c.clone()
        }
    };
    let first: Basic = free(a, &taken);
    taken.insert(name_of(&first).to_string());
    let second: Basic = free(b, &taken);
    let Some(solution) = first_integral(&e, &first, &second)? else {
        return Ok(None);
    };
    // common factors taken out (Charpit's method gives (a**2 + 1)*(a*y + b + x)**2/(-2*a**2 - 2)**2 for
    // p**2 + q**2 = u, which is (a*y + b + x)**2/(4*(a**2 + 1))); the value is the same
    let factored: Basic = crate::core::exprtools::factor_terms(&solution, false, false, false, true)?;
    Ok(Some(eq(f, &factored)))
}
