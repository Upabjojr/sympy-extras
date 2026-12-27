//! Port of `sympy_extras/integrals/meijer_products.py`: antiderivatives of
//! sums and products of G-functions.
//!
//! [`crate::integrals::meijerint::meijerint_indefinite`] integrates one term
//! `C*x**s*G(a*x**b)` (a G-function times a power) by the indefinite integral
//! of a G-function [R] (section 5). Two kinds of integrands are not of that
//! form:
//!
//! * a polynomial times G-functions, `(x**2 + 1)*besselj(0, x)`, and a sum:
//!   multiplied out ([`expanded_terms`]), the terms are each of that form
//!   (products of sines and cosines first written as sums, as `sin(2*x)/(2*x)`
//!   for `sin(x)*cos(x)/x`);
//! * a product of two G-functions, `x*exp(-x**2)*erf(x)`: its antiderivative is
//!   the integral of `G_1(t)*G_2(t)` times the G-function `H(1 - t/x)` of `t/x`
//!   over `(0, oo)`, a product of three G-functions, which has no closed form in
//!   general (it is a G-function of two variables). [`integrate_by_parts`] takes
//!   the products with a factor `h` whose derivative is a G-function times a
//!   power, a function defined as the integral of one (`erf`, `erfc`, `erfi`,
//!   `Si`, `Ci`, `Shi`, `Chi`, `Ei`, `li`, `expint(1, u)`, the incomplete gamma
//!   functions, the Fresnel integrals, `log`, the inverse trigonometric and
//!   hyperbolic functions) or a power of one:
//!
//!   ```text
//!   int g h dx = G h - int G h' dx,    G = int g dx,
//!   ```
//!
//!   where `G*h'` is again a product, often one G-function
//!   (`exp(-x**2)*exp(-x**2) = exp(-2*x**2)`), or the integrand `f` times a
//!   constant `lambda` plus such terms: then `(1 + lambda)*int(f) = G*h -
//!   int(rest)` (`exp(-x**2)*erf(x)` gives `sqrt(pi)*erf(x)**2/4`, `lambda =
//!   1`). The method is applied again to `G*h'`, a bounded number of times
//!   (`erf(x)**2` needs two).
//!
//! Each antiderivative found this way is an identity of differentials once `G`
//! and the integral of `G*h'` are antiderivatives, which the caller checks; its
//! condition is the conjunction of theirs.
//!
//! References
//! ==========
//!
//! - [R] K. B. Roach, *Meijer G function representations*, in ISSAC '97, pp.
//!   205-211, ACM, 1997.

use super::expression::ex;
use super::meijer_branches::tidy;
use super::meijerint::*;
use crate::core::basic::{Basic, Function};
use crate::core::expr::as_independent;
use crate::error::PolyResult;
use crate::functions::elementary::piecewise::has_piecewise;

type R = PolyResult<Basic>;

/// The functions whose derivative is a G-function times a power (of the
/// derivative of their argument) (`_INTEGRALS`).
const INTEGRALS: [Function; 23] = [
    Function::Erf,
    Function::Erfc,
    Function::Erfi,
    Function::FresnelS,
    Function::FresnelC,
    Function::Si,
    Function::Ci,
    Function::Shi,
    Function::Chi,
    Function::Ei,
    Function::LogIntegral,
    Function::Expint,
    Function::LowerGamma,
    Function::UpperGamma,
    Function::Log,
    Function::Atan,
    Function::Acot,
    Function::Asin,
    Function::Acos,
    Function::Asinh,
    Function::Acosh,
    Function::Atanh,
    Function::Acoth,
];

/// `expand(e, deep=False, power_base=False, power_exp=False, log=False)`.
fn multiplied_out(e: &Basic) -> R {
    crate::core::function::expand(e, false, true, true)
}

fn is_positive_integer(e: &Basic) -> bool {
    is_integer_node(e) && yes(e, crate::core::assumptions::Predicate::positive)
}

/// The terms of `f` multiplied out (the products and the positive integer
/// powers of sums, the products of sines and cosines written as sums), when
/// there are two or more; `None` otherwise (`expanded_terms`).
pub fn expanded_terms(f: &Basic, _x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let circular = |e: &Basic| is_fn(e, &[Function::Sin, Function::Cos]);
    let mut e: Basic = f.clone();
    let count: usize = mul_args(&e)
        .iter()
        .filter(|factor| circular(factor) || (factor.is_pow() && circular(&factor.args()[0])))
        .count();
    if count > 1 {
        e = crate::simplify::fu::sincos_to_sum(&e)?;
    }
    let mut terms: Vec<Basic> = Vec::new();
    for term in add_args(&e) {
        let mut factors: Vec<Basic> = Vec::new();
        for factor in mul_args(&term) {
            if factor.is_pow() && factor.args()[0].is_add() && is_positive_integer(&factor.args()[1]) {
                factors.push(multiplied_out(&factor)?);
            } else {
                factors.push(factor);
            }
        }
        let product: Basic = multiplied_out(&mul_n(&factors)?)?;
        terms.extend(add_args(&product).into_iter().filter(|t| *t != zero()));
    }
    let e: Basic = add_n(&terms)?;
    if terms.len() < 2 && e == *f {
        return Ok(None);
    }
    // (sorted with reverse=True: equal terms keep their order)
    terms.sort_by_cached_key(|t| std::cmp::Reverse(sort_key(t)));
    Ok(Some(terms))
}

/// The antiderivative `c*x**(a + 1)/(a + 1)` of a monomial `g = c*x**a`
/// (`c*log(x)` for `a = -1`), with `a` free of `x`; for a symbolic `a` the
/// generic form, undefined at `a = -1` (the callers give that value its case);
/// `None` when `g` is not a monomial (`power_antiderivative`).
pub fn power_antiderivative(g: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (c, rest) = as_independent(g, x, false)?;
    if rest == one() {
        return m2(&c, x).map(Some);
    }
    let a: Basic = if rest == *x {
        one()
    } else if rest.is_pow() && rest.args()[0] == *x && !rest.args()[1].has(x) {
        rest.args()[1].clone()
    } else {
        return Ok(None);
    };
    if a == int(-1) {
        return m2(&c, &log(x)?).map(Some);
    }
    let next: Basic = a2(&a, &one())?;
    (ex(c) * p2(x, &next) / &next).get().map(Some)
}

/// The factors `h` of `f` to be differentiated: a function of [`INTEGRALS`] of
/// an argument with `x` (its other arguments free of `x`, the order of `expint`
/// an integer), or a positive integer power of one (`_parts`).
fn parts(f: &Basic, x: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for factor in mul_args(f) {
        let (base, exponent) = if factor.is_pow() {
            (factor.args()[0].clone(), factor.args()[1].clone())
        } else {
            (factor.clone(), one())
        };
        if !(is_positive_integer(&exponent) && is_fn(&base, &INTEGRALS)) {
            continue;
        }
        let Some((last, others)) = base.args().split_last() else {
            continue;
        };
        if !last.has(x) || others.iter().any(|a| a.has(x)) {
            continue;
        }
        if is_fn(&base, &[Function::Expint]) && !is_integer_node(&base.args()[0]) {
            continue;
        }
        if !found.contains(&factor) {
            found.push(factor);
        }
    }
    sorted(found)
}

/// An antiderivative of the product `f` by parts, `G*h - int(G*h')` for a
/// factor `h` of [`INTEGRALS`] (see the module documentation), `G` the
/// antiderivative of the rest of `f` and the integral of `G*h'` by `integrate`,
/// with the conjunction of their conditions; `None` when no factor gives one
/// (`integrate_by_parts`).
pub fn integrate_by_parts(
    f: &Basic,
    x: &Basic,
    integrate: &dyn Fn(&Basic) -> PolyResult<Option<ConditionalExpr>>,
) -> PolyResult<Option<ConditionalExpr>> {
    for h in parts(f, x) {
        let g: Basic = powsimp(&d2(f, &h)?)?;
        let found: Option<ConditionalExpr> = match power_antiderivative(&g, x)? {
            Some(value) => Some((value, true_())),
            None => integrate(&g)?,
        };
        let Some((big_g, mut condition)) = found.filter(|r| !has_piecewise(&r.0)) else {
            continue;
        };
        let slope: Basic = crate::core::function::derivative(&h, x)?;
        let remainder: Basic = multiplied_out(&powsimp(&m2(&big_g, &slope)?)?)?;
        // the terms which are the integrand times a constant
        let mut proportional: Basic = zero();
        let mut rest: Vec<Basic> = Vec::new();
        for term in add_args(&remainder) {
            let ratio: Basic = powsimp(&d2(&term, f)?)?;
            if ratio.has(x) {
                rest.push(term);
            } else {
                proportional = a2(&proportional, &ratio)?;
            }
        }
        if proportional == int(-1) {
            continue;
        }
        let mut integral: Basic = zero();
        if !rest.is_empty() {
            let Some((value, more)) = integrate(&add_n(&rest)?)?.filter(|r| !has_piecewise(&r.0)) else {
                continue;
            };
            integral = value;
            condition = and_(&[condition, more]);
        }
        let value: Basic = ((ex(&big_g) * &h - integral) / a2(&one(), &proportional)).get()?;
        return Ok(Some((tidy(&multiplied_out(&value)?, x)?, condition)));
    }
    Ok(None)
}
