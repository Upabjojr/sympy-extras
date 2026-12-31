//! Port of `sympy_extras/integrals/segments.py`: definite integrals whose
//! ends are plain (complex) parameters, the integral along the straight
//! segment from `a` to `b`.
//!
//! An end `b` which is not known to be real makes `Integral(f, (x, a, b))`
//! the integral along the segment `[a, b]` of the complex plane (for a real
//! `b` it is the usual one). Its value is `F(b) - F(a)` for an antiderivative
//! `F` analytic on a neighbourhood of the segment, which holds only where the
//! segment avoids the singular points of the integrand and the cuts of `F`:
//! the methods of [`super::definite`] read the range as real, and an
//! antiderivative of the real line (`log(Abs(x))` for `1/x`) gave
//! `log(Abs(b))` for every `b`, wrong for every non-real `b` and for a
//! negative one, where the segment passes through the pole.
//!
//! Two rules:
//!
//! 1. **Rational integrands**, by partial fractions over the roots of the
//!    denominator: with the ratio `z_k = (b - r_k)/(a - r_k)`,
//!    `Integral(1/(x - r), (x, a, b)) = log(z)` and `Integral(1/(x - r)**m,
//!    (x, a, b)) = ((b - r)**(1 - m) - (a - r)**(1 - m))/(1 - m)`, the
//!    principal logarithm being right exactly when `z` is not in `(-oo, 0]`:
//!    `(x - r)/(a - r)` runs along the segment from `1` to `z`, which meets
//!    the cut `(-oo, 0]` exactly when `z` lies on it, and the pole `r` is on
//!    the closed segment exactly then too. The condition is that no `z_k` is
//!    in `(-oo, 0]`, written `(re(z) > 0) | Ne(im(z), 0)`.
//! 2. **The values of the other methods** for such ends are kept under the
//!    condition that the segment avoids every singular point of the integrand
//!    (the zeros of the bases of negative and fractional powers, of the
//!    arguments of logarithms, the branch points of the inverse trigonometric
//!    and hyperbolic functions), after checking them by quadrature along the
//!    segment at complex values of the ends; a value with a form of the real
//!    line in the parameters of the ends (`Abs`, `arg`, `re`, `im`, `sign`,
//!    `Heaviside`, `floor`) or an integrand whose singular points are not
//!    found is refused.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::evalf::{numeric_value, parts, Complex, Real};
use crate::core::logic::{and_, or_};
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::{decide, ConditionalValue};
use crate::integrals::plainparameters::{
    add2, by_name, diff, div, expand, factorial, failed, has_any, has_head, is_real, mul2, neg, neg_oo, oo,
    positive_real_parts, pow, sub, subs, yes, OptCV, R,
};
use crate::integrals::quadrature::{modulus, quad, Point, Value};
use crate::numbers::{Int, Rat};
use crate::polys::polyroots::RootsResult;
use crate::polys::polytools::{cancel, Poly};

/// The forms of the real line, wrong for a complex end (`_REAL_FORMS`).
const REAL_FORMS: [Function; 8] = [
    Function::Abs,
    Function::Arg,
    Function::Re,
    Function::Im,
    Function::Sign,
    Function::Heaviside,
    Function::Floor,
    Function::Ceiling,
];
/// The largest degree of a polynomial whose roots are looked for
/// (`_MAX_DEGREE`).
const MAX_DEGREE: i64 = 6;
/// The sample values of a plain end for the quadratures along the segment
/// (`_SAMPLES`).
const SAMPLES: [(f64, f64); 4] = [(0.6, 0.8), (-0.9, -0.7), (1.3, -0.4), (-0.4, 1.2)];
/// The precision of the values (`_PREC`), and mpmath's own of the
/// quadratures.
const PREC: usize = 60;
const QUADRATURE_PREC: usize = 53;

fn infinite(end: &Basic) -> bool {
    *end == oo() || *end == neg_oo() || matches!(end.head(), Head::ComplexInfinity)
}

fn is_false(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanFalse)
}

/// The roots of a polynomial in `x` of a degree of at most `MAX_DEGREE`,
/// all of them with their multiplicities, or `None`.
fn all_roots(p: &Poly, x: &Basic) -> PolyResult<Option<RootsResult>> {
    let degree: i64 = p.degree(0)?;
    if degree > MAX_DEGREE {
        return Ok(None);
    }
    roots_of(p, degree, x)
}

fn roots_of(p: &Poly, degree: i64, x: &Basic) -> PolyResult<Option<RootsResult>> {
    let found: PolyResult<RootsResult> = p
        .as_expr()
        .and_then(|e| crate::polys::polyroots::roots(&e, std::slice::from_ref(x), true, true, None));
    Ok(failed(found)?.filter(|found| found.values().sum::<usize>() as i64 == degree))
}

/// The symbols of the ends which are not known to be real, sorted by name
/// (`end_parameters`).
pub fn end_parameters(x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut symbols: BTreeSet<Basic> = a.free_symbols();
    symbols.extend(b.free_symbols());
    symbols.remove(x);
    let mut found: Vec<Basic> = Vec::new();
    for p in by_name(symbols) {
        if !is_real(&p, assumptions)? && !fixed_real(&p, assumptions)? {
            found.push(p);
        }
    }
    Ok(found)
}

/// Whether an equation of the assumptions in `p` alone has only real roots
/// (`Eq(b**2 - 3, 0)`: the isolated values of the cases) (`_fixed_real`).
fn fixed_real(p: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    for item in assumptions {
        let free: BTreeSet<Basic> = item.free_symbols();
        if !matches!(item.head(), Head::Relational(RelOp::Eq)) || free.len() != 1 || !free.contains(p) {
            continue;
        }
        let polynomial: PolyResult<(Poly, i64)> = sub(&item.args()[0], &item.args()[1])
            .and_then(|e| Poly::new(&expand(&e)?, std::slice::from_ref(p)))
            .and_then(|q| {
                let degree: i64 = q.degree(0)?;
                Ok((q, degree))
            });
        let Some((polynomial, degree)) = failed(polynomial)? else {
            continue;
        };
        if let Some(found) = roots_of(&polynomial, degree, p)? {
            if !found.is_empty() && found.keys().all(|r| yes(r, Predicate::extended_real)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The condition that the point `s` is not on the closed segment from `a` to
/// `b`: `(b - s)/(a - s)` (or `(a - s)/(b - s)`, the one whose reduced
/// denominator is free of the `plain` parameters: `I*p` and the segment from
/// `0` to `p` give the number `1 + I`) is not in `(-oo, 0]`; `None` when
/// neither is free of them or `s` is an end (`not_on_segment`).
pub fn not_on_segment(s: &Basic, a: &Basic, b: &Basic, plain: &[Basic]) -> PolyResult<Option<Basic>> {
    let zero: Basic = Basic::zero();
    for (near, far) in [(a, b), (b, a)] {
        let distance: Basic = sub(near, s)?;
        if expand(&distance)? == zero {
            continue;
        }
        let ratio: R = sub(far, s)
            .and_then(|e| div(&e, &distance))
            .and_then(|e| cancel(&e, &[]));
        let Some(ratio) = failed(ratio)? else {
            continue;
        };
        if has_any(&crate::core::expr::as_numer_denom(&ratio)?.1, plain) {
            continue;
        }
        let z: Basic = expand(&ratio)?;
        let mut imaginary: Basic = expand(&crate::functions::elementary::complexes::im(&z)?)?;
        if crate::core::printing::could_extract_minus_sign(&imaginary) {
            imaginary = expand(&neg(&imaginary)?)?;
        }
        return Ok(Some(or_(&[
            crate::core::relational::ne(&imaginary, &zero)?,
            positive_real_parts(std::slice::from_ref(&z), &[])?,
        ])));
    }
    Ok(None)
}

/// The zeros in `x` of a polynomial, all of them, or `None` (`_zeros`).
fn zeros(target: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(p) = failed(Poly::new(target, std::slice::from_ref(x)))? else {
        return Ok(None);
    };
    if p.degree(0)? <= 0 {
        return Ok(Some(Vec::new()));
    }
    Ok(all_roots(&p, x)?.map(|found| found.keys().cloned().collect()))
}

/// The expressions whose zeros are the singular points of `e`, or `None` for
/// a node with unknown singular points (`_targets`).
fn targets(e: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if !e.has(x) || e == x {
        return Ok(Some(Vec::new()));
    }
    if e.is_add() || e.is_mul() {
        let mut found: Vec<Basic> = Vec::new();
        for arg in e.args() {
            let Some(inner) = targets(arg, x)? else {
                return Ok(None);
            };
            found.extend(inner);
        }
        return Ok(Some(found));
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if exponent.has(x) {
            if base.has(x) {
                return Ok(None);
            }
            return targets(exponent, x);
        }
        let Some(mut inner) = targets(base, x)? else {
            return Ok(None);
        };
        let polynomial: bool = exponent.is_integer_value()
            && exponent
                .as_rational()
                .is_some_and(|r| !crate::numbers::rat_is_negative(r));
        if !polynomial {
            inner.push(base.clone());
        }
        return Ok(Some(inner));
    }
    if e.args().is_empty() {
        return Ok(None);
    }
    let function: Option<Function> = match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    };
    if let Some(f @ (Function::BesselJ | Function::BesselI | Function::BesselY | Function::BesselK)) = function {
        if !e.args()[0].has(x) {
            // entire for an integer order of J and I, a branch point at 0 otherwise
            let argument: &Basic = &e.args()[1];
            let Some(mut inner) = targets(argument, x)? else {
                return Ok(None);
            };
            if !(matches!(f, Function::BesselJ | Function::BesselI) && e.args()[0].is_integer_value()) {
                inner.push(argument.clone());
            }
            return Ok(Some(inner));
        }
    }
    let argument: &Basic = &e.args()[0];
    if !crate::core::expr::is_expr(argument) {
        return Err(PolyError::Type(format!("an expression is expected, got {}", argument)));
    }
    if e.args().len() != 1 {
        return Ok(None);
    }
    let Some(mut inner) = targets(argument, x)? else {
        return Ok(None);
    };
    let i: Basic = Basic::imaginary_unit();
    let one: Basic = Basic::one();
    match function {
        // the functions with no singular point (of an argument without one) (`_ENTIRE`)
        Some(
            Function::Exp
            | Function::Sin
            | Function::Cos
            | Function::Sinh
            | Function::Cosh
            | Function::Erf
            | Function::Erfc
            | Function::Erfi
            | Function::Si
            | Function::Shi
            | Function::FresnelS
            | Function::FresnelC,
        ) => {}
        Some(Function::Log | Function::Ci | Function::Chi | Function::Ei) => inner.push(argument.clone()),
        Some(f @ (Function::Atan | Function::Acot | Function::Asinh)) => {
            inner.extend([sub(argument, &i)?, add2(argument, &i)?]);
            if f == Function::Acot {
                inner.push(argument.clone());
            }
        }
        Some(f @ (Function::Asin | Function::Acos | Function::Atanh | Function::Acoth | Function::Acosh)) => {
            inner.extend([sub(argument, &one)?, add2(argument, &one)?]);
            if f == Function::Acoth {
                inner.push(argument.clone());
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(inner))
}

/// The singular points of `f` in `x` in the complex plane: the zeros of the
/// bases of negative and fractional powers and of the arguments of
/// logarithms, the branch points of the inverse trigonometric and hyperbolic
/// functions; `None` when a function with other singular points occurs or the
/// zeros of a polynomial are not found (`singular_points`).
pub fn singular_points(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(found) = targets(f, x)? else {
        return Ok(None);
    };
    let mut points: Vec<Basic> = Vec::new();
    for target in &found {
        let Some(zeros) = zeros(target, x)? else {
            return Ok(None);
        };
        for z in zeros {
            if !contains(&points, &z)? {
                points.push(z);
            }
        }
    }
    Ok(Some(points))
}

/// Whether `z` is one of the points, by the expanded differences.
fn contains(points: &[Basic], z: &Basic) -> PolyResult<bool> {
    for p in points {
        if expand(&sub(z, p)?)? == Basic::zero() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `(b**k - a**k)/k`.
fn power_difference(a: &Basic, b: &Basic, k: i64) -> R {
    let k: Basic = Basic::int(k);
    div(&sub(&pow(b, &k)?, &pow(a, &k)?)?, &k)
}

/// `Integral(f, (x, a, b))` along the segment from `a` to `b` for a rational
/// `f` whose denominator has explicit roots and finite ends of which one at
/// least is not known to be real: rule 1 of the module, by partial fractions,
/// under the condition that the segment avoids the poles; `None` otherwise
/// (`segment_rational_integral`).
pub fn segment_rational_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if [a, b].iter().any(|end| infinite(end) || end.has(x)) {
        return Ok(None);
    }
    let plain: Vec<Basic> = end_parameters(x, a, b, assumptions)?;
    if plain.is_empty()
        || polynomial_like(f, std::slice::from_ref(x), PolynomialKind::Rational) != Some(true)
        || has_any(f, &plain)
    {
        return Ok(None);
    }
    let divided = || -> PolyResult<(Basic, Poly, Poly, Poly)> {
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&cancel(f, &[])?)?;
        let n: Poly = Poly::new(&numerator, std::slice::from_ref(x))?;
        let d: Poly = Poly::new(&denominator, std::slice::from_ref(x))?;
        let (quotient, remainder) = n.div(&d)?;
        Ok((denominator, d, quotient, remainder))
    };
    let Some((denominator, d, quotient, remainder)) = failed(divided())? else {
        return Ok(None);
    };
    let Some(found) = all_roots(&d, x)? else {
        return Ok(None);
    };
    // the polynomial part
    let mut total: Basic = Basic::zero();
    for (monomial, c) in quotient.terms()? {
        let k: i64 = i64::from(monomial.first().copied().unwrap_or(0));
        total = add2(&total, &mul2(&c, &power_difference(a, b, k + 1)?)?)?;
    }
    let proper: Basic = div(&remainder.as_expr()?, &denominator)?;
    let mut conditions: Vec<Basic> = Vec::new();
    for (r, multiplicity) in found.iter() {
        let Some(condition) = not_on_segment(r, a, b, &plain)? else {
            return Ok(None);
        };
        conditions.push(condition);
        let multiplicity: i64 = *multiplicity as i64;
        let regular: R = sub(x, r)
            .and_then(|e| pow(&e, &Basic::int(multiplicity)))
            .and_then(|e| mul2(&proper, &e))
            .and_then(|e| cancel(&e, &[]));
        let Some(mut derivative) = failed(regular)? else {
            return Ok(None);
        };
        for j in 0..multiplicity {
            // the coefficient of (x - r)**(j - multiplicity)
            let m: i64 = multiplicity - j;
            let c: Basic = cancel(&div(&subs(&derivative, x, r)?, &factorial(j)?)?, &[])?;
            if has_head(&c, &|h| matches!(h, Head::NaN | Head::ComplexInfinity)) {
                return Ok(None);
            }
            if c != Basic::zero() {
                let (start, end) = (sub(a, r)?, sub(b, r)?);
                let part: Basic = if m == 1 {
                    crate::functions::elementary::exponential::log(&div(&end, &start)?)?
                } else {
                    power_difference(&start, &end, 1 - m)?
                };
                total = add2(&total, &mul2(&c, &part)?)?;
            }
            derivative = diff(&derivative, x)?;
        }
    }
    Ok(decide(&and_(&conditions), assumptions)?
        .filter(|condition| !is_false(condition))
        .map(|condition| ConditionalValue::new(total, condition)))
}

/// Whether `e` has a form of the real line in the `plain` parameters
/// (`_real_forms`).
fn real_forms(e: &Basic, plain: &[Basic]) -> bool {
    e.preorder()
        .iter()
        .any(|node| matches!(node.head(), Head::Function(f) if REAL_FORMS.contains(f)) && has_any(node, plain))
}

/// A complex float as an exact number (`_exact`); `None` for one which is
/// not finite.
fn exact(re: f64, im: f64) -> PolyResult<Option<Basic>> {
    let bound: Int = Int::from(10u64.pow(15));
    let rational = |v: f64| -> Option<Basic> {
        let value: Rat = Rat::try_from(v).ok()?;
        Some(Basic::from_rational(crate::simplify::nsimplify::limit_denominator(
            &value, &bound,
        )))
    };
    let (Some(re), Some(im)) = (rational(re), rational(im)) else {
        return Ok(None);
    };
    Ok(Some(add2(&re, &mul2(&Basic::imaginary_unit(), &im)?)?))
}

/// `u * v` of two complex numbers as pairs.
fn product(u: &Value, v: &Value) -> Value {
    (&u.0 * &v.0 - &u.1 * &v.1, &u.0 * &v.1 + &u.1 * &v.0)
}

/// The integral of a numerical `f` along the segment, or `None`
/// (`_segment_quadrature`).
fn segment_quadrature(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Value>> {
    let (Some(start), Some(end)) = (numeric_value(a, PREC), numeric_value(b, PREC)) else {
        return Ok(None);
    };
    let start: Value = parts(&start);
    let end: Value = parts(&end);
    let width: Value = (&end.0 - &start.0, &end.1 - &start.1);
    let mut failure: Option<PolyError> = None;
    let mut g = |t: &Real| -> Option<Value> {
        let re: f64 = (&start.0 + t * &width.0).to_f64().value();
        let im: f64 = (&start.1 + t * &width.1).to_f64().value();
        let value = || -> PolyResult<Option<Complex>> {
            crate::timeout::check()?;
            let Some(point) = exact(re, im)? else {
                return Ok(None);
            };
            Ok(numeric_value(&subs(f, x, &point)?, PREC))
        };
        match value() {
            Ok(found) => Some(product(&parts(&found?), &width)),
            Err(PolyError::Value(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_)) => None,
            Err(e) => {
                failure = Some(e);
                None
            }
        }
    };
    let unit = |n: u8| Point::Finite(Real::from(n).with_precision(QUADRATURE_PREC).value());
    let found: Option<(Value, Real)> = quad(&mut g, &[unit(0), unit(1)], QUADRATURE_PREC);
    match failure {
        Some(e) => Err(e),
        None => Ok(found.map(|(value, _)| value)),
    }
}

/// A value of the other methods for ends not known to be real (rule 2 of the
/// module): `found` under the condition that the segment avoids the singular
/// points of `f`, when no value has a form of the real line in the parameters
/// of the ends and the values agree with quadratures along the segment at
/// complex values of the ends; `None` otherwise. `found` itself for real ends
/// or infinite ones (`checked_on_segment`).
pub fn checked_on_segment(
    found: Option<ConditionalValue>,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> OptCV {
    let Some(found) = found else {
        return Ok(None);
    };
    if infinite(a) || infinite(b) {
        return Ok(Some(found));
    }
    let plain: Vec<Basic> = end_parameters(x, a, b, assumptions)?;
    if plain.is_empty() {
        return Ok(Some(found));
    }
    let cases: Option<Vec<(Basic, Basic)>> = found.cases();
    let one_value: bool = cases.is_none();
    let pairs: Vec<(Basic, Basic)> = cases.unwrap_or_else(|| vec![(found.value.clone(), found.condition.clone())]);
    let mut segment_condition: Option<Basic> = None;
    let mut kept: Vec<(Basic, Basic)> = Vec::new();
    let mut changed: bool = false;
    for (value, condition) in pairs {
        let mut facts: Vec<Basic> = vec![condition.clone()];
        facts.extend(assumptions.iter().cloned());
        if all_real(&plain, &facts)? {
            // a case of real ends (1/x over (p, q) for p, q > 0): the range is real, as the methods read it
            kept.push((value, condition));
            continue;
        }
        changed = true;
        if real_forms(&value, &plain) {
            continue;
        }
        let avoided: Basic = match &segment_condition {
            Some(known) => known.clone(),
            None => {
                let Some(new) = avoids_singular_points(f, x, a, b, &plain)? else {
                    return Ok(None);
                };
                segment_condition = Some(new.clone());
                new
            }
        };
        match decide(&and_(&[condition, avoided]), assumptions)? {
            Some(restricted) if !is_false(&restricted) => kept.push((value, restricted)),
            _ => {}
        }
    }
    if !changed {
        return Ok(Some(found));
    }
    if kept.is_empty() {
        return Ok(None);
    }
    let result: ConditionalValue = if kept.len() == 1 && one_value {
        let (value, condition) = kept.remove(0);
        ConditionalValue::new(value, condition)
    } else {
        use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
        let conditions: Vec<Basic> = kept.iter().map(|(_, c)| c.clone()).collect();
        ConditionalValue::new(
            piecewise_node(kept.iter().map(|(v, c)| expr_cond_pair(v, c)).collect()),
            or_(&conditions),
        )
    };
    if let [p] = plain.as_slice() {
        if f.free_symbols().iter().all(|s| s == x) && !agrees_on_segment(&result, f, x, a, b, p)? {
            return Ok(None);
        }
    }
    Ok(Some(result))
}

/// Whether the `assumptions` make every symbol real (its flags do not).
fn all_real(symbols: &[Basic], assumptions: &[Basic]) -> PolyResult<bool> {
    for p in symbols {
        if !is_real(p, assumptions)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The condition that the segment avoids the singular points of `f` not at
/// its ends, or `None` when they are not found (`_avoids_singular_points`).
fn avoids_singular_points(f: &Basic, x: &Basic, a: &Basic, b: &Basic, plain: &[Basic]) -> PolyResult<Option<Basic>> {
    let Some(points) = singular_points(f, x)? else {
        return Ok(None);
    };
    let mut conditions: Vec<Basic> = Vec::new();
    for s in points {
        if contains(&[a.clone(), b.clone()], &s)? {
            // (a singular point at an end: its integrability was decided by the methods)
            continue;
        }
        let Some(condition) = not_on_segment(&s, a, b, plain)? else {
            return Ok(None);
        };
        conditions.push(condition);
    }
    Ok(Some(and_(&conditions)))
}

/// Whether the value agrees with the quadrature along the segment at the
/// complex samples of `p` where its condition holds (the cuts of an
/// antiderivative which the segment crosses) (`_agrees_on_segment`).
fn agrees_on_segment(
    found: &ConditionalValue,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    p: &Basic,
) -> PolyResult<bool> {
    let nan: Basic = Basic::atom(Head::NaN);
    for (re, im) in SAMPLES {
        let Some(value) = exact(re, im)? else {
            continue;
        };
        let holds: Basic = subs(&found.condition, p, &value)?;
        if !matches!(holds.head(), Head::BooleanTrue) {
            continue;
        }
        let number: Option<Complex> = numeric_value(&subs(&found.as_piecewise(&nan)?, p, &value)?, PREC);
        let expected: Option<Value> = segment_quadrature(f, x, &subs(a, p, &value)?, &subs(b, p, &value)?)?;
        let (Some(number), Some(expected)) = (number, expected) else {
            continue;
        };
        let number: Value = parts(&number);
        let error: Real = modulus(&(&number.0 - &expected.0, &number.1 - &expected.1));
        let size: f64 = modulus(&expected).to_f64().value().max(1.0);
        if error.to_f64().value() > 1e-8 * size {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn a_logarithm_at_a_plain_end() {
        let (x, b) = (symbol("x"), symbol("b"));
        let f: Basic = div(&Basic::one(), &x).unwrap();
        let found = segment_rational_integral(&f, &x, &Basic::one(), &b, &[])
            .unwrap()
            .unwrap();
        assert_eq!(found.repr(), "ConditionalValue(log(b), (re(b) > 0) | Ne(im(b), 0))");
        // the antiderivative of the real line is refused, that of the plane is kept
        let real_line: Basic = {
            let modulus = crate::functions::apply_function(Function::Abs, std::slice::from_ref(&b)).unwrap();
            crate::functions::elementary::exponential::log(&modulus).unwrap()
        };
        let given = ConditionalValue::new(real_line, crate::core::logic::true_());
        assert!(checked_on_segment(Some(given), &f, &x, &Basic::one(), &b, &[])
            .unwrap()
            .is_none());
        assert!(segment_quadrature(&f, &x, &Basic::one(), &Basic::int(2))
            .unwrap()
            .is_some());
    }
}
