//! Port of `sympy_extras/integrals/oddintegrands.py`: odd rational
//! integrands over a range symmetric about 0.
//!
//! For an odd integrand over `(-c, c)` or the real line the integral is `0`
//! wherever it converges, both halves converging on their own (the
//! principal value of a divergent integral is not taken). For a rational
//! integrand `p/q`, the common factors cancelled, the condition is exact:
//! `q` has no zero on the closed range and, over the line, a degree gap
//! `deg q - deg p` of two or more with the leading coefficient of `q` not zero. An odd `q` vanishes
//! at `0` (nothing is returned); an even one is `Q(x**2)`, whose zeros on
//! the range are the roots `y` of `Q` in `[0, c**2]`. Each constant which is
//! not a polynomial in symbols (`sin(a)`) is held by a symbol of its own,
//! every symbol `g` not known to be real is `u + I*v`, and the quantifier
//! elimination of [`crate::polys::cad::qe`] turns `exists y: 0 <= y <= c**2,
//! re Q = im Q = 0` into a formula in the `u` and `v`; the integral
//! converges where it fails. The formula holds for every value of the
//! symbols, so the relations between them do not matter.
//!
//! The rule is not applied to other integrands, nor when the quantifier
//! elimination does not end within its share of the time limit: the other
//! methods then take the integral.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::core::logic::{and_, false_, not_, or_};
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::residues::{coefficients, dummy, is_bad, replace, replace1, sorted_symbols, Placeholders};
use crate::polys::cad::qe::{quantifier_elimination, Quantifier};

type R = PolyResult<Basic>;

/// The share of the time limit of the settings given to the quantifier
/// elimination (`_QE_SHARE`).
const QE_SHARE: f64 = 8.0;

fn qe_budget() -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / QE_SHARE)
}

fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}

fn product(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}

fn sum(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}

fn power(a: &Basic, k: i64) -> R {
    crate::core::power::pow(a, &Basic::int(k))
}

fn infinite(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

/// Whether `e` is real, by its own assumptions or by `ask`.
fn is_real(e: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is(e, Predicate::extended_real) == Some(true) {
        return Ok(true);
    }
    let query: Basic = crate::assumptions::facts::element(e, &Basic::atom(Head::Reals))?;
    Ok(crate::assumptions::ask::ask(&query, assumptions, None)? == Some(true))
}

/// `c` (`oo` for the line) when the range `(a, b)` is `(-c, c)` or `(c, -c)`
/// with a real `c`; `None` otherwise (`_symmetric_end`).
fn symmetric_end(a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    if matches!(a.head(), Head::NegativeInfinity) && matches!(b.head(), Head::Infinity) {
        return Ok(Some(b.clone()));
    }
    if infinite(a) || infinite(b) || is_bad(a) || is_bad(b) {
        return Ok(None);
    }
    if expand(&sum(a, b)?)? != Basic::zero() || *b == Basic::zero() {
        return Ok(None);
    }
    Ok(if is_real(b, assumptions)? {
        Some(b.clone())
    } else {
        None
    })
}

/// `e` at `-x`, expanded (`_reflected`).
fn reflected(e: &Basic, x: &Basic) -> R {
    expand(&replace1(e, x, &crate::core::mul::neg(x)?)?)
}

/// The negation of a formula of relations, pushed down to them (`_negated`).
fn negated(formula: &Basic) -> Basic {
    match formula.head() {
        Head::Relational(_) => crate::core::relational::negated(formula),
        Head::And => or_(&formula.args().iter().map(negated).collect::<Vec<Basic>>()),
        Head::Or => and_(&formula.args().iter().map(negated).collect::<Vec<Basic>>()),
        Head::Not => formula.args()[0].clone(),
        _ => not_(formula),
    }
}

/// The real and imaginary parts of a polynomial in real `variables` with
/// Gaussian rational coefficients; `None` for other coefficients
/// (`_real_and_imaginary`).
fn real_and_imaginary(e: &Basic, variables: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    let mut real: Vec<Basic> = Vec::new();
    let mut imaginary: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(e)?) {
        if term == Basic::zero() {
            continue;
        }
        let mut coefficient: Basic = Basic::one();
        let mut monomial: Basic = Basic::one();
        for factor in crate::core::expr::factors_of(&term) {
            if crate::core::assumptions::is_number(&factor) {
                coefficient = product(&coefficient, &factor)?;
            } else if factor.free_symbols().iter().all(|s| variables.contains(s)) {
                monomial = product(&monomial, &factor)?;
            } else {
                return Ok(None);
            }
        }
        let real_part: Basic = crate::functions::elementary::complexes::re(&coefficient)?;
        let imaginary_part: Basic = crate::functions::elementary::complexes::im(&coefficient)?;
        if real_part.as_rational().is_none() || imaginary_part.as_rational().is_none() {
            return Ok(None);
        }
        real.push(product(&real_part, &monomial)?);
        imaginary.push(product(&imaginary_part, &monomial)?);
    }
    Ok(Some((
        crate::core::add::add(&real)?,
        crate::core::add::add(&imaginary)?,
    )))
}

/// `cancel(e)`, `None` on the errors which the Python catches.
fn cancelled(e: &Basic) -> PolyResult<Option<Basic>> {
    match crate::integrals::residues::caught(crate::polys::polytools::cancel(e, &[])) {
        Err(PolyError::ZeroDivision(_)) => Ok(None),
        other => other,
    }
}

/// `0` with the exact condition under which `Integral(f, (x, a, b))`
/// converges, for a rational integrand `f` odd in `x` over `(-c, c)` (`c`
/// real) or the real line; `None` when the rule does not apply, the integral
/// diverges for every value of the parameters (a pole at `0`, or the
/// degrees), or the condition is not found (`odd_rational_integral`).
pub fn odd_rational_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    use crate::core::relational::{eq, ge, le, ne};
    if a.has(x)
        || b.has(x)
        || !f.has(x)
        || polynomial_like(f, std::slice::from_ref(x), PolynomialKind::Rational) != Some(true)
    {
        return Ok(None);
    }
    let Some(c) = symmetric_end(a, b, assumptions)? else {
        return Ok(None);
    };
    let mut hidden: Placeholders = Placeholders::new(x, true);
    let held: Basic = hidden.hide(f)?;
    let Some(reduced) = cancelled(&held)? else {
        return Ok(None);
    };
    let (p, q) = crate::core::expr::as_numer_denom(&reduced)?;
    if p == Basic::zero() || (!q.has(x) && !p.has(x)) {
        return Ok(None);
    }
    let mirrored: Basic = reflected(&q, x)?;
    // odd: p(-x) q(x) = -p(x) q(-x)
    let crossed: Basic = sum(&product(&reflected(&p, x)?, &q)?, &product(&p, &mirrored)?)?;
    if expand(&crossed)? != Basic::zero() {
        return Ok(None);
    }
    if expand(&crate::core::add::sub(&mirrored, &q)?)? != Basic::zero() {
        // q odd (or the common factors not all cancelled): a pole at 0
        return Ok(None);
    }
    let (Some(p_coefficients), Some(q_coefficients)) = (coefficients(&p, x)?, coefficients(&q, x)?) else {
        return Ok(None);
    };
    let Some((degree_q, leading)) = q_coefficients.iter().max_by_key(|(degree, _)| *degree).cloned() else {
        return Ok(None);
    };
    let degree_p: i64 = p_coefficients
        .iter()
        .map(|(degree, _)| *degree as i64)
        .max()
        .unwrap_or(-1);
    let line: bool = infinite(&c);
    if line && (degree_q as i64) - degree_p < 2 {
        return Ok(None);
    }
    let real_dummy = |name: &str| dummy(name, &[(Predicate::real, true)]);
    let y: Basic = real_dummy("y");
    let mut terms: Vec<Basic> = Vec::new();
    for (degree, coefficient) in &q_coefficients {
        terms.push(product(coefficient, &power(&y, (*degree / 2) as i64)?)?);
    }
    let in_squares: Basic = crate::core::add::add(&terms)?;
    let bound: Option<Basic> = if line {
        None
    } else {
        Some(expand(&power(&hidden.hide(&c)?, 2)?)?)
    };
    let of_bound: BTreeSet<Basic> = bound.as_ref().map(|e| e.free_symbols()).unwrap_or_default();
    let mut symbols: BTreeSet<Basic> = in_squares.free_symbols();
    symbols.extend(of_bound.iter().cloned());
    symbols.remove(&y);
    let mut real_variables: Vec<Basic> = Vec::new();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for g in sorted_symbols(&symbols) {
        let original: Basic = hidden.original(&g);
        let u: Basic = real_dummy("u");
        real_variables.push(u.clone());
        if is_real(&original, assumptions)? {
            rule.insert(g, u.clone());
            back.insert(u, original);
            continue;
        }
        if of_bound.contains(&g) {
            // (the end of the range is real, its symbols are taken as such)
            return Ok(None);
        }
        let v: Basic = real_dummy("v");
        real_variables.push(v.clone());
        rule.insert(g, sum(&u, &product(&Basic::imaginary_unit(), &v)?)?);
        back.insert(u, Basic::new(Head::Function(Function::Re), vec![original.clone()]));
        back.insert(v, Basic::new(Head::Function(Function::Im), vec![original]));
    }
    let mut variables: Vec<Basic> = vec![y.clone()];
    variables.extend(real_variables.iter().cloned());
    let Some((real_part, imaginary_part)) = real_and_imaginary(&replace(&in_squares, &rule)?, &variables)? else {
        return Ok(None);
    };
    let mut statements: Vec<Basic> = vec![ge(&y, &Basic::zero())?];
    if let Some(bound) = &bound {
        match real_and_imaginary(&replace(bound, &rule)?, &real_variables)? {
            Some((top, rest)) if rest == Basic::zero() => statements.push(le(&y, &top)?),
            _ => return Ok(None),
        }
    }
    for part in [real_part, imaginary_part] {
        if part != Basic::zero() {
            statements.push(eq(&part, &Basic::zero())?);
        }
    }
    let formula: Basic = and_(&statements);
    let free: Vec<Basic> = real_variables.into_iter().filter(|u| formula.has(u)).collect();
    let prefix: [(Quantifier, Basic); 1] = [(Quantifier::Exists, y)];
    let Some(pole) = crate::timeout::attempt_within(qe_budget(), || {
        quantifier_elimination(&formula, &prefix, Some(&free), None, true)
    })?
    else {
        return Ok(None);
    };
    let converges: Basic = negated(&pole);
    if converges == false_() {
        return Ok(None);
    }
    let mut condition: Basic = replace(&converges, &back)?;
    let leading: Basic = hidden.restore(&leading)?;
    if !leading.free_symbols().is_empty() {
        condition = and_(&[condition, ne(&leading, &Basic::zero())?]);
    }
    Ok(crate::integrals::conditions::decide(&condition, assumptions)?
        .map(|decided| ConditionalValue::new(Basic::zero(), decided)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    /// `x**m/(x**n + c)`.
    fn quotient(x: &Basic, m: i64, n: i64, c: &Basic) -> Basic {
        let q: Basic = sum(&power(x, n).unwrap(), c).unwrap();
        crate::core::mul::div(&power(x, m).unwrap(), &q).unwrap()
    }

    fn over_the_line(f: &Basic, x: &Basic) -> Option<String> {
        let (low, high) = (Basic::atom(Head::NegativeInfinity), Basic::atom(Head::Infinity));
        let found = odd_rational_integral(f, x, &low, &high, &[]).unwrap();
        found.map(|v| format!("{} {}", v.value, v.condition))
    }

    #[test]
    fn over_the_real_line() {
        let (x, b) = (symbol("x"), symbol("b"));
        let one: Basic = Basic::one();
        assert_eq!(over_the_line(&quotient(&x, 1, 4, &one), &x).as_deref(), Some("0 True"));
        assert_eq!(
            over_the_line(&quotient(&x, 1, 4, &b), &x).as_deref(),
            Some("0 (re(b) > 0) | Ne(im(b), 0)")
        );
        // a degree gap of 1, a pole at 0, an even integrand
        assert_eq!(over_the_line(&quotient(&x, 1, 2, &one), &x), None);
        assert_eq!(over_the_line(&quotient(&x, -1, 2, &one), &x), None);
        assert_eq!(over_the_line(&quotient(&x, 0, 2, &one), &x), None);
    }

    #[test]
    fn over_a_finite_range() {
        let (x, b) = (symbol("x"), symbol("b"));
        let (low, high) = (Basic::int(-1), Basic::int(1));
        let found = odd_rational_integral(&quotient(&x, 3, 2, &b), &x, &low, &high, &[])
            .unwrap()
            .unwrap();
        assert_eq!(found.condition.to_string(), "(re(b) > 0) | (re(b) < -1) | Ne(im(b), 0)");
        // a pole inside the range: no principal value
        let minus: Basic = Basic::from_rational(crate::numbers::rat(-1, 2));
        assert!(odd_rational_integral(&quotient(&x, 1, 2, &minus), &x, &low, &high, &[])
            .unwrap()
            .is_none());
    }
}
