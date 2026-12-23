//! Port of `sympy_extras/concrete/_common_zeros.py`: the common real zeros of
//! polynomial conditions on the parameters of a sum or a product, as cases.
//!
//! An infinite sum or product of a rational function of the index which does
//! not converge for the generic values of its parameters may converge where
//! some coefficients vanish: the sum of `(a*k + b)/(k*(k + 1))` where `a =
//! 0`, that of `((a - b)*k + 1)/(k**2 + 1)` on the line `a = b`, the product
//! of `(k + a)*(k + b)/(k*(k + 1))` on `a + b = 1`. The callers state the
//! coefficients ([`sum_convergence_conditions`], the conditions of
//! [`crate::concrete::products::infinite_rational_product`]), and
//! [`common_zeros`] describes the real points where they all vanish: the
//! curves of their greatest common divisor (a factor linear in a parameter,
//! `Eq(a, b)` or `Eq(a*b - 1, 0)`; a positive definite form, the point where
//! its parameters are 0; the roots of a factor in one parameter) and the
//! isolated common zeros of the rest, for at most two parameters. Each comes
//! with a substitution under which the problem is solved again by the caller.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::expr::{as_numer_denom, is, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::{expand_default, xreplace_evaluated};
use crate::core::logic::and_;
use crate::core::relational::eq;
use crate::error::PolyResult;
use crate::polys::polytools::{cancel, factor_list, gcd_expr, resultant_expr};
use crate::timeout::attempt_within;

/// A substitution of parameters.
pub type Rule = Vec<(Basic, Basic)>;

/// A set of common zeros: the condition which describes it and the
/// substitution of parameters which puts the problem on it.
pub type CommonZero = (Basic, Rule);

/// The most sets returned.
const MAX_ZEROS: usize = 8;

/// The time limit of a factorisation, a gcd or a resultant.
const SECONDS: Option<f64> = Some(2.0);

/// The name of a symbol.
pub(crate) fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(data) | Head::Dummy(data, _) => data.name.clone(),
        _ => s.to_string(),
    }
}

fn degree_of(k: &Basic) -> Option<i64> {
    if !crate::core::expr::is_integer_class(k) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(k.as_rational()?))
        .ok()
        .filter(|k| *k >= 0)
}

/// The coefficients of `e` as a polynomial in `p`, by degree, `None` when it
/// is not one (`_degree_in`).
fn degree_in(e: &Basic, p: &Basic) -> PolyResult<Option<BTreeMap<i64, Basic>>> {
    let mut found: BTreeMap<i64, Vec<Basic>> = BTreeMap::new();
    for t in terms_of(&expand_default(e)?) {
        let (c, k) = crate::solvers::solvers::as_coeff_exponent(&t, p)?;
        let Some(k) = degree_of(&k).filter(|_| !c.has(p)) else {
            return Ok(None);
        };
        found.entry(k).or_default().push(c);
    }
    let mut result: BTreeMap<i64, Basic> = BTreeMap::new();
    for (d, cs) in found {
        let total: Basic = crate::core::add::add(&cs)?;
        if total != Basic::zero() {
            result.insert(d, total);
        }
    }
    Ok(Some(result))
}

/// The explicit real roots of a polynomial in one parameter (`_real_roots`).
fn real_roots(g: &Basic, p: &Basic) -> PolyResult<Vec<Basic>> {
    let found = attempt_within(SECONDS, || {
        crate::polys::polyroots::roots(g, std::slice::from_ref(p), true, true, None)
    })?;
    let Some(found) = found else {
        return Ok(Vec::new());
    };
    let mut real: Vec<Basic> = found
        .iter()
        .map(|(r, _)| r.clone())
        .filter(|r| r.free_symbols().is_empty() && is(r, Predicate::real) == Some(true))
        .collect();
    real.sort_by_key(|r| r.to_string());
    Ok(real)
}

/// The real zeros of an irreducible factor `h`: the roots of a polynomial in
/// one parameter, the solution in a parameter in which it is linear (a
/// numerical coefficient first: `Eq(a, b)`; otherwise `Eq(h, 0)`, the
/// coefficient nonzero on the curve, `h` being irreducible), the origin of a
/// positive definite form (`_curve`).
fn curve(h: &Basic, parameters: &[Basic]) -> PolyResult<Vec<CommonZero>> {
    let symbols: Vec<Basic> = parameters.iter().filter(|p| h.has(p)).cloned().collect();
    if symbols.is_empty() {
        return Ok(Vec::new());
    }
    if let [p] = symbols.as_slice() {
        return real_roots(h, p)?
            .into_iter()
            .map(|r| Ok((eq(p, &r)?, vec![(p.clone(), r)])))
            .collect();
    }
    let mut coefficients: Vec<(Basic, BTreeMap<i64, Basic>)> = Vec::new();
    for p in &symbols {
        let Some(c) = degree_in(h, p)? else {
            return Ok(Vec::new());
        };
        coefficients.push((p.clone(), c));
    }
    for numerical in [true, false] {
        for (p, c) in &coefficients {
            let Some((1, lead)) = c.last_key_value() else {
                continue;
            };
            if numerical && !lead.free_symbols().is_empty() {
                continue;
            }
            let constant: Basic = c.get(&0).cloned().unwrap_or_else(Basic::zero);
            let value: Basic = crate::core::mul::div(&crate::core::mul::neg(&constant)?, lead)?;
            let condition: Basic = if numerical {
                eq(p, &value)?
            } else {
                eq(h, &Basic::zero())?
            };
            return Ok(vec![(condition, vec![(p.clone(), value)])]);
        }
    }
    if crate::special_values::definite_form(h, &symbols)? {
        let zeros: Vec<Basic> = symbols
            .iter()
            .map(|p| eq(p, &Basic::zero()))
            .collect::<PolyResult<_>>()?;
        let rule: Rule = symbols.into_iter().map(|p| (p, Basic::zero())).collect();
        return Ok(vec![(and_(&zeros), rule)]);
    }
    Ok(Vec::new())
}

/// The isolated common real zeros, with explicit coordinates, of polynomials
/// in two parameters without a common factor: the roots in the first
/// parameter of a resultant in the second, then the common roots in the
/// second (`_points`).
fn points(polynomials: &[Basic], parameters: &[Basic]) -> PolyResult<Vec<Rule>> {
    let [a, b] = parameters else {
        return Ok(Vec::new());
    };
    if polynomials.len() < 2 {
        return Ok(Vec::new());
    }
    let mut eliminant: Option<Basic> = None;
    'pairs: for (i, first) in polynomials.iter().enumerate() {
        for second in &polynomials[i + 1..] {
            let r = attempt_within(SECONDS, || resultant_expr(first, second, std::slice::from_ref(b)))?;
            if let Some(r) = r.filter(|r| *r != Basic::zero()) {
                eliminant = Some(r);
                break 'pairs;
            }
        }
    }
    let Some(eliminant) = eliminant.filter(|e| e.has(a)) else {
        return Ok(Vec::new());
    };
    let mut found: Vec<Rule> = Vec::new();
    for u in real_roots(&eliminant, a)? {
        let rule: HashMap<Basic, Basic> = [(a.clone(), u.clone())].into_iter().collect();
        let mut common: Basic = Basic::zero();
        for p in polynomials {
            let at: Basic = expand_default(&xreplace_evaluated(p, &rule)?)?;
            let Some(g) = attempt_within(SECONDS, || gcd_expr(&common, &at, std::slice::from_ref(b)))? else {
                return Ok(Vec::new());
            };
            common = g;
        }
        if is_number(&common) {
            continue;
        }
        for v in real_roots(&common, b)? {
            found.push(vec![(a.clone(), u.clone()), (b.clone(), v)]);
        }
    }
    Ok(found)
}

/// The real points where all `conditions` (polynomials in the `parameters`,
/// at most two of them in the conditions) vanish, as conditions with a
/// substitution: the isolated points first, then the curves of the common
/// factor (see the module). A condition which is not a polynomial in the
/// parameters, or a nonzero constant, gives none; so does a set which is not
/// written so (`a**2 + b**2 = 1`) (`common_zeros`).
pub fn common_zeros(conditions: &[Basic], parameters: &[Basic]) -> PolyResult<Vec<CommonZero>> {
    let mut polynomials: Vec<Basic> = Vec::new();
    for c in conditions {
        let numerator: Basic = expand_default(&as_numer_denom(c)?.0)?;
        if numerator == Basic::zero() {
            continue;
        }
        if polynomial_like(&numerator, parameters, PolynomialKind::Polynomial) != Some(true)
            || numerator.free_symbols().iter().any(|s| !parameters.contains(s))
            || is_number(&numerator)
        {
            return Ok(Vec::new());
        }
        if !polynomials.contains(&numerator) {
            polynomials.push(numerator);
        }
    }
    let used: Vec<Basic> = parameters
        .iter()
        .filter(|p| polynomials.iter().any(|q| q.has(p)))
        .cloned()
        .collect();
    if polynomials.is_empty() || used.len() > 2 {
        return Ok(Vec::new());
    }
    let mut common: Basic = Basic::zero();
    for q in &polynomials {
        let Some(g) = attempt_within(SECONDS, || gcd_expr(&common, q, &used))? else {
            return Ok(Vec::new());
        };
        common = g;
    }
    let mut found: Vec<CommonZero> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for q in &polynomials {
        let quotient = attempt_within(SECONDS, || cancel(&crate::core::mul::div(q, &common)?, &[]))?;
        let Some(quotient) = quotient else {
            return Ok(Vec::new());
        };
        if is_number(&quotient) {
            // (a condition which is the common factor: no isolated point beside its curves)
            rest.clear();
            break;
        }
        rest.push(quotient);
    }
    for point in points(&rest, &used)?.into_iter().take(MAX_ZEROS) {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        if expand_default(&xreplace_evaluated(&common, &rule)?)? != Basic::zero() {
            let mut sorted: Rule = point.clone();
            sorted.sort_by_key(|(p, _)| symbol_name(p));
            let equations: Vec<Basic> = sorted.iter().map(|(p, v)| eq(p, v)).collect::<PolyResult<_>>()?;
            found.push((and_(&equations), point));
        }
    }
    if !common.free_symbols().is_empty() {
        let Some((_, factors)) = attempt_within(SECONDS, || factor_list(&common, &used))? else {
            return Ok(found);
        };
        for (h, _) in factors {
            for zero in curve(&h, &used)? {
                if !found.contains(&zero) {
                    found.push(zero);
                }
            }
        }
    }
    found.truncate(MAX_ZEROS);
    Ok(found)
}

/// The coefficients which must vanish for the sum of `term`, a rational
/// function of `k`, to infinity to converge: those of the numerator in the
/// degrees from that of the denominator less one on (the term is then
/// `O(1/k**2)`). `None` when the term is not such a function with a
/// denominator whose leading coefficient is a nonzero number (its degree the
/// same for every value of the parameters), or when no coefficient depends on
/// the parameters (`sum_convergence_conditions`).
pub fn sum_convergence_conditions(term: &Basic, k: &Basic, parameters: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let Some(reduced) = attempt_within(SECONDS, || cancel(term, &[]))? else {
        return Ok(None);
    };
    let (numerator, denominator) = as_numer_denom(&reduced)?;
    let (Some(top), Some(bottom)) = (degree_in(&numerator, k)?, degree_in(&denominator, k)?) else {
        return Ok(None);
    };
    let Some((degree, lead)) = bottom.last_key_value() else {
        return Ok(None);
    };
    if !is_number(lead) || *lead == Basic::zero() {
        return Ok(None);
    }
    let conditions: Vec<Basic> = top
        .iter()
        .rev()
        .filter(|(d, _)| **d >= degree - 1)
        .map(|(_, c)| c.clone())
        .collect();
    if conditions.is_empty() || conditions.iter().any(is_number) {
        // (no coefficient to vanish, or one which never does: no point of convergence)
        return Ok(None);
    }
    if conditions
        .iter()
        .any(|c| !c.free_symbols().iter().any(|s| parameters.contains(s)))
    {
        return Ok(None);
    }
    Ok(Some(conditions))
}
