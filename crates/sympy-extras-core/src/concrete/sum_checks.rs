//! Port of `sympy_extras/concrete/_sum_checks.py`: checks and repairs of the
//! closed forms of `eval_sum_hyper`.
//!
//! `hyperexpand` gives a formula for generic parameters and argument: at the
//! argument 1 its terms may be infinite one by one (`Sum(1/((k + 1/2)*(k +
//! 2)), (k, 0, oo))` was `nan`), and at the integers which are the only
//! values of the limit `n` a quotient of gamma functions may be undefined
//! (`Sum((-1)**k*binomial(n, k)**2, (k, 0, n))` was
//! `gamma(1 - n/2)/(gamma(1 - n)*gamma(n/2 + 1))`, which is `nan` for every even `n`). The first ones,
//! rational functions of the index, are summed by partial fractions; the
//! second ones are reflected; a formula which is shown wrong at some values
//! of the limit is not returned.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is, terms_of};
use crate::core::function::{derivative, expand_method, xreplace_evaluated};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn as_int(e: &Basic) -> Option<i64> {
    if !e.is_integer_value() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}

fn has(e: &Basic, wanted: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(wanted)
}

/// `e.has(NaN, ComplexInfinity)`.
fn undefined_in(e: &Basic) -> bool {
    has(e, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}

fn is_polar(n: &Basic) -> bool {
    matches!(n.head(), Head::Function(Function::ExpPolar | Function::PolarLift))
}

fn unpolarify(e: &Basic) -> R {
    crate::functions::elementary::polar::unpolarify(e, false)
}

fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}

/// A value of a symbol which is no integer: `(7*(3 + index) + 2)/5`.
fn sample(index: usize) -> R {
    Basic::rational(Int::from(7 * (3 + index as i64) + 2), Int::from(5))
}

/// The sum of a rational function of the index with rational coefficients
/// and rational poles off the range (a product of gamma functions which is
/// one too), by partial fractions: polygamma functions, Hurwitz zeta
/// functions and, for an integer pole and a symbolic end, harmonic numbers;
/// `None` for another summand, a divergent series or a polynomial part
/// (`partial_fraction_sum`).
pub fn partial_fraction_sum(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> OptR {
    use crate::core::expr::{as_base_exp, as_independent, as_numer_denom, polynomial_like, PolynomialKind};
    use crate::functions::combinatorial::numbers::harmonic;
    use crate::functions::special::gamma_functions::polygamma;
    use crate::functions::special::zeta_functions::zeta;
    let rational = |e: &Basic| polynomial_like(e, std::slice::from_ref(i), PolynomialKind::Rational) == Some(true);
    let g: Basic = if rational(f) {
        f.clone()
    } else {
        crate::simplify::gammasimp::combsimp(f)?
    };
    if !rational(&g) || g.free_symbols() != BTreeSet::from([i.clone()]) || !a.is_integer_value() {
        return Ok(None);
    }
    let parts: Vec<Basic> = match crate::polys::partfrac::apart(&together(&g)?, Some(i), false) {
        Ok(found) => terms_of(&found),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Err(PolyError::NotImplemented(m))
        }
        Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::NotImplemented(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let infinite: bool = matches!(b.head(), Head::Infinity);
    let mut total: Vec<Basic> = Vec::new();
    let mut residues: Vec<Basic> = Vec::new();
    for part in &parts {
        let (numerator, denominator) = as_numer_denom(part)?;
        if numerator.has(i) {
            return Ok(None);
        }
        let (constant, moving) = as_independent(&denominator, i, false)?;
        let (base, exponent) = as_base_exp(&moving)?;
        let slope: Basic = derivative(&base, i)?;
        let Some(m) = as_int(&exponent).filter(|m| *m >= 1) else {
            return Ok(None);
        };
        if slope.as_rational().is_none() || slope == Basic::zero() {
            return Ok(None);
        }
        let shift: Basic = sub(&expand_method(&div(&base, &slope)?)?, i)?;
        let c: Basic = div(&numerator, &mul(&[constant, pow(&slope, &exponent)?])?)?;
        if shift.as_rational().is_none() || !is_number(&c) {
            return Ok(None);
        }
        let first: Basic = add(&[a.clone(), shift.clone()])?;
        let whole: bool = first.is_integer_value();
        if whole && is(&first, Predicate::nonpositive) == Some(true) {
            // (a pole in the range, or below it: the zeta functions have none of their formulas there)
            return Ok(None);
        }
        let piece: Basic = if infinite {
            if m == 1 {
                residues.push(c.clone());
                neg(&polygamma(&int(0), &first)?)?
            } else {
                zeta(&int(m), Some(&first))?
            }
        } else if whole {
            let order: Option<Basic> = (m > 1).then(|| int(m));
            sub(
                &harmonic(&add(&[b.clone(), shift])?, order.as_ref())?,
                &harmonic(&sub(&first, &int(1))?, order.as_ref())?,
            )?
        } else {
            let last: Basic = add(&[b.clone(), shift, int(1)])?;
            if m == 1 {
                sub(&polygamma(&int(0), &last)?, &polygamma(&int(0), &first)?)?
            } else {
                sub(&zeta(&int(m), Some(&first))?, &zeta(&int(m), Some(&last))?)?
            }
        };
        total.push(mul(&[c, piece])?);
    }
    if expand_method(&add(&residues)?)? != Basic::zero() {
        return Ok(None);
    }
    Ok(Some(expand_method(&add(&total)?)?))
}

/// `closed` with its polar numbers unpolarified when nothing shows it
/// wrong; the sum of a rational function by partial fractions when `closed`
/// is undefined, or complex for a real summand; the closed form with its
/// gamma functions reflected when this is defined; else `None`
/// (`checked_closed_form`).
pub fn checked_closed_form(f: &Basic, i: &Basic, a: &Basic, b: &Basic, closed: Option<Basic>) -> OptR {
    let mut closed: Option<Basic> = closed;
    if let Some(c) = &closed {
        if has(c, &is_polar) && !has(f, &is_polar) {
            closed = Some(unpolarify(&ordinary_terms(c)?)?);
        }
    }
    let usable: Option<Basic> = closed.filter(|c| !undefined_in(c));
    let imaginary = |n: &Basic| matches!(n.head(), Head::ImaginaryUnit);
    let doubtful: bool = match &usable {
        None => true,
        Some(c) => {
            has(c, &|n| {
                matches!(n.head(), Head::Function(Function::LerchPhi | Function::ExpPolar))
            }) || (has(c, &imaginary) && !has(f, &imaginary))
        }
    };
    if doubtful {
        if let Some(rational) = partial_fraction_sum(f, i, a, b)? {
            return Ok(Some(rational));
        }
    }
    let Some(c) = usable else { return Ok(None) };
    let closed: Basic = powers_combined(&factors_cancelled(&c)?)?;
    if matches!(b.head(), Head::Infinity) {
        return Ok(Some(closed));
    }
    if !shown_wrong(f, i, a, b, &closed)? {
        return Ok(Some(with_small_ends(f, i, a, b, &closed)?));
    }
    if let Some(other) = reflected(&closed, b)? {
        if !shown_wrong(f, i, a, b, &other)? {
            return Ok(Some(with_small_ends(f, i, a, b, &other)?));
        }
    }
    Ok(None)
}

/// `sum(f, (i, low, high))` term by term.
fn direct_sum(f: &Basic, i: &Basic, low: i64, high: i64) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for j in low..=high {
        terms.push(subs(f, i, &int(j))?);
    }
    add(&terms)
}

/// `closed`, or an expanded form of it, defined at the ends `n = 0` and `n =
/// 1` where the sum is (an empty sum is 0): `Sum(binomial(n, k), (k, 1, n))`
/// was `n*(2**n/n - 1/n)`, undefined at `n = 0`; a case for the value which
/// is left (`_with_small_ends`).
fn with_small_ends(f: &Basic, i: &Basic, a: &Basic, b: &Basic, closed: &Basic) -> R {
    let ends: Vec<Basic> = a
        .free_symbols()
        .union(&b.free_symbols())
        .filter(|s| s.is_symbol())
        .cloned()
        .collect();
    let [n] = ends.as_slice() else {
        return Ok(closed.clone());
    };
    if is(n, Predicate::integer) != Some(true) {
        return Ok(closed.clone());
    }
    let mut others: HashMap<Basic, Basic> = HashMap::new();
    let free: BTreeSet<Basic> = closed.free_symbols().union(&f.free_symbols()).cloned().collect();
    for (index, s) in free.iter().filter(|s| *s != n && *s != i).enumerate() {
        others.insert(s.clone(), sample(index)?);
    }
    let defined = |e: &Basic, size: i64| -> PolyResult<bool> {
        let fixed: Basic = xreplace_evaluated(e, &others)?;
        Ok(!undefined_in(&xreplace_evaluated(
            &fixed,
            &HashMap::from([(n.clone(), int(size))]),
        )?))
    };
    let mut missing: Vec<(i64, Basic)> = Vec::new();
    for size in [0i64, 1] {
        if (is(n, Predicate::positive) == Some(true) && size == 0) || defined(closed, size)? {
            continue;
        }
        let at: Basic = int(size);
        if let (Some(low), Some(high)) = (as_int(&subs(a, n, &at)?), as_int(&subs(b, n, &at)?)) {
            if (-1..=40).contains(&(high - low)) {
                let value: Basic = direct_sum(&subs(f, n, &at)?, i, low, high)?;
                if !undefined_in(&value) && !has(&value, &|n| matches!(n.head(), Head::Infinity)) {
                    missing.push((size, value));
                }
            }
        }
    }
    if missing.is_empty() {
        return Ok(closed.clone());
    }
    let joined: Basic = together(closed)?;
    for other in [expand_method(closed)?, joined.clone(), expand_method(&joined)?] {
        let mut everywhere: bool = true;
        for (size, _) in &missing {
            everywhere = everywhere && defined(&other, *size)?;
        }
        if everywhere && !shown_wrong(f, i, a, b, &other)? {
            return Ok(other);
        }
    }
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for (size, value) in missing {
        pieces.push((value, crate::core::relational::eq(n, &int(size))?));
    }
    pieces.push((closed.clone(), crate::core::logic::true_()));
    crate::functions::elementary::piecewise::piecewise(&pieces)
}

/// `e` with `c*(a/c + b/c)`, `c` a symbol, as `a + b`: defined for `c = 0`
/// too (`n*(2**n/n - 1/n)`, the sum of `binomial(n, k)` from 1 to `n`)
/// (`_factors_cancelled`).
fn factors_cancelled(e: &Basic) -> R {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_mul())) {
        for c in node.args().iter().filter(|c| c.is_symbol()) {
            let inverse: Basic = pow(c, &int(-1))?;
            let total: Option<&Basic> = node
                .args()
                .iter()
                .find(|a| a.is_add() && a.args().iter().all(|term| factors_of(term).contains(&inverse)));
            if let Some(total) = total {
                let mut factors: Vec<Basic> = node.args().iter().filter(|a| *a != c && *a != total).cloned().collect();
                let mut terms: Vec<Basic> = Vec::new();
                for term in total.args() {
                    terms.push(mul(&[c.clone(), term.clone()])?);
                }
                factors.push(add(&terms)?);
                rules.insert(node.clone(), mul(&factors)?);
                break;
            }
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, &rules)
}

/// Whether the denominator of `e` over a common one has symbols.
fn symbolic_denominator(e: &Basic) -> PolyResult<bool> {
    let whole: Basic = together(e)?;
    Ok(!crate::simplify::radsimp::fraction(&whole)?.1.free_symbols().is_empty())
}

/// `e` with the powers of one symbolic integer exponent in a product as a
/// power of the expanded product of their bases where no base is left in a
/// denominator: `b**n*(1 + z/b)**n` is `(b + z)**n`, defined for `b = 0`
/// too, as `Sum(binomial(n, k)*z**k*b**(n - k), (k, 0, n))`
/// (`_powers_combined`).
fn powers_combined(e: &Basic) -> R {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_mul())) {
        let mut groups: Vec<(Basic, Vec<Basic>)> = Vec::new();
        for factor in node.args().iter().filter(|a| a.is_pow()) {
            let exponent: &Basic = &factor.args()[1];
            if is(exponent, Predicate::integer) != Some(true) || exponent.free_symbols().is_empty() {
                continue;
            }
            match groups.iter_mut().find(|(known, _)| known == exponent) {
                Some((_, members)) => members.push(factor.clone()),
                None => groups.push((exponent.clone(), vec![factor.clone()])),
            }
        }
        for (exponent, factors) in groups {
            let bases: Vec<Basic> = factors.iter().map(|factor| factor.args()[0].clone()).collect();
            if bases.len() < 2 {
                continue;
            }
            let mut fractions: bool = false;
            for base in &bases {
                fractions = fractions || symbolic_denominator(base)?;
            }
            if !fractions {
                continue;
            }
            let base: Basic = expand_method(&mul(&bases)?)?;
            if !symbolic_denominator(&base)? {
                let mut rest: Vec<Basic> = node.args().iter().filter(|a| !factors.contains(a)).cloned().collect();
                rest.push(pow(&base, &exponent)?);
                rules.insert(node.clone(), mul(&rest)?);
            }
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, &rules)
}

/// `e` with the polar numbers which are terms of sums made ordinary: a sum
/// is no polar number, and `log(1 - exp_polar(5*I*pi/3))`, which
/// `unpolarify` keeps, has no numerical value (`_ordinary_terms`).
fn ordinary_terms(e: &Basic) -> R {
    let polar = |n: &Basic| matches!(n.head(), Head::Function(Function::ExpPolar));
    let mut e: Basic = e.clone();
    loop {
        let mut rules: Vec<(Basic, Basic)> = Vec::new();
        for node in e.atoms(Some(&|n: &Basic| n.is_add())) {
            if has(&node, &polar) {
                let ordinary: Basic = unpolarify(&node)?;
                if ordinary != node {
                    rules.push((node, ordinary));
                }
            }
        }
        // (the innermost sums first)
        let innermost: HashMap<Basic, Basic> = rules
            .iter()
            .filter(|(node, _)| !rules.iter().any(|(other, _)| other != node && node.has(other)))
            .cloned()
            .collect();
        if innermost.is_empty() {
            return Ok(e);
        }
        e = xreplace_evaluated(&e, &innermost)?;
    }
}

/// Whether `closed` is no number, or another one than the sum, at some
/// small values of the integer symbols of the limits (`_shown_wrong`).
fn shown_wrong(f: &Basic, i: &Basic, a: &Basic, b: &Basic, closed: &Basic) -> PolyResult<bool> {
    let mut ends: Vec<Basic> = a.free_symbols().union(&b.free_symbols()).cloned().collect();
    ends.sort_by_cached_key(crate::core::sorting::sort_key);
    if ends.is_empty() || !ends.iter().all(|s| is(s, Predicate::integer) == Some(true)) {
        return Ok(false);
    }
    let mut others: Vec<Basic> = f
        .free_symbols()
        .union(&closed.free_symbols())
        .filter(|s| !ends.contains(s) && *s != i)
        .cloned()
        .collect();
    others.sort_by_cached_key(crate::core::sorting::sort_key);
    let mut point: HashMap<Basic, Basic> = HashMap::new();
    for (index, s) in others.iter().enumerate() {
        let value: Basic = if is(s, Predicate::integer) == Some(true) {
            int(7 + 2 * index as i64)
        } else {
            sample(index)?
        };
        point.insert(s.clone(), value);
    }
    for size in [2i64, 3, 4, 5] {
        let mut values: HashMap<Basic, Basic> = point.clone();
        for (index, end) in ends.iter().enumerate() {
            values.insert(end.clone(), int(size + index as i64));
        }
        let (Some(low), Some(high)) = (
            as_int(&xreplace_evaluated(a, &values)?),
            as_int(&xreplace_evaluated(b, &values)?),
        ) else {
            continue;
        };
        if !(0..=40).contains(&(high - low)) {
            continue;
        }
        let at: Basic = xreplace_evaluated(closed, &values)?;
        let exact: Basic = direct_sum(&xreplace_evaluated(f, &values)?, i, low, high)?;
        if has(&at, &|n| matches!(n.head(), Head::Sum))
            || undefined_in(&exact)
            || has(&exact, &|n| matches!(n.head(), Head::Infinity))
        {
            continue;
        }
        if crate::concrete::summations::numerically_different(&at, &exact) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `closed` with `gamma(c - m*n)`, `m > 0`, by the reflection formula
/// `gamma(-u) = -pi/(sin(pi*u)*gamma(1 + u))`, and the quotients of the
/// sines, `sin(2*t) = 2*sin(t)*cos(t)`, reduced; `None` when there is no
/// such gamma function (`_reflected`).
fn reflected(closed: &Basic, b: &Basic) -> OptR {
    use crate::functions::elementary::trigonometric::{cos, sin};
    use crate::functions::special::gamma_functions::gamma;
    let symbols: Vec<Basic> = b.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    let [n] = symbols.as_slice() else {
        return Ok(None);
    };
    // (no integer: sin(pi*n) is 0)
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let mut e: Basic = xreplace_evaluated(closed, &HashMap::from([(n.clone(), t.clone())]))?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Gamma))) {
        let u: &Basic = &node.args()[0];
        let slope: Basic = derivative(u, &t)?;
        let constant: Basic = subs(u, &t, &Basic::zero())?;
        let Some(c) = as_int(&constant) else { continue };
        if slope.as_rational().is_none() || is(&slope, Predicate::negative) != Some(true) {
            continue;
        }
        let j: i64 = c.max(0);
        let v: Basic = expand_method(&sub(&int(j), u)?)?;
        let mut factors: Vec<Basic> = Vec::new();
        for k in 1..=j {
            factors.push(sub(u, &int(k))?);
        }
        let below: Basic = mul(&[sin(&mul(&[Basic::pi(), v.clone()])?)?, gamma(&add(&[int(1), v])?)?])?;
        factors.push(neg(&div(&Basic::pi(), &below)?)?);
        rules.insert(node.clone(), mul(&factors)?);
    }
    if rules.is_empty() {
        return Ok(None);
    }
    e = xreplace_evaluated(&e, &rules)?;
    let sines: Vec<Basic> = e
        .atoms(Some(&|n: &Basic| n.is_function(Function::Sin)))
        .iter()
        .map(|node| node.args()[0].clone())
        .collect();
    let mut doubled: HashMap<Basic, Basic> = HashMap::new();
    for argument in &sines {
        let half: Basic = expand_method(&div(argument, &int(2))?)?;
        if sines.contains(&half) {
            doubled.insert(sin(argument)?, mul(&[int(2), sin(&half)?, cos(&half)?])?);
        }
    }
    e = expand_method(&xreplace_evaluated(&e, &doubled)?)?;
    let mut terms: Vec<Basic> = Vec::new();
    for term in terms_of(&e) {
        terms.push(mul(&factors_of(&term))?);
    }
    e = add(&terms)?;
    Ok(Some(xreplace_evaluated(&e, &HashMap::from([(t, n.clone())]))?))
}
