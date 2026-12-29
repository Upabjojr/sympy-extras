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
//!
//! A sum with the term `1/0` is not defined, and a closed form which has a
//! value there hides it: `Sum(1/((k + b)*(k + b + 1)), (k, 0, n))` telescopes
//! to `1/b - 1/(b + n + 1)`, which is `-1 - 1/n` at `b = -1`.
//! [`with_pole_cases`] gives such values of the parameters a case, the
//! unevaluated sum; [`with_point_cases`] the isolated values of the
//! parameters at which the closed form is undefined (`((z + 1)**(n + 1) -
//! 1)/(z*(n + 1))` at `z = 0`), or a factor 0 hides a denominator of it which
//! vanishes.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::concrete::summations::allowed_value;
use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{factors_of, is, terms_of};
use crate::core::function::{derivative, expand_method, xreplace_evaluated};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;
use crate::special_values::Point;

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

/// `nan` for a `ValueError`: a function which is not defined at a point.
fn undefined_soft(r: R) -> R {
    match r {
        Err(PolyError::Value(_)) => Ok(Basic::nan()),
        other => other,
    }
}

/// The term of `f` at `i = j`: `nan` where a function of it is not defined and
/// raises `ValueError` (`tribonacci(-1)`, `fibonacci(0, x)`), as for a term
/// `1/0`. The checks evaluate the summand and the closed forms below the range
/// (Karr's convention), where the sum of such a summand is not defined
/// (`term_at`).
pub fn term_at(f: &Basic, i: &Basic, j: &Basic) -> R {
    undefined_soft(subs(f, i, j))
}

/// `e` after the substitution `rule`, evaluated: `nan` where a function of it
/// is not defined and raises `ValueError` ([`term_at`]) (`value_at`).
pub fn value_at(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    undefined_soft(xreplace_evaluated(e, rule))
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
            closed = Some(principal_polars(&unpolarify(&ordinary_terms(c)?)?)?);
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
    let closed: Basic = powers_combined(&factors_cancelled(&divergent_lerchphis_cancelled(&c)?)?)?;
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

/// `e` with each `exp_polar(I*t)` which is a number of the principal sheet
/// where it stands made `exp(I*t)`: anywhere for `-pi < t <= pi`, where the
/// functions with a branch cut take their principal value, and as a factor
/// or a term, or in the argument of an entire function, for any real `t`.
/// `exp(-I*pi*a)*lowergamma(a, exp_polar(I*pi))`, the sum of `1/((a +
/// k)*factorial(k))` from 0 to `oo`, is `exp(-I*pi*a)*lowergamma(a, -1)`
/// (`principal_polars`).
pub fn principal_polars(e: &Basic) -> R {
    fn principal(node: &Basic) -> PolyResult<bool> {
        let turn: Basic = mul(&[Basic::imaginary_unit(), Basic::pi()])?;
        let ratio: Basic = expand_method(&div(&node.args()[0], &turn)?)?;
        Ok(ratio
            .as_rational()
            .is_some_and(|r| *r > crate::numbers::rat(-1, 1) && *r <= crate::numbers::rat(1, 1)))
    }
    fn walk(node: &Basic, sheet: Sheet, safe: &mut HashMap<Basic, bool>) -> PolyResult<()> {
        if node.is_function(Function::ExpPolar) {
            let ok: bool = sheet == Sheet::Any || (sheet == Sheet::Principal && principal(node)?);
            let known: bool = safe.get(node).copied().unwrap_or(true);
            safe.insert(node.clone(), known && ok);
            return Ok(());
        }
        for (argument, inside) in sheets_of_the_arguments(node, sheet) {
            walk(&argument, inside, safe)?;
        }
        Ok(())
    }
    let mut safe: HashMap<Basic, bool> = HashMap::new();
    walk(e, Sheet::Any, &mut safe)?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for (node, ok) in safe {
        if ok {
            let value: Basic = crate::functions::elementary::exponential::exp(&node.args()[0])?;
            rules.insert(node, value);
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, &rules)
}

/// How a polar number is taken: as its value, on the principal sheet of a
/// function with a branch cut, or on another one (`_ANY_SHEET`,
/// `_PRINCIPAL_SHEET`, `_OTHER_SHEET`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sheet {
    Any,
    Principal,
    Other,
}

/// The arguments of `node` with how a polar number there is taken: on the
/// principal sheet in the argument of a function with a branch cut and in
/// the base of a power with a noninteger exponent; in a product as the
/// product is when the other factors are positive numbers, else on a sheet
/// which is not known (`_sheets_of_the_arguments`).
fn sheets_of_the_arguments(node: &Basic, sheet: Sheet) -> Vec<(Basic, Sheet)> {
    let all = |s: Sheet| -> Vec<(Basic, Sheet)> { node.args().iter().map(|a| (a.clone(), s)).collect() };
    if sheet == Sheet::Other {
        return all(Sheet::Other);
    }
    if node.is_add() || (node.is_mul() && sheet == Sheet::Any) {
        return all(Sheet::Any);
    }
    if node.is_mul() {
        let others: Vec<&Basic> = node
            .args()
            .iter()
            .filter(|a| !has(a, &|n| n.is_function(Function::ExpPolar)))
            .collect();
        let positive: bool =
            others.len() + 1 == node.args().len() && others.iter().all(|o| yes(o, Predicate::positive));
        return all(if positive { Sheet::Principal } else { Sheet::Other });
    }
    if node.is_pow() {
        let of_base: Sheet = if crate::core::expr::is_integer_class(&node.args()[1]) {
            Sheet::Any
        } else {
            Sheet::Principal
        };
        return vec![(node.args()[0].clone(), of_base), (node.args()[1].clone(), Sheet::Any)];
    }
    match node.head() {
        Head::Function(
            Function::Exp
            | Function::Sin
            | Function::Cos
            | Function::Sinh
            | Function::Cosh
            | Function::Erf
            | Function::Erfc
            | Function::Erfi,
        ) => all(Sheet::Any),
        Head::Function(Function::LowerGamma | Function::UpperGamma) => vec![
            (node.args()[0].clone(), Sheet::Any),
            (node.args()[1].clone(), Sheet::Principal),
        ],
        _ => all(Sheet::Principal),
    }
}

/// `closed` with its divergent series `lerchphi(1, 1, z) = sum(1/(k + z))`
/// written `-digamma(z)` when their coefficients add up to 0, so that the
/// divergent parts cancel: the sum of `1/(k**2 - a**2)` from 1 to `oo` was
/// `(lerchphi(1, 1, 1 - a) - lerchphi(1, 1, a + 1))/(2*a)`, which has no
/// value (`oo - oo`) at any `a` (`_divergent_lerchphis_cancelled`).
fn divergent_lerchphis_cancelled(closed: &Basic) -> R {
    let one: Basic = int(1);
    let divergent: Vec<Basic> = closed.atoms(Some(&|n: &Basic| {
        n.is_function(Function::LerchPhi) && n.args()[0] == one && n.args()[1] == one
    }));
    if divergent.is_empty() {
        return Ok(closed.clone());
    }
    let expanded: Basic = expand_method(closed)?;
    let mut coefficients: Vec<Basic> = Vec::new();
    let mut parts: Vec<Basic> = Vec::new();
    for node in &divergent {
        let c: Basic = crate::core::expr::coeff(&expanded, node)?;
        parts.push(mul(&[c.clone(), node.clone()])?);
        coefficients.push(c);
    }
    let rest: Basic = expand_method(&sub(&expanded, &add(&parts)?)?)?;
    if divergent.iter().any(|node| rest.has(node))
        || crate::polys::polytools::cancel(&add(&coefficients)?, &[])? != Basic::zero()
    {
        return Ok(closed.clone());
    }
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in divergent {
        let value: Basic = neg(&crate::functions::special::gamma_functions::digamma(&node.args()[2])?)?;
        rules.insert(node, value);
    }
    xreplace_evaluated(closed, &rules)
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
    if is(n, Predicate::integer) == Some(false) {
        return Ok(closed.clone());
    }
    let mut parameters: Vec<Basic> = closed
        .free_symbols()
        .union(&f.free_symbols())
        .filter(|t| *t != n && *t != i)
        .cloned()
        .collect();
    parameters.sort_by_cached_key(|t| t.to_string());
    // (a sample of small values too: a branch for Abs(z) <= 1 is not taken at z = 23/5)
    let mut samples: [Rule; 2] = [Rule::new(), Rule::new()];
    for (index, s) in parameters.into_iter().enumerate() {
        samples[1].insert(s.clone(), Basic::rational(Int::ONE, Int::from(3 + index as i64))?);
        samples[0].insert(s, sample(index)?);
    }
    let defined = |e: &Basic, size: i64| -> PolyResult<bool> {
        let at_end: Rule = Rule::from([(n.clone(), int(size))]);
        for others in &samples {
            if undefined_in(&xreplace_evaluated(&xreplace_evaluated(e, others)?, &at_end)?) {
                return Ok(false);
            }
        }
        Ok(true)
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
    pieces.extend(branches_of(closed));
    piecewise(&pieces)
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

/// The rules of a substitution at a point.
type Rule = HashMap<Basic, Basic>;

/// The expressions of a value by cases under their conditions.
type Branches = Vec<(Basic, Basic)>;

/// The small integers at which the symbols of the condition of a pole are
/// sampled (`_SMALL`).
const SMALL: [i64; 10] = [3, 4, 5, 2, 1, 0, -1, -2, -3, -4];

/// The seconds given to the search for the zeros of the denominators of a
/// closed form, and to the sum at one of them (`_POINT_SECONDS`).
const POINT_SECONDS: f64 = 2.0;

fn true_() -> Basic {
    crate::core::logic::true_()
}

fn and_(parts: &[Basic]) -> Basic {
    crate::core::logic::and_(parts)
}

fn or_(parts: &[Basic]) -> Basic {
    crate::core::logic::or_(parts)
}

fn is_true(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanTrue)
}

fn is_false(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanFalse)
}

fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

fn is_equality(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}

fn is_piecewise(e: &Basic) -> bool {
    matches!(e.head(), Head::Piecewise)
}

fn has_sum(e: &Basic) -> bool {
    has(e, &|n| matches!(n.head(), Head::Sum))
}

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

/// Whether `e` is a symbol of either kind.
fn symbol_like(e: &Basic) -> bool {
    matches!(e.head(), Head::Symbol(_) | Head::Dummy(..))
}

fn symbols_of(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols().into_iter().filter(symbol_like).collect()
}

fn name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

fn by_name(symbols: BTreeSet<Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = symbols.into_iter().collect();
    found.sort_by_cached_key(name);
    found
}

fn by_sort_key(symbols: BTreeSet<Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = symbols.into_iter().collect();
    found.sort_by_cached_key(crate::core::sorting::sort_key);
    found
}

fn unevaluated_sum(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    let limit: Basic = Basic::new(Head::Tuple, vec![i.clone(), a.clone(), b.clone()]);
    crate::concrete::expr_with_limits::sum_(f, &[limit])
}

/// The branches of a value by cases, the value itself under `true`
/// otherwise.
fn branches_of(value: &Basic) -> Branches {
    if is_piecewise(value) {
        return value
            .args()
            .iter()
            .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
            .collect();
    }
    vec![(value.clone(), true_())]
}

fn piecewise(pieces: &[(Basic, Basic)]) -> R {
    crate::functions::elementary::piecewise::piecewise(pieces)
}

fn disjuncts(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::Or) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    }
}

/// `None` for the errors which the Python catches as `(PolynomialError,
/// CoercionFailed, ValueError, NotImplementedError)`.
fn polynomial_soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::NotImplemented(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `None` for a `TypeError` (a comparison of a number which is not real).
fn type_soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Type(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The tuples of `count` of the values, the last one changing first
/// (`itertools.product`).
fn choices(values: &[i64], count: usize) -> Vec<Vec<i64>> {
    let mut found: Vec<Vec<i64>> = vec![Vec::new()];
    for _ in 0..count {
        found = found
            .into_iter()
            .flat_map(|start| {
                values.iter().map(move |v| {
                    let mut longer: Vec<i64> = start.clone();
                    longer.push(*v);
                    longer
                })
            })
            .collect();
    }
    found
}

/// The point of a choice of integers for the symbols, `None` where the flags
/// of one refuse it.
fn point_of_choice(symbols: &[Basic], choice: &[i64]) -> Option<Rule> {
    let mut point: Rule = Rule::new();
    for (s, v) in symbols.iter().zip(choice) {
        let value: Basic = int(*v);
        if !allowed_value(s, &value) {
            return None;
        }
        point.insert(s.clone(), value);
    }
    Some(point)
}

/// `closed` with the quotients `gamma(u)/gamma(u + m)`, `m` an increasing
/// linear function of the symbols of the upper limit `b` and `u` with
/// another symbol which may make it a nonpositive integer, as
/// `1/RisingFactorial(u, m)`, and their inverses: defined where both gamma
/// functions have a pole. `Sum((-1)**k*binomial(n, k)/(k + z), (k, 0, n))`
/// was `gamma(n + 1)*gamma(z + 1)/(z*gamma(n + z + 1))`, undefined at `z =
/// -4`, `n = 3`, where the sum is `1/4` (`with_rising_factorials`).
pub fn with_rising_factorials(closed: &Basic, b: &Basic) -> R {
    // (the nodes inside a replaced one in the next pass: gamma(n + 1)/gamma(n) outside, gamma(z + 1)/gamma(n + z +
    // 1) inside)
    let mut closed: Basic = closed.clone();
    for _ in 0..4 {
        let replaced: Basic = rising_factorials_once(&closed, b)?;
        if replaced == closed {
            break;
        }
        closed = replaced;
    }
    Ok(closed)
}

/// One pass of [`with_rising_factorials`] (`_rising_factorials_once`).
fn rising_factorials_once(closed: &Basic, b: &Basic) -> R {
    use crate::core::function::{expand_with, Hints};
    use crate::functions::combinatorial::factorials::rf;
    let hints: Hints = Hints {
        log: false,
        func: true,
        ..Hints::DEFAULT
    };
    let ends: BTreeSet<Basic> = symbols_of(b);
    let mut rules: Rule = Rule::new();
    for node in closed.atoms(Some(&|n: &Basic| n.is_mul())) {
        let above: Vec<&Basic> = node.args().iter().filter(|a| a.is_function(Function::Gamma)).collect();
        let below: Vec<&Basic> = node.args().iter().filter(|a| is_inverse_gamma(a)).collect();
        let mut factors: Vec<Basic> = node.args().to_vec();
        for u_node in &above {
            for v_node in &below {
                let mut u: Basic = u_node.args()[0].clone();
                let v: &Basic = &v_node.args()[0].args()[0];
                let mut m: Basic = expand_method(&sub(v, &u)?)?;
                let mut inverse: bool = false;
                if let Some(shift) = as_int(&m).filter(|shift| *shift != 0 && shift.abs() <= 8) {
                    if !u.free_symbols().is_empty()
                        && !yes(&u, Predicate::positive)
                        && is(&u, Predicate::integer) != Some(false)
                        && factors.contains(u_node)
                        && factors.contains(v_node)
                    {
                        // (an integer shift: gamma(a + 1)/gamma(a - 1), in the sum of binomial(a, k)/2**k from 2 to
                        // oo, was undefined at every integer a < 0, where it is a*(a - 1))
                        factors.retain(|a| a != *u_node && a != *v_node);
                        factors.push(if shift < 0 {
                            expand_with(&rf(v, &int(-shift))?, true, hints)?
                        } else {
                            div(&int(1), &expand_with(&rf(&u, &m)?, true, hints)?)?
                        });
                        continue;
                    }
                }
                let symbols = m.free_symbols();
                if symbols.is_empty() || !symbols.is_subset(&ends) {
                    continue;
                }
                let mut slopes: Vec<Basic> = Vec::new();
                for s in symbols_of(&m) {
                    slopes.push(derivative(&m, &s)?);
                }
                let signed = |p: Predicate| {
                    slopes
                        .iter()
                        .all(|slope| slope.as_rational().is_some() && yes(slope, p))
                };
                if signed(Predicate::negative) {
                    u = v.clone();
                    m = expand_method(&neg(&m)?)?;
                    inverse = true;
                } else if !signed(Predicate::positive) {
                    continue;
                }
                if u.free_symbols().is_subset(&ends)
                    || yes(&u, Predicate::positive)
                    || is(&u, Predicate::integer) == Some(false)
                {
                    continue;
                }
                let places = (
                    factors.iter().position(|a| a == *u_node),
                    factors.iter().position(|a| a == *v_node),
                );
                let (Some(_), Some(_)) = places else { continue };
                factors.retain(|a| a != *u_node && a != *v_node);
                let rising: Basic = rf(&u, &m)?;
                factors.push(if inverse { rising } else { div(&int(1), &rising)? });
            }
        }
        if factors.len() != node.args().len() {
            rules.insert(node.clone(), mul(&factors)?);
        }
    }
    if rules.is_empty() {
        return Ok(closed.clone());
    }
    xreplace_evaluated(closed, &rules)
}

/// Whether the factor is `1/gamma(v)`.
fn is_inverse_gamma(a: &Basic) -> bool {
    a.is_pow() && a.args()[1] == int(-1) && a.args()[0].is_function(Function::Gamma)
}

/// `closed` with the quotients `lowergamma(u, w)/gamma(u + j)`, `j` an
/// integer and `u` with a symbol not in the upper limit `b` which may make it
/// a nonpositive integer, as `(1 - uppergamma(u, w)/
/// gamma(u))/RisingFactorial(u, j)`, which is regular there
/// (<https://dlmf.nist.gov/8.2.E5>). `Sum(x**k/factorial(b + k), (k, 0, oo))`
/// had the factor `b*lowergamma(b, x)/gamma(b + 1)`, which was 0 at `b = 0`,
/// where the sum is `exp(x)` (`with_regular_gammas`).
pub fn with_regular_gammas(closed: &Basic, b: &Basic) -> R {
    use crate::core::function::{expand_with, Hints};
    use crate::functions::combinatorial::factorials::rf;
    use crate::functions::special::gamma_functions::{gamma, uppergamma};
    let ends: BTreeSet<Basic> = symbols_of(b);
    let mut rules: Rule = Rule::new();
    for node in closed.atoms(Some(&|n: &Basic| n.is_mul())) {
        let lower: Vec<&Basic> = node
            .args()
            .iter()
            .filter(|a| a.is_function(Function::LowerGamma))
            .collect();
        let [lower] = lower.as_slice() else { continue };
        let (u, w): (&Basic, &Basic) = (&lower.args()[0], &lower.args()[1]);
        if u.free_symbols().is_subset(&ends) || yes(u, Predicate::positive) || is(u, Predicate::integer) == Some(false)
        {
            continue;
        }
        for over in node.args().iter().filter(|a| is_inverse_gamma(a)) {
            let shift: Basic = expand_method(&sub(&over.args()[0].args()[0], u)?)?;
            let Some(j) = as_int(&shift).filter(|j| j.abs() <= 8) else {
                continue;
            };
            let rest: Vec<Basic> = node
                .args()
                .iter()
                .filter(|a| a != lower && *a != over)
                .cloned()
                .collect();
            let rest: Basic = mul(&rest)?;
            let factor: Basic = if j < 0 {
                div(&mul(&[rest, gamma(u)?])?, &gamma(&add(&[u.clone(), shift.clone()])?)?)?
            } else {
                let hints: Hints = Hints {
                    log: false,
                    func: true,
                    ..Hints::DEFAULT
                };
                div(&rest, &expand_with(&rf(u, &shift)?, true, hints)?)?
            };
            let regular: Basic = sub(&int(1), &div(&uppergamma(u, w)?, &gamma(u)?)?)?;
            rules.insert(
                node.clone(),
                mul(&[crate::polys::polytools::cancel(&factor, &[])?, regular])?,
            );
            break;
        }
    }
    if rules.is_empty() {
        return Ok(closed.clone());
    }
    xreplace_evaluated(closed, &rules)
}

/// The zeros in `i` of the factors linear in it of the denominator of `f`
/// (of the polynomial factors of it, when `f` is no rational function of
/// `i`) (`_linear_poles`).
fn linear_poles(f: &Basic, i: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::core::expr::{as_base_exp, polynomial_like, PolynomialKind};
    let mut found: Vec<Basic> = Vec::new();
    let mut parts: Vec<Basic> = Vec::new();
    for term in terms_of(f) {
        for factor in factors_of(&term) {
            let (base, exponent) = as_base_exp(&factor)?;
            if exponent.as_rational().is_some()
                && yes(&exponent, Predicate::negative)
                && base.has(i)
                && polynomial_like(&base, std::slice::from_ref(i), PolynomialKind::Polynomial) == Some(true)
            {
                parts.push(base);
            }
        }
    }
    for part in parts {
        let factored = polynomial_soft(crate::polys::polytools::factor_list(&part, std::slice::from_ref(i)))?;
        let Some((_, factors)) = factored else { continue };
        for (factor, _) in factors {
            let slope: Basic = derivative(&factor, i)?;
            if slope.has(i) || slope == Basic::zero() {
                continue;
            }
            let quotient: Basic = div(&neg(&subs(&factor, i, &Basic::zero())?)?, &slope)?;
            let Some(root) = polynomial_soft(crate::polys::polytools::cancel(&quotient, &[]))? else {
                continue;
            };
            if !found.contains(&root) {
                found.push(root);
            }
        }
    }
    Ok(found)
}

/// The condition that one of the consecutive numbers `first, ..., last` is an
/// integer of the range from `a` to `b`, on the symbol itself when there is
/// one, with the slope 1 or -1 (`integer_in_range`).
pub fn integer_in_range(first: &Basic, last: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::assumptions::facts::element;
    use crate::core::relational::{ge, le};
    let integers: Basic = Basic::atom(Head::Integers);
    let mut subject: Basic = first.clone();
    // low <= 0 <= high
    let (low, high): (Basic, Basic) = (sub(a, last)?, sub(b, first)?);
    let symbols: Vec<Basic> = symbols_of(first).into_iter().collect();
    if let [s] = symbols.as_slice() {
        let slope: Basic = derivative(first, s)?;
        let rest: Basic = subs(first, s, &Basic::zero())?;
        let rising: bool = slope == int(1);
        if (rising || slope == int(-1)) && rest.is_integer_value() {
            subject = s.clone();
            if !a.free_symbols().contains(s) && !b.free_symbols().contains(s) {
                let shift: Basic = expand_method(&sub(last, first)?)?;
                let (lower, upper): (Basic, Basic) = if rising {
                    (
                        ge(s, &expand_method(&sub(&sub(a, &rest)?, &shift)?)?)?,
                        if is_infinity(b) {
                            true_()
                        } else {
                            le(s, &expand_method(&sub(b, &rest)?)?)?
                        },
                    )
                } else {
                    (
                        le(s, &expand_method(&sub(&add(&[rest.clone(), shift])?, a)?)?)?,
                        if is_infinity(b) {
                            true_()
                        } else {
                            ge(s, &expand_method(&sub(&rest, b)?)?)?
                        },
                    )
                };
                return Ok(and_(&[element(s, &integers)?, lower, upper]));
            }
        }
    }
    let above: Basic = if is_infinity(b) {
        true_()
    } else {
        ge(&expand_method(&high)?, &Basic::zero())?
    };
    Ok(and_(&[
        element(&subject, &integers)?,
        le(&expand_method(&low)?, &Basic::zero())?,
        above,
    ]))
}

/// The condition on the parameters under which `f` has a pole at an integer
/// of the range (of the poles of [`linear_poles`]) (`_pole_condition`).
fn pole_condition(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    let mut roots: Vec<Basic> = linear_poles(f, i)?;
    if let Some(start) = as_int(a) {
        // the first one in the range
        let inside: Option<i64> = roots.iter().filter_map(as_int).filter(|r| *r >= start).min();
        if roots.iter().any(|root| root.is_integer_value()) {
            roots.retain(|root| !root.is_integer_value());
            roots.extend(inside.map(int));
        }
    }
    let after = |other: &Basic, root: &Basic| -> R { expand_method(&sub(other, root)?) };
    if is_infinity(b) {
        // the last one of those which differ by integers
        let mut last: Vec<Basic> = Vec::new();
        for root in &roots {
            let mut followed: bool = false;
            for other in &roots {
                let difference: Basic = after(other, root)?;
                followed = followed || (yes(&difference, Predicate::positive) && yes(&difference, Predicate::integer));
            }
            if !followed {
                last.push(root.clone());
            }
        }
        roots = last;
    }
    let one: Basic = int(1);
    let mut clusters: Vec<Vec<Basic>> = Vec::new();
    for root in roots {
        // the poles r, r + 1, ..., r + m have one condition
        let mut merged: Vec<Basic> = vec![root.clone()];
        let mut apart: Vec<Vec<Basic>> = Vec::new();
        for cluster in clusters {
            if after(&root, &cluster[cluster.len() - 1])? == one {
                let mut longer: Vec<Basic> = cluster;
                longer.extend(merged);
                merged = longer;
            } else if after(&cluster[0], &root)? == one {
                merged.extend(cluster);
            } else {
                apart.push(cluster);
            }
        }
        apart.push(merged);
        clusters = apart;
    }
    let mut conditions: Vec<Basic> = Vec::new();
    for cluster in clusters {
        // (a pole which is no real number: none)
        conditions.extend(type_soft(integer_in_range(
            &cluster[0],
            &cluster[cluster.len() - 1],
            a,
            b,
        ))?);
    }
    Ok(or_(&conditions))
}

/// The conditions on the parameters under which a gamma function `gamma(i +
/// c)` (or factorial) which is a factor of a term of `f` has a pole at the
/// lower limit `a` (`_gamma_poles`).
fn gamma_poles(f: &Basic, i: &Basic, a: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for term in terms_of(f) {
        for factor in factors_of(&term) {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            let factorial: bool = base.is_function(Function::Factorial);
            if !(factorial || base.is_function(Function::Gamma))
                || !exponent.is_integer_value()
                || yes(&exponent, Predicate::negative)
            {
                continue;
            }
            let u: Basic = add(&[base.args()[0].clone(), int(i64::from(factorial))])?;
            if derivative(&u, i)? != int(1) {
                continue;
            }
            let start: Basic = neg(&expand_method(&subs(&u, i, a)?)?)?;
            found.extend(type_soft(integer_in_range(
                &start,
                &start,
                &Basic::zero(),
                &Basic::oo(),
            ))?);
        }
    }
    Ok(found)
}

/// Whether the term of `f` at `i = j` is undefined at `point`: `nan` or `zoo`
/// with the index substituted first, or with the index and the point
/// substituted together (`k*binomial(n, k)/(k + z)` at `k = 0`, `z = 0` is
/// `0/0`; the index first gives `0`, and the point first `binomial(n, k)`,
/// the factor `k` cancelled) (`_undefined_term`).
fn undefined_term(f: &Basic, i: &Basic, j: &Basic, point: &Rule) -> PolyResult<bool> {
    if undefined_in(&value_at(&term_at(f, i, j)?, point)?) {
        return Ok(true);
    }
    let mut together: Rule = point.clone();
    together.insert(i.clone(), j.clone());
    Ok(undefined_in(&value_at(f, &together)?))
}

/// Whether `value` is a number at one of a few small values of the symbols
/// where `condition` holds and `f` has an undefined term in the range from
/// `a` to `b` (`_hidden_at`).
fn hidden_at(value: &Basic, condition: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let symbols: Vec<Basic> = by_sort_key(symbols_of(condition));
    if symbols.len() > 3 {
        return Ok(false);
    }
    let mut found: usize = 0;
    for choice in choices(&SMALL, symbols.len()) {
        let Some(point) = point_of_choice(&symbols, &choice) else {
            continue;
        };
        if !is_true(&xreplace_evaluated(condition, &point)?) {
            continue;
        }
        let at: Basic = xreplace_evaluated(value, &point)?;
        if !undefined_in(&at) && !has_sum(&at) {
            let Some(first) = as_int(&xreplace_evaluated(a, &point)?) else {
                return Ok(true);
            };
            let length: i64 = match as_int(&xreplace_evaluated(b, &point)?) {
                Some(last) => (last - first + 1).min(12),
                None => 12,
            };
            for j in 0..length {
                if undefined_term(f, i, &int(first + j), &point)? {
                    return Ok(true);
                }
            }
        }
        found += 1;
        if found >= 40 {
            break;
        }
    }
    Ok(false)
}

/// The conditions on the parameters under which a term of `f` divides by a
/// `binomial(i + c, i)` which is 0 at an integer `i` of the range from `a >=
/// 0` to `b`: those `i >= -c` for a negative integer `c` (`_binomial_poles`).
fn binomial_poles(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    if !as_int(a).is_some_and(|start| start >= 0) {
        return Ok(found);
    }
    for term in terms_of(f) {
        for factor in factors_of(&term) {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            if !base.is_function(Function::Binomial)
                || !exponent.is_integer_value()
                || !yes(&exponent, Predicate::negative)
                || base.args()[1] != *i
            {
                continue;
            }
            let c: Basic = expand_method(&sub(&base.args()[0], i)?)?;
            if c.has(i) {
                continue;
            }
            let first: Basic = neg(&c)?;
            found.extend(type_soft(integer_in_range(&first, &first, &int(1), b))?);
        }
    }
    Ok(found)
}

/// Whether `value` is undefined at one of a few small values of the symbols
/// where `condition` holds and the terms of `f` from `a` to `b` (at least
/// one, or none with `empty`) are defined (`_undefined_before_the_pole`).
fn undefined_before_the_pole(
    value: &Basic,
    condition: &Basic,
    f: &Basic,
    i: &Basic,
    a: &Basic,
    b: &Basic,
    empty: bool,
) -> PolyResult<bool> {
    let mut wanted: BTreeSet<Basic> = symbols_of(condition);
    wanted.extend(symbols_of(b));
    let symbols: Vec<Basic> = by_sort_key(wanted);
    let Some(first) = as_int(a).filter(|_| symbols.len() <= 3) else {
        return Ok(false);
    };
    for choice in choices(&[-1, -2, -3, -4, 0, 1, 2, 3], symbols.len()) {
        let Some(point) = point_of_choice(&symbols, &choice) else {
            continue;
        };
        let Some(last) = as_int(&xreplace_evaluated(b, &point)?) else {
            continue;
        };
        if last < first - i64::from(empty) || !is_true(&xreplace_evaluated(condition, &point)?) {
            continue;
        }
        let at: Basic = xreplace_evaluated(value, &point)?;
        if !undefined_in(&at) || has_sum(&at) {
            continue;
        }
        let mut defined: bool = true;
        for j in first..=last {
            defined = defined && !undefined_in(&value_at(&term_at(f, i, &int(j))?, &point)?);
        }
        if defined {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `value`, a closed form of the sum of `f` from `a` to `b`, with the
/// unevaluated sum for the parameters which put a pole of `f` at an integer
/// of the range, when `value` is a number at some of them; the sum itself
/// when a pole is there whatever the parameters (`nan` between two integers,
/// as the sum of the terms). With `undefined` also for those which put it at
/// an integer beyond the range, when `value` is undefined at some of them
/// (`with_pole_cases`).
pub fn with_pole_cases(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic, undefined: bool) -> R {
    if matches!(a.head(), Head::NegativeInfinity | Head::Infinity) || undefined_in(value) {
        return Ok(value.clone());
    }
    // (hyper((-n, z), (z + 1,), -1), the sum of binomial(n, k)*z/(k + z), is another one at z = -n - 1, where a
    // lower parameter is the upper one which ends the series)
    let last: Basic = if has(value, &|n| matches!(n.head(), Head::Hyper)) {
        add(&[b.clone(), int(1)])?
    } else {
        b.clone()
    };
    let mut condition: Basic = pole_condition(f, i, a, &last)?;
    if is_false(&condition) || !hidden_at(value, &condition, f, i, a, b)? {
        condition = or_(&[]);
    }
    if undefined && !is_infinity(b) {
        // lerchphi(1, 2, z + 1) - lerchphi(1, 2, n + z + 1), the sum of 1/(k + z)**2 from 1 to n, is undefined for
        // every integer z < 0, and the sum is not for n < -z
        let beyond: Basic = pole_condition(f, i, a, &Basic::oo())?;
        if !is_false(&beyond) && !is_true(&beyond) && undefined_before_the_pole(value, &beyond, f, i, a, b, false)? {
            condition = beyond;
        }
    }
    for others in [or_(&gamma_poles(f, i, a)?), or_(&binomial_poles(f, i, a, b)?)] {
        // (the empty sum: ((n + z)*gamma(n + z)/gamma(n + 1) - gamma(z + 1))/z, the sum of gamma(k + z)/gamma(k + 1)
        // from 1 to n, was undefined at n = 0 for every integer z < 0)
        if !is_false(&others)
            && (hidden_at(value, &others, f, i, a, b)?
                || (undefined && !is_true(&others) && undefined_before_the_pole(value, &others, f, i, a, b, true)?))
        {
            condition = or_(&[condition, others]);
        }
    }
    if is_false(&condition) {
        return Ok(value.clone());
    }
    if is_true(&condition) && a.is_integer_value() && b.is_integer_value() {
        return Ok(Basic::nan());
    }
    // (the cases of the value side by side: those of a nested Piecewise had no cases at the isolated values)
    let mut pieces: Branches = vec![(unevaluated_sum(f, i, a, b)?, condition)];
    pieces.extend(branches_of(value));
    piecewise(&pieces)
}

/// The powers of `0` with an exponent in `k` in `term` (`zero_powers`).
pub fn zero_powers(term: &Basic, k: &Basic) -> Vec<Basic> {
    term.preorder()
        .into_iter()
        .filter(|node| node.is_pow() && yes(&node.args()[0], Predicate::zero) && node.args()[1].has(k))
        .collect()
}

/// The sum of `term` from `lower` to `upper` when its powers `0**(c*k + d)`
/// (`c` a positive integer, `d` a rational number) are `0` over the range
/// except at the lower limit, where the exponent may vanish: the sum of
/// `term` with them written `0`, and the term at the lower limit, where they
/// are `1`, for its own; `None` when a power is not of this form or is
/// infinite somewhere in the range (`sum_of_zero_powers`).
pub fn sum_of_zero_powers(term: &Basic, k: &Basic, lower: &Basic, upper: &Basic) -> OptR {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if !lower.is_integer_value() {
        return Ok(None);
    }
    let mut zeroed: Rule = Rule::new();
    let mut at_lower: bool = false;
    for power in zero_powers(term, k) {
        let exponent: &Basic = &power.args()[1];
        if polynomial_like(exponent, std::slice::from_ref(k), PolynomialKind::Polynomial) != Some(true) {
            return Ok(None);
        }
        let polynomial = crate::polys::polytools::Poly::new(exponent, std::slice::from_ref(k))?;
        if polynomial.degree(0)? != 1 {
            return Ok(None);
        }
        let coefficients: Vec<Basic> = polynomial.all_coeffs()?;
        let (c, d): (&Basic, &Basic) = (&coefficients[0], &coefficients[1]);
        if !c.is_integer_value() || !yes(c, Predicate::positive) || d.as_rational().is_none() {
            return Ok(None);
        }
        let vanishing: Basic = div(&neg(d)?, c)?;
        if is_true(&crate::core::relational::gt(&vanishing, lower)?) {
            // 0 to a negative power inside the range
            return Ok(None);
        }
        at_lower = at_lower || vanishing == *lower;
        zeroed.insert(power.clone(), Basic::zero());
    }
    let rest: Basic = xreplace_evaluated(term, &zeroed)?;
    let mut value: Basic = if rest == Basic::zero() {
        // (not 0*oo, for an infinite sum)
        Basic::zero()
    } else if rest.has(k) {
        crate::concrete::summations::summation(&rest, &(k.clone(), lower.clone(), upper.clone()))?
    } else {
        mul(&[rest.clone(), add(&[sub(upper, lower)?, int(1)])?])?
    };
    if at_lower {
        value = add(&[value, subs(term, k, lower)?, neg(&subs(&rest, k, lower)?)?])?;
    }
    Ok(Some(value))
}

/// `high >= low` (`_reaches`).
fn reaches(low: &Basic, high: &Basic) -> R {
    use crate::core::relational::ge;
    let length: Basic = expand_method(&sub(high, low)?)?;
    if yes(&length, Predicate::infinite) || yes(&length, Predicate::nonnegative) {
        return Ok(true_());
    }
    if yes(&length, Predicate::extended_real) {
        return ge(high, low);
    }
    ge(&crate::functions::elementary::complexes::re(high)?, low)
}

/// The sum of `term`, the summand at the `point`, as cases under the
/// equations of the point: the value where it is found, the unevaluated sum
/// where it is not. The value of a sum of powers `0**k` is that of its terms,
/// from the first one to a last one: the unevaluated sum is left for an upper
/// limit below the lower one (below that of the empty sum, where the first
/// term has no power `0**0`) (`_cases_at`).
fn cases_at(term: &Basic, i: &Basic, low: &Basic, high: &Basic, point: &Point) -> PolyResult<Branches> {
    use crate::special_values::{flattened, point_condition};
    use crate::timeout::attempt_within;
    let left: Basic = unevaluated_sum(term, i, low, high)?;
    let powers: Vec<Basic> = zero_powers(term, i);
    let mut condition: Basic = true_();
    let value: Option<Basic> = if *term == Basic::zero() {
        Some(Basic::zero())
    } else if !powers.is_empty() {
        let mut ones: bool = false;
        for power in &powers {
            ones = ones || subs(power, i, low)? == int(1);
        }
        condition = if ones {
            reaches(low, high)?
        } else {
            reaches(&sub(low, &int(1))?, high)?
        };
        attempt_within(Some(POINT_SECONDS), || sum_of_zero_powers(term, i, low, high))?.flatten()
    } else if term.has(i) {
        attempt_within(Some(POINT_SECONDS), || {
            crate::concrete::summations::eval_sum(term, &(i.clone(), low.clone(), high.clone()), true)
        })?
        .flatten()
    } else {
        Some(mul(&[term.clone(), add(&[sub(high, low)?, int(1)])?])?)
    };
    let Some(value) = value.filter(|v| !undefined_in(v)) else {
        return Ok(vec![(left, point_condition(point)?)]);
    };
    let mut cases: Branches = flattened(&value, point)?
        .into_iter()
        .map(|(e, holds, _)| (e, and_(&[holds, condition.clone()])))
        .collect();
    if !is_true(&condition) {
        cases.push((left, point_condition(point)?));
    }
    Ok(cases)
}

/// The value of a symbol of `b` with `b = a - 1 + terms`, allowed by its
/// flags (`_last_of_the_sum`; the last of the empty sum for `terms = 0`).
fn last_of_the_sum(a: &Basic, b: &Basic, terms: i64) -> PolyResult<Option<(Basic, Basic)>> {
    let length: Basic = expand_method(&add(&[b.clone(), neg(a)?, int(1 - terms)])?)?;
    for s in by_sort_key(symbols_of(b)) {
        let slope: Basic = derivative(&length, &s)?;
        if slope.as_rational().is_none() || slope == Basic::zero() {
            continue;
        }
        let point: Basic = expand_method(&sub(&s, &div(&length, &slope)?)?)?;
        if !point.free_symbols().contains(&s) {
            return Ok(if allowed_value(&s, &point) {
                Some((s, point))
            } else {
                None
            });
        }
    }
    Ok(None)
}

/// Whether `closed` at the parameters `rule` is undefined at the `end` where
/// the sum is empty, the substitutions made in one order or in the other
/// (`_bad_at_the_empty_sum`).
fn bad_at_the_empty_sum(closed: &Basic, rule: &Rule, end: &(Basic, Basic)) -> PolyResult<bool> {
    let at_end: Rule = Rule::from([end.clone()]);
    for (first, second) in [(rule, &at_end), (&at_end, rule)] {
        let mut then: Rule = Rule::new();
        for (s, e) in second {
            then.insert(s.clone(), xreplace_evaluated(e, first)?);
        }
        if undefined_in(&xreplace_evaluated(&xreplace_evaluated(closed, first)?, &then)?) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `closed` at the parameters `rule` and the `end` of the range, the
/// substitutions made in one order or in the other, is a number other than
/// the sum `direct` (`_other_at_the_end`).
fn other_at_the_end(closed: &Basic, rule: &Rule, end: &(Basic, Basic), direct: &Basic) -> PolyResult<bool> {
    let at_end: Rule = Rule::from([end.clone()]);
    for (first, second) in [(rule, &at_end), (&at_end, rule)] {
        let at: Basic = at_both_in_order(closed, first, second)?;
        if at.free_symbols().is_empty() && !undefined_in(&at) && expand_method(&sub(&at, direct)?)? != Basic::zero() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `closed` with the substitution `first`, then `second` (whose values take
/// `first` too).
fn at_both_in_order(closed: &Basic, first: &Rule, second: &Rule) -> R {
    let mut then: Rule = Rule::new();
    for (s, e) in second {
        then.insert(s.clone(), xreplace_evaluated(e, first)?);
    }
    xreplace_evaluated(&xreplace_evaluated(closed, first)?, &then)
}

/// Whether `value` is a number other than the sum of `f` for an upper limit
/// `b = a - 1` (0), `a - 2` or `a - 3` (`-(f(b + 1) + ... + f(a - 1))`,
/// Karr's convention), the other symbols at sample values, or at 0, -1 or 1
/// for the empty sum (`RisingFactorial(z + 1, n)/factorial(n)` is 1 at `z =
/// 0` for every `n`). A value which is undefined there is not wrong, unless
/// `undefined` (`_wrong_below_the_range`).
fn wrong_below_the_range(
    value: &Basic,
    f: &Basic,
    i: &Basic,
    a: &Basic,
    b: &Basic,
    undefined: bool,
) -> PolyResult<bool> {
    use crate::concrete::summations::numerically_different;
    for below in 0..3i64 {
        let Some(end) = last_of_the_sum(a, &add(&[b.clone(), int(below)])?, 0)? else {
            return Ok(false);
        };
        let at_end: Rule = Rule::from([end.clone()]);
        let mut terms: Vec<Basic> = Vec::new();
        for t in 1..=below {
            terms.push(term_at(f, i, &sub(a, &int(t))?)?);
        }
        let direct: Basic = value_at(&neg(&add(&terms)?)?, &at_end)?;
        let at: Basic = value_at(value, &at_end)?;
        if !undefined_in(&direct)
            && (undefined || !undefined_in(&at))
            && at != direct
            && numerically_different(&at, &direct)
        {
            return Ok(true);
        }
        if below > 0 {
            continue;
        }
        let of_limit = b.free_symbols();
        let others: BTreeSet<Basic> = symbols_of(value)
            .into_iter()
            .filter(|s| !of_limit.contains(s))
            .collect();
        for s in by_name(others) {
            for number in [int(0), int(-1), int(1)] {
                if !allowed_value(&s, &number) {
                    continue;
                }
                let rule: Rule = Rule::from([(s.clone(), number)]);
                let at_both: Rule = Rule::from([(end.0.clone(), xreplace_evaluated(&end.1, &rule)?)]);
                let at: Basic = value_at(&value_at(value, &rule)?, &at_both)?;
                if !undefined_in(&at) && numerically_different(&at, &Basic::zero()) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// The terms below the lower limit at which a summand is looked at for one which
/// is undefined whatever the parameters (`_TERMS_BELOW`).
const TERMS_BELOW: i64 = 12;

/// The farthest integer pole of a summand below the lower limit which is looked
/// at (`_FARTHEST_POLE_BELOW`).
const FARTHEST_POLE_BELOW: i64 = 40;

/// The least `t >= 1` such that the term of `f` at `i = a - t` is undefined
/// (`nan` or `zoo`, the index substituted first) for every value of the
/// parameters, among the first terms below `a` and the integer poles of `f` not
/// far below it; `None` when none is found (`_first_undefined_below`).
fn first_undefined_below(f: &Basic, i: &Basic, a: &Basic) -> PolyResult<Option<i64>> {
    let mut candidates: BTreeSet<i64> = (1..=TERMS_BELOW).collect();
    if let Some(start) = as_int(a) {
        for root in linear_poles(f, i)? {
            let distance: Option<i64> = as_int(&root).and_then(|r| start.checked_sub(r));
            candidates.extend(distance.filter(|d| (1..=FARTHEST_POLE_BELOW).contains(d)));
        }
    }
    for t in candidates {
        if undefined_in(&term_at(f, i, &sub(a, &int(t))?)?) {
            return Ok(Some(t));
        }
    }
    Ok(None)
}

/// The condition `b >= c` under which `value`, a closed form of the sum of `f`
/// from `a` to `b`, has the value of the sum, when it is a number at an upper
/// limit below `a` where a term of the reversed range is undefined whatever the
/// parameters, so that the sum is: by Karr's convention the sum up to `b < a -
/// 1` is `-(f(b + 1) + ... + f(a - 1))`. `c` is the first undefined term `a - t`
/// when `value` has the value of the sum at every upper limit from `a - 1` down
/// to it (or is undefined there, a point which gets a case of its own
/// afterwards), the first limit where it has another value otherwise. Only for
/// an integer symbol of `b`: a symbol which is no integer has these values at
/// isolated points where the sum is not defined, which get no case. `None` when
/// `value` is not shown to be a number there (`_defined_down_to`).
fn defined_down_to(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> OptR {
    use crate::concrete::summations::numerically_different;
    use crate::core::relational::ge;
    let Some(t) = first_undefined_below(f, i, a)? else {
        return Ok(None);
    };
    let mut shown: bool = false;
    for further in 0..3i64 {
        let Some(end) = last_of_the_sum(a, b, -t - further)?.filter(|end| yes(&end.0, Predicate::integer)) else {
            return Ok(None);
        };
        if !undefined_in(&value_at(value, &Rule::from([end]))?) {
            shown = true;
            break;
        }
    }
    if !shown {
        return Ok(None);
    }
    for below in 0..t {
        // (the upper limit a - 1 - below, whose reversed range has the terms from a - below on, all defined)
        let Some(end) = last_of_the_sum(a, b, -below)? else {
            return ge(b, a).map(Some);
        };
        let at_end: Rule = Rule::from([end]);
        let mut terms: Vec<Basic> = Vec::new();
        for u in 1..=below {
            terms.push(term_at(f, i, &sub(a, &int(u))?)?);
        }
        let direct: Basic = value_at(&neg(&add(&terms)?)?, &at_end)?;
        let at: Basic = value_at(value, &at_end)?;
        if undefined_in(&at) {
            // (an isolated value where the closed form is undefined and the sum is not gets a case of its own
            // afterwards: the empty sum at n = 0 of (-1)**k*binomial(n, k)/(k + 2) from 0 to n - 1)
            continue;
        }
        if at != direct && expand_method(&sub(&at, &direct)?)? != Basic::zero() && numerically_different(&at, &direct) {
            return ge(b, &sub(a, &int(below))?).map(Some);
        }
    }
    ge(b, &sub(a, &int(t))?).map(Some)
}

/// `value`, a closed form of the sum of `f` from `a` to `b`, on the condition
/// `b >= a` and the unevaluated sum elsewhere, when it is shown not to be the
/// sum for an upper limit below the lower one (the empty sum, 0, or one of
/// Karr's convention); with `undefined` also when it is no number there and
/// the sum is one.
///
/// A closed form which is a number where a term of the reversed range is
/// undefined whatever the parameters, so that the sum is, is not its value there
/// either: for an integer symbol of `b` it is given on the condition `b >= c`,
/// `c` the first such term (or `a`), and the unevaluated sum below
/// ([`defined_down_to`]). The sum of `(-1)**k*binomial(n, k)/(k + 1)` from 0 to
/// `n` was `1/(n + 1)`, `-1` at `n = -2`, where it is minus the term at `k =
/// -1`, `0/0` (`with_range_condition`).
pub fn with_range_condition(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic, undefined: bool) -> R {
    let mut reached: Basic = reaches(a, b)?;
    let branches: Branches = branches_of(value);
    if is_true(&reached) || is_false(&reached) || (branches.len() > 1 && has_sum(&branches[branches.len() - 1].0)) {
        // (a value by cases on the upper limit has those of eval_sum_hyper)
        return Ok(value.clone());
    }
    if !wrong_below_the_range(value, f, i, a, b, undefined)? {
        let Some(down_to) = defined_down_to(value, f, i, a, b)? else {
            return Ok(value.clone());
        };
        reached = down_to;
    }
    let of_limit = b.free_symbols();
    let mut pieces: Branches = Vec::new();
    for (e, condition) in branches {
        // (the cases Eq(n, 0), ... were computed there, also those Eq(n, -2) | Eq(n, -1) of several points)
        let kept: bool =
            disjuncts(&condition).iter().all(is_equality) && !condition.free_symbols().is_disjoint(&of_limit);
        let condition: Basic = if kept {
            condition
        } else {
            and_(&[condition, reached.clone()])
        };
        pieces.push((e, condition));
    }
    pieces.push((unevaluated_sum(f, i, a, b)?, true_()));
    piecewise(&pieces)
}

/// The sum of the terms of `f` from `a` to `b` after the substitution `rule`,
/// when the range has then a number of terms (at most 20) and each of them is
/// defined; `None` otherwise (`_sum_at`).
fn sum_at(f: &Basic, i: &Basic, a: &Basic, b: &Basic, rule: &Rule) -> OptR {
    let (low, high): (Basic, Basic) = (xreplace_evaluated(a, rule)?, xreplace_evaluated(b, rule)?);
    let Some(length) = as_int(&expand_method(&sub(&high, &low)?)?).filter(|l| (-10..=20).contains(l)) else {
        return Ok(None);
    };
    // (the index first: binomial(-1, k) is zoo for a symbol k)
    let reversed: bool = length < -1;
    let mut terms: Vec<Basic> = Vec::new();
    for j in if reversed { 1..-length } else { 0..length + 1 } {
        let at: Basic = add(&[if reversed { high.clone() } else { low.clone() }, int(j)])?;
        terms.push(value_at(&term_at(f, i, &at)?, rule)?);
    }
    let total: Basic = add(&terms)?;
    let value: Basic = if reversed { neg(&total)? } else { total };
    Ok(Some(value).filter(|v| !undefined_in(v)))
}

/// `value`, a closed form of the sum of `f` from `a` to `b` which is a sum of
/// multiples of the sums of its terms, each by cases: the cases of the whole
/// sum. The terms have cases `Eq(n, c)` on the limit, where the sum is
/// computed again, then one closed form on its condition and the unevaluated
/// sum; `value` for any other one (`joined_cases`).
pub fn joined_cases(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    let mut pieces: Vec<Basic> = value.atoms(Some(&is_piecewise));
    if is_piecewise(value) || pieces.is_empty() {
        return Ok(value.clone());
    }
    pieces.sort_by_cached_key(|p| p.to_string());
    let of_limit = b.free_symbols();
    let mut points: Vec<Basic> = Vec::new();
    let mut cases: Branches = Vec::new();
    let mut closed: Rule = Rule::new();
    let mut conditions: Vec<Basic> = Vec::new();
    for piece in pieces {
        let pairs: Branches = branches_of(&piece);
        let count: usize = pairs.len();
        if count < 2 || !is_true(&pairs[count - 1].1) || !matches!(pairs[count - 1].0.head(), Head::Sum) {
            return Ok(value.clone());
        }
        for (_, condition) in &pairs[..count - 2] {
            for c in disjuncts(condition) {
                if !is_equality(&c) || !symbol_like(&c.args()[0]) || !of_limit.contains(&c.args()[0]) {
                    return Ok(value.clone());
                }
                if points.contains(&c) {
                    continue;
                }
                let rule: Rule = Rule::from([(c.args()[0].clone(), c.args()[1].clone())]);
                let Some(at) = sum_at(f, i, a, b, &rule)? else {
                    return Ok(value.clone());
                };
                points.push(c.clone());
                cases.push((at, c));
            }
        }
        let (general, condition) = &pairs[count - 2];
        if has(general, &is_piecewise) || has_sum(general) {
            return Ok(value.clone());
        }
        closed.insert(piece.clone(), general.clone());
        if !conditions.contains(condition) {
            conditions.push(condition.clone());
        }
    }
    let whole: Basic = xreplace_evaluated(value, &closed)?;
    if has(&whole, &is_piecewise) || has_sum(&whole) || undefined_in(&whole) {
        return Ok(value.clone());
    }
    cases.push((whole, and_(&conditions)));
    cases.push((unevaluated_sum(f, i, a, b)?, true_()));
    piecewise(&cases)
}

/// `(n, c)` when `condition` is `n >= c`, or holds when this does, for an
/// integer symbol `n` of `high` (`_bound_below`).
fn bound_below(condition: &Basic, high: &Basic) -> Option<(Basic, i64)> {
    let of_limit = high.free_symbols();
    for c in disjuncts(condition) {
        let strict: bool = match c.head() {
            Head::Relational(RelOp::Ge) => false,
            Head::Relational(RelOp::Gt) => true,
            _ => continue,
        };
        let (n, bound): (&Basic, &Basic) = (&c.args()[0], &c.args()[1]);
        if symbol_like(n) && yes(n, Predicate::integer) && of_limit.contains(n) {
            if let Some(bound) = as_int(bound) {
                return Some((n.clone(), bound + i64::from(strict)));
            }
        }
    }
    None
}

/// `value`, a closed form of the sum of `f` from `a` to `b` under a condition
/// which holds for `n >= c`, for an integer `n` of `b` which is not negative:
/// the closed form without its condition and the sums at `n = 0, ..., c - 1`
/// where it is not shown to have their value. Under a condition `(n >= 0) &
/// ((n >= c) | ...)` the same, the closed form for `n >= 0`
/// (`with_cases_below_a_bound`).
pub fn with_cases_below_a_bound(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::core::relational::{eq, ge};
    let pairs: Branches = branches_of(value);
    let count: usize = pairs.len();
    if !is_piecewise(value)
        || count < 2
        || !is_true(&pairs[count - 1].1)
        || !matches!(pairs[count - 1].0.head(), Head::Sum)
    {
        return Ok(value.clone());
    }
    let (closed, condition) = &pairs[count - 2];
    if has(closed, &is_piecewise) || has_sum(closed) {
        return Ok(value.clone());
    }
    let conjuncts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let found: Vec<(Basic, i64)> = conjuncts.iter().filter_map(|c| bound_below(c, b)).collect();
    if found.is_empty() || found.len() < conjuncts.len() || found.iter().any(|(s, _)| *s != found[0].0) {
        return Ok(value.clone());
    }
    let n: &Basic = &found[0].0;
    let bound: i64 = found.iter().map(|(_, v)| *v).fold(i64::MIN, i64::max);
    // (the values for which there is something to show: n >= 0 by the flags, or by a conjunct)
    let mut stated: bool = false;
    let start: Option<i64> = if yes(n, Predicate::nonnegative) {
        Some(i64::from(yes(n, Predicate::positive)))
    } else {
        let least: Option<i64> = conjuncts
            .iter()
            .zip(&found)
            .filter(|(c, _)| !matches!(c.head(), Head::Or))
            .map(|(_, (_, v))| *v)
            .max();
        stated = least.is_some();
        least
    };
    let Some(mut start) = start.filter(|start| bound - start <= 8) else {
        return Ok(value.clone());
    };
    loop {
        if !stated {
            break;
        }
        // (the closed form for n >= 1 may hold down to the sum of one term; not to the empty one, where
        // RisingFactorial(z + 1, n)/gamma(n + 1) is 0 for a symbol z and undefined at z = 0)
        let below: Rule = Rule::from([(n.clone(), int(start - 1))]);
        let length: Basic = xreplace_evaluated(&sub(b, a)?, &below)?;
        if !as_int(&length).is_some_and(|l| l >= 0) {
            break;
        }
        let Some(direct) = sum_at(f, i, a, b, &below)? else {
            break;
        };
        if expand_method(&sub(&xreplace_evaluated(closed, &below)?, &direct)?)? != Basic::zero() {
            break;
        }
        start -= 1;
    }
    let mut cases: Branches = pairs[..count - 2].to_vec();
    if !cases.iter().all(|(_, given)| disjuncts(given).iter().all(is_equality)) {
        return Ok(value.clone());
    }
    for v in start..bound {
        let at_v: Basic = eq(n, &int(v))?;
        if cases.iter().any(|(_, given)| disjuncts(given).contains(&at_v)) {
            continue;
        }
        let rule: Rule = Rule::from([(n.clone(), int(v))]);
        let Some(direct) = sum_at(f, i, a, b, &rule)? else {
            return Ok(value.clone());
        };
        let at: Basic = xreplace_evaluated(closed, &rule)?;
        if undefined_in(&at) || expand_method(&sub(&at, &direct)?)? != Basic::zero() {
            cases.push((direct, at_v));
        }
    }
    if stated {
        cases.push((closed.clone(), ge(n, &int(start))?));
        cases.push(pairs[count - 1].clone());
    } else {
        cases.push((closed.clone(), true_()));
    }
    piecewise(&cases)
}

/// `value`, a closed form of the sum of `f` from `a` to `b`, with a case for
/// the parameter at which the base of a power in the limit vanishes and the
/// small limits for which the value is undefined (the exponent is negative),
/// from that of the empty sum on (`with_cases_at_zero_powers`).
pub fn with_cases_at_zero_powers(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::core::relational::eq;
    let branches: Branches = branches_of(value);
    let of_limit = b.free_symbols();
    let mut cases: Branches = Vec::new();
    let mut known: Vec<Basic> = Vec::new();
    // (the limits with no term, one, two and three terms)
    let mut ends: Vec<(Basic, Basic)> = Vec::new();
    for terms in 0..4 {
        ends.extend(last_of_the_sum(a, b, terms)?);
    }
    for (position, (closed, _)) in branches.iter().enumerate() {
        if has_sum(closed) {
            continue;
        }
        let mut powers: Vec<Basic> = closed.atoms(Some(&|n: &Basic| {
            n.is_pow() && !n.args()[1].free_symbols().is_disjoint(&of_limit)
        }));
        powers.sort_by_cached_key(|p| p.to_string());
        for power in powers {
            let base: &Basic = &power.args()[0];
            for s in by_name(symbols_of(base)) {
                let slope: Basic = derivative(base, &s)?;
                if of_limit.contains(&s) || slope.as_rational().is_none() || slope == Basic::zero() {
                    continue;
                }
                let zero: Basic = expand_method(&sub(&s, &div(base, &slope)?)?)?;
                if zero.as_rational().is_none() || !allowed_value(&s, &zero) {
                    break;
                }
                let rule: Rule = Rule::from([(s.clone(), zero.clone())]);
                for end in &ends {
                    let mut both: Rule = rule.clone();
                    both.insert(end.0.clone(), end.1.clone());
                    let at_both: Basic = and_(&[eq(&end.0, &end.1)?, eq(&s, &zero)?]);
                    if known.contains(&at_both) || !may_be_taken(&branches, position, &both)? {
                        continue;
                    }
                    // (also a number other than the sum: (1 - a**(-n - 1))/(1 - 1/a), the sum of a**(-k) from 0 to
                    // n, was 0 at a = 0, n = 0, the parameter substituted first, where the sum is 1)
                    let bad: bool = bad_at_the_empty_sum(closed, &rule, end)?;
                    if let Some(direct) = sum_at(f, i, a, b, &both)? {
                        if bad || other_at_the_end(closed, &rule, end, &direct)? {
                            known.push(at_both.clone());
                            cases.push((direct, at_both));
                        }
                    }
                }
                break;
            }
        }
    }
    if cases.is_empty() {
        return Ok(value.clone());
    }
    cases.extend(branches);
    piecewise(&cases)
}

/// Whether `e` has an infinity (`_infinite`).
fn infinite(e: &Basic) -> bool {
    has(e, &|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    })
}

/// `value`, a closed form of the sum of `f` from `a` (an integer) to `b`
/// (linear in one symbol), with a case for the value of a parameter at which
/// the base of a power `base**(c*i + d)` of `f` vanishes, over the whole
/// half-line of the symbol of `b` where the range is reversed (`b < a - 1`):
/// by Karr's convention the sum is `-(f(b + 1) + ... + f(a - 1))` there,
/// whose powers of `0` are defined when the summed ones are not. The case is
/// given when that sum is found ([`sum_of_zero_powers`], the index
/// reflected), agrees with the terms added up at a few values of the limit,
/// and `value` is not that number six terms below the empty range.
///
/// The sum of `-5/(2*a**k)` from 1 to `n - 1` has a pole at `a = 0` for every
/// `n >= 2`, and is `-(-5/2*0**0) = 5/2` there for every `n <= 0`: the cases
/// at isolated values of `n` stopped at `n = -3`
/// (`with_cases_on_reversed_ranges`).
pub fn with_cases_on_reversed_ranges(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::core::relational::{eq, lt};
    if !crate::core::expr::is_integer_class(a) || infinite(b) {
        return Ok(value.clone());
    }
    let mut excluded = b.free_symbols();
    excluded.insert(i.clone());
    let parameters: Vec<Basic> = by_name(symbols_of(f).into_iter().filter(|s| !excluded.contains(s)).collect());
    if parameters.is_empty() {
        return Ok(value.clone());
    }
    let Some(farthest) = last_of_the_sum(a, b, -6)? else {
        return Ok(value.clone());
    };
    let reflected: Basic = xreplace_evaluated(f, &Rule::from([(i.clone(), neg(i)?)]))?;
    let reversed_range: Basic = lt(b, &sub(a, &int(1))?)?;
    let mut cases: Branches = Vec::new();
    let mut points: Vec<(Basic, Basic)> = Vec::new();
    let mut powers: Vec<Basic> = f.atoms(Some(&|n: &Basic| n.is_pow() && n.args()[1].has(i)));
    powers.sort_by_cached_key(|p| p.to_string());
    for power in powers {
        let base: &Basic = &power.args()[0];
        let free = base.free_symbols();
        let symbols: Vec<&Basic> = parameters.iter().filter(|s| free.contains(*s)).collect();
        let [p] = symbols.as_slice() else { continue };
        let p: &Basic = p;
        if free.len() != 1 {
            continue;
        }
        let slope: Basic = derivative(base, p)?;
        if !slope.is_rational_class() || slope == Basic::zero() {
            continue;
        }
        let zero: Basic = expand_method(&sub(p, &div(base, &slope)?)?)?;
        let point: (Basic, Basic) = (p.clone(), zero.clone());
        if !zero.is_rational_class() || !allowed_value(p, &zero) || points.contains(&point) {
            continue;
        }
        points.push(point.clone());
        let rule: Rule = Rule::from([point]);
        let term: Basic = xreplace_evaluated(&reflected, &rule)?;
        if zero_powers(&term, i).is_empty() {
            continue;
        }
        let (first, last): (Basic, Basic) = (sub(&int(1), a)?, sub(&neg(b)?, &int(1))?);
        let found: Option<Basic> =
            crate::timeout::attempt_within(Some(POINT_SECONDS), || sum_of_zero_powers(&term, i, &first, &last))?
                .flatten();
        let Some(found) = found.filter(|v| !undefined_in(v) && !v.has(i)) else {
            continue;
        };
        let reversed_value: Basic = neg(&found)?;
        let mut at_farthest: Rule = rule.clone();
        at_farthest.insert(farthest.0.clone(), farthest.1.clone());
        let before: Basic = xreplace_evaluated(value, &at_farthest)?;
        if !undefined_in(&before)
            && expand_method(&sub(&before, &xreplace_evaluated(&reversed_value, &at_farthest)?)?)? == Basic::zero()
        {
            continue;
        }
        let mut agrees: bool = true;
        for terms in [-1, -2, -4, -6] {
            let direct: Option<(Basic, Rule)> = match last_of_the_sum(a, b, terms)? {
                None => None,
                Some(end) => {
                    let mut both: Rule = rule.clone();
                    both.insert(end.0.clone(), end.1.clone());
                    sum_at(f, i, a, b, &both)?.map(|direct| (direct, Rule::from([end])))
                }
            };
            agrees = match direct {
                None => false,
                Some((direct, at_end)) => {
                    expand_method(&sub(&direct, &xreplace_evaluated(&reversed_value, &at_end)?)?)? == Basic::zero()
                }
            };
            if !agrees {
                break;
            }
        }
        if agrees {
            cases.push((reversed_value, and_(&[eq(p, &zero)?, reversed_range.clone()])));
        }
    }
    if cases.is_empty() {
        return Ok(value.clone());
    }
    cases.extend(branches_of(value));
    piecewise(&cases)
}

/// The numbers of terms of the ranges at which the closed forms are compared
/// with the sums at the joint points (`_JOINT_TERMS`).
const JOINT_TERMS: [i64; 10] = [0, 1, 2, 3, 4, 5, -1, -2, -3, -4];
/// The values around 0 of the arguments of the gamma functions at which the
/// joint points are looked for (`_JOINT_WINDOW`).
const JOINT_WINDOW: std::ops::Range<i64> = -3..4;
/// The numbers of terms at which a value of a parameter is seen to be wrong
/// for every n, not at a point (`_FARTHER_TERMS`).
const FARTHER_TERMS: [i64; 2] = [7, 8];

/// The values of the limit found for each value of a parameter.
type LimitsByValue = Vec<(Basic, Vec<Basic>)>;
/// The parameter and the symbol of the limit, with [`LimitsByValue`].
type BySymbols = Vec<((Basic, Basic), LimitsByValue)>;

/// The entry of `key` in an insertion-ordered dict, made when missing.
fn entry_of<K: PartialEq, V: Default>(dict: &mut Vec<(K, V)>, key: K) -> &mut V {
    let place: usize = match dict.iter().position(|(k, _)| *k == key) {
        Some(place) => place,
        None => {
            dict.push((key, V::default()));
            dict.len() - 1
        }
    };
    &mut dict[place].1
}

/// `value`, a closed form of the sum of `f` from `a` to `b`, with a case for
/// each isolated point made of a value of a parameter of `f` and one of a
/// symbol of `b` at which the range has -4 to 5 terms (the negative ones by
/// Karr's convention), at which the closed form is undefined, or another
/// number, the substitutions made in one order or in the other, while the
/// terms of the range are defined. The candidates are the zeros of the
/// denominators of `value` and the small integer values of the arguments of
/// its gamma functions, rising factorials and hypergeometric parameters,
/// there. A value of a parameter at which the closed form is wrong at 7 and 8
/// terms too gets a case of its own, the sum computed again there.
///
/// The sum of `(-1)**k*binomial(n, k)/binomial(a + k, k)` from 0 to `n` is
/// `a/(a + n)`, which was 0 at `a = 0`, `n = 0`, where the sum is 1: neither
/// value is special alone (`with_cases_at_joint_points`).
pub fn with_cases_at_joint_points(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::core::relational::eq;
    if infinite(a) || infinite(b) {
        return Ok(value.clone());
    }
    let mut excluded = a.free_symbols();
    excluded.extend(b.free_symbols());
    excluded.insert(i.clone());
    let parameters: Vec<Basic> = by_name(symbols_of(f).into_iter().filter(|s| !excluded.contains(s)).collect());
    if parameters.is_empty() {
        return Ok(value.clone());
    }
    let branches: Branches = branches_of(value);
    let mut ends: Vec<(Basic, Basic)> = Vec::new();
    for terms in JOINT_TERMS {
        ends.extend(last_of_the_sum(a, b, terms)?);
    }
    let mut farther: Vec<(Basic, Basic)> = Vec::new();
    for terms in FARTHER_TERMS {
        farther.extend(last_of_the_sum(a, b, terms)?);
    }
    let deadline = crate::special_values::Deadline::new(Some(POINT_SECONDS));
    // (the value, then the parameter and the symbol of the limit, then the value of the parameter: those of the
    // limit)
    let mut found: Vec<(Basic, BySymbols)> = Vec::new();
    let mut known: Vec<Basic> = Vec::new();
    // (the values of a parameter at which the closed form is wrong farther from the start too: a case of their own)
    let mut alone: Vec<(Basic, Basic)> = Vec::new();
    let mut looked: Vec<(Basic, Basic)> = Vec::new();
    let mut cases: Branches = Vec::new();
    for (position, (closed, _)) in branches.iter().enumerate() {
        let free = closed.free_symbols();
        if !parameters.iter().any(|p| free.contains(p)) || deadline.up() {
            continue;
        }
        for end in &ends {
            for point in joint_candidates(closed, &parameters, end)? {
                if deadline.up() {
                    break;
                }
                if alone.contains(&point) {
                    continue;
                }
                let rule: Rule = Rule::from([point.clone()]);
                let mut both: Rule = rule.clone();
                both.insert(end.0.clone(), end.1.clone());
                let at_both: Basic = and_(&[eq(&end.0, &end.1)?, eq(&point.0, &point.1)?]);
                if known.contains(&at_both) || !may_be_taken(&branches, position, &both)? {
                    continue;
                }
                let Some(direct) = sum_at(f, i, a, b, &both)?.filter(|d| d.free_symbols().is_empty()) else {
                    continue;
                };
                if !wrong_at_the_point(closed, &rule, end, &direct)? {
                    continue;
                }
                if !looked.contains(&point) {
                    looked.push(point.clone());
                    let mut everywhere: bool = !farther.is_empty();
                    for other in &farther {
                        everywhere = everywhere && wrong_at_the_end(f, i, a, b, closed, &rule, other)?;
                    }
                    if everywhere {
                        // (the sum of (-1)**k*binomial(a, k)/((k + 1)*RisingFactorial(a, k)) from 1 to n was -1 at
                        // a = 1 for n >= 4, where it is -1/2)
                        alone.push(point.clone());
                        let term: Basic = xreplace_evaluated(f, &rule)?;
                        cases.extend(cases_at(&term, i, a, b, &vec![point])?);
                        continue;
                    }
                }
                known.push(at_both);
                let (p, v) = point;
                let by_symbols: &mut BySymbols = entry_of(&mut found, direct);
                let by_value: &mut LimitsByValue = entry_of(by_symbols, (p, end.0.clone()));
                entry_of(by_value, v).push(end.1.clone());
            }
        }
    }
    for (direct, by_symbols) in found {
        // (the values of the parameter with the same values of the limit together: a grid is a conjunction)
        let mut conditions: Vec<Basic> = Vec::new();
        for ((p, m), by_value) in by_symbols {
            let mut grouped: Vec<(Vec<Basic>, Vec<Basic>)> = Vec::new();
            for (v, limits) in by_value {
                if alone.contains(&(p.clone(), v.clone())) {
                    continue;
                }
                match grouped.iter_mut().find(|(_, same)| *same == limits) {
                    Some((values, _)) => values.push(v),
                    None => grouped.push((vec![v], limits)),
                }
            }
            for (values, limits) in grouped {
                let of_parameter: Vec<Basic> = values.iter().map(|v| eq(&p, v)).collect::<PolyResult<_>>()?;
                let of_limit: Vec<Basic> = limits.iter().map(|w| eq(&m, w)).collect::<PolyResult<_>>()?;
                conditions.push(and_(&[or_(&of_parameter), or_(&of_limit)]));
            }
        }
        if !conditions.is_empty() {
            cases.push((direct, or_(&conditions)));
        }
    }
    if cases.is_empty() {
        return Ok(value.clone());
    }
    // (the neighbouring cases of the same value as one, which piecewise would join in a conjunctive form)
    let mut joined: Branches = Vec::new();
    for (e, c) in cases.into_iter().chain(branches) {
        match joined.last_mut() {
            Some(last) if last.0 == e && !is_true(&c) => last.1 = or_(&[last.1.clone(), c]),
            _ => joined.push((e, c)),
        }
    }
    piecewise(&joined)
}

/// Whether `closed` at the parameters `rule` and the `end` is undefined or
/// another number than the sum there (defined) (`_wrong_at_the_end`).
fn wrong_at_the_end(
    f: &Basic,
    i: &Basic,
    low: &Basic,
    high: &Basic,
    closed: &Basic,
    rule: &Rule,
    end: &(Basic, Basic),
) -> PolyResult<bool> {
    let mut both: Rule = rule.clone();
    both.insert(end.0.clone(), end.1.clone());
    match sum_at(f, i, low, high, &both)? {
        Some(direct) if direct.free_symbols().is_empty() => wrong_at_the_point(closed, rule, end, &direct),
        _ => Ok(false),
    }
}

/// Whether `closed` at the parameters `rule` and the `end` of the range, the
/// substitutions made in one order or in the other, is undefined or a number
/// other than the sum `direct`, numerically where the difference is no
/// rational number (an unevaluated `hyper((0,), (1,), 1)` is 1); the sums
/// left in it computed (undecided when they stay) (`_wrong_at_the_point`).
fn wrong_at_the_point(closed: &Basic, rule: &Rule, end: &(Basic, Basic), direct: &Basic) -> PolyResult<bool> {
    let summed = |e: &Basic| has(e, &|n| matches!(n.head(), Head::Sum | Head::Product));
    let at_end: Rule = Rule::from([end.clone()]);
    for (first, second) in [(rule, &at_end), (&at_end, rule)] {
        let mut at: Basic = at_both_in_order(closed, first, second)?;
        if summed(&at) {
            at = crate::core::function::doit(&at)?;
            if summed(&at) {
                continue;
            }
        }
        if undefined_in(&at) {
            return Ok(true);
        }
        if !at.free_symbols().is_empty() || at == *direct {
            continue;
        }
        let difference: Basic = expand_method(&sub(&at, direct)?)?;
        if (difference.is_rational_class() && difference != Basic::zero())
            || crate::concrete::summations::numerically_different(&at, direct)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The values of one parameter at which, with the `end` substituted, a
/// denominator of `closed` vanishes or the argument of a gamma function, a
/// rising or falling factorial, a factorial, a binomial or a parameter of a
/// hypergeometric function is a small integer: the arguments linear in one
/// parameter only, with rational coefficients (`_joint_candidates`).
fn joint_candidates(closed: &Basic, parameters: &[Basic], end: &(Basic, Basic)) -> PolyResult<Vec<(Basic, Basic)>> {
    let at_end: Rule = Rule::from([end.clone()]);
    let mut parts: Vec<(Basic, bool)> = Vec::new();
    for node in closed.preorder() {
        match node.head() {
            // (also a power whose exponent is negative at the end: (1 - a)**(n - 2) at n = 1)
            Head::Pow => {
                if yes(&xreplace_evaluated(&node.args()[1], &at_end)?, Predicate::negative) {
                    parts.push((node.args()[0].clone(), false));
                }
            }
            Head::Function(
                Function::Gamma
                | Function::RisingFactorial
                | Function::FallingFactorial
                | Function::Factorial
                | Function::Binomial,
            ) => parts.extend(node.args().iter().map(|argument| (argument.clone(), true))),
            Head::Hyper => {
                for list in &node.args()[..2] {
                    parts.extend(list.args().iter().map(|p| (p.clone(), true)));
                }
            }
            _ => {}
        }
    }
    let mut points: Vec<(Basic, Basic)> = Vec::new();
    let mut seen: BTreeSet<(Basic, bool)> = BTreeSet::new();
    for (part, window) in parts {
        if !seen.insert((part.clone(), window)) {
            continue;
        }
        let at: Basic = expand_method(&xreplace_evaluated(&part, &at_end)?)?;
        let free = at.free_symbols();
        let symbols: Vec<&Basic> = parameters.iter().filter(|s| free.contains(*s)).collect();
        let [p] = symbols.as_slice() else { continue };
        let p: &Basic = p;
        if free.len() != 1 {
            continue;
        }
        let slope: Basic = derivative(&at, p)?;
        if !slope.is_rational_class() || slope == Basic::zero() {
            continue;
        }
        let constant: Basic = xreplace_evaluated(&at, &Rule::from([(p.clone(), Basic::zero())]))?;
        if !constant.is_rational_class() {
            continue;
        }
        let window: std::ops::Range<i64> = if window { JOINT_WINDOW } else { 0..1 };
        for j in window {
            let point: (Basic, Basic) = (p.clone(), div(&sub(&int(j), &constant)?, &slope)?);
            if !points.contains(&point) && allowed_value(p, &point.1) {
                points.push(point);
            }
        }
    }
    Ok(points)
}

/// The branch of the `Piecewise` `value` taken at the point `rule` (the first
/// whose condition is true there, the earlier ones false); `value` itself when
/// it is no `Piecewise`; `None` when a condition is not decided there
/// (`_taken_branch`).
fn taken_branch(value: &Basic, rule: &Rule) -> OptR {
    if !is_piecewise(value) {
        return Ok(Some(value.clone()));
    }
    for (expr, condition) in branches_of(value) {
        let held: Basic = match xreplace_evaluated(&condition, rule) {
            Ok(held) => held,
            Err(PolyError::Type(_) | PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        if is_true(&held) {
            return Ok(Some(expr));
        }
        if !is_false(&held) {
            return Ok(None);
        }
    }
    Ok(None)
}

/// `value`, a closed form of the sum of `f` from `a` to `b`, with a case for
/// each value of a symbol of `b` at which the range has -2 to 2 terms (the
/// negative ones by Karr's convention) and `value` is undefined while the
/// terms are not: the telescoped Gosper certificate may have a pole at the
/// end of the range. The sum of `(-1)**k*binomial(n, k)/(k + 2)` from 0 to `n
/// - 1` had the denominator `n*(n + 1)*(n + 2)` and was `nan` at `n = 0`, the
/// empty sum
/// (`with_cases_at_the_ends`).
pub fn with_cases_at_the_ends(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    if is_infinity(b) || matches!(a.head(), Head::NegativeInfinity) {
        return Ok(value.clone());
    }
    let mut cases: Branches = Vec::new();
    for terms in [0, 1, 2, -1, -2] {
        let Some(end) = last_of_the_sum(a, b, terms)? else {
            continue;
        };
        let rule: Rule = Rule::from([end.clone()]);
        let taken: Option<Basic> = taken_branch(value, &rule)?;
        if !undefined_in(&value_at(value, &rule)?)
            && !crate::special_values::lower_gamma_pole(taken.as_ref().unwrap_or(value), &vec![end.clone()])?
        {
            // (also at a pole of an incomplete gamma function times a factor which vanishes there: see
            // lower_gamma_pole; in the branch taken there, when it is known: the case n <= -2 of the sum of
            // 2**k*k/factorial(k + 1) from 0 to n got the cases Eq(n, -3) | Eq(n, -2) of its own value, for
            // the incomplete gamma function of another branch)
            continue;
        }
        if let Some(direct) = sum_at(f, i, a, b, &rule)? {
            cases.push((direct, crate::core::relational::eq(&end.0, &end.1)?));
        }
    }
    if cases.is_empty() {
        return Ok(value.clone());
    }
    cases.extend(branches_of(value));
    piecewise(&cases)
}

/// The terms of the reversed range at the end of which a constant sum below the
/// range is computed (`_CONSTANT_TERMS`).
const CONSTANT_TERMS: i64 = 60;
/// The upper limits below the range at which a closed form is compared with the
/// constant sum there (`_CONSTANT_CHECKS`).
const CONSTANT_CHECKS: i64 = 6;

/// The integer slope and the intercept of `e` as a linear function of `i` with
/// an integer slope, `None` otherwise (`_linear_in`).
fn linear_in(e: &Basic, i: &Basic) -> PolyResult<Option<(i64, Basic)>> {
    let slope: Basic = derivative(e, i)?;
    let Some(s) = integer_of_class(&slope).filter(|s| *s != 0) else {
        return Ok(None);
    };
    let intercept: Basic = expand_method(&sub(e, &mul(&[slope, i.clone()])?)?)?;
    Ok(if intercept.has(i) { None } else { Some((s, intercept)) })
}

/// The value of a node of Python's class `Integer`.
fn integer_of_class(e: &Basic) -> Option<i64> {
    if crate::core::expr::is_integer_class(e) {
        as_int(e)
    } else {
        None
    }
}

/// The floor of the quotient `a/b` of two integers.
fn floor_quotient(a: i64, b: i64) -> i64 {
    let (q, r) = (a / b, a % b);
    if r != 0 && (r < 0) != (b < 0) {
        q - 1
    } else {
        q
    }
}

/// Where a function of a linear argument has its poles ([`gamma_threshold`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Threshold {
    /// at every `i <= p`
    Below(i64),
    /// at every `i >= q`
    Above(i64),
    Never,
}

/// Where `u = slope*i + intercept` is an integer at most `threshold` (a pole of
/// `gamma(u)` for `0`, of `factorial(u)` for `-1`) at an integer `i`: below a
/// point for a positive slope, above one for a negative one, never for an
/// intercept which is a rational number and no integer; `None` for another
/// intercept (`_gamma_threshold`).
fn gamma_threshold(slope: i64, intercept: &Basic, threshold: i64) -> Option<Threshold> {
    if let Some(m) = integer_of_class(intercept) {
        return Some(if slope > 0 {
            Threshold::Below(floor_quotient(threshold - m, slope))
        } else {
            // (the ceiling)
            Threshold::Above(-floor_quotient(m - threshold, slope))
        });
    }
    // (slope*i + p/q with q > 1 and an integer slope is no integer)
    if intercept.is_rational_class() && !crate::core::expr::is_integer_class(intercept) {
        Some(Threshold::Never)
    } else {
        None
    }
}

/// `max` with a first value.
fn greatest(known: Option<i64>, value: i64) -> Option<i64> {
    Some(known.map_or(value, |v| v.max(value)))
}

/// `min` with a first value.
fn least(known: Option<i64>, value: i64) -> Option<i64> {
    Some(known.map_or(value, |v| v.min(value)))
}

/// The greatest integer `c` such that every term of `f` at an integer `i <= c`
/// is 0, as the term is evaluated (the index substituted first), proved from
/// its factors; `None` when it is not proved.
///
/// A term vanishes for every `i <= p` when it has a factor `1/gamma(u)` or
/// `1/factorial(u)` of an argument `u = s*i + m` with a positive integer slope
/// and an integer intercept, at a pole for every `i <= p`, and no factor which
/// is infinite at an `i <= c`: the other factors are free of `i`; powers
/// `z**(s*i + m)` of a `z` known nonzero; polynomials in `i` with rational
/// coefficients, in the denominator without an integer zero at most `c`; gamma
/// functions and factorials of `s*i + m` with a rational `m` which is no
/// integer, or a negative slope and no pole at most `c`; rising and falling
/// factorials `rf(x, s*i + m)`, `ff(x, s*i + m)` of a rational `x` which is no
/// integer. A factor `binomial(u, s*i + m)` (`s > 0`) vanishes where its lower
/// argument is negative, and is finite at the integers, as is one of an integer
/// lower argument free of `i` or of a negative slope. The terms of `rf(1/2,
/// k)/factorial(k + 1)` vanish for `k <= -2`, those of `binomial(n - k, k)` for
/// `k <= -1` (`_vanishing_below`).
pub fn vanishing_below(f: &Basic, i: &Basic) -> PolyResult<Option<i64>> {
    use crate::core::expr::{as_base_exp, is_integer_class, polynomial_like, PolynomialKind};
    let mut found: Option<i64> = None;
    for term in terms_of(f) {
        if !term.has(i) {
            if yes(&term, Predicate::zero) {
                continue;
            }
            return Ok(None);
        }
        let mut zero: Option<i64> = None;
        // (c is below every pole of a factor at a negative slope, and below every integer zero of a denominator)
        let mut ceiling: Option<i64> = None;
        for factor in factors_of(&term) {
            let (base, exponent) = as_base_exp(&factor)?;
            if !factor.has(i) {
                continue;
            }
            if !base.has(i) {
                if linear_in(&exponent, i)?.is_none() || is(&base, Predicate::zero) != Some(false) {
                    return Ok(None);
                }
                continue;
            }
            if !is_integer_class(&exponent) || exponent == Basic::zero() {
                return Ok(None);
            }
            let positive: bool = yes(&exponent, Predicate::positive);
            match base.head() {
                Head::Function(function @ (Function::Gamma | Function::Factorial)) => {
                    let Some((slope, intercept)) = linear_in(&base.args()[0], i)? else {
                        return Ok(None);
                    };
                    let threshold: i64 = if *function == Function::Gamma { 0 } else { -1 };
                    match gamma_threshold(slope, &intercept, threshold) {
                        None => return Ok(None),
                        Some(Threshold::Below(at)) => {
                            if positive {
                                return Ok(None);
                            }
                            zero = greatest(zero, at);
                        }
                        Some(Threshold::Above(at)) => ceiling = least(ceiling, at - 1),
                        Some(Threshold::Never) => {}
                    }
                    continue;
                }
                Head::Function(Function::RisingFactorial | Function::FallingFactorial) => {
                    let (x, m) = (&base.args()[0], &base.args()[1]);
                    if !x.is_rational_class() || is_integer_class(x) || linear_in(m, i)?.is_none() {
                        return Ok(None);
                    }
                    continue;
                }
                Head::Function(Function::Binomial) => {
                    // (known bugs, batch 31: binomial(n - k, k), 0 for k <= -1) binomial(u, s*i + m) of an integer
                    // lower argument: 0 where it is negative, a polynomial in u elsewhere (finite)
                    let lower: &Basic = &base.args()[1];
                    if !positive {
                        return Ok(None);
                    }
                    if !lower.has(i) {
                        if !is_integer_class(lower) {
                            return Ok(None);
                        }
                        continue;
                    }
                    let Some((slope, intercept)) = linear_in(lower, i)?.filter(|(_, m)| is_integer_class(m)) else {
                        return Ok(None);
                    };
                    if let Some(Threshold::Below(at)) = gamma_threshold(slope, &intercept, -1) {
                        zero = greatest(zero, at);
                    }
                    continue;
                }
                _ => {}
            }
            let polynomial: Option<bool> = polynomial_like(&base, std::slice::from_ref(i), PolynomialKind::Polynomial);
            if polynomial != Some(true) || base.free_symbols().iter().any(|s| s != i) {
                return Ok(None);
            }
            if positive {
                continue;
            }
            let listed = polynomial_soft(crate::polys::polytools::factor_list(&base, std::slice::from_ref(i)))?;
            let Some((_, factors)) = listed else {
                return Ok(None);
            };
            for (part, _) in factors {
                if derivative(&derivative(&part, i)?, i)? != Basic::zero() {
                    continue;
                }
                let Some((slope, intercept)) = linear_in(&part, i)? else {
                    continue;
                };
                if let Some(root) = integer_of_class(&div(&neg(&intercept)?, &int(slope))?) {
                    ceiling = least(ceiling, root - 1);
                }
            }
        }
        let Some(zero) = zero else {
            return Ok(None);
        };
        found = least(found, ceiling.map_or(zero, |c| c.min(zero)));
    }
    Ok(found)
}

/// `value`, a closed form of the sum of `f` from the integer `a` to `b` (an
/// integer, linear in an integer symbol), with the case `b <= c` of the
/// constant value of the sum there when every term of `f` at an integer `i <=
/// c` is 0 ([`vanishing_below`]) and `value` is not that number at the upper
/// limits `c`, `c - 1`, ...: by Karr's convention the sum up to `b < a - 1` is
/// `-(f(b + 1) + ... + f(a - 1))`, the same number for every `b <= c`. The sum
/// of `rf(1/2, k)/factorial(k + 1)` from 0 to `n` is `2 - (2*n + 1)*rf(1/2,
/// n)/(n + 1)!` in a form which was `nan` for every `n <= -2` (`zoo/zoo`),
/// where the sum is 2 (known bugs, batch 30) (`with_constant_below`).
pub fn with_constant_below(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    let Some(low) = integer_of_class(a) else {
        return Ok(value.clone());
    };
    if !yes(b, Predicate::integer) || b.free_symbols().is_empty() || is_infinity(b) {
        return Ok(value.clone());
    }
    let Some(c) = vanishing_below(f, i)? else {
        return Ok(value.clone());
    };
    let c: i64 = c.min(low - 1);
    if low - 1 - c > CONSTANT_TERMS {
        return Ok(value.clone());
    }
    // (the index first, as term_at)
    let terms: Vec<Basic> = (c + 1..low)
        .map(|j| term_at(f, i, &int(j)))
        .collect::<PolyResult<_>>()?;
    if terms.iter().any(undefined_in) {
        return Ok(value.clone());
    }
    for j in 0..CONSTANT_CHECKS {
        if !yes(&term_at(f, i, &int(c - j))?, Predicate::zero) {
            return Ok(value.clone());
        }
    }
    let constant: Basic = neg(&add(&terms)?)?;
    let mut same: bool = true;
    for j in 0..CONSTANT_CHECKS {
        let Some(end) = last_of_the_sum(a, b, c - j - low + 1)? else {
            same = false;
            break;
        };
        let at: Basic = value_at(value, &Rule::from([end]))?;
        if undefined_in(&at) || expand_method(&sub(&at, &constant)?)? != Basic::zero() {
            same = false;
            break;
        }
    }
    if same {
        return Ok(value.clone());
    }
    let mut pieces: Branches = vec![(constant, crate::core::relational::le(b, &int(c))?)];
    for (e, condition) in branches_of(value) {
        if equations_within(&condition, b, c)? {
            continue;
        }
        if above(&condition, b, c) {
            // (the rest of the integers: the branches after it are never reached; known bugs, batch 31, the sum
            // of binomial(n - k, k) from 0 to n kept its unevaluated sum after 0 for n <= -1 and the Fibonacci
            // numbers for n >= 0)
            pieces.push((e, true_()));
            break;
        }
        pieces.push((e, condition));
    }
    piecewise(&pieces)
}

/// Whether `condition` is a case at points of the range `high <= c`, `Eq(n, -3)
/// | Eq(n, -2)` (`within` in `with_constant_below`).
fn equations_within(condition: &Basic, high: &Basic, c: i64) -> PolyResult<bool> {
    let of_limit = high.free_symbols();
    for e in disjuncts(condition) {
        if !is_equality(&e) || !symbol_like(&e.args()[0]) || !of_limit.contains(&e.args()[0]) {
            return Ok(false);
        }
        let last: Basic = value_at(high, &Rule::from([(e.args()[0].clone(), e.args()[1].clone())]))?;
        if !integer_of_class(&last).is_some_and(|v| v <= c) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `condition` is a conjunction of lower bounds of the integer `high`
/// by numbers which every integer above `c` satisfies (`(n >= -1) & (n >
/// -1/2)` for `c = -1`) (`_above`).
fn above(condition: &Basic, high: &Basic, c: i64) -> bool {
    let parts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let first: Basic = int(c + 1);
    let first = first.as_rational();
    parts.iter().all(|part| {
        let Head::Relational(op) = part.head() else {
            return false;
        };
        let (left, right): (&Basic, &Basic) = (&part.args()[0], &part.args()[1]);
        let (bound, strict): (&Basic, bool) = match op {
            RelOp::Ge | RelOp::Gt if left == high => (right, *op == RelOp::Gt),
            RelOp::Le | RelOp::Lt if right == high => (left, *op == RelOp::Lt),
            _ => return false,
        };
        match (bound.as_rational(), first) {
            (Some(bound), Some(first)) => {
                if strict {
                    bound < first
                } else {
                    bound <= first
                }
            }
            _ => false,
        }
    })
}

/// Whether `base` is one of the `parameters` or an integer power of one
/// (`x`, `x**2`) (`_power_of_a_parameter`).
fn power_of_a_parameter(base: &Basic, parameters: &[Basic]) -> bool {
    let base: &Basic = if base.is_pow() && crate::core::expr::is_integer_class(&base.args()[1]) {
        &base.args()[0]
    } else {
        base
    };
    parameters.contains(base)
}

/// `value`, a closed form of the sum of `f` from `a` to `b`, with a case for
/// the isolated values of the parameters of `f` at which it is not the sum,
/// the terms of the sum being defined there: the values where it is
/// undefined, and those where a denominator of `value` vanishes and a factor
/// 0 hides it. The sum is computed again at the point, and left unevaluated
/// where it is not found. Without `undefined` only the values which are
/// hidden, wrong ones, have a case.
///
/// The sum of `binomial(n, k)*z**k/(k + 1)` from 0 to `n` is `((z + 1)**(n +
/// 1) - 1)/(z*(n + 1))`, which was `nan` at `z = 0`, where the sum is 1. The
/// sum of `binomial(n, k)*z**(n - k)` from 1 to `n` is a series in `1/z`,
/// `z**(n - 1)*(z*(1 + 1/z)**n - z)` for `n >= 1`, and `0*zoo**n` is 0: it was
/// 0 at `z = 0`, where the sum is 1 (`with_point_cases`).
pub fn with_point_cases(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic, undefined: bool) -> R {
    use crate::special_values::{point_condition, special_points, undefined_at};
    let mut excluded = a.free_symbols();
    excluded.extend(b.free_symbols());
    excluded.insert(i.clone());
    let parameters: Vec<Basic> = by_name(symbols_of(f).into_iter().filter(|s| !excluded.contains(s)).collect());
    if parameters.is_empty() {
        return Ok(value.clone());
    }
    let branches: Branches = branches_of(value);
    let mut cases: Branches = Vec::new();
    let mut known: Vec<Basic> = Vec::new();
    let end: Option<(Basic, Basic)> = if undefined { last_of_the_sum(a, b, 0)? } else { None };
    let mut empty: Vec<Basic> = Vec::new();
    for (position, (closed, _)) in branches.iter().enumerate() {
        // (also the powers of a parameter, or of its square, whose exponent has another one: the sum of
        // x**k/factorial(k + a) from 1 is x*x**(-a - 1)*(1 - uppergamma(a + 1, x)/gamma(a + 1))*exp(x), which was
        // nan at x = 0, where the sum is 0; not (1 - x)**(-a), the sum of rf(a, k)*x**k/k!, which is 0 at x = 1 for
        // re(a) < 0, as the sum)
        let powers: Vec<Basic> = closed.atoms(Some(&|n: &Basic| {
            n.is_pow()
                && (yes(&n.args()[1], Predicate::negative)
                    || (power_of_a_parameter(&n.args()[0], &parameters)
                        && !yes(&n.args()[1], Predicate::nonnegative)
                        && !is_number(&n.args()[1])
                        && n.args()[1].free_symbols().is_disjoint(&excluded)))
        }));
        if powers.is_empty() || has_sum(closed) {
            continue;
        }
        for point in special_points(closed, &parameters, &[], Some(POINT_SECONDS))? {
            let rule: Rule = point.iter().cloned().collect();
            let condition: Basic = point_condition(&point)?;
            if known.contains(&condition) || !may_be_taken(&branches, position, &rule)? {
                continue;
            }
            if undefined_at(closed, &point)? {
                if !undefined {
                    continue;
                }
            } else {
                let mut hidden: bool = false;
                for power in &powers {
                    hidden = hidden || yes(&xreplace_evaluated(&power.args()[0], &rule)?, Predicate::zero);
                }
                if !hidden {
                    continue;
                }
            }
            let term: Basic = xreplace_evaluated(f, &rule)?;
            if undefined_in(&term) || infinite_at(&term, i, a)? {
                // (the sum is not defined, but for the empty one: -((-z - 1)*gamma(n + 1)/(z*RisingFactorial(z + 1,
                // n)) + (z + 1)/z)/(z + 1), the sum of (-1)**k*binomial(n, k)/(k + z) from 1 to n, was nan at n = 0,
                // z = -1)
                if let Some(end) = end.as_ref().filter(|_| !empty.contains(&condition)) {
                    let mut at_end: Rule = rule.clone();
                    at_end.insert(end.0.clone(), end.1.clone());
                    if bad_at_the_empty_sum(closed, &rule, end)? && may_be_taken(&branches, position, &at_end)? {
                        empty.push(condition);
                    }
                }
                continue;
            }
            known.push(condition);
            cases.extend(cases_at(&term, i, a, b, &point)?);
        }
    }
    if let Some((s, last)) = end.filter(|_| !empty.is_empty()) {
        let at_end: Basic = crate::core::relational::eq(&s, &last)?;
        let condition: Basic = if empty.len() == 1 {
            and_(&[empty[0].clone(), at_end])
        } else {
            at_end
        };
        cases.insert(0, (Basic::zero(), condition));
    }
    if cases.is_empty() {
        return Ok(value.clone());
    }
    cases.extend(branches);
    piecewise(&cases)
}

/// Whether the term at the lower limit is `1/0` (also where the denominator
/// is expanded, `k**2 - k*b - k + b` at `k = 1`) (`_infinite_at`).
fn infinite_at(term: &Basic, i: &Basic, low: &Basic) -> PolyResult<bool> {
    if undefined_in(&subs(term, i, low)?) {
        return Ok(true);
    }
    for power in term.atoms(Some(&|n: &Basic| n.is_pow())) {
        if yes(&power.args()[1], Predicate::negative)
            && expand_method(&subs(&power.args()[0], i, low)?)? == Basic::zero()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the branch at `position` may be the one taken after the
/// substitution `rule`: its condition is not false, and that of no branch
/// before it is true (`_may_be_taken`).
fn may_be_taken(branches: &[(Basic, Basic)], position: usize, rule: &Rule) -> PolyResult<bool> {
    for (index, (_, condition)) in branches[..=position].iter().enumerate() {
        // (evaluated: Eq(z**2, 1) is true at z = 1; an invalid comparison is undecided)
        let Some(at) = type_soft(xreplace_evaluated(condition, rule))? else {
            continue;
        };
        if (index < position && is_true(&at)) || (index == position && is_false(&at)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The factors with a symbol of the denominator of `e` as written (not
/// cancelled); `None` when they are not found (`_denominator_factors`).
fn denominator_factors(e: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let den: Basic = crate::core::expr::as_numer_denom(e)?.1;
    if den.free_symbols().is_empty() {
        return Ok(Some(Vec::new()));
    }
    let found = polynomial_soft(crate::polys::polytools::factor_list(&den, &[]))?;
    Ok(found.map(|(_, factors)| {
        factors
            .into_iter()
            .map(|(factor, _)| factor)
            .filter(|factor| !factor.free_symbols().is_empty())
            .collect()
    }))
}

/// Whether `u - v` cancels to 0; `false` when it cannot be cancelled.
fn cancels(u: &Basic, v: &Basic) -> PolyResult<bool> {
    let difference = polynomial_soft(crate::polys::polytools::cancel(&sub(u, v)?, &[]))?;
    Ok(difference == Some(Basic::zero()))
}

/// Whether `v` is the function `u` of its symbols (their difference cancels to
/// 0) and is defined wherever `u` is: each factor of its denominator divides
/// that of `u` (up to the sign) (`_same_function`).
fn same_function(u: &Basic, v: &Basic) -> PolyResult<bool> {
    if undefined_in(v) || has_sum(v) || (u != v && !cancels(u, v)?) {
        return Ok(false);
    }
    let (Some(of_u), Some(of_v)) = (denominator_factors(u)?, denominator_factors(v)?) else {
        return Ok(false);
    };
    for f in &of_v {
        let mut divides: bool = false;
        for g in &of_u {
            divides = divides
                || expand_method(&sub(f, g)?)? == Basic::zero()
                || expand_method(&add(&[f.clone(), g.clone()])?)? == Basic::zero();
        }
        if !divides {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the branches `later` of a `Piecewise` have the value `e` wherever the
/// `point` (equations for some of the symbols) holds: each branch which may be
/// taken there has the value of `e` where its condition holds (at the point of
/// an equation, as a function of the symbols elsewhere), and one of them holds
/// whatever the other symbols (`_given_by_the_others`).
fn given_by_the_others(e: &Basic, later: &[(Basic, Basic)], point: &Rule) -> PolyResult<bool> {
    let at: Basic = value_at(e, point)?;
    if undefined_in(&at) || has_sum(&at) {
        return Ok(false);
    }
    // (the points of the branches before: a branch at one of them is not taken there)
    let mut taken: Vec<Rule> = Vec::new();
    for (x, condition) in later {
        let held: Basic = match xreplace_evaluated(condition, point) {
            Err(PolyError::Type(_) | PolyError::Value(_)) => return Ok(false),
            other => other?,
        };
        if is_false(&held) {
            continue;
        }
        let there: Basic = value_at(x, point)?;
        if is_true(&held) {
            return same_function(&at, &there);
        }
        let inner: Vec<Option<Point>> = disjuncts(&held)
            .iter()
            .map(crate::special_values::condition_point)
            .collect::<PolyResult<_>>()?;
        if let Some(points) = inner.into_iter().collect::<Option<Vec<Point>>>() {
            for p in points {
                let rule: Rule = p.into_iter().collect();
                if taken
                    .iter()
                    .any(|before| before.iter().all(|(s, v)| rule.get(s) == Some(v)))
                {
                    continue;
                }
                if !same_function(&value_at(&at, &rule)?, &value_at(&there, &rule)?)? {
                    return Ok(false);
                }
                taken.push(rule);
            }
        } else if !same_function(&at, &there)? {
            return Ok(false);
        }
    }
    Ok(false)
}

/// Values of the other symbols at which a case to drop is compared with the
/// branches after it (`_SAMPLE_RATIONALS`, `_SAMPLE_INTEGERS`).
const SAMPLE_RATIONALS: [(i64, i64); 3] = [(3, 7), (-5, 11), (13, 5)];
const SAMPLE_INTEGERS: [(i64, i64); 3] = [(3, 1), (5, 1), (2, 1)];

/// Three points of the `symbols` (integers for an integer symbol), allowed by
/// their facts; `None` when a symbol allows none (`_samples`).
fn samples_of(symbols: &[Basic]) -> PolyResult<Option<Vec<Rule>>> {
    let mut found: Vec<Rule> = Vec::new();
    for j in 0..3 {
        let mut point: Rule = Rule::new();
        for (index, s) in symbols.iter().enumerate() {
            let values: &[(i64, i64); 3] = if yes(s, Predicate::integer) {
                &SAMPLE_INTEGERS
            } else {
                &SAMPLE_RATIONALS
            };
            let mut allowed: Option<Basic> = None;
            for shift in 0..3 {
                let (p, q) = values[(j + index + shift) % 3];
                let value: Basic = Basic::rational(Int::from(p), Int::from(q))?;
                if allowed.is_none() && allowed_value(s, &value) {
                    allowed = Some(value);
                }
            }
            let Some(value) = allowed else { return Ok(None) };
            point.insert(s.clone(), value);
        }
        found.push(point);
    }
    Ok(Some(found))
}

/// Whether the `Piecewise` `current` and `candidate` (without a case) have the
/// same defined values at the `point`, the other symbols given sample values
/// first: the comparison of [`given_by_the_others`] substitutes the point first,
/// and `x*x**(-a - 1)` is 0 at `x = 0` then, `nan` at `x = 0` for every number `a
/// > -1` (`_same_at_samples`).
fn same_at_samples(current: &Basic, candidate: &Basic, point: &Rule) -> PolyResult<bool> {
    let mut symbols: BTreeSet<Basic> = symbols_of(current);
    symbols.extend(symbols_of(candidate));
    symbols.retain(|s| !point.contains_key(s));
    let Some(samples) = samples_of(&by_sort_key(symbols))? else {
        return Ok(false);
    };
    for sample in samples {
        let u: Basic = value_at(&value_at(current, &sample)?, point)?;
        let v: Basic = value_at(&value_at(candidate, &sample)?, point)?;
        let unusable = |e: &Basic| undefined_in(e) || has_sum(e) || !e.free_symbols().is_empty();
        if unusable(&u) || unusable(&v) || (u != v && !cancels(&u, &v)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `value` without the cases at points (a condition of equations `Eq(s, c)`, or
/// a disjunction of them) where the branches after them are shown to have the
/// same value: the case at the point is dropped when every later branch which
/// may be taken there has its value, as a function of the symbols the point
/// leaves free, and is defined wherever it is ([`given_by_the_others`]), and the
/// values with the case and without it agree at the point when the other symbols
/// are given sample values first ([`same_at_samples`]). A case is kept where
/// this is not shown. The cases at `c = 0, n = 1` and `n = 2` of the
/// q-Chu-Vandermonde sum, whose values were those of the general branch,
/// unsimplified, were left (`without_redundant_cases`).
pub fn without_redundant_cases(value: &Basic) -> R {
    if !is_piecewise(value) {
        return Ok(value.clone());
    }
    let branches: Branches = branches_of(value);
    let mut kept: Branches = Vec::new();
    for (position, (e, condition)) in branches.iter().enumerate() {
        let mut points: Vec<Rule> = Vec::new();
        let mut solved: bool = true;
        for c in disjuncts(condition) {
            match crate::special_values::condition_point(&c)? {
                Some(p) if !p.is_empty() => points.push(p.into_iter().collect()),
                _ => solved = false,
            }
        }
        if solved && position < branches.len() - 1 {
            let mut redundant: bool = true;
            for p in &points {
                redundant = redundant && given_by_the_others(e, &branches[position + 1..], p)?;
            }
            if redundant {
                // (and the same values with the other symbols given first)
                let current: Basic = piecewise(&[&kept[..], &branches[position..]].concat())?;
                let candidate: Basic = piecewise(&[&kept[..], &branches[position + 1..]].concat())?;
                for p in &points {
                    redundant = redundant && same_at_samples(&current, &candidate, p)?;
                }
                if redundant {
                    continue;
                }
            }
        }
        kept.push((e.clone(), condition.clone()));
    }
    if kept.len() == branches.len() {
        Ok(value.clone())
    } else {
        piecewise(&kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The integer symbols `k` and `n`, and an expression in them.
    fn read(text: &str) -> Basic {
        let integers: Rule = ["k", "n"]
            .iter()
            .map(|name| {
                let symbol = |facts: &[(Predicate, bool)]| crate::core::symbol::Symbol::new(name, facts).0;
                (symbol(&[]), symbol(&[(Predicate::integer, true)]))
            })
            .collect();
        xreplace_evaluated(&crate::core::parsing::parse(text, false).unwrap(), &integers).unwrap()
    }

    #[test]
    fn terms_which_vanish_below() {
        // Python: the docstring of _vanishing_below and test_binomials_vanish_below_the_range
        for (term, expected) in [
            ("RisingFactorial(1/2, k)/factorial(k + 1)", Some(-2)),
            ("2**k/gamma(2*k + 3)", Some(-2)),
            ("gamma(k + 3)/factorial(k + 1)", None),
            ("1/factorial(k + 1)/k", Some(-2)),
            ("binomial(n - k, k)", Some(-1)),
            ("binomial(n - k, 2*k + 3)", Some(-2)),
            ("binomial(n, k)/binomial(n + k, k)", None),
        ] {
            assert_eq!(vanishing_below(&read(term), &read("k")).unwrap(), expected, "{}", term);
        }
    }

    #[test]
    fn conditions_above_a_number() {
        // Python: the docstring of _above
        let n: Basic = read("n");
        let half: Basic = Basic::half();
        let ge = |v: &Basic| crate::core::relational::ge(&n, v).unwrap();
        let gt = |v: &Basic| crate::core::relational::gt(&n, v).unwrap();
        assert!(above(&and_(&[ge(&int(-1)), gt(&neg(&half).unwrap())]), &n, -1));
        assert!(!above(&gt(&int(0)), &n, -1));
        assert!(!above(&crate::core::relational::lt(&n, &int(5)).unwrap(), &n, -1));
    }

    #[test]
    fn thresholds() {
        assert_eq!(gamma_threshold(2, &int(3), 0), Some(Threshold::Below(-2)));
        assert_eq!(gamma_threshold(-2, &int(3), 0), Some(Threshold::Above(2)));
        assert_eq!(gamma_threshold(1, &Basic::half(), 0), Some(Threshold::Never));
        assert_eq!(gamma_threshold(1, &read("n"), 0), None);
    }
}
