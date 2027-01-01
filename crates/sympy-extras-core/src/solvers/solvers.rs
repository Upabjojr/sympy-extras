//! Port of `sympy_extras/solvers/solvers.py` (parts of SymPy's
//! `solvers.py`): [`solve_equation`], the solutions of one equation in one
//! unknown as SymPy's `solve(f, x)` lists them (a product factor by
//! factor, the roots of a polynomial numerator, a polynomial in one
//! generator, radicals of one base removed by a resultant, the
//! transcendental equations by inversion, factoring, `logcombine` and the
//! Lambert forms of `bivariate`), every candidate checked as `checksol`
//! does; and [`solve_system`], polynomial systems by substitution after a
//! lexicographic Gröbner basis. `None` where SymPy raises
//! `NotImplementedError`.

#![allow(clippy::mutable_key_type, clippy::type_complexity)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, is, is_true};
use crate::core::sorting::sort_key;
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::elementary::exponential::{exp, log};
use crate::numbers::*;

type R = PolyResult<Basic>;
type O = PolyResult<Option<Vec<Basic>>>;

/// The deepest recursion of the solver (`_MAX_DEPTH`).
const MAX_DEPTH: usize = 12;

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn is_one(e: &Basic) -> bool {
    *e == Basic::one()
}
fn integer_of(e: &Basic) -> Option<i64> {
    if !crate::core::expr::is_integer_class(e) {
        return None;
    }
    e.as_rational().and_then(|v| i64::try_from(&numer(v)).ok())
}
fn is_application(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(_) | Head::Undefined(_))
}
fn has_application(e: &Basic) -> bool {
    e.preorder().iter().any(is_application)
}
fn count_function(e: &Basic, f: Function) -> usize {
    e.preorder().iter().filter(|n| n.is_function(f)).count()
}
fn count_applications(e: &Basic) -> usize {
    e.preorder().iter().filter(|n| is_application(n)).count()
}

/// `(c, e)` with `self == c*x**e`, `c` free of `x`, or `(self, 0)`
/// (`as_coeff_exponent`).
pub fn as_coeff_exponent(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let s: Basic = crate::simplify::radsimp::collect(e, std::slice::from_ref(x), None, Some(false))?;
    let (c, p): (Basic, Vec<Basic>) = if s.is_mul() {
        let free: Vec<Basic> = s.args().iter().filter(|f| !f.has(x)).cloned().collect();
        let p: Vec<Basic> = s.args().iter().filter(|f| f.has(x)).cloned().collect();
        let c: Basic = match free.len() {
            0 => Basic::one(),
            1 => free[0].clone(),
            _ => crate::core::mul::raw_mul(free),
        };
        (c, p)
    } else if s.has(x) {
        (Basic::one(), vec![s.clone()])
    } else {
        (s.clone(), vec![])
    };
    if p.len() == 1 {
        let (b, ex) = crate::core::expr::as_base_exp(&p[0])?;
        if b == *x {
            return Ok((c, ex));
        }
    }
    Ok((s, Basic::zero()))
}

// -- the checks

pub(crate) fn numeric_truth(value: &Basic) -> Option<bool> {
    let settings = crate::settings::settings();
    if !settings.numerical_checks {
        return None;
    }
    let digits: usize = settings.precision;
    let (re, im) = crate::numeric::reliable_complex(value, digits, &[])?;
    let size: f64 = re.hypot(im);
    if !size.is_finite() {
        return None;
    }
    if size > 10f64.powi(-((digits * 2 / 3) as i32)) {
        return Some(false);
    }
    Some(true)
}

/// Whether `x = v` solves `f = 0`: `Some(true)`, `Some(false)` when
/// provably not, `None` when undecided (`checksol`).
pub fn checksol(f: &Basic, x: &Basic, v: &Basic) -> PolyResult<Option<bool>> {
    checksol_with(f, x, v, true)
}

/// `checksol(f, x, v, positive)`: without `positive` the symbols keep
/// their assumptions, and `Some(false)` then holds for every value of the
/// parameters.
pub fn checksol_with(f: &Basic, x: &Basic, v: &Basic, positive: bool) -> PolyResult<Option<bool>> {
    let value: Basic = match subs(f, x, v) {
        Ok(value) => value,
        Err(crate::error::PolyError::Type(_))
        | Err(crate::error::PolyError::Value(_))
        | Err(crate::error::PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if value.free_symbols().contains(x) {
        return Ok(None);
    }
    zero_truth_with(&value, positive)
}

/// Whether an expression is zero: structurally or after `cancel`, not
/// zero for positive symbols (`posify`), or by a reliable value
/// (`zero_truth`).
pub fn zero_truth(value: &Basic) -> PolyResult<Option<bool>> {
    zero_truth_with(value, true)
}

/// `zero_truth(value, positive)`: without `positive`, `Some(false)` only
/// where the assumptions of the symbols prove the value not zero.
pub fn zero_truth_with(value: &Basic, positive: bool) -> PolyResult<Option<bool>> {
    if *value == Basic::zero() {
        return Ok(Some(true));
    }
    if is_true(value, Predicate::infinite) {
        return Ok(Some(false));
    }
    if crate::core::assumptions::is_number(value) {
        if let Some(z) = is(value, Predicate::zero) {
            return Ok(Some(z));
        }
        return Ok(numeric_truth(value));
    }
    let cancelled: Option<Basic> =
        crate::timeout::attempt_within(crate::settings::settings().timeout, || cancel(value))?;
    if cancelled.is_some_and(|c| c == Basic::zero()) {
        return Ok(Some(true));
    }
    if !positive {
        return Ok(if is(value, Predicate::zero) == Some(false) {
            Some(false)
        } else {
            None
        });
    }
    // as checksol with posify: a residual which is not zero for positive
    // values of the symbols refutes the candidate
    let (made_positive, _) = crate::simplify::simplify::posify(value)?;
    if is(&made_positive, Predicate::zero) == Some(false) {
        return Ok(Some(false));
    }
    Ok(None)
}

fn zeroes_denominator(denominator: &Basic, x: &Basic, v: &Basic) -> PolyResult<bool> {
    if !denominator.has(x) {
        return Ok(false);
    }
    Ok(checksol(denominator, x, v)? == Some(true))
}

// -- polynomials

pub(crate) fn coefficients(e: &Basic, v: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    let ex: Basic = expand(e)?;
    let terms: Vec<Basic> = if ex.is_add() { ex.args().to_vec() } else { vec![ex] };
    let mut gathered: Vec<(i64, Vec<Basic>)> = Vec::new();
    for term in terms {
        let (c, k) = as_coeff_exponent(&term, v)?;
        let Some(kk) = integer_of(&k).filter(|kk| *kk >= 0) else {
            return Ok(None);
        };
        if c.has(v) {
            return Ok(None);
        }
        match gathered.iter().position(|(d, _)| *d == kk) {
            Some(i) => gathered[i].1.push(c),
            None => gathered.push((kk, vec![c])),
        }
    }
    let mut result: Vec<(i64, Basic)> = Vec::new();
    for (degree, cs) in gathered {
        let coefficient: Basic = add(&cs)?;
        if coefficient != Basic::zero() {
            result.push((degree, coefficient));
        }
    }
    Ok(Some(result))
}

fn polynomial_of(coefficients: &[(i64, Basic)], x: &Basic) -> R {
    let terms: Vec<Basic> = coefficients
        .iter()
        .map(|(k, c)| mul(&[c.clone(), pow(x, &int(*k))?]))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

fn distinct(values: Vec<Basic>) -> Vec<Basic> {
    let mut result: Vec<Basic> = Vec::new();
    for v in values {
        if !result.contains(&v) {
            result.push(v);
        }
    }
    result
}

pub(crate) fn polynomial_roots(e: &Basic, x: &Basic, degree: usize) -> O {
    // (roots, but for a cubic whose depressed coefficient is zero without being written 0, which Cardano's
    // formula made nan for every value of the parameters)
    let found = match crate::polys::polyroots::generic_roots(e, std::slice::from_ref(x), true, true) {
        Ok(f) => Some(f),
        // the Gaussian domain ZZ_I, which the typed Poly does not have (the
        // Python one neither, CoercionFailed): the roots of ex_roots below,
        // as in the Python
        Err(err) if crate::polys::rootoftools::is_failure(&err) => None,
        Err(err) => return Err(err),
    };
    if let Some(found) = found {
        let total: usize = found.iter().map(|(_, k)| *k).sum();
        if total == degree {
            return Ok(Some(found.iter().map(|(r, _)| r.clone()).collect()));
        }
        let free = e.free_symbols();
        if free.iter().all(|c| is_true(c, Predicate::rational)) && free.iter().all(|s| s == x) {
            let listed = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                crate::polys::complexrootof::all_roots(e, Some(x), true)
            })?;
            if let Some(listed) = listed {
                if listed.len() == degree {
                    return Ok(Some(distinct(listed)));
                }
            }
        }
        return Ok(None);
    }
    let listed: Vec<Basic> = match crate::polys::polyroots::ex_roots(&expand(e)?, x) {
        Ok(l) => l,
        Err(err) if crate::polys::rootoftools::is_failure(&err) => match roots_in_power(e, x)? {
            Some(d) => d,
            None => return Ok(None),
        },
        Err(err) => return Err(err),
    };
    if listed.len() != degree {
        return Ok(None);
    }
    Ok(Some(distinct(listed)))
}

fn roots_of_unity(n: usize) -> PolyResult<Option<Vec<Basic>>> {
    let w: Basic = Dummy::new("w", &[]).0;
    let unity: Vec<Basic> = crate::polys::polyroots::roots_list(
        &sub(&pow(&w, &int(n as i64))?, &Basic::one())?,
        std::slice::from_ref(&w),
        true,
        true,
        None,
    )?;
    Ok(if unity.len() == n { Some(unity) } else { None })
}

fn roots_in_power(e: &Basic, x: &Basic) -> O {
    let Some(cs) = coefficients(e, x)? else { return Ok(None) };
    let mut g: i64 = 0;
    for (k, _) in &cs {
        g = num_gcd(g, *k);
    }
    if g < 2 {
        return Ok(None);
    }
    let y: Basic = Dummy::new("y", &[]).0;
    let reduced: Vec<Basic> = cs
        .iter()
        .map(|(k, c)| mul(&[c.clone(), pow(&y, &int(k / g))?]))
        .collect::<PolyResult<_>>()?;
    let inner: Vec<Basic> = match crate::polys::polyroots::ex_roots(&expand(&add(&reduced)?)?, &y) {
        Ok(i) => i,
        Err(err) if crate::polys::rootoftools::is_failure(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(unity) = roots_of_unity(g as usize)? else {
        return Ok(None);
    };
    let mut result: Vec<Basic> = Vec::new();
    for value in inner {
        let principal: Basic = pow(&value, &Basic::from_rational(rat(1, g)))?;
        for u in &unity {
            result.push(mul(&[principal.clone(), u.clone()])?);
        }
    }
    Ok(Some(result))
}

fn num_gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// -- the inversion of the outer functions

fn inverse(f: &Basic) -> Option<fn(&Basic) -> R> {
    use crate::functions::elementary::hyperbolic as h;
    use crate::functions::elementary::inverse as inv;
    use crate::functions::elementary::trigonometric as t;
    use Function as F;
    let Head::Function(g) = f.head() else { return None };
    Some(match g {
        F::Tan => inv::atan,
        F::Cot => inv::acot,
        F::Sec => inv::asec,
        F::Csc => inv::acsc,
        F::Asin => t::sin,
        F::Acos => t::cos,
        F::Atan => t::tan,
        F::Acot => t::cot,
        F::Asec => t::sec,
        F::Acsc => t::csc,
        F::Sinh => inv::asinh,
        F::Cosh => inv::acosh,
        F::Tanh => inv::atanh,
        F::Coth => inv::acoth,
        F::Sech => inv::asech,
        F::Csch => inv::acsch,
        F::Asinh => h::sinh,
        F::Acosh => h::cosh,
        F::Atanh => h::tanh,
        F::Acoth => h::coth,
        F::Asech => h::sech,
        F::Acsch => h::csch,
        _ => return None,
    })
}

/// `(r, g)` with `f = rhs` equivalent to `g = r`, the free terms and
/// factors and the outer invertible functions moved to the right
/// (`invert`, SymPy's `_invert`).
pub fn invert(f: &Basic, x: &Basic, rhs: &Basic) -> PolyResult<(Basic, Basic)> {
    let (mut lhs, mut r) = (f.clone(), rhs.clone());
    for _ in 0..100 {
        if lhs == *x || !lhs.has(x) {
            break;
        }
        if lhs.is_add() {
            let (independent, dependent) = as_independent(&lhs, x, true)?;
            if independent != Basic::zero() {
                r = sub(&r, &independent)?;
                lhs = dependent;
                continue;
            }
            break;
        }
        if lhs.is_mul() {
            let (independent, dependent) = as_independent(&lhs, x, false)?;
            if independent != Basic::one() {
                r = div(&r, &independent)?;
                lhs = dependent;
                continue;
            }
            break;
        }
        if lhs.is_pow() {
            let (base, e) = (lhs.args()[0].clone(), lhs.args()[1].clone());
            if !e.has(x) {
                if crate::core::expr::is_integer_class(&e) && r != Basic::zero() {
                    break;
                }
                r = pow(&r, &div(&Basic::one(), &e)?)?;
                lhs = base;
                continue;
            }
            if !base.has(x) {
                r = div(&log(&r)?, &log(&base)?)?;
                lhs = e;
                continue;
            }
            break;
        }
        if lhs.is_function(Function::Exp) {
            r = log(&r)?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        if lhs.is_function(Function::Log) {
            r = exp(&r)?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        if lhs.is_function(Function::LambertW) && lhs.args().len() == 1 {
            r = mul(&[r.clone(), exp(&r)?])?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        if let Some(inv) = inverse(&lhs).filter(|_| lhs.args().len() == 1) {
            r = inv(&r)?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        break;
    }
    Ok((r, lhs))
}

// -- generators

fn as_base_q(g: &Basic) -> PolyResult<(Basic, i64)> {
    if g.is_function(Function::Exp) {
        let (c, rest) = crate::core::expr::as_coeff_mul(&g.args()[0]);
        if c.is_rational_class() && c != Basic::one() {
            return Ok((
                exp(&rest)?,
                i64::try_from(&denom(c.as_rational().expect("a rational"))).unwrap_or(1),
            ));
        }
        return Ok((g.clone(), 1));
    }
    if g.is_pow() {
        let (base, e) = (g.args()[0].clone(), g.args()[1].clone());
        if e.is_rational_class() {
            return Ok((
                base,
                i64::try_from(&denom(e.as_rational().expect("a rational"))).unwrap_or(1),
            ));
        }
        let (c, rest) = crate::core::expr::as_coeff_mul(&e);
        if c.is_rational_class() && c != Basic::one() {
            return Ok((
                pow(&base, &rest)?,
                i64::try_from(&denom(c.as_rational().expect("a rational"))).unwrap_or(1),
            ));
        }
    }
    Ok((g.clone(), 1))
}

/// The generators containing `x` of `e` read as a polynomial
/// (`_generators`).
pub fn generators(e: &Basic, x: &Basic) -> Vec<Basic> {
    fn visit(a: &Basic, x: &Basic, found: &mut Vec<Basic>) {
        if !a.has(x) {
            return;
        }
        if a == x {
            if !found.contains(x) {
                found.push(x.clone());
            }
            return;
        }
        if a.is_add() || a.is_mul() {
            for b in a.args() {
                visit(b, x, found);
            }
            return;
        }
        if a.is_pow() && crate::core::expr::is_integer_class(&a.args()[1]) {
            visit(&a.args()[0], x, found);
            return;
        }
        if !matches!(a.head(), Head::Tuple) && !crate::core::logic::is_boolean(a) && !found.contains(a) {
            found.push(a.clone());
        }
    }
    let mut found: Vec<Basic> = Vec::new();
    visit(e, x, &mut found);
    found
}

fn exponent_in(g: &Basic, base: &Basic, q: i64) -> PolyResult<Option<i64>> {
    if base.is_function(Function::Exp) && g.is_function(Function::Exp) {
        let r: Basic = cancel(&div(&g.args()[0], &base.args()[0])?)?;
        let k: Basic = mul(&[r.clone(), int(q)])?;
        return Ok(if r.is_rational_class() { integer_of(&k) } else { None });
    }
    let (b, e) = crate::core::expr::as_base_exp(g)?;
    let (bb, be) = crate::core::expr::as_base_exp(base)?;
    if b != bb {
        return Ok(None);
    }
    let r: Basic = cancel(&div(&e, &be)?)?;
    if r.is_rational_class() {
        return Ok(integer_of(&mul(&[r, int(q)])?));
    }
    Ok(None)
}

fn by_generator(numerator: &Basic, x: &Basic, depth: usize, keep: bool) -> O {
    let gens: Vec<Basic> = generators(numerator, x);
    if gens.is_empty() || gens.as_slice() == std::slice::from_ref(x) {
        return Ok(None);
    }
    let pairs: Vec<(Basic, i64)> = gens.iter().map(as_base_q).collect::<PolyResult<_>>()?;
    let mut bases: Vec<Basic> = Vec::new();
    for (b, _) in &pairs {
        if !bases.contains(b) {
            bases.push(b.clone());
        }
    }
    if gens.len() == 1 && !(is_application(&gens[0]) || gens[0].is_pow() || gens[0].is_symbol()) {
        return Ok(Some(vec![]));
    }
    let t: Basic = Dummy::new("t", &[]).0;
    let (replaced, generator): (Basic, Basic);
    if bases.len() == 1 && bases[0] != *x {
        let base: Basic = bases[0].clone();
        let mut q: i64 = 1;
        for (_, qi) in &pairs {
            q = q / num_gcd(q, *qi) * qi;
        }
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for g in &gens {
            let Some(k) = exponent_in(g, &base, q)? else {
                return Ok(None);
            };
            rule.insert(g.clone(), pow(&t, &int(k))?);
        }
        replaced = numerator.xreplace(&rule);
        if replaced.has(x) {
            return Ok(None);
        }
        generator = if q == 1 {
            base
        } else if base.is_function(Function::Exp) {
            exp(&div(&base.args()[0], &int(q))?)?
        } else {
            pow(&base, &Basic::from_rational(rat(1, q)))?
        };
    } else {
        let mut functions: Vec<Basic> = gens.iter().filter(|g| is_application(g)).cloned().collect();
        functions.sort_by_cached_key(|g| (count_applications(g), sort_key(g)));
        let Some(first) = functions.first().cloned() else {
            return Ok(None);
        };
        generator = first;
        replaced = subs(numerator, &generator, &t)?;
        if replaced.has(x) {
            return Ok(None);
        }
    }
    let Some(values) = solve_keep(&replaced, &t, depth + 1, keep)? else {
        return Ok(None);
    };
    let mut result: Vec<Basic> = Vec::new();
    for value in values {
        let Some(found) = solve_keep(&sub(&generator, &value)?, x, depth + 1, keep)? else {
            return Ok(None);
        };
        result.extend(found);
    }
    Ok(Some(result))
}

// -- radicals

fn is_rational_function(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(x), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}

fn fraction_of_together(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)
}

fn unrad(numerator: &Basic, x: &Basic, depth: usize, keep: bool) -> O {
    let gens: Vec<Basic> = generators(numerator, x).into_iter().filter(|g| g != x).collect();
    if gens.is_empty() {
        return Ok(None);
    }
    let mut bases: Vec<Basic> = Vec::new();
    let mut q: i64 = 1;
    for g in &gens {
        if !g.is_pow() || !g.args()[1].is_rational_class() || crate::core::expr::is_integer_class(&g.args()[1]) {
            return Ok(None);
        }
        let b: &Basic = &g.args()[0];
        if !is_rational_function(b, x) {
            return Ok(None);
        }
        if !bases.contains(b) {
            bases.push(b.clone());
        }
        let gq: i64 = i64::try_from(&denom(g.args()[1].as_rational().expect("a rational"))).unwrap_or(1);
        q = q / num_gcd(q, gq) * gq;
    }
    if bases.len() != 1 {
        return Ok(None);
    }
    let base: Basic = bases[0].clone();
    let t: Basic = Dummy::new("t", &[]).0;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for g in &gens {
        let k: Basic = mul(&[g.args()[1].clone(), int(q)])?;
        if integer_of(&k).is_none() {
            return Ok(None);
        }
        rule.insert(g.clone(), pow(&t, &k)?);
    }
    let polynomial: Basic = fraction_of_together(&numerator.xreplace(&rule))?.0;
    let (base_numerator, base_denominator) = fraction_of_together(&base)?;
    if crate::core::expr::polynomial_like(
        &polynomial,
        &[t.clone(), x.clone()],
        crate::core::expr::PolynomialKind::Polynomial,
    ) != Some(true)
    {
        return Ok(None);
    }
    let defining: Basic = sub(&mul(&[base_denominator.clone(), pow(&t, &int(q))?])?, &base_numerator)?;
    let mut eliminated: Option<Basic> = None;
    if q == 2 {
        eliminated = square_eliminated(&polynomial, &t, &base_numerator, &base_denominator)?;
    }
    if eliminated.is_none() {
        eliminated = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            crate::polys::polytools::resultant_expr(
                &expand(&polynomial)?,
                &expand(&defining)?,
                std::slice::from_ref(&t),
            )
        })?;
    }
    let Some(eliminated) = eliminated else { return Ok(None) };
    if !eliminated.has(x) {
        // a nonzero constant: no solution (x - sqrt(x**2 - 1) = 0); one which
        // vanishes for some values of the parameters leaves the equation
        // unsolved (the bug: sqrt(x**2 + a) - x = 0 had no solution, and at
        // a = 0 every x >= 0 is one)
        return Ok(if is(&eliminated, Predicate::zero) == Some(false) {
            Some(vec![])
        } else {
            None
        });
    }
    let Some(candidates) = solve_keep(&eliminated, x, depth + 1, keep)? else {
        return Ok(None);
    };
    let free = eliminated.free_symbols();
    if !(free.len() == 1 && free.contains(x)) {
        return Ok(Some(candidates));
    }
    Ok(Some(checked_by_roots(numerator, x, candidates, &eliminated)?))
}

fn value_of(e: &Basic) -> Option<(f64, f64)> {
    crate::numeric::reliable_complex(e, 30, &[])
}

fn checked_by_roots(
    numerator: &Basic,
    x: &Basic,
    candidates: Vec<Basic>,
    eliminated: &Basic,
) -> PolyResult<Vec<Basic>> {
    let Some(proxies) = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::polys::complexrootof::all_roots(eliminated, Some(x), false)
    })?
    else {
        return Ok(candidates);
    };
    let values: Vec<Option<(f64, f64)>> = proxies.iter().map(value_of).collect();
    let mut kept: Vec<Basic> = Vec::new();
    for c in candidates {
        if checksol(numerator, x, &c)?.is_some() || !crate::core::assumptions::is_number(&c) {
            kept.push(c);
            continue;
        }
        let Some((vr, vi)) = value_of(&c) else {
            kept.push(c);
            continue;
        };
        let size: f64 = vr.hypot(vi).max(1.0);
        let near: Vec<&Basic> = proxies
            .iter()
            .zip(&values)
            .filter(|(_, w)| w.is_some_and(|(wr, wi)| (wr - vr).hypot(wi - vi) < 1e-12 * size))
            .map(|(p, _)| p)
            .collect();
        if near.len() == 1 && checksol(numerator, x, near[0])? == Some(false) {
            continue;
        }
        kept.push(c);
    }
    Ok(kept)
}

fn square_eliminated(polynomial: &Basic, t: &Basic, n: &Basic, d: &Basic) -> PolyResult<Option<Basic>> {
    let Some(cs) = coefficients(polynomial, t)? else {
        return Ok(None);
    };
    let top: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
    let k: i64 = top / 2;
    let (mut even, mut odd): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
    for (degree, c) in &cs {
        let term: Basic = mul(&[c.clone(), pow(n, &int(degree / 2))?, pow(d, &int(k - degree / 2))?])?;
        if degree % 2 == 1 {
            odd.push(term);
        } else {
            even.push(term);
        }
    }
    let (a, b) = (add(&even)?, add(&odd)?);
    Ok(Some(expand(&sub(
        &mul(&[d.clone(), pow(&a, &int(2))?])?,
        &mul(&[n.clone(), pow(&b, &int(2))?])?,
    )?)?))
}

// -- the transcendental equations

fn tsolve(numerator: &Basic, x: &Basic, depth: usize, keep: bool) -> O {
    let (rhs, lhs) = invert(numerator, x, &Basic::zero())?;
    if lhs == *x {
        return Ok(Some(vec![rhs]));
    }
    if lhs.is_add() {
        let difference: Basic = sub(&lhs, &rhs)?;
        let factored: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            crate::polys::polytools::factor(
                &crate::simplify::powsimp::powdenest(&difference, false, false)?,
                &[],
                false,
                true,
            )
        })?;
        if let Some(factored) = factored {
            if factored.is_mul() && factored.args().iter().filter(|m| m.has(x)).count() > 1 {
                return solve_keep(&factored, x, depth + 1, keep);
            }
        }
        if rhs != Basic::zero() {
            let combined: Basic = crate::simplify::simplify::logcombine(&lhs, true)?;
            if count_function(&combined, Function::Log) != count_function(&lhs, Function::Log) {
                if combined.is_function(Function::Log) {
                    return solve_keep(&sub(&combined.args()[0], &exp(&rhs)?)?, x, depth + 1, keep);
                }
                return solve_keep(&sub(&combined, &rhs)?, x, depth + 1, keep);
            }
        }
    } else if lhs.is_pow() {
        let (base, e) = (lhs.args()[0].clone(), lhs.args()[1].clone());
        if let Some(n) = integer_of(&e) {
            if n >= 2 && rhs != Basic::zero() && !rhs.has(x) {
                return nth_roots(&base, &rhs, n as usize, x, depth, keep);
            }
            if sub(&lhs, &rhs)? != *numerator {
                return solve_keep(&sub(&lhs, &rhs)?, x, depth + 1, keep);
            }
        }
        if rhs == Basic::zero() && e.has(x) && base.has(x) {
            let Some(found) = solve_keep(&base, x, depth + 1, keep)? else {
                return Ok(None);
            };
            let mut kept: Vec<Basic> = Vec::new();
            for s in found {
                if subs(&e, x, &s)? != Basic::zero() {
                    kept.push(s);
                }
            }
            return Ok(Some(kept));
        }
        if base.has(x) && e.has(x) {
            return solve_keep(&sub(&mul(&[e, log(&base)?])?, &log(&rhs)?)?, x, depth + 1, keep);
        }
    } else if lhs.is_function(Function::Exp)
        || lhs.is_function(Function::Log)
        || (lhs.is_function(Function::LambertW) && lhs.args().len() == 1)
    {
        return solve_keep(&sub(&lhs, &rhs)?, x, depth + 1, keep);
    }
    if let Some(inverses) = multi_inverses(&lhs, &rhs)? {
        let argument: Basic = lhs.args()[0].clone();
        let mut result: Vec<Basic> = Vec::new();
        for value in inverses {
            let Some(found) = solve_keep(&sub(&argument, &value)?, x, depth + 1, keep)? else {
                return Ok(None);
            };
            result.extend(found);
        }
        return Ok(Some(distinct(result)));
    }
    super::bivariate::solve_lambert(&sub(&lhs, &rhs)?, x)
}

fn multi_inverses(f: &Basic, r: &Basic) -> O {
    use crate::functions::elementary::inverse as inv;
    if f.is_function(Function::Abs) && is_true(&f.args()[0], Predicate::real) {
        // r and -r, which are solutions where r >= 0 (see under_its_condition)
        return Ok(Some(vec![r.clone(), neg(r)?]));
    }
    let pi: Basic = Basic::pi();
    if f.is_function(Function::Sin) && f.args().len() == 1 {
        let a: Basic = inv::asin(r)?;
        return Ok(Some(vec![a.clone(), sub(&pi, &a)?]));
    }
    if f.is_function(Function::Cos) && f.args().len() == 1 {
        let a: Basic = inv::acos(r)?;
        return Ok(Some(vec![a.clone(), sub(&mul(&[int(2), pi])?, &a)?]));
    }
    Ok(None)
}

fn nth_roots(base: &Basic, r: &Basic, n: usize, x: &Basic, depth: usize, keep: bool) -> O {
    let Some(unity) = roots_of_unity(n)? else {
        return Ok(None);
    };
    let principal: Basic = principal_root(r, n)?;
    let slope: Basic = crate::core::function::derivative(base, x)?;
    let linear: bool = slope != Basic::zero() && !slope.has(x);
    let offset: Basic = if linear {
        subs(base, x, &Basic::zero())?
    } else {
        Basic::zero()
    };
    let mut result: Vec<Basic> = Vec::new();
    for u in unity {
        if linear {
            let shifted: Basic = sub(&mul(&[principal.clone(), u])?, &offset)?;
            result.push(if !is_one(&slope) {
                div(&shifted, &slope)?
            } else {
                shifted
            });
            continue;
        }
        let Some(found) = solve_keep(&sub(base, &mul(&[principal.clone(), u])?)?, x, depth + 1, keep)? else {
            return Ok(None);
        };
        result.extend(found);
    }
    Ok(Some(result))
}

fn principal_root(r: &Basic, n: usize) -> R {
    let e: Basic = Basic::from_rational(rat(1, n as i64));
    if !r.is_mul() {
        return pow(r, &e);
    }
    let (mut outside, mut inside): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
    for f in r.args() {
        if is_true(f, Predicate::positive) {
            outside.push(f.clone());
        } else {
            inside.push(f.clone());
        }
    }
    if outside.is_empty() {
        return pow(r, &e);
    }
    let powered: Vec<Basic> = outside.iter().map(|f| pow(f, &e)).collect::<PolyResult<_>>()?;
    mul(&[mul(&powered)?, pow(&mul(&inside)?, &e)?])
}

// -- the solver

fn simplified(v: &Basic) -> R {
    let found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::simplify::simplify::simplify(v, &crate::simplify::simplify::Options::default())
    })?;
    Ok(found.unwrap_or_else(|| v.clone()))
}

/// The solutions of `f = 0` (`None`: no method), unchecked except for the
/// denominators (`_solve`).
pub(crate) fn solve_inner(f: &Basic, x: &Basic, depth: usize) -> O {
    solve_keep(f, x, depth, false)
}

/// `_solve(f, x, depth, keep)`: with `keep`, a candidate with parameters is
/// dropped only when its residual is not zero whatever the parameters: one
/// which positive values of the symbols refute (the check of `checksol`
/// with `posify`) may hold for other values, and stays for its condition
/// (`a**2` for `sqrt(x) + a = 0`).
fn solve_keep(f: &Basic, x: &Basic, depth: usize, keep: bool) -> O {
    if depth > MAX_DEPTH {
        return Ok(None);
    }
    if !f.has(x) {
        return Ok(Some(vec![]));
    }
    if f == x {
        return Ok(Some(vec![Basic::zero()]));
    }
    let negative_exponent = |m: &Basic| m.is_pow() && is_true(&m.args()[1], Predicate::negative);
    if f.is_mul() {
        let mut found: Vec<Basic> = Vec::new();
        for m in f.args() {
            if !m.has(x) {
                if is_true(m, Predicate::infinite) {
                    return Ok(Some(vec![]));
                }
                continue;
            }
            if negative_exponent(m) && !m.args()[1].has(x) {
                continue;
            }
            let Some(solved) = solve_keep(m, x, depth + 1, keep)? else {
                return Ok(None);
            };
            found.extend(solved);
        }
        let denominators: Vec<Basic> = f
            .args()
            .iter()
            .filter(|m| negative_exponent(m) && m.args()[0].has(x))
            .map(|m| m.args()[0].clone())
            .collect();
        let mut result: Vec<Basic> = Vec::new();
        for v in distinct(found) {
            let mut zeroes: bool = false;
            for d in &denominators {
                if zeroes_denominator(d, x, &v)? {
                    zeroes = true;
                    break;
                }
            }
            if !zeroes {
                result.push(v);
            }
        }
        return Ok(Some(result));
    }
    let (numerator, denominator) = fraction_of_together(f)?;
    if !numerator.has(x) {
        return Ok(Some(vec![]));
    }
    let mut candidates: Option<Vec<Basic>> = None;
    let mut checked: bool = true;
    if let Some(cs) = coefficients(&numerator, x)? {
        if !cs.iter().any(|(_, c)| c.has(x)) {
            let degree: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
            if degree == 0 {
                return Ok(Some(vec![]));
            }
            candidates = polynomial_roots(&polynomial_of(&cs, x)?, x, degree as usize)?;
            checked = candidates.is_none();
        }
    }
    if candidates.is_none() {
        candidates = by_generator(&numerator, x, depth, keep)?;
    }
    if candidates.is_none() {
        candidates = unrad(&numerator, x, depth, keep)?;
    }
    if candidates.is_none() {
        candidates = tsolve(&numerator, x, depth, keep)?;
    }
    let Some(candidates) = candidates else { return Ok(None) };
    let mut result: Vec<Basic> = Vec::new();
    for v in distinct(candidates) {
        if v.free_symbols().contains(x) {
            continue;
        }
        if zeroes_denominator(&denominator, x, &v)? {
            continue;
        }
        if checked && checksol_with(&numerator, x, &v, !(keep && !v.free_symbols().is_empty()))? == Some(false) {
            continue;
        }
        result.push(v);
    }
    Ok(Some(result))
}

/// The solutions of `f = 0` for `x` (SymPy's `solve(f, x)`), sorted;
/// two or fewer simplified; those contradicting the assumptions of `x`
/// dropped; `None` when no method applies (`solve_equation`).
pub fn solve_equation(f: &Basic, x: &Basic) -> O {
    solve_equation_cases(f, x, true)
}

/// `solve_equation(f, x, cases)`: with `cases`, a root which holds for
/// some values of the parameters only (the unknown under a logarithm, an
/// inverse function, a radical, a symbolic power, an absolute value) is a
/// `Piecewise` with its condition, derived exactly from the residual (see
/// [`under_its_condition`]: no sample value of the parameters decides
/// anything); without, every root is returned as SymPy's `solve` returns
/// it (a candidate, for a caller which verifies what it makes of the roots
/// or wants every branch).
pub fn solve_equation_cases(f: &Basic, x: &Basic, cases: bool) -> O {
    solve_equation_with(f, x, cases, true)
}

/// `solve_equation(f, x, cases, lead_cases)`: the roots of a polynomial whose
/// leading coefficient vanishes for some values of the parameters come with
/// the cases of those values, where the degree drops and the roots are those
/// of the polynomial of lower degree; without `lead_cases`, for the callers
/// which take the generic roots only, they are left out.
pub fn solve_equation_with(f: &Basic, x: &Basic, cases: bool, lead_cases: bool) -> O {
    let Some(solved) = solve_inner(f, x, 0)? else {
        return Ok(None);
    };
    let mut found: Vec<Basic> = solved.clone();
    if found.len() <= 2 {
        found = distinct(found.iter().map(simplified).collect::<PolyResult<_>>()?);
    }
    let mut kept: Vec<Basic> = found
        .into_iter()
        .filter(|v| crate::core::assumptions::check_against(v, x) != Some(false))
        .collect();
    if cases {
        let candidates: Vec<Basic> = kept.clone();
        let mut conditioned: Vec<Basic> = Vec::new();
        for v in &kept {
            if let Some(w) = under_its_condition(f, x, v, false)? {
                conditioned.push(w);
            }
        }
        kept = distinct(conditioned);
        let parameters: bool = f.free_symbols().iter().any(|s| s != x);
        if parameters && has_branch_of(f, x) {
            // the candidates which positive values of the symbols refute, and which hold for other values
            // of the parameters: sqrt(x) + a = 0 had no root, and a**2 is one at a = -1
            if let Some(more) = solve_keep(f, x, 0, true)? {
                let mut more: Vec<Basic> = more.into_iter().filter(|v| !solved.contains(v)).collect();
                if more.len() <= 2 {
                    more = distinct(more.iter().map(simplified).collect::<PolyResult<_>>()?);
                }
                for v in more {
                    if candidates.contains(&v)
                        || v.free_symbols().is_empty()
                        || crate::core::assumptions::check_against(&v, x) == Some(false)
                    {
                        continue;
                    }
                    if let Some(recovered) = under_its_condition(f, x, &v, true)? {
                        if !kept.contains(&recovered) {
                            kept.push(recovered);
                        }
                    }
                }
            }
        }
        if lead_cases {
            kept = with_degree_cases(f, x, kept, false)?;
        }
    }
    kept.sort_by_cached_key(sort_key);
    Ok(Some(kept))
}

/// The pairs of a root under `condition`: those of a root by cases (without
/// its `nan`), each with `condition` added (`_case_pairs`).
fn case_pairs(v: &Basic, condition: &Basic) -> Vec<Basic> {
    use crate::functions::elementary::piecewise::expr_cond_pair;
    if !matches!(v.head(), Head::Piecewise) {
        return vec![expr_cond_pair(v, condition)];
    }
    let mut pairs: Vec<Basic> = Vec::new();
    for pair in v.args() {
        let (value, holds) = (&pair.args()[0], &pair.args()[1]);
        if matches!(value.head(), Head::NaN) {
            continue;
        }
        let both: Basic = and2(condition.clone(), holds.clone());
        if !is_false_node(&both) {
            pairs.push(expr_cond_pair(value, &both));
        }
    }
    pairs
}

/// The roots `found` of `f = 0` with the cases of the values of the
/// parameters at which the leading coefficient of its numerator, a polynomial
/// in `x`, vanishes: the degree drops there and the roots are those of the
/// polynomial of lower degree, solved with the value of a parameter
/// substituted where the coefficient is linear in it with a numerical root
/// (`Eq(a, 0)`), under `Eq(lead, 0)` otherwise. The `k`-th root is
/// `Piecewise((k-th root of lower degree, Eq(lead, 0)), (k-th generic root,
/// Ne(lead, 0)), (nan, True))`. (The bug: the roots of `a*x**2 + b*x + c` were
/// `(-b +- sqrt(b**2 - 4*a*c))/(2*a)`, `nan` at `a = 0`, where `-c/b` is one;
/// those of `a*x**3 + x + 1`, Cardano's, `nan` or infinite at `a = 0`, where
/// `-1` is one.) The solveset port does the same (`with_vanishing_lead`). The
/// roots are left alone where the polynomial of lower degree has none (they
/// are no numbers there either), but for the roots of a polynomial of lower
/// degree (`inner`), which take the cases of their own leading coefficient
/// (`_with_degree_cases`).
fn with_degree_cases(f: &Basic, x: &Basic, found: Vec<Basic>, inner: bool) -> PolyResult<Vec<Basic>> {
    use crate::core::relational::{eq, ne};
    use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
    let at = |e: &Basic, p: &Basic, v: &Basic| -> R {
        let rule: HashMap<Basic, Basic> = [(p.clone(), v.clone())].into_iter().collect();
        crate::core::function::xreplace_evaluated(e, &rule)
    };
    let (numerator, mut denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(f, false, true)?)?;
    let Some(cs) = coefficients(&numerator, x)? else {
        return Ok(found);
    };
    let Some((degree, lead)) = cs.iter().max_by_key(|(k, _)| *k).cloned() else {
        return Ok(found);
    };
    if cs.iter().any(|(_, c)| c.has(x))
        || degree < 1
        || lead.free_symbols().is_empty()
        || is(&lead, Predicate::zero) == Some(false)
    {
        return Ok(found);
    }
    let mut lower: Basic = expand(&sub(&numerator, &mul(&[lead.clone(), pow(x, &int(degree))?])?)?)?;
    let parameters: Vec<Basic> = lead
        .free_symbols()
        .into_iter()
        .filter(|s| s.is_symbol() && s != x)
        .collect();
    // the value of the one parameter in which the leading coefficient is linear, a number
    let mut substitution: Option<(Basic, Basic)> = None;
    if let [p] = parameters.as_slice() {
        if let Some(linear) = coefficients(&lead, p)? {
            if linear.iter().map(|(k, _)| *k).max() == Some(1) {
                let get = |k: i64| linear.iter().find(|(d, _)| *d == k).map(|(_, c)| c.clone());
                let value: Basic = mul(&[
                    int(-1),
                    get(0).unwrap_or_else(Basic::zero),
                    pow(&get(1).expect("a linear coefficient"), &int(-1))?,
                ])?;
                if value.free_symbols().is_empty() {
                    substitution = Some((p.clone(), value));
                }
            }
        }
    }
    let vanishing: Basic = crate::core::expr::as_coeff_mul(&crate::core::expr::primitive(&lead)?.1).1;
    let case: Basic = match &substitution {
        Some((p, value)) => {
            lower = at(&lower, p, value)?;
            denominator = at(&denominator, p, value)?;
            eq(p, value)?
        }
        None => eq(&vanishing, &zero())?,
    };
    if is_false_node(&case) || denominator == zero() {
        return Ok(found);
    }
    let reduced: Basic = mul(&[lower, pow(&denominator, &int(-1))?])?;
    let lower_roots: Vec<Basic> = if reduced.has(x) {
        match solve_equation_with(&reduced, x, true, false)? {
            Some(roots) => roots,
            None => return Ok(found),
        }
    } else {
        Vec::new()
    };
    let lower_roots: Vec<Basic> = with_degree_cases(&reduced, x, lower_roots, true)?;
    if lower_roots.is_empty() && !inner {
        // (no root of lower degree: the generic roots, a division by the leading coefficient, are no
        // numbers there either, as SymPy's solve has them: -v*y**3/(v*y + 1) for -p/(p*y + y**3) - v)
        return Ok(found);
    }
    let nonzero: Basic = ne(&vanishing, &zero())?;
    let mut result: Vec<Basic> = Vec::new();
    for k in 0..found.len().max(lower_roots.len()) {
        let mut pairs: Vec<Basic> = Vec::new();
        if let Some(r) = lower_roots.get(k) {
            pairs.extend(case_pairs(r, &case));
        }
        if let Some(r) = found.get(k) {
            pairs.extend(case_pairs(r, &nonzero));
        }
        if !pairs.is_empty() {
            pairs.push(expr_cond_pair(&Basic::atom(Head::NaN), &true_()));
            result.push(piecewise_node(pairs));
        }
    }
    Ok(result)
}

/// The inverse trigonometric and hyperbolic functions, each with the
/// function it inverts and its name (`_inverse_pairs`).
const INVERSE_PAIRS: [(Function, Function, &str); 12] = [
    (Function::Asin, Function::Sin, "asin"),
    (Function::Acos, Function::Cos, "acos"),
    (Function::Atan, Function::Tan, "atan"),
    (Function::Acot, Function::Cot, "acot"),
    (Function::Asec, Function::Sec, "asec"),
    (Function::Acsc, Function::Csc, "acsc"),
    (Function::Asinh, Function::Sinh, "asinh"),
    (Function::Acosh, Function::Cosh, "acosh"),
    (Function::Atanh, Function::Tanh, "atanh"),
    (Function::Acoth, Function::Coth, "acoth"),
    (Function::Asech, Function::Sech, "asech"),
    (Function::Acsch, Function::Csch, "acsch"),
];

/// For an inverse trigonometric or hyperbolic function, the function it
/// inverts and its name (`_inverted_function`).
fn inverted_function(node: &Basic) -> Option<(Function, &'static str)> {
    INVERSE_PAIRS
        .iter()
        .find(|(outer, _, _)| node.is_function(*outer))
        .map(|(_, inner, name)| (*inner, *name))
}

fn is_integer_exponent(e: &Basic) -> bool {
    crate::core::expr::is_integer_class(e)
}

fn has_piecewise(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise))
}

/// Whether `x` occurs in `f` under a function whose inversion is no
/// equivalence: a logarithm, an inverse trigonometric or hyperbolic
/// function, Lambert's function, an absolute value, or a power with an
/// exponent which is no integer (`_has_branch_of`).
fn has_branch_of(f: &Basic, x: &Basic) -> bool {
    f.preorder().iter().any(|n| {
        if n.is_pow() {
            return n.args()[0].has(x) && !is_integer_exponent(&n.args()[1]);
        }
        n.has(x)
            && (n.is_function(Function::Log)
                || n.is_function(Function::LambertW)
                || n.is_function(Function::Abs)
                || inverted_function(n).is_some())
    })
}

/// `re(u)` or `im(u)`, left unevaluated when its expansion goes through
/// the polar form of `u` (`_part`).
pub(crate) fn part(u: &Basic, imaginary: bool) -> R {
    use crate::functions::elementary::complexes as c;
    let expanded: Basic = if imaginary { c::im(u)? } else { c::re(u)? };
    let polar: bool = expanded
        .preorder()
        .iter()
        .any(|n| n.is_function(Function::Atan2) || n.is_function(Function::Abs));
    if polar {
        let f: Function = if imaginary { Function::Im } else { Function::Re };
        return Ok(Basic::new(Head::Function(f), vec![u.clone()]));
    }
    Ok(expanded)
}

fn zero() -> Basic {
    Basic::zero()
}

fn and2(a: Basic, b: Basic) -> Basic {
    crate::core::logic::and_(&[a, b])
}

fn true_() -> Basic {
    crate::core::logic::true_()
}

fn false_() -> Basic {
    crate::core::logic::false_()
}

fn is_true_node(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}

fn is_false_node(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}

/// The condition on `u` of `inverse(function(u)) = u` for the inverse
/// function `name`: its principal range, with the part of its border which
/// belongs to it; `None` for a range which is not written here
/// (`_principal_range`).
fn principal_range(name: &str, u: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::logic::or_;
    use crate::core::relational::{eq, ge, gt, le, lt};
    let pi: Basic = Basic::pi();
    let half: Basic = div(&pi, &int(2))?;
    let minus_half: Basic = neg(&half)?;
    let z: Basic = zero();
    if is_true(u, Predicate::real) {
        return Ok(Some(match name {
            "asinh" | "atanh" | "acoth" | "acsch" => true_(),
            "asin" | "acsc" => and2(le(&minus_half, u)?, le(u, &half)?),
            "acos" | "asec" => and2(ge(u, &z)?, le(u, &pi)?),
            "atan" => and2(lt(&minus_half, u)?, lt(u, &half)?),
            "acot" => and2(lt(&minus_half, u)?, le(u, &half)?),
            "acosh" | "asech" => nonnegative(u)?,
            _ => return Ok(None),
        }));
    }
    let (r, j) = (part(u, false)?, part(u, true)?);
    Ok(Some(match name {
        "asin" => or_(&[
            and2(lt(&minus_half, &r)?, lt(&r, &half)?),
            and2(eq(&r, &half)?, le(&j, &z)?),
            and2(eq(&r, &minus_half)?, ge(&j, &z)?),
        ]),
        "acos" => or_(&[
            and2(lt(&z, &r)?, lt(&r, &pi)?),
            and2(eq(&r, &z)?, ge(&j, &z)?),
            and2(eq(&r, &pi)?, le(&j, &z)?),
        ]),
        "atan" => or_(&[
            and2(lt(&minus_half, &r)?, lt(&r, &half)?),
            and2(eq(&r, &half)?, gt(&j, &z)?),
            and2(eq(&r, &minus_half)?, lt(&j, &z)?),
        ]),
        "asinh" => or_(&[
            and2(lt(&minus_half, &j)?, lt(&j, &half)?),
            and2(eq(&j, &half)?, ge(&r, &z)?),
            and2(eq(&j, &minus_half)?, le(&r, &z)?),
        ]),
        "acosh" => or_(&[
            crate::core::logic::and_(&[gt(&r, &z)?, lt(&neg(&pi)?, &j)?, le(&j, &pi)?]),
            crate::core::logic::and_(&[eq(&r, &z)?, ge(&j, &z)?, le(&j, &pi)?]),
        ]),
        "atanh" => or_(&[
            and2(lt(&minus_half, &j)?, lt(&j, &half)?),
            and2(eq(&j, &half)?, lt(&r, &z)?),
            and2(eq(&j, &minus_half)?, gt(&r, &z)?),
        ]),
        _ => return Ok(None),
    }))
}

/// `u >= 0` for a real `u`, written on what a rational factor multiplies
/// and on the base of a reciprocal (`s > 0` for `2/s`) (`_nonnegative`).
fn nonnegative(u: &Basic) -> R {
    use crate::core::relational::{ge, gt, le, lt};
    let (c, rest) = crate::core::expr::as_coeff_mul(u);
    let negative: bool = is_true(&c, Predicate::negative);
    if rest.is_pow() {
        if let Some(p) = integer_of(&rest.args()[1]) {
            if p < 0 && p.rem_euclid(2) == 1 {
                let base: &Basic = &rest.args()[0];
                return if negative { lt(base, &zero()) } else { gt(base, &zero()) };
            }
        }
    }
    if negative {
        le(&rest, &zero())
    } else {
        ge(&rest, &zero())
    }
}

/// The exact condition on the parameters under which `v` is a real
/// number, where the assumptions or one root tell it (`true` or `false`
/// by the assumptions, `b >= 0` for a sum of real terms and of one rational
/// multiple of a root `b**(p/q)` with `|p/q| < 1`); `None` otherwise
/// (`radical_real_condition`).
pub fn radical_real_condition(v: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::relational::{eq, ge, gt};
    match is(v, Predicate::real) {
        Some(true) => return Ok(Some(true_())),
        Some(false) => return Ok(Some(false_())),
        None => {}
    }
    let terms: Vec<Basic> = if v.is_add() { v.args().to_vec() } else { vec![v.clone()] };
    let others: Vec<&Basic> = terms.iter().filter(|t| !is_true(t, Predicate::real)).collect();
    if others.len() == 1 {
        let (mut c, mut rest) = crate::core::expr::as_coeff_mul(others[0]);
        if let Some(scaled) = without_real_factor(others[0])? {
            // (a real number which is not rational as the factor: sqrt(2)*sqrt(a))
            c = Basic::one();
            rest = scaled.rest;
        }
        if c != zero() && rest.is_pow() {
            if let Some(e) = rest.args()[1].as_rational() {
                let (p, q) = (numer(e), denom(e));
                if q > Int::from(1) && &p * &p < &q * &q {
                    let base: &Basic = &rest.args()[0];
                    let positive: bool = p > Int::from(0);
                    if is_true(base, Predicate::real) {
                        return Ok(Some(if positive {
                            nonnegative(base)?
                        } else {
                            gt(base, &zero())?
                        }));
                    }
                    let (r, j) = (part(base, false)?, part(base, true)?);
                    let sign: Basic = if positive { ge(&r, &zero())? } else { gt(&r, &zero())? };
                    return Ok(Some(and2(eq(&j, &zero())?, sign)));
                }
            }
        }
    }
    Ok(None)
}

/// The condition on the parameters under which `v` is a real number,
/// exact wherever `v` is defined: the one of [`radical_real_condition`]
/// where it gives one, `Eq(im(v), 0)` otherwise (`real_condition`).
pub fn real_condition(v: &Basic) -> R {
    if let Some(found) = radical_real_condition(v)? {
        return Ok(found);
    }
    crate::core::relational::eq(&part(v, true)?, &zero())
}

/// The statement of [`sign_statement`]: `e op 0` for the four inequalities,
/// "`e` is a real number" (`'real'`) or "`e` is not zero" (`'nonzero'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignOp {
    Gt,
    Ge,
    Lt,
    Le,
    Real,
    Nonzero,
}

impl SignOp {
    /// The operator of an inequality (`None` for `==` and `!=`).
    pub fn of(op: crate::core::basic::RelOp) -> Option<SignOp> {
        use crate::core::basic::RelOp;
        match op {
            RelOp::Gt => Some(SignOp::Gt),
            RelOp::Ge => Some(SignOp::Ge),
            RelOp::Lt => Some(SignOp::Lt),
            RelOp::Le => Some(SignOp::Le),
            _ => None,
        }
    }

    fn is_inequality(self) -> bool {
        matches!(self, SignOp::Gt | SignOp::Ge | SignOp::Lt | SignOp::Le)
    }

    /// The inequality with its sides turned (`>` for `<`).
    fn flipped(self) -> SignOp {
        match self {
            SignOp::Gt => SignOp::Lt,
            SignOp::Ge => SignOp::Le,
            SignOp::Lt => SignOp::Gt,
            SignOp::Le => SignOp::Ge,
            other => other,
        }
    }
}

/// `e op 0` evaluated (`_compared`).
fn compared(op: SignOp, e: &Basic) -> R {
    use crate::core::relational::{ge, gt, le, lt};
    let z: Basic = zero();
    match op {
        SignOp::Gt => gt(e, &z),
        SignOp::Ge => ge(e, &z),
        SignOp::Lt => lt(e, &z),
        SignOp::Le => le(e, &z),
        _ => unreachable!("an inequality"),
    }
}

/// `Ne(e, 0)`, the node (`Ne(e, zero)`).
fn ne_node(e: &Basic) -> Basic {
    Basic::new(Head::Relational(crate::core::basic::RelOp::Ne), vec![e.clone(), zero()])
}

/// `e op 0` for `op` among `>`, `>=`, `<`, `<=`, or "`e` is a real number"
/// for `Real`, as a statement which is exact for parameters which are not
/// known to be real, and which no value of them makes an error of the core
/// (`I > 0` is one): `Eq(im(a), 0) & (re(a) > 0)` for `a > 0`. A rational
/// factor, a reciprocal and a principal root are taken off first:
/// `sqrt(w) > 0` is `w > 0` (the principal root of a number off the
/// positive half-line is not real), `-sqrt(w) > 0` is false, `1/w > 0` is
/// `w > 0` (`sign_statement`).
pub fn sign_statement(e: &Basic, op: SignOp) -> R {
    use crate::core::relational::eq;
    let z: Basic = zero();
    let mut op: SignOp = op;
    if is_true(e, Predicate::real) {
        if op == SignOp::Nonzero {
            return Ok(match is(e, Predicate::zero) {
                None => ne_node(e),
                Some(true) => false_(),
                Some(false) => true_(),
            });
        }
        if op == SignOp::Real {
            return Ok(true_());
        }
        // (sqrt(p) - 1 > 0 for a positive p as p - 1 > 0)
        return match square_root_compared(e, op)? {
            Some(found) => Ok(found),
            None => compared(op, e),
        };
    }
    if is(e, Predicate::extended_real) == Some(false) {
        return Ok(false_());
    }
    if let Some(scaled) = without_real_factor(e)? {
        // a real number which is not zero as a factor (not only a rational one: sqrt(2)*sqrt(a) >= 0 was
        // written on atan2(im(a), re(a))/2, which is not a number at a = 0, and the solution 0 of
        // x**2 = 2*a under x >= 0 was lost there)
        if scaled.negative && op.is_inequality() {
            op = op.flipped();
        }
        return sign_statement(&scaled.rest, op);
    }
    let (c, rest) = crate::core::expr::as_coeff_mul(e);
    if c != z && rest.is_pow() {
        if let Some(p) = rest.args()[1].as_rational().cloned() {
            let w: Basic = rest.args()[0].clone();
            let (pn, pq) = (numer(&p), Int::from(denom(&p)));
            if pn == Int::from(-1) && pq == Int::from(1) {
                if matches!(op, SignOp::Real | SignOp::Nonzero) {
                    return sign_statement(&w, SignOp::Nonzero);
                }
                return sign_statement(
                    &w,
                    if matches!(op, SignOp::Gt | SignOp::Ge) {
                        SignOp::Gt
                    } else {
                        SignOp::Lt
                    },
                );
            }
            if pq > Int::from(1) && &pn * &pn < &pq * &pq {
                // a principal root: a real number for w >= 0 only (w > 0 under a negative exponent), and
                // not a negative one
                let positive: bool = pn > Int::from(0);
                let defined: Basic = sign_statement(&w, if positive { SignOp::Ge } else { SignOp::Gt })?;
                if matches!(op, SignOp::Real | SignOp::Ge) {
                    return Ok(defined);
                }
                if matches!(op, SignOp::Gt | SignOp::Nonzero) {
                    return sign_statement(&w, SignOp::Gt);
                }
                if op == SignOp::Le && positive {
                    return eq(&w, &z);
                }
                return Ok(false_());
            }
        }
    }
    let logarithm: Option<Basic> = if c == Basic::one() { log_compared(e, op)? } else { None };
    if let Some(logarithm) = logarithm {
        // real terms and one logarithm of a real expression (the bound log(r) of a statement on the
        // unknown): 1 - log(r) > 0 was written Eq(-arg(r), 0) & (re(1 - log(r)) > 0)
        return Ok(logarithm);
    }
    if let Some((numerator, denominator)) = real_quotient(&rest)? {
        // a quotient of real expressions: a number where the denominator is not zero, with the sign of
        // the product there ((a > 0) & (1/a - 1 < 0) was an error of the core at a = 0: zoo < 0)
        let defined: Basic = ne_node(&denominator);
        if op == SignOp::Real {
            return Ok(defined);
        }
        if op == SignOp::Nonzero {
            return Ok(and2(defined, ne_node(&numerator)));
        }
        let product: Basic = compared(op, &crate::core::mul::mul(&[numerator, denominator])?)?;
        return Ok(if matches!(op, SignOp::Gt | SignOp::Lt) {
            product
        } else {
            and2(defined, product)
        });
    }
    let radical: Option<Basic> = if c == Basic::one() {
        radical_real_condition(e)?
    } else {
        None
    };
    if let Some(radical) = radical {
        // real terms and one root: a real number where the root is one, a nonnegative number then
        if is_false_node(&radical) || op == SignOp::Real {
            return Ok(radical);
        }
        if let Some(decided) = sign_beside_a_root(e, op)? {
            return Ok(if decided { radical } else { false_() });
        }
        if let Some(found) = square_root_compared(e, op)? {
            return Ok(found);
        }
        let r: Basic = part(e, false)?;
        return Ok(and2(
            radical,
            if op == SignOp::Nonzero {
                ne_node(&r)
            } else {
                compared(op, &r)?
            },
        ));
    }
    let two_roots: Option<Basic> = if c == Basic::one() {
        square_root_compared(e, op)?
    } else {
        None
    };
    if let Some(two_roots) = two_roots {
        // (two roots of real bases: sqrt(r) - sqrt(r + 1) < 0, of the ends of two intervals)
        return Ok(two_roots);
    }
    let over: Option<(Basic, Basic)> = if c == Basic::one() {
        over_real_denominator(&rest)?
    } else {
        None
    };
    if let Some((numerator, denominator)) = over {
        // an expression which is not known to be real over a real denominator (the root (-b + sqrt(d))/(2*a)
        // of a quadratic with the parameter in its leading coefficient, compared with the end of a
        // region): a number where the denominator is not zero, with the sign of the numerator where the
        // denominator is positive and the opposite one where it is negative (it was written on the real
        // and imaginary parts of the quotient)
        let defined: Basic = ne_node(&denominator);
        if matches!(op, SignOp::Real | SignOp::Nonzero) {
            return Ok(and2(defined, sign_statement(&numerator, op)?));
        }
        let turned: SignOp = op.flipped();
        return Ok(crate::core::logic::or_(&[
            and2(compared(SignOp::Gt, &denominator)?, sign_statement(&numerator, op)?),
            and2(compared(SignOp::Lt, &denominator)?, sign_statement(&numerator, turned)?),
        ]));
    }
    let real: Basic = eq(&part(&rest, true)?, &z)?;
    if op == SignOp::Real {
        return Ok(real);
    }
    Ok(and2(
        real,
        if op == SignOp::Nonzero {
            ne_node(&rest)
        } else {
            compared(op, &part(&rest, false)?)?
        },
    ))
}

/// `e = 0` for `e = k*w**(1/n) + d` with real numbers `k != 0` and `d` and
/// a principal root of an expression `w` in the parameters, as an equation
/// on `w`: the principal root is the number `t = -d/k` exactly where `t >=
/// 0` and `w = t**n` (it is no negative number), and the equation is
/// written for the parameter where `w` is linear in one symbol with
/// numbers for coefficients: `Eq(a, 10 - 6*sqrt(3))` for `(-a)**(1/3) -
/// (-1 + sqrt(3))`. `None` for another expression, or where the sign of `t`
/// is not known (`root_equation`).
pub fn root_equation(e: &Basic) -> PolyResult<Option<Basic>> {
    let terms: Vec<Basic> = if e.is_add() { e.args().to_vec() } else { vec![e.clone()] };
    let mut found: Vec<(usize, RootTerm)> = Vec::new();
    for (index, t) in terms.iter().enumerate() {
        if let Some(term) = root_term(t)? {
            found.push((index, term));
        }
    }
    if found.len() != 1 {
        return Ok(None);
    }
    let (index, term) = found.pop().expect("one root");
    let others: Vec<Basic> = terms
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != index)
        .map(|(_, t)| t.clone())
        .collect();
    let d: Basic = add(&others)?;
    if !d.free_symbols().is_empty() || !is_true(&d, Predicate::real) {
        return Ok(None);
    }
    let t: Basic = expand(&div(&neg(&d)?, &term.c)?)?;
    if is_true(&t, Predicate::negative) {
        return Ok(Some(false_()));
    }
    if !is_true(&t, Predicate::nonnegative) {
        return Ok(None);
    }
    let power: Basic = expand(&pow(&t, &int(term.n))?)?;
    let w: Basic = term.base;
    let free = w.free_symbols();
    let symbols: Vec<Basic> = free.iter().filter(|s| s.is_symbol()).cloned().collect();
    if symbols.len() == 1 && free.len() == 1 {
        if let Some(cs) = coefficients(&w, &symbols[0])? {
            let slope: Option<&Basic> = cs.iter().find(|(k, _)| *k == 1).map(|(_, c)| c);
            let zero_: Basic = zero();
            let constant: &Basic = cs.iter().find(|(k, _)| *k == 0).map(|(_, c)| c).unwrap_or(&zero_);
            if let Some(slope) = slope {
                if cs.iter().all(|(k, _)| *k == 0 || *k == 1)
                    && slope.free_symbols().is_empty()
                    && constant.free_symbols().is_empty()
                {
                    let value: Basic = expand(&div(&sub(&power, constant)?, slope)?)?;
                    return Ok(Some(crate::core::relational::eq(&symbols[0], &value)?));
                }
            }
        }
    }
    Ok(Some(crate::core::relational::eq(&w, &power)?))
}

/// `k*log(w) + d op 0` (or "it is a real number", or "it is not zero") for
/// a real number `k` of known sign, a real expression `w` and a real `d`,
/// as a statement on `w`: the logarithm of a real number is a real number
/// for `w > 0` only, and grows with `w` there, so that `log(w) > t` is `w >
/// exp(t)` and `log(w) < t` is `0 < w < exp(t)`; no value of the
/// parameters makes an error of the core of these (`1 - log(r) > 0` is one
/// at a negative `r`). `None` for another expression (`_log_compared`).
fn log_compared(e: &Basic, op: SignOp) -> PolyResult<Option<Basic>> {
    let terms: Vec<Basic> = if e.is_add() { e.args().to_vec() } else { vec![e.clone()] };
    let others: Vec<usize> = (0..terms.len())
        .filter(|i| !is_true(&terms[*i], Predicate::real))
        .collect();
    if others.len() != 1 {
        return Ok(None);
    }
    let index: usize = others[0];
    let term: &Basic = &terms[index];
    let logarithm: Basic = match without_real_factor(term)? {
        None => term.clone(),
        Some(scaled) => scaled.rest,
    };
    if !logarithm.is_function(Function::Log) {
        return Ok(None);
    }
    let w: Basic = logarithm.args()[0].clone();
    let rule: HashMap<Basic, Basic> = [(logarithm.clone(), Basic::one())].into_iter().collect();
    let k: Basic = term.xreplace(&rule);
    let negative: Option<bool> = known_sign(&k);
    let d: Basic = add(&terms
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != index)
        .map(|(_, t)| t.clone())
        .collect::<Vec<Basic>>())?;
    let Some(negative) = negative else {
        return Ok(None);
    };
    if !is_true(&w, Predicate::real) || *term != mul(&[k.clone(), logarithm.clone()])? || !is_true(&d, Predicate::real)
    {
        return Ok(None);
    }
    let positive: Basic = sign_statement(&w, SignOp::Gt)?;
    if op == SignOp::Real {
        return Ok(Some(positive));
    }
    let bound: Basic = exp(&expand(&div(&neg(&d)?, &k)?)?)?;
    if !is_true(&bound, Predicate::real) {
        return Ok(None);
    }
    if op == SignOp::Nonzero {
        let unequal: Basic = Basic::new(Head::Relational(crate::core::basic::RelOp::Ne), vec![w, bound]);
        return Ok(Some(and2(positive, unequal)));
    }
    let op: SignOp = if negative { op.flipped() } else { op };
    let compared: Basic = sign_statement(&sub(&w, &bound)?, op)?;
    Ok(Some(if matches!(op, SignOp::Gt | SignOp::Ge) {
        compared
    } else {
        and2(positive, compared)
    }))
}

/// The numerator and the denominator of `e` over a common denominator,
/// when both are real for every value of their symbols and the
/// denominator is not a number; `None` otherwise (`_real_quotient`).
fn real_quotient(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let symbols = e.free_symbols();
    if symbols.is_empty() || symbols.iter().any(|symbol| !is_true(symbol, Predicate::real)) {
        return Ok(None);
    }
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)?;
    if denominator.free_symbols().is_empty()
        || !is_true(&numerator, Predicate::real)
        || !is_true(&denominator, Predicate::real)
    {
        return Ok(None);
    }
    Ok(Some((numerator, denominator)))
}

/// A product without its factors which are real numbers of a known sign,
/// and whether their product is negative (`_without_real_factor`).
pub(crate) struct Scaled {
    pub negative: bool,
    pub rest: Basic,
}

/// Whether the number `c` is negative, for a real number which the core
/// knows to be positive or negative; `None` for another expression
/// (`_known_sign`).
fn known_sign(c: &Basic) -> Option<bool> {
    if !c.free_symbols().is_empty() || !is_true(c, Predicate::real) {
        return None;
    }
    if is_true(c, Predicate::positive) {
        return Some(false);
    }
    if is_true(c, Predicate::negative) {
        return Some(true);
    }
    None
}

/// A product without its factors which are real numbers of a known sign,
/// and whether their product is negative; `None` when there is no such
/// factor (or nothing else) (`_without_real_factor`).
fn without_real_factor(e: &Basic) -> PolyResult<Option<Scaled>> {
    if !e.is_mul() {
        return Ok(None);
    }
    let mut negative: bool = false;
    let mut rest: Vec<Basic> = Vec::new();
    for factor in e.args() {
        match known_sign(factor) {
            None => rest.push(factor.clone()),
            Some(true) => negative = !negative,
            Some(false) => {}
        }
    }
    if rest.is_empty() || rest.len() == e.args().len() {
        return Ok(None);
    }
    Ok(Some(Scaled {
        negative,
        rest: mul(&rest)?,
    }))
}

/// The numerator and the denominator of `e` over a common denominator, for
/// a denominator which is a polynomial in real symbols (not a number) and a
/// numerator without a denominator of its own; `None` otherwise
/// (`_over_real_denominator`).
fn over_real_denominator(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let symbols = e.free_symbols();
    if symbols.is_empty() || symbols.iter().any(|symbol| !is_true(symbol, Predicate::real)) {
        return Ok(None);
    }
    use crate::polys::rationaltools::together;
    use crate::simplify::radsimp::fraction;
    let (numerator, denominator) = fraction(&together(e, false, true)?)?;
    // (the symbols sorted by name: those of the denominator)
    let mut of_denominator: Vec<Basic> = denominator.free_symbols().into_iter().collect();
    of_denominator.sort_by_key(crate::core::symbol::name_key);
    if of_denominator.is_empty()
        || !is_true(&denominator, Predicate::real)
        || crate::core::expr::polynomial_like(
            &denominator,
            &of_denominator,
            crate::core::expr::PolynomialKind::Polynomial,
        ) != Some(true)
    {
        return Ok(None);
    }
    if fraction(&together(&numerator, false, true)?)?.1 != Basic::one() {
        return Ok(None);
    }
    Ok(Some((numerator, denominator)))
}

/// A real number of known sign times a principal root `w**(1/n)`
/// (`_root_term`).
struct RootTerm {
    /// whether the number is negative
    negative: bool,
    /// the number
    c: Basic,
    /// `w`
    base: Basic,
    /// `n`
    n: i64,
}

/// A real number of known sign times a principal root `w**(1/n)`: whether
/// the number is negative, the number, `w` and `n`; `None` for another
/// term (`_root_term`).
fn root_term(term: &Basic) -> PolyResult<Option<RootTerm>> {
    let root: Basic = match without_real_factor(term)? {
        None => term.clone(),
        Some(scaled) => scaled.rest,
    };
    if !root.is_pow() || root.free_symbols().is_empty() {
        return Ok(None);
    }
    let Some(exponent) = root.args()[1].as_rational().cloned() else {
        return Ok(None);
    };
    let n: Option<i64> = i64::try_from(&Int::from(denom(&exponent))).ok();
    let Some(n) = n.filter(|n| *n > 1 && numer(&exponent) == Int::ONE) else {
        return Ok(None);
    };
    let rule: HashMap<Basic, Basic> = [(root.clone(), Basic::one())].into_iter().collect();
    let c: Basic = term.xreplace(&rule);
    let Some(negative) = known_sign(&c) else {
        return Ok(None);
    };
    if *term != mul(&[c.clone(), root.clone()])? {
        return Ok(None);
    }
    Ok(Some(RootTerm {
        negative,
        c,
        base: root.args()[0].clone(),
        n,
    }))
}

/// `c*w**(1/n) + d op 0` for a real number `c` of known sign, a principal
/// root (`sqrt(w)`, the cube root, ...) and a real `d` (a number of known
/// sign, or an expression in real parameters), as a statement on `w`: the
/// root is compared with `t = -d/c`, and a principal root which is a real
/// number is not negative (it is one for `w >= 0` only) and grows with `w`
/// there, so that `w**(1/n) > t` is `w >= 0` for a negative `t` and `w >
/// t**n` otherwise, and `w**(1/n) < t` is false for `t <= 0` and `0 <= w <
/// t**n` otherwise. Two roots of the same order with real bases,
/// `c*u**(1/n) + k*v**(1/n) op 0`, are compared by their `n`-th powers
/// where both are real numbers (and the sum is zero where both bases are
/// negative and the terms cancel). `None` for another expression or
/// another `op` (`_square_root_compared`).
fn square_root_compared(e: &Basic, op: SignOp) -> PolyResult<Option<Basic>> {
    use crate::core::logic::{and_, or_};
    use crate::core::relational::eq;
    if !e.is_add() || !op.is_inequality() {
        return Ok(None);
    }
    let mut op: SignOp = op;
    let terms: Vec<Basic> = e.args().to_vec();
    // (the root beside a sum of several terms too: -sqrt(a) - a + 1 < 0, of the candidate -sqrt(a) under
    // the statement x < a - 1, was written on atan2(im(a), re(a))/2)
    let mut found: Vec<(RootTerm, Basic)> = Vec::new();
    for (index, t) in terms.iter().enumerate() {
        if let Some(term) = root_term(t)? {
            let others: Vec<Basic> = terms
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != index)
                .map(|(_, o)| o.clone())
                .collect();
            found.push((term, add(&others)?));
        }
    }
    if found.is_empty() || found.len() > 2 || (found.len() == 2 && terms.len() != 2) {
        return Ok(None);
    }
    if found.len() == 2 {
        let beside: RootTerm = found.pop().expect("two roots").0;
        let first: RootTerm = found.pop().expect("two roots").0;
        let (negative, c, u, n) = (first.negative, first.c, first.base, first.n);
        let v: Basic = beside.base.clone();
        if beside.n != n || !is_true(&u, Predicate::real) || !is_true(&v, Predicate::real) {
            return Ok(None);
        }
        if negative {
            op = op.flipped();
        }
        let k: Basic = beside.c.clone();
        let defined: Basic = and_(&[sign_statement(&u, SignOp::Ge)?, sign_statement(&v, SignOp::Ge)?]);
        if !(beside.negative ^ negative) {
            // two terms of the same sign: a sum which is not negative
            return Ok(Some(match op {
                SignOp::Ge => defined,
                SignOp::Gt => and_(&[
                    defined,
                    or_(&[sign_statement(&u, SignOp::Gt)?, sign_statement(&v, SignOp::Gt)?]),
                ]),
                SignOp::Le => and_(&[eq(&u, &zero())?, eq(&v, &zero())?]),
                _ => false_(),
            }));
        }
        let power: Basic = int(n);
        let difference: Basic = if !negative {
            let other: Basic = if n % 2 != 0 { neg(&k)? } else { k.clone() };
            expand(&sub(
                &mul(&[pow(&c, &power)?, u.clone()])?,
                &mul(&[pow(&other, &power)?, v.clone()])?,
            )?)?
        } else {
            let first_factor: Basic = if n % 2 != 0 { neg(&c)? } else { c.clone() };
            expand(&sub(
                &mul(&[pow(&first_factor, &power)?, u.clone()])?,
                &mul(&[pow(&k, &power)?, v.clone()])?,
            )?)?
        };
        let mut compared: Basic = and_(&[defined, sign_statement(&difference, op)?]);
        if matches!(op, SignOp::Ge | SignOp::Le) && n == 2 {
            // (two imaginary numbers which cancel)
            compared = or_(&[
                compared,
                and_(&[
                    sign_statement(&u, SignOp::Lt)?,
                    sign_statement(&v, SignOp::Lt)?,
                    eq(&difference, &zero())?,
                ]),
            ]);
        } else if matches!(op, SignOp::Ge | SignOp::Le) {
            return Ok(None);
        }
        return Ok(Some(compared));
    }
    let (term, d) = found.pop().expect("one root");
    let (turned, c, w, n) = (term.negative, term.c, term.base, term.n);
    if !is_true(&d, Predicate::real) {
        return Ok(None);
    }
    if turned {
        op = op.flipped();
    }
    let t: Basic = expand(&neg(&div(&d, &c)?)?)?;
    let power: Basic = expand(&pow(&t, &int(n))?)?;
    let defined: Basic = sign_statement(&w, SignOp::Ge)?;
    if !d.free_symbols().is_empty() {
        if !is_true(&t, Predicate::real) {
            return Ok(None);
        }
        // (the sign of t = -d/c on d itself, of which the coefficients are those of the statement: a < 0
        // for sqrt(2)*a/2 < 0, which the conditions on one parameter with rational coefficients read)
        let side: Basic = if turned { d.clone() } else { neg(&d)? };
        let shifted: Basic = sub(&w, &power)?;
        if matches!(op, SignOp::Gt | SignOp::Ge) {
            return Ok(Some(and_(&[
                defined,
                or_(&[
                    sign_statement(&side, if op == SignOp::Gt { SignOp::Lt } else { SignOp::Le })?,
                    sign_statement(&shifted, op)?,
                ]),
            ])));
        }
        return Ok(Some(and_(&[
            defined,
            sign_statement(&side, if op == SignOp::Lt { SignOp::Gt } else { SignOp::Ge })?,
            sign_statement(&shifted, op)?,
        ])));
    }
    let Some(below) = known_sign(&d) else {
        return Ok(None);
    };
    // t = -d/c, of the sign opposite to that of d*c
    let negative: bool = below == turned;
    let shifted: Basic = sub(&w, &power)?;
    if matches!(op, SignOp::Gt | SignOp::Ge) {
        if negative {
            return Ok(Some(defined));
        }
        return Ok(Some(sign_statement(&shifted, op)?));
    }
    if negative {
        return Ok(Some(false_()));
    }
    Ok(Some(and2(defined, sign_statement(&shifted, op)?)))
}

/// Where a number times a principal root is a real number, and what it is
/// there (`real_root_form`).
#[derive(Clone, Debug, PartialEq)]
pub struct RealRootForm {
    /// the condition on `w` under which `v` is real
    pub on_ray: Basic,
    /// `v` written in real terms under it
    pub form: Basic,
}

/// Where a number times a principal root is a real number, and what it is
/// there: for `v = z*w**(1/n)` with a number `z` which is not real and of
/// which the `n`-th power is a real number `c` (a root of unity times a
/// real number: the candidates of `x**n = w`), the condition on `w` under
/// which `v` is real and `v` written in real terms under it.
///
/// `v**n = c*w` is real for a real `v`, so that `w` is real, and it is not
/// positive (`w**(1/n)` is positive for a positive `w` and `z` is not
/// real). For a negative `w` the principal root is
/// `(-w)**(1/n)*exp(I*pi/n)`, and `u = z*exp(I*pi/n)` is an `n`-th root of
/// the real number `-c`: these have arguments which are multiples of
/// `pi/n`, so that a numerical value tells for sure whether `u` is real,
/// and with which sign. The answer is `(w <= 0,
/// s*abs(c)**(1/n)*(-w)**(1/n))` when it is (`s` the sign of `u`),
/// `(Eq(w, 0), 0)` otherwise. `None` for another form, or when `z**n` is
/// not proved real (`real_root_form`).
pub fn real_root_form(v: &Basic) -> PolyResult<Option<RealRootForm>> {
    use crate::functions::elementary::complexes::{im, re};
    let roots: Vec<Basic> = v.atoms(Some(&|p: &Basic| {
        p.is_pow() && !p.free_symbols().is_empty() && p.args()[1].as_rational().is_some_and(|e| denom(e) > Int::ONE)
    }));
    if roots.len() != 1 {
        return Ok(None);
    }
    let root: Basic = roots[0].clone();
    let exponent: Rat = root.args()[1].as_rational().cloned().expect("a rational exponent");
    let w: Basic = root.args()[0].clone();
    if numer(&exponent) != Int::ONE {
        return Ok(None);
    }
    let Some(n) = i64::try_from(&Int::from(denom(&exponent))).ok() else {
        return Ok(None);
    };
    let rule: HashMap<Basic, Basic> = [(root.clone(), Basic::one())].into_iter().collect();
    let z: Basic = expand(&v.xreplace(&rule))?;
    if !z.free_symbols().is_empty()
        || is_true(&z, Predicate::real)
        || expand(&sub(v, &mul(&[z.clone(), root.clone()])?)?)? != zero()
    {
        return Ok(None);
    }
    let mut c: Basic = expand(&pow(&z, &int(n))?)?;
    if !is_true(&c, Predicate::real) {
        // (the fifth roots of unity in radicals: the power expands into nested roots)
        let imaginary: Basic = expand(&im(&c)?)?;
        if !crate::numeric::proved_zero(&imaginary) {
            return Ok(None);
        }
        c = expand(&re(&c)?)?;
    }
    if !is_true(&c, Predicate::real) || is(&c, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let digits: usize = 30;
    let rotation: Basic = exp(&div(&mul(&[Basic::imaginary_unit(), Basic::pi()])?, &int(n))?)?;
    let turned: Option<(f64, f64)> = crate::numeric::reliable_complex(&mul(&[z.clone(), rotation])?, digits, &[]);
    let plain: Option<(f64, f64)> = crate::numeric::reliable_complex(&z, digits, &[]);
    let (Some(turned), Some(plain)) = (turned, plain) else {
        return Ok(None);
    };
    let size: f64 = plain.0.hypot(plain.1);
    if size == 0.0 {
        return Ok(None);
    }
    // the arguments of the n-th roots of a real number are multiples of pi/n
    let gap: f64 = size * (std::f64::consts::PI / n as f64).sin() / 4.0;
    if plain.1.abs() < gap {
        // z is real, in a form which does not show it
        return Ok(None);
    }
    if turned.1.abs() > gap {
        return Ok(Some(RealRootForm {
            on_ray: crate::core::relational::eq(&w, &zero())?,
            form: zero(),
        }));
    }
    let inverse: Basic = Basic::rational(Int::ONE, Int::from(n))?;
    let modulus: Basic = pow(
        &if is_true(&c, Predicate::positive) {
            c.clone()
        } else {
            neg(&c)?
        },
        &inverse,
    )?;
    if !is_true(&c, Predicate::positive) && !is_true(&c, Predicate::negative) {
        return Ok(None);
    }
    let signed: Basic = if turned.0 > 0.0 { modulus } else { neg(&modulus)? };
    Ok(Some(RealRootForm {
        on_ray: sign_statement(&w, SignOp::Le)?,
        form: mul(&[signed, pow(&neg(&w)?, &inverse)?])?,
    }))
}

/// Whether `e op 0` for a sum `e` of real terms and of a rational multiple
/// of one root, where the root is a real number: it is a nonnegative one
/// then (positive under a negative exponent), and the core decides with a
/// symbol of that sign in its place; `None` when it does not
/// (`_sign_beside_a_root`).
fn sign_beside_a_root(e: &Basic, op: SignOp) -> PolyResult<Option<bool>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    let terms: Vec<Basic> = if e.is_add() { e.args().to_vec() } else { vec![e.clone()] };
    for term in &terms {
        if is_true(term, Predicate::real) {
            continue;
        }
        let mut rest: Basic = crate::core::expr::as_coeff_mul(term).1;
        if let Some(scaled) = without_real_factor(term)? {
            rest = scaled.rest;
        }
        let exponent: Option<Rat> = if rest.is_pow() {
            rest.args()[1].as_rational().cloned()
        } else {
            None
        };
        let Some(exponent) = exponent else { return Ok(None) };
        if !rule.is_empty() {
            return Ok(None);
        }
        let predicate: Predicate = if numer(&exponent) > Int::from(0) {
            Predicate::nonnegative
        } else {
            Predicate::positive
        };
        rule.insert(rest.clone(), Dummy::new("root", &[(predicate, true)]).0);
    }
    if rule.is_empty() {
        return Ok(None);
    }
    let signed: Basic = crate::core::function::xreplace_evaluated(e, &rule)?;
    Ok(is(
        &signed,
        match op {
            SignOp::Gt => Predicate::positive,
            SignOp::Ge => Predicate::nonnegative,
            SignOp::Lt => Predicate::negative,
            SignOp::Le => Predicate::nonpositive,
            _ => Predicate::nonzero,
        },
    ))
}

/// The condition on `u` of `(u**m)**(1/m) = u`: `u` is zero or
/// `-pi/m < arg(u) <= pi/m` (`u >= 0` for a real `u`), written on what a
/// positive factor multiplies and on the base of a reciprocal
/// (`_principal_sector`).
fn principal_sector(u: &Basic, m: i64) -> R {
    use crate::core::relational::{eq, le, lt};
    use crate::functions::elementary::argument::arg;
    if is_true(u, Predicate::real) {
        return nonnegative(u);
    }
    let (c, rest) = crate::core::expr::as_coeff_mul(u);
    let bound: Basic = div(&Basic::pi(), &int(m))?;
    let minus: Basic = neg(&bound)?;
    if rest.is_pow() && rest.args()[1] == Basic::negative_one() {
        // c/s is not zero, and its argument is the opposite of that of s/c off the negative numbers
        let s: Basic = if is_true(&c, Predicate::positive) {
            rest.args()[0].clone()
        } else {
            neg(&rest.args()[0])?
        };
        let a: Basic = arg(&s)?;
        return Ok(and2(le(&minus, &a)?, lt(&a, &bound)?));
    }
    let w: Basic = if is_true(&c, Predicate::positive) {
        rest.clone()
    } else {
        u.clone()
    };
    let a: Basic = arg(&w)?;
    Ok(crate::core::logic::or_(&[
        eq(&rest, &zero())?,
        and2(lt(&minus, &a)?, le(&a, &bound)?),
    ]))
}

/// `u` with `base = u**m` read on the form of `base`: a power with an
/// exponent which `m` divides, a rational number which is an `m`-th
/// power, a product of them (`_structural_root`).
fn structural_root(base: &Basic, m: i64) -> PolyResult<Option<Basic>> {
    if base.is_pow() {
        if let Some(p) = integer_of(&base.args()[1]) {
            if p % m == 0 {
                return Ok(Some(pow(&base.args()[0], &int(p / m))?));
            }
        }
        return Ok(None);
    }
    if base.is_number_node() && base.as_rational().is_some() {
        let one_m: Basic = Basic::from_rational(rat(1, m));
        if is_true(base, Predicate::positive) {
            let root: Basic = pow(base, &one_m)?;
            return Ok(root.as_rational().is_some().then_some(root));
        }
        if is_true(base, Predicate::negative) && m % 2 == 1 {
            let root: Basic = pow(&neg(base)?, &one_m)?;
            return Ok(if root.as_rational().is_some() {
                Some(neg(&root)?)
            } else {
                None
            });
        }
        return Ok(None);
    }
    if base.is_mul() {
        let mut roots: Vec<Basic> = Vec::new();
        for f in base.args() {
            let Some(r) = structural_root(f, m)? else {
                return Ok(None);
            };
            roots.push(r);
        }
        return Ok(Some(mul(&roots)?));
    }
    Ok(None)
}

/// `u` with `argument = u*exp(u)` (`_lambert_argument`).
fn lambert_argument(argument: &Basic) -> PolyResult<Option<Basic>> {
    if !argument.is_mul() {
        return Ok(None);
    }
    for m in argument.args() {
        if m.is_function(Function::Exp) {
            let u: Basic = m.args()[0].clone();
            if div(argument, m)? == u {
                return Ok(Some(u));
            }
        }
    }
    Ok(None)
}

/// A value which a node `g(h(u))` takes, with the condition under which it
/// takes it.
type Collapse = (Basic, Basic);

/// Whether `u` is a value of the logarithm or of the principal branch of
/// Lambert's function: `-pi < im(u) <= pi` (`_in_the_strip`).
fn in_the_strip(u: &Basic) -> bool {
    u.is_function(Function::Log) || (u.is_function(Function::LambertW) && u.args().len() == 1)
}

/// The values of an inverse function applied to its function, each with
/// the condition under which the node has this value, and whether they are
/// all the values of the node (`_collapses`).
fn collapses(node: &Basic) -> PolyResult<(Vec<Collapse>, bool)> {
    use crate::core::relational::{eq, ge, le, lt};
    let none = || Ok((Vec::new(), false));
    if node.is_function(Function::Log) && node.args().len() == 1 {
        let inner: &Basic = &node.args()[0];
        if inner.is_function(Function::Exp) {
            let u: Basic = inner.args()[0].clone();
            if in_the_strip(&u) {
                return Ok((vec![(u, true_())], true));
            }
            let j: Basic = part(&u, true)?;
            let pi: Basic = Basic::pi();
            return Ok((vec![(u, and2(lt(&neg(&pi)?, &j)?, le(&j, &pi)?))], false));
        }
        return none();
    }
    if matches!(node.head(), Head::Function(_)) && node.args().len() == 1 {
        // a function of its inverse function is the argument, wherever it is defined
        let argument: &Basic = &node.args()[0];
        for (outer, function, _) in INVERSE_PAIRS {
            if node.is_function(function) && argument.is_function(outer) && argument.args().len() == 1 {
                return Ok((vec![(argument.args()[0].clone(), true_())], true));
            }
        }
    }
    if node.is_function(Function::LambertW) {
        if node.args().len() != 1 {
            return none();
        }
        let Some(u) = lambert_argument(&node.args()[0])? else {
            return none();
        };
        let condition: Basic = if is_true(&u, Predicate::real) {
            ge(&u, &Basic::negative_one())?
        } else {
            eq(node, &u)?
        };
        return Ok((vec![(u, condition)], false));
    }
    if node.is_mul() {
        // W(z)*exp(W(z)) is z
        for lambert in node.args() {
            if lambert.is_function(Function::LambertW) && lambert.args().len() == 1 {
                let e: Basic = Basic::new(Head::Function(Function::Exp), vec![lambert.clone()]);
                if !node.args().contains(&e) {
                    continue;
                }
                let rest: Vec<Basic> = node
                    .args()
                    .iter()
                    .filter(|t| *t != lambert && **t != e)
                    .cloned()
                    .collect();
                if rest.len() == node.args().len() - 2 {
                    let mut factors: Vec<Basic> = vec![lambert.args()[0].clone()];
                    factors.extend(rest);
                    return Ok((vec![(mul(&factors)?, true_())], true));
                }
            }
        }
        return none();
    }
    if node.is_function(Function::Abs) {
        let u: Basic = node.args()[0].clone();
        let minus: Basic = neg(&u)?;
        if is_true(&u, Predicate::real) {
            let (p, n) = (ge(&u, &zero())?, le(&u, &zero())?);
            return Ok((vec![(u, p), (minus, n)], true));
        }
        let (r, j) = (part(&u, false)?, part(&u, true)?);
        let real: Basic = eq(&j, &zero())?;
        return Ok((
            vec![
                (u, and2(real.clone(), ge(&r, &zero())?)),
                (minus, and2(real, le(&r, &zero())?)),
            ],
            false,
        ));
    }
    if let Some((function, name)) = inverted_function(node) {
        if node.args().len() != 1 {
            return none();
        }
        let inside: &Basic = &node.args()[0];
        if inside.is_function(function) && inside.args().len() == 1 {
            let u: Basic = inside.args()[0].clone();
            let written: Basic = match principal_range(name, &u)? {
                Some(c) => c,
                None => eq(node, &u)?,
            };
            let mut values: Vec<Collapse> = vec![(u.clone(), written)];
            if matches!(name, "acos" | "asec" | "acosh" | "asech") {
                // an even function: its inverse gives -u where -u is in the range
                let minus: Basic = neg(&u)?;
                let opposite: Basic = match principal_range(name, &minus)? {
                    Some(c) => c,
                    None => eq(node, &minus)?,
                };
                values.push((minus, opposite));
            }
            return Ok((values, false));
        }
        if inside.is_add() {
            // the argument written as the function it is: atan(sqrt(3)*(-sqrt(3)*tan(u) - 1)/3 + sqrt(3)/3)
            let expanded: Basic = expand(inside)?;
            if expanded != *inside && !expanded.is_add() {
                let rule: HashMap<Basic, Basic> = HashMap::from([(inside.clone(), expanded)]);
                return Ok((
                    vec![(crate::core::function::xreplace_evaluated(node, &rule)?, true_())],
                    true,
                ));
            }
        }
        return none();
    }
    if node.is_pow() {
        let (base, e) = (&node.args()[0], &node.args()[1]);
        if is_integer_exponent(e) {
            return none();
        }
        if base.is_function(Function::Exp) && in_the_strip(&base.args()[0]) {
            // exp(u)**e is exp(e*log(exp(u))), and log(exp(u)) is u for a u in the strip
            return Ok((vec![(exp(&mul(&[base.args()[0].clone(), e.clone()])?)?, true_())], true));
        }
        if let Some(q) = e.as_rational() {
            let Ok(m) = i64::try_from(&denom(q)) else { return none() };
            let Ok(p) = i64::try_from(&numer(q)) else { return none() };
            let Some(root) = structural_root(base, m)? else {
                return none();
            };
            let mut values: Vec<Collapse> = vec![(pow(&root, &int(p))?, principal_sector(&root, m)?)];
            if m % 2 == 0 {
                let minus: Basic = neg(&root)?;
                values.push((pow(&minus, &int(p))?, principal_sector(&minus, m)?));
            }
            // (a square root of u**2 is u or -u; a fourth root of u**4 may be I*u too)
            return Ok((values, m == 2));
        }
        if base.is_pow() {
            // (u**q)**(k/q) is u**k for an integer k where (u**q)**(1/q) is u
            let k: Basic = mul(&[base.args()[1].clone(), e.clone()])?;
            if is_integer_exponent(&k) && k != zero() {
                let back: Basic = pow(base, &div(&Basic::one(), &base.args()[1])?)?;
                return Ok((vec![(pow(&base.args()[0], &k)?, eq(&back, &base.args()[0])?)], false));
            }
        }
        let exponent: Basic = mul(&[e.clone(), log(base)?])?;
        if exponent.is_function(Function::Log) && e.preorder().iter().any(|n| n.is_function(Function::Log)) {
            // b**(log(z)/log(b)) is z
            return Ok((vec![(exponent.args()[0].clone(), true_())], true));
        }
    }
    none()
}

/// The first node of `e`, the arguments before the node, which
/// [`collapses`] gives values for, with them (`_innermost_collapse`).
fn innermost_collapse(e: &Basic) -> PolyResult<Option<(Basic, Vec<Collapse>, bool)>> {
    for a in e.args() {
        if let Some(found) = innermost_collapse(a)? {
            return Ok(Some(found));
        }
    }
    if crate::core::logic::is_boolean(e) {
        return Ok(None);
    }
    let (values, exhaustive) = collapses(e)?;
    if values.is_empty() {
        return Ok(None);
    }
    Ok(Some((e.clone(), values, exhaustive)))
}

/// `E` such that `residual = 0` implies `w = E`, for a residual which is
/// an injective function of `w`; `None` for another residual
/// (`_forced_value`).
fn forced_value(residual: &Basic, w: &Basic) -> PolyResult<Option<Basic>> {
    let mut lhs: Basic = residual.clone();
    let mut r: Basic = zero();
    for _ in 0..50 {
        if lhs == *w {
            return Ok(Some(r));
        }
        if lhs.is_add() {
            let (independent, dependent) = as_independent(&lhs, w, true)?;
            if independent == zero() {
                return Ok(None);
            }
            r = sub(&r, &independent)?;
            lhs = dependent;
            continue;
        }
        if lhs.is_mul() {
            let (independent, dependent) = as_independent(&lhs, w, false)?;
            if is_one(&independent) {
                return Ok(None);
            }
            // (a product which is not zero has no zero factor: a*w = 1 gives w = 1/a)
            if is(&r, Predicate::zero) != Some(false)
                && (!crate::core::assumptions::is_number(&independent)
                    || is(&independent, Predicate::zero) != Some(false)
                    || !is_true(&independent, Predicate::finite))
            {
                return Ok(None);
            }
            r = div(&r, &independent)?;
            lhs = dependent;
            continue;
        }
        if lhs.is_pow() {
            if let Some(e) = lhs.args()[1].as_rational() {
                let (p, q) = (numer(e), denom(e));
                if (p != Int::from(1) && p != Int::from(-1)) || (q == Int::from(1) && p == Int::from(1)) {
                    return Ok(None);
                }
                // w**(1/n) = r gives w = r**n, and 1/w = r gives w = 1/r
                let inverse_exponent: Basic = div(&Basic::one(), &lhs.args()[1])?;
                r = pow(&r, &inverse_exponent)?;
                lhs = lhs.args()[0].clone();
                continue;
            }
        }
        if lhs.is_function(Function::Log) && lhs.args().len() == 1 {
            r = exp(&r)?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        if lhs.is_function(Function::LambertW) && lhs.args().len() == 1 {
            r = mul(&[r.clone(), exp(&r)?])?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        if inverted_function(&lhs).is_some() && lhs.args().len() == 1 {
            let Some(function) = inverse(&lhs) else { return Ok(None) };
            r = function(&r)?;
            lhs = lhs.args()[0].clone();
            continue;
        }
        return Ok(None);
    }
    Ok(None)
}

/// Whether the residual is zero for every value of its symbols:
/// structurally, after `cancel` or after `simplify` (`_proved_zero`).
fn proved_zero(residual: &Basic) -> PolyResult<bool> {
    if zero_truth(residual)? == Some(true) {
        return Ok(true);
    }
    let o = crate::simplify::simplify::Options::default();
    let simplified: Option<Option<Basic>> = caught(crate::timeout::attempt_within(
        crate::settings::settings().timeout,
        || crate::simplify::simplify::simplify(residual, &o),
    ))?;
    Ok(simplified.flatten().is_some_and(|s| s == zero()))
}

fn numerator_of(residual: &Basic) -> R {
    let together: Basic = crate::polys::rationaltools::together(residual, false, true)?;
    Ok(crate::simplify::radsimp::fraction(&together)?.0)
}

/// The exact statement that the residual vanishes, where it is defined
/// (`_vanishing`).
fn vanishing(residual: &Basic) -> R {
    use crate::core::relational::eq;
    let Some(numerator) = caught(numerator_of(residual))? else {
        return eq(residual, &zero());
    };
    if numerator == zero() {
        return Ok(true_());
    }
    if is(&numerator, Predicate::zero) == Some(false) {
        return Ok(false_());
    }
    let (_, rest) = crate::core::expr::as_coeff_mul(&numerator);
    let factors: Vec<Basic> = if rest.is_mul() {
        rest.args().to_vec()
    } else {
        vec![rest.clone()]
    };
    let mut statements: Vec<Basic> = Vec::new();
    for f in factors {
        let base: Basic = if f.is_pow() && integer_of(&f.args()[1]).is_some_and(|p| p > 0) {
            f.args()[0].clone()
        } else {
            f
        };
        if !base.is_symbol() {
            return eq(&rest, &zero());
        }
        statements.push(eq(&base, &zero())?);
    }
    Ok(crate::core::logic::or_(&statements))
}

/// The disjunct `condition & Eq(s, 0)` of a zero condition at the
/// isolated value `s = 0` of a parameter: `false` where the other
/// disjuncts hold at `s = 0` already, where the condition fails there or
/// where the root is not defined there (`_at_isolated_zero`).
fn at_isolated_zero(disjunct: &Basic, statement: &Basic, others: &Basic, root: Option<&Basic>) -> R {
    let is_eq_zero: bool = matches!(statement.head(), Head::Relational(crate::core::basic::RelOp::Eq))
        && statement.args()[0].is_symbol()
        && statement.args()[1] == zero();
    if !is_eq_zero {
        return Ok(disjunct.clone());
    }
    let s: &Basic = &statement.args()[0];
    if let Some(root) = root {
        let Some(at_zero) = caught(subs(root, s, &zero()))? else {
            return Ok(false_());
        };
        if is(&at_zero, Predicate::finite) == Some(false) || matches!(at_zero.head(), Head::NaN) {
            return Ok(false_());
        }
    }
    let o: Option<Basic> = caught(subs(others, s, &zero()))?;
    let d: Option<Basic> = caught(subs(disjunct, s, &zero()))?;
    if o.is_some_and(|o| is_true_node(&o)) || d.is_some_and(|d| is_false_node(&d)) {
        return Ok(false_());
    }
    Ok(disjunct.clone())
}

/// A condition on the parameters under which `residual` is zero, derived
/// exactly, and whether it is the exact one (`_zero_condition`).
fn zero_condition(residual: &Basic, depth: usize, root: Option<&Basic>) -> PolyResult<Option<(Basic, bool)>> {
    if *residual == zero() {
        return Ok(Some((true_(), true)));
    }
    if depth > 6 {
        return Ok(None);
    }
    let Some((node, values, exhaustive)) = innermost_collapse(residual)? else {
        if proved_zero(residual)? {
            return Ok(Some((true_(), true)));
        }
        if is(residual, Predicate::zero) == Some(false) {
            return Ok(Some((false_(), true)));
        }
        return Ok(None);
    };
    let mut replaced: Vec<(Basic, Basic, Option<Basic>, Option<(Basic, bool)>)> = Vec::new();
    for (value, condition) in values {
        if is_false_node(&condition) {
            continue;
        }
        let rule: HashMap<Basic, Basic> = HashMap::from([(node.clone(), value.clone())]);
        let left: Option<Basic> = caught(crate::core::function::xreplace_evaluated(residual, &rule))?;
        let rest: Option<(Basic, bool)> = match &left {
            Some(l) => zero_condition(l, depth + 1, root)?,
            None => None,
        };
        replaced.push((value, condition, left, rest));
    }
    let w: Basic = Dummy::new("w", &[]).0;
    let rule: HashMap<Basic, Basic> = HashMap::from([(node.clone(), w.clone())]);
    let forced: Option<Basic> = match caught(crate::core::function::xreplace_evaluated(residual, &rule))? {
        Some(with_w) => caught(forced_value(&with_w, &w))?.flatten(),
        None => None,
    };
    if let Some(forced) = forced {
        for (value, condition, _, rest) in &replaced {
            if let Some((c, exact)) = rest {
                if !is_false_node(c) && zero_truth(&sub(&forced, value)?)? == Some(true) {
                    // the residual vanishes only where the node has this value
                    return Ok(Some((and2(condition.clone(), c.clone()), *exact)));
                }
            }
        }
    }
    let mut alternatives: Vec<Basic> = Vec::new();
    let mut isolated: Vec<(Basic, Basic)> = Vec::new();
    let mut exact: bool = exhaustive;
    for (_, condition, left, rest) in &replaced {
        let Some((c, rest_exact)) = rest else {
            match left {
                None => exact = false,
                Some(l) if exhaustive => {
                    let statement: Basic = vanishing(l)?;
                    if !is_false_node(&statement) {
                        isolated.push((and2(condition.clone(), statement.clone()), statement));
                    }
                }
                Some(_) => {}
            }
            continue;
        };
        if is_false_node(c) {
            exact = exact && *rest_exact;
            continue;
        }
        alternatives.push(and2(condition.clone(), c.clone()));
        exact = exact && *rest_exact;
    }
    let others: Basic = if alternatives.is_empty() {
        false_()
    } else {
        crate::core::logic::or_(&alternatives)
    };
    for (disjunct, statement) in &isolated {
        let kept: Basic = at_isolated_zero(disjunct, statement, &others, root)?;
        if !is_false_node(&kept) {
            alternatives.push(kept);
        }
    }
    if alternatives.is_empty() {
        return Ok(if exact { Some((false_(), true)) } else { None });
    }
    Ok(Some((crate::core::logic::or_(&alternatives), exact)))
}

/// The condition with `s >= 0` and `s <= 0` made strict for a symbol `s`
/// at whose zero the root `v` is not defined (`_strict_where_undefined`).
fn strict_where_undefined(condition: &Basic, v: &Basic) -> R {
    use crate::core::basic::RelOp;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for relation in condition.preorder() {
        let Head::Relational(op) = relation.head() else {
            continue;
        };
        if !matches!(op, RelOp::Ge | RelOp::Le) || relation.args()[1] != zero() || !relation.args()[0].is_symbol() {
            continue;
        }
        let s: &Basic = &relation.args()[0];
        let Some(at_zero) = caught(subs(v, s, &zero()))? else {
            continue;
        };
        if is(&at_zero, Predicate::finite) == Some(false) || matches!(at_zero.head(), Head::NaN) {
            let strict: Basic = if matches!(op, RelOp::Ge) {
                crate::core::relational::gt(s, &zero())?
            } else {
                crate::core::relational::lt(s, &zero())?
            };
            rule.insert(relation.clone(), strict);
        }
    }
    if rule.is_empty() {
        return Ok(condition.clone());
    }
    crate::core::function::xreplace_evaluated(condition, &rule)
}

/// `Eq(residual, 0)` without the denominator and the rational factor of
/// the residual (`_residual_statement`).
fn residual_statement(residual: &Basic) -> R {
    let numerator: Basic = numerator_of(residual)?;
    let (c, rest) = crate::core::expr::as_coeff_mul(&numerator);
    let side: &Basic = if c != zero() && !rest.free_symbols().is_empty() {
        &rest
    } else {
        &numerator
    };
    crate::core::relational::eq(side, &zero())
}

fn caught<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(crate::error::PolyError::Type(_))
        | Err(crate::error::PolyError::Value(_))
        | Err(crate::error::PolyError::ZeroDivision(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// A root with parameters which is a root for some values of the
/// parameters only, as the case `Piecewise((v, condition), (nan, True))`;
/// the root itself when it is proved to hold for every value, `None` when
/// its condition is false. `recovered` is for a candidate which positive
/// values of the symbols refute: it is returned as a case only
/// (`_under_its_condition`). Nothing is decided by values of the
/// parameters: the condition is the one derived from the residual
/// ([`zero_condition`]) where it is proved to be the exact one; where it
/// is only sufficient, `Eq(residual, 0)` is added to it as an alternative;
/// a root for which nothing is derived holds where `Eq(residual, 0)` does.
fn under_its_condition(f: &Basic, x: &Basic, v: &Basic, recovered: bool) -> PolyResult<Option<Basic>> {
    let unconditional: Option<Basic> = if recovered { None } else { Some(v.clone()) };
    if v.free_symbols().is_empty() || has_piecewise(v) || !has_branch_of(f, x) {
        return Ok(unconditional);
    }
    let Some(residual) = caught(subs(f, x, v))? else {
        return Ok(unconditional);
    };
    if residual.free_symbols().contains(x) || zero_truth(&residual)? == Some(true) {
        return Ok(unconditional);
    }
    let condition: Basic = match zero_condition(&residual, 0, Some(v))? {
        None => residual_statement(&residual)?,
        Some((c, exact)) if exact || is_true_node(&c) => c,
        Some((c, _)) => {
            // (sufficient only: the root may hold at more values, which the residual states)
            let statement: Basic = residual_statement(&residual)?;
            if is_false_node(&c) {
                statement
            } else {
                crate::core::logic::or_(&[c, statement])
            }
        }
    };
    if is_true_node(&condition) {
        return Ok(unconditional);
    }
    if is_false_node(&condition) {
        return Ok(None);
    }
    // the class Piecewise of the Python, unevaluated (the evaluating
    // function would rewrite the condition)
    use crate::functions::elementary::piecewise::checked_pair;
    Ok(Some(Basic::new(
        Head::Piecewise,
        vec![
            checked_pair(v, &strict_where_undefined(&condition, v)?)?,
            checked_pair(&Basic::nan(), &true_())?,
        ],
    )))
}

// -- systems

/// A solution of a system: the values of the unknowns solved.
pub type Solution = Vec<(Basic, Basic)>;

fn unknowns_in(e: &Basic, unknowns: &[Basic]) -> Vec<Basic> {
    unknowns.iter().filter(|u| e.has(u)).cloned().collect()
}

fn choice(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<(usize, Basic, Vec<(i64, Basic)>)>> {
    let mut best: Option<((i64, i64, usize), usize, Basic, Vec<(i64, Basic)>)> = None;
    for (i, e) in equations.iter().enumerate() {
        let present: Vec<Basic> = unknowns_in(e, unknowns);
        for u in &present {
            let Some(cs) = coefficients(e, u)? else { continue };
            if cs.iter().any(|(_, c)| c.has(u)) {
                continue;
            }
            let degree: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
            if degree < 1 {
                continue;
            }
            let lead: &Basic = &cs.iter().find(|(k, _)| *k == degree).expect("the leading term").1;
            let constrained: i64 = i64::from(present.iter().any(|v| lead.has(v)));
            let key = (constrained, degree, present.len());
            if best.as_ref().map_or(true, |(b, ..)| key < *b) {
                best = Some((key, i, u.clone(), cs));
            }
        }
    }
    Ok(best.map(|(_, i, u, cs)| (i, u, cs)))
}

fn numerators(equations: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    for e in equations {
        let n: Basic = expand(&fraction_of_together(e)?.0)?;
        if n != Basic::zero() && !result.contains(&n) {
            result.push(n);
        }
    }
    Ok(result)
}

fn nonzero_constant(e: &Basic, unknowns: &[Basic]) -> bool {
    unknowns_in(e, unknowns).is_empty() && *e != Basic::zero()
}

fn substitute(equations: &[Basic], u: &Basic, value: &Basic) -> PolyResult<Vec<Basic>> {
    let mut replaced: Vec<Basic> = Vec::new();
    for e in equations {
        let r: Basic = subs(e, u, value)?;
        replaced.push(if has_application(&r) { r } else { cancel(&r)? });
    }
    numerators(&replaced)
}

fn solve_low(cs: &[(i64, Basic)], u: &Basic) -> O {
    let degree: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
    let get = |k: i64| {
        cs.iter()
            .find(|(d, _)| *d == k)
            .map(|(_, c)| c.clone())
            .unwrap_or_else(Basic::zero)
    };
    let sqrt = |e: &Basic| pow(e, &Basic::half());
    if degree == 1 {
        return Ok(Some(vec![cancel(&div(&neg(&get(0))?, &get(1))?)?]));
    }
    if degree == 2 {
        let (a, b, c0) = (get(2), get(1), get(0));
        if b == Basic::zero() {
            let r: Basic = sqrt(&cancel(&div(&neg(&c0)?, &a)?)?)?;
            return Ok(Some(distinct(vec![neg(&r)?, r])));
        }
        let d: Basic = sqrt(&cancel(&sub(&pow(&b, &int(2))?, &mul(&[int(4), a.clone(), c0])?)?)?)?;
        let two_a: Basic = mul(&[int(2), a])?;
        let centre: Basic = cancel(&div(&neg(&b)?, &two_a)?)?;
        let offset: Basic = div(&d, &two_a)?;
        return Ok(Some(distinct(vec![sub(&centre, &offset)?, add(&[centre, offset])?])));
    }
    solve_equation_with(&polynomial_of(cs, u)?, u, true, false)
}

fn branches(equations: &[Basic], unknowns: &[Basic], depth: usize, out: &mut Vec<Solution>) -> PolyResult<bool> {
    if depth > 3 * unknowns.len() + 6 || out.len() > 200 {
        return Ok(false);
    }
    let equations: Vec<Basic> = numerators(equations)?;
    // an equation left without unknowns is a number which no expansion may write 0 (a cube root of a
    // radical substituted into the remaining equation of a triangular system); the zero test decides:
    // refuted, the branch is inconsistent, otherwise the equation holds or is left to the final check.
    // One with parameters holds for some values of them only: inconsistent for generic ones
    for e in &equations {
        if nonzero_constant(e, unknowns) && (!crate::core::assumptions::is_number(e) || zero_truth(e)? == Some(false)) {
            return Ok(true); // inconsistent
        }
    }
    let equations: Vec<Basic> = equations
        .into_iter()
        .filter(|e| !unknowns_in(e, unknowns).is_empty())
        .collect();
    if equations.is_empty() {
        out.push(vec![]);
        return Ok(true);
    }
    let Some((index, u, cs)) = choice(&equations, unknowns)? else {
        return Ok(false);
    };
    let e: Basic = equations[index].clone();
    let others: Vec<Basic> = equations
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, e)| e.clone())
        .collect();
    let degree: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
    let lead: Basic = cs
        .iter()
        .find(|(k, _)| *k == degree)
        .expect("the leading term")
        .1
        .clone();
    let remaining: Vec<Basic> = unknowns.iter().filter(|v| **v != u).cloned().collect();
    let values: Option<Vec<Basic>> = if degree > 2 || has_application(&lead) {
        solve_equation_with(&e, &u, true, false)?
    } else {
        solve_low(&cs, &u)?
    };
    let Some(values) = values else { return Ok(false) };
    let mut complete: bool = true;
    for value in values {
        let mut sub_out: Vec<Solution> = Vec::new();
        if !branches(&substitute(&others, &u, &value)?, &remaining, depth + 1, &mut sub_out)? {
            complete = false;
            continue;
        }
        for s in sub_out {
            let mut v: Basic = value.clone();
            for (w, wv) in &s {
                v = subs(&v, w, wv)?;
            }
            if !has_application(&v) {
                v = cancel(&v)?;
            }
            let mut solution: Solution = s.clone();
            match solution.iter().position(|(k, _)| *k == u) {
                Some(i) => solution[i].1 = v,
                None => solution.push((u.clone(), v)),
            }
            out.push(solution);
        }
    }
    if !unknowns_in(&lead, unknowns).is_empty() {
        let rest: Vec<(i64, Basic)> = cs.iter().filter(|(k, _)| *k != degree).cloned().collect();
        let mut system: Vec<Basic> = others.clone();
        system.push(lead.clone());
        system.push(polynomial_of(&rest, &u)?);
        let mut sub_out: Vec<Solution> = Vec::new();
        if branches(&system, unknowns, depth + 1, &mut sub_out)? {
            out.extend(sub_out);
        } else {
            complete = false;
        }
    }
    Ok(complete)
}

/// Whether a solution is not refuted by substitution into the equations
/// (`_verified`).
fn verified(solution: &Solution, equations: &[Basic]) -> PolyResult<bool> {
    let rule: HashMap<Basic, Basic> = solution.iter().cloned().collect();
    let pairs: Vec<(Basic, Basic)> = rule.into_iter().collect();
    for e in equations {
        let value: Basic = crate::core::subs::subs_mapping(e, &pairs)?;
        if zero_truth(&value)? == Some(false) {
            return Ok(false);
        }
        // a point where a denominator vanishes is no solution, even when the numerator does too
        // ((2, -2) of (-2*x*y - 4*x)/(x - 2) = 0)
        let (_, denominator) =
            crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)?;
        if !denominator.free_symbols().is_empty()
            && zero_truth(&crate::core::subs::subs_mapping(&denominator, &pairs)?)? == Some(true)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `e` has a denominator with symbols (`_has_denominator`).
fn has_denominator(e: &Basic) -> PolyResult<bool> {
    Ok(!fraction_of_together(e)?.1.free_symbols().is_empty())
}

/// The solutions of a reduced lexicographic Gröbner basis with rational
/// coefficients in shape position, `[u_1 - p_1(v), ..., u_k - p_k(v), q(v)]`
/// with `v` the last unknown, when `q` has an irreducible factor of degree
/// three or more: for each root `r` of each irreducible factor `q_j` of `q`,
/// `v = r` and `u_i` the remainder of `p_i` by `q_j` at `r`, a polynomial of
/// degree less than that of `q_j` in `r` (the shape lemma). These are the
/// solutions, each once, by construction: nothing is substituted back (the
/// residuals in Cardano's radicals or in `CRootOf` took minutes). `None`
/// when the basis is not of this form or the roots are not all found
/// (`_shape_solutions`).
fn shape_solutions(basis: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<Vec<Solution>>> {
    use crate::error::PolyError;
    use crate::polys::polytools::Poly;
    if unknowns.len() < 2 || basis.len() != unknowns.len() {
        return Ok(None);
    }
    let last: &Basic = &unknowns[unknowns.len() - 1];
    let mut univariate: Option<Basic> = None;
    let mut lines: Vec<(Basic, Basic)> = Vec::new();
    for g in basis {
        let present: Vec<Basic> = unknowns_in(g, unknowns);
        if present.len() == 1 && present[0] == *last {
            if univariate.is_some() {
                return Ok(None);
            }
            univariate = Some(g.clone());
            continue;
        }
        let others: Vec<&Basic> = present.iter().filter(|u| *u != last).collect();
        let [u] = others.as_slice() else {
            return Ok(None);
        };
        if lines.iter().any(|(k, _)| k == *u) {
            return Ok(None);
        }
        let Some(cs) = coefficients(g, u)? else {
            return Ok(None);
        };
        if cs.iter().map(|(k, _)| *k).max() != Some(1) {
            return Ok(None);
        }
        let get = |k: i64| -> Basic {
            cs.iter()
                .find(|(d, _)| *d == k)
                .map_or_else(Basic::zero, |(_, c)| c.clone())
        };
        let lead: Basic = get(1);
        if !lead.free_symbols().is_empty() {
            return Ok(None);
        }
        lines.push(((*u).clone(), div(&neg(&get(0))?, &lead)?));
    }
    let Some(univariate) = univariate else {
        return Ok(None);
    };
    if lines.len() != unknowns.len() - 1 {
        return Ok(None);
    }
    let gens: &[Basic] = std::slice::from_ref(last);
    let polynomials = || -> PolyResult<(Vec<(Poly, usize)>, Vec<(Basic, Poly)>)> {
        let (_, factors) = Poly::new(&univariate, gens)?.factor_list()?;
        let mut tails: Vec<(Basic, Poly)> = Vec::new();
        for (u, value) in &lines {
            tails.push((u.clone(), Poly::new(value, gens)?));
        }
        Ok((factors, tails))
    };
    let (factors, tails) = match polynomials() {
        Ok(found) => found,
        Err(PolyError::Polys(..) | PolyError::Type(_) | PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut largest: i64 = 0;
    for (f, _) in &factors {
        largest = largest.max(f.degree(0)?);
    }
    if largest < 3 {
        return Ok(None);
    }
    let mut solutions: Vec<Solution> = Vec::new();
    for (f, _) in &factors {
        let Some(found) = solve_equation_with(&f.as_expr()?, last, true, false)? else {
            return Ok(None);
        };
        if found.len() as i64 != f.degree(0)? {
            return Ok(None);
        }
        let mut remainders: Vec<(Basic, Vec<Basic>)> = Vec::new();
        for (u, tail) in &tails {
            remainders.push((u.clone(), tail.div(f)?.1.all_coeffs()?));
        }
        for r in &found {
            let mut solution: Solution = vec![(last.clone(), r.clone())];
            for (u, cs) in &remainders {
                let mut terms: Vec<Basic> = Vec::new();
                for (k, c) in cs.iter().enumerate() {
                    if *c != Basic::zero() {
                        terms.push(mul(&[c.clone(), pow(r, &int((cs.len() - 1 - k) as i64))?])?);
                    }
                }
                solution.push((u.clone(), add(&terms)?));
            }
            solutions.push(solution);
        }
    }
    Ok(Some(solutions))
}

fn groebner(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    use crate::polys::domains::QQ;
    use crate::polys::ideals::Ideal;
    use crate::polys::rings::MonomialOrder;
    if equations.is_empty()
        || equations
            .iter()
            .any(|e| e.free_symbols().iter().any(|s| !unknowns.contains(s)))
    {
        return Ok(None);
    }
    if equations.iter().any(|e| {
        crate::core::expr::polynomial_like(e, unknowns, crate::core::expr::PolynomialKind::Polynomial) != Some(true)
    }) {
        return Ok(None);
    }
    crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        let ideal = Ideal::new(equations, unknowns, QQ, MonomialOrder::Lex)?;
        let graded = ideal.groebner_basis(Some(&MonomialOrder::Grevlex))?;
        if graded.iter().any(|g| g.LM().iter().all(|e| *e == 0)) {
            return Ok(vec![Basic::one()]);
        }
        ideal.groebner_basis(None)?.iter().map(|g| ideal.to_expr(g)).collect()
    })
}

/// The largest precision, in decimal digits, of the floats of the
/// equations, `None` without floats (`_float_digits`).
fn float_digits(equations: &[Basic]) -> Option<usize> {
    equations
        .iter()
        .flat_map(|e| e.preorder())
        .filter_map(|node| node.float_precision())
        .max()
        .map(|prec| crate::core::float::prec_to_dps(prec).max(1) as usize)
}

/// The linear equations `log(k_1/k_2) + u_1 - u_2 = 0` of a system of
/// equations `k_1*exp(u_1) - k_2*exp(u_2) = 0` in unknowns which are real by
/// their flags, `k_i` positive numbers and `u_i` linear, the powers of positive
/// numbers among the exponentials (`2**m = 2**(2*n)`, `4*2**m = 2**(4*n)`,
/// sympy/sympy#31275 V277). `None` for another system: over the complex numbers
/// the logarithms have their multiples of `2*pi*I` (`_logarithms_of_binomials`).
fn logarithms_of_binomials(equations: &[Basic], unknowns: &[Basic]) -> O {
    use crate::core::assumptions::is_number;
    use crate::functions::elementary::exponential::log;
    let known = |e: &Basic, p: Predicate| is(e, p) == Some(true);
    if unknowns.is_empty() || unknowns.iter().any(|u| !known(u, Predicate::extended_real)) {
        return Ok(None);
    }
    let mut found: Vec<Basic> = Vec::new();
    let mut transcendental: bool = false;
    for equation in equations {
        let terms: Vec<Basic> = crate::core::expr::terms_of(equation);
        if terms.len() != 2 {
            return Ok(None);
        }
        let mut logarithms: Vec<Basic> = Vec::new();
        let mut signs: Vec<bool> = Vec::new();
        for term in &terms {
            let mut coefficient: Basic = Basic::one();
            let mut exponent: Basic = Basic::zero();
            for factor in crate::core::expr::factors_of(term) {
                if factor.free_symbols().is_empty() {
                    coefficient = mul(&[coefficient, factor])?;
                } else if factor.is_function(Function::Exp) {
                    exponent = add(&[exponent, factor.args()[0].clone()])?;
                } else if factor.is_pow()
                    && is_number(&factor.args()[0])
                    && known(&factor.args()[0], Predicate::positive)
                {
                    exponent = add(&[exponent, mul(&[factor.args()[1].clone(), log(&factor.args()[0])?])?])?;
                } else {
                    return Ok(None);
                }
            }
            let sign: Option<bool> = is(&coefficient, Predicate::positive);
            let Some(sign) = sign
                .filter(|_| is(&coefficient, Predicate::zero) == Some(false) && known(&coefficient, Predicate::real))
            else {
                return Ok(None);
            };
            for u in unknowns {
                if !crate::core::function::derivative(&exponent, u)?
                    .free_symbols()
                    .is_empty()
                {
                    return Ok(None);
                }
            }
            if exponent.free_symbols().iter().any(|s| !unknowns.contains(s)) {
                return Ok(None);
            }
            transcendental = transcendental || !exponent.free_symbols().is_empty();
            signs.push(sign);
            let size: Basic = if sign { coefficient } else { neg(&coefficient)? };
            logarithms.push(add(&[log(&size)?, exponent])?);
        }
        if signs[0] == signs[1] {
            // a sum of two terms of one sign: no solution
            return Ok(Some(vec![Basic::one()]));
        }
        found.push(expand(&sub(&logarithms[0], &logarithms[1])?)?);
    }
    Ok(transcendental.then_some(found))
}

/// The solutions of the equations (each `= 0`) for the unknowns, as
/// SymPy's `solve(equations, unknowns, dict=True)`; `None` when an
/// equation cannot be solved (`solve_system`).
pub fn solve_system(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<Vec<Solution>>> {
    if let Some(digits) = float_digits(equations) {
        // a float is the rational number it stores (the policy of the matrices): the exact system is
        // solved and checked, the solutions are written with floats. A float root substituted into the
        // equations leaves a rounding error, and every solution of [y**2 - 2.0, x] was refuted
        // (sympy/sympy#31275 V254)
        let rationals: Vec<Basic> = equations.iter().map(crate::core::evalf::floats_as_rationals).collect();
        let Some(exact) = solve_system(&rationals, unknowns)? else {
            return Ok(None);
        };
        return exact
            .into_iter()
            .map(|s| {
                s.into_iter()
                    .map(|(u, v)| Ok((u, crate::core::evalf::evalf(&v, digits, &[])?)))
                    .collect::<PolyResult<Solution>>()
            })
            .collect::<PolyResult<Vec<Solution>>>()
            .map(Some);
    }
    if let Some(logarithmic) = logarithms_of_binomials(equations, unknowns)? {
        return solve_system(&logarithmic, unknowns);
    }
    let mut system: Vec<Basic> = numerators(equations)?;
    let mut shaped: Option<Vec<Solution>> = None;
    if let Some(basis) = groebner(&system, unknowns)? {
        if basis.iter().any(|g| nonzero_constant(g, unknowns)) {
            return Ok(Some(vec![]));
        }
        shaped = shape_solutions(&basis, unknowns)?;
        system = basis;
    }
    // the solutions of a basis in shape position are those of the numerators by construction: only a
    // vanishing denominator is left to check
    let mut by_construction: bool = shaped.is_some();
    if by_construction {
        for e in equations {
            by_construction = by_construction && !has_denominator(e)?;
        }
    }
    let mut out: Vec<Solution> = Vec::new();
    if let Some(shaped) = shaped {
        out = shaped;
    } else if !branches(&system, unknowns, 0, &mut out)? {
        return Ok(None);
    }
    let mut result: Vec<Solution> = Vec::new();
    let mut keys: Vec<String> = Vec::new();
    for s in out {
        if !by_construction && !verified(&s, equations)? {
            continue;
        }
        let mut pairs: Vec<(String, String)> = s.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        pairs.sort();
        let key: String = format!("{:?}", pairs);
        if keys.contains(&key) {
            continue;
        }
        keys.push(key);
        result.push(
            unknowns
                .iter()
                .filter_map(|u| s.iter().find(|(k, _)| k == u).cloned())
                .collect(),
        );
    }
    result.sort_by_cached_key(|s| {
        unknowns
            .iter()
            .map(|u| {
                sort_key(
                    &s.iter()
                        .find(|(k, _)| k == u)
                        .map(|(_, v)| v.clone())
                        .unwrap_or_else(|| u.clone()),
                )
            })
            .collect::<Vec<_>>()
    });
    Ok(Some(result))
}
