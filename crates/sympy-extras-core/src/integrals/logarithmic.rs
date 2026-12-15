//! Port of `sympy_extras/integrals/logarithmic.py`: antiderivatives of a
//! logarithm of a polynomial times a rational function.
//!
//! `log(P(x))*R(x)` with a polynomial `P` and a rational function `R` whose
//! antiderivative `S` is rational is integrated by parts,
//! `∫ log(P) R dx = S log(P) - ∫ S P'/P dx`, and the last integrand is
//! rational. The parameters in the coefficients of `P` are kept: a
//! quadratic denominator `A*x**2 + B*x + C` is integrated by the formula
//! with `atan((2*A*x + B)/sqrt(4*A*C - B**2))` (the real logarithms when
//! `4*A*C - B**2` is known to be negative), and a binomial `A*x**n + C` by
//! the logarithms at its roots.
//!
//! A power of a logarithm of a linear function times a rational function
//! with linear factors is integrated in polylogarithms
//! ([`logarithm_power_times_rational`]).
//!
//! References: Gradshteyn–Ryzhik 2.103, 2.728; Bronstein, *Symbolic
//! Integration I*, chapter 2.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, polynomial_like, PolynomialKind};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The degree of a binomial denominator beyond which its roots are not
/// written (`_MAX_BINOMIAL`).
const MAX_BINOMIAL: i64 = 6;

/// Values of the parameters at which the signs the forms depend on are
/// read (`Sample`).
pub type Sample<'a> = Option<&'a [(Basic, Basic)]>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(parts: &[Basic]) -> R {
    crate::core::add::add(parts)
}
fn a2(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    m2(a, &pw(b, &int(-1))?)
}
fn ng(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn sqrt(a: &Basic) -> R {
    pw(a, &Basic::half())
}
fn log(a: &Basic) -> R {
    crate::functions::elementary::exponential::log(a)
}
fn exp(a: &Basic) -> R {
    crate::functions::elementary::exponential::exp(a)
}
fn atan(a: &Basic) -> R {
    crate::functions::elementary::inverse::atan(a)
}
fn abs_(a: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(a)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
fn add_args(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn is_fn(e: &Basic, f: Function) -> bool {
    matches!(e.head(), Head::Function(g) if *g == f)
}
fn has_fn(e: &Basic, fs: &[Function]) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(g) if fs.contains(g)))
}
fn has_infinities(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    })
}
fn is_polynomial(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true)
}
fn is_rational_function(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true)
}
/// The value of an integer node that fits in an `i64`.
fn small_int(e: &Basic) -> Option<i64> {
    let r = e.as_rational().filter(|_| e.is_number_node())?;
    if crate::numbers::denom(r) != Int::ONE {
        return None;
    }
    i64::try_from(crate::numbers::numer(r)).ok()
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}

/// The errors after which the Python gives up (`BasePolynomialError`,
/// `ValueError`, `TypeError`, `NotImplementedError`, `ZeroDivisionError`):
/// a time limit and a gap of the port go on.
fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::TimeLimit(m)) => Err(PolyError::TimeLimit(m)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(_) => Ok(None),
    }
}

/// `e` at the sample as a complex number at 30 digits, as exact rationals.
fn sampled_number(e: &Basic, sample: &[(Basic, Basic)]) -> PolyResult<Option<(Rat, Rat)>> {
    let rule: HashMap<Basic, Basic> = sample.iter().cloned().collect();
    let at: Basic = crate::core::function::xreplace_evaluated(e, &rule)?;
    if !at.free_symbols().is_empty() {
        return Ok(None);
    }
    let prec: usize = crate::numeric::dps_to_prec(30);
    let Some(value) = crate::core::evalf::numeric_value(&at, prec) else {
        return Ok(None);
    };
    let (re, im) = crate::core::evalf::parts(&value);
    Ok(Some((
        crate::assumptions::ivarith::real_to_rat(&re),
        crate::assumptions::ivarith::real_to_rat(&im),
    )))
}

fn size(q: &Rat) -> Rat {
    if *q < Rat::ZERO {
        -q.clone()
    } else {
        q.clone()
    }
}

/// `10**(-20)`.
fn tiny() -> Rat {
    Rat::ONE / Rat::from(Int::from(10u8).pow(20))
}

/// The sign of the real number `e`: known from its assumptions, or read at
/// the `sample` of the parameters (the caller's cell, in which the sign is
/// constant); `None` when it is neither, or `e` is not real there (`_sign`).
fn sign(e: &Basic, sample: Sample) -> PolyResult<Option<i32>> {
    if is(e, Predicate::positive) == Some(true) {
        return Ok(Some(1));
    }
    if is(e, Predicate::negative) == Some(true) {
        return Ok(Some(-1));
    }
    let Some(sample) = sample else {
        return Ok(None);
    };
    let Some((re, im)) = sampled_number(e, sample)? else {
        return Ok(None);
    };
    // |number| ~ max(|re|, |im|) up to a factor sqrt(2), as the bound is
    let magnitude: Rat = size(&re).max(size(&im));
    if size(&im) > tiny() * (Rat::ONE + magnitude) {
        return Ok(None);
    }
    if size(&re) < tiny() {
        return Ok(None);
    }
    Ok(Some(if re > Rat::ZERO { 1 } else { -1 }))
}

fn poly(e: &Basic, x: &Basic) -> PolyResult<Option<Poly>> {
    if !is_polynomial(e, x) {
        return Ok(None);
    }
    soft(Poly::new(e, std::slice::from_ref(x)))
}

/// A term of a partial fraction decomposition as `(N, D, k)` for `N/D**k`
/// with `D` a polynomial in `x` which is not a power (`D = 1` and `k = 0`
/// for a polynomial term) (`_split`).
fn split(term: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(term)?;
    if !denominator.has(x) {
        return Ok(Some((term.clone(), Basic::one(), 0)));
    }
    let mut constant: Basic = Basic::one();
    let mut base: Option<Basic> = None;
    let mut power: i64 = 0;
    for factor in mul_args(&denominator) {
        if !factor.has(x) {
            constant = m2(&constant, &factor)?;
            continue;
        }
        if base.is_some() {
            return Ok(None);
        }
        let exponent: Option<i64> = if factor.is_pow() {
            small_int(&factor.args()[1]).filter(|n| *n > 0)
        } else {
            None
        };
        match exponent {
            Some(n) => {
                base = Some(factor.args()[0].clone());
                power = n;
            }
            None => {
                base = Some(factor.clone());
                power = 1;
            }
        }
    }
    let Some(base) = base else {
        return Ok(None);
    };
    if !is_polynomial(&base, x) || !is_polynomial(&numerator, x) {
        return Ok(None);
    }
    Ok(Some((d2(&numerator, &constant)?, base, power)))
}

/// The partial fractions of the rational function `f` in `x` (`_terms`).
fn terms(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, Basic, i64)>>> {
    let Some(decomposed) = soft(crate::polys::partfrac::apart(f, Some(x), false))? else {
        return Ok(None);
    };
    let mut found: Vec<(Basic, Basic, i64)> = Vec::new();
    for term in add_args(&decomposed) {
        let Some(piece) = split(&term, x)? else {
            return Ok(None);
        };
        found.push(piece);
    }
    Ok(Some(found))
}

/// The antiderivative of a polynomial (`_polynomial_primitive`).
fn polynomial_primitive(numerator: &Basic, x: &Basic) -> OptR {
    let Some(p) = poly(numerator, x)? else {
        return Ok(None);
    };
    let mut total: Basic = Basic::zero();
    for (monomial, c) in p.terms()? {
        let n: i64 = i64::from(monomial[0]);
        let piece: Basic = d2(&m2(&c, &pw(x, &int(n + 1))?)?, &int(n + 1))?;
        total = a2(&total, &piece)?;
    }
    Ok(Some(total))
}

/// `Integral((B*x + C)/(a*x**2 + b*x + c), x)` (`_quadratic`).
#[allow(clippy::too_many_arguments)]
fn quadratic(big_b: &Basic, big_c: &Basic, a: &Basic, b: &Basic, c: &Basic, x: &Basic, sample: Sample) -> R {
    let two_a: Basic = m2(&int(2), a)?;
    let quadratic: Basic = add(&[m2(a, &pw(x, &int(2))?)?, m2(b, x)?, c.clone()])?;
    let rest: Basic = cancel(&s2(big_c, &d2(&m2(big_b, b)?, &two_a)?)?)?;
    let total: Basic = m2(&d2(big_b, &two_a)?, &log(&quadratic)?)?;
    if is_zero(&rest) {
        return Ok(total);
    }
    let delta: Basic = cancel(&s2(&m2(&m2(&int(4), a)?, c)?, &pw(b, &int(2))?)?)?;
    if sign(&delta, sample)? == Some(-1) {
        // two real roots: the logarithms at them
        let r: Basic = sqrt(&ng(&delta)?)?;
        let lower: Basic = log(&a2(x, &d2(&s2(b, &r)?, &two_a)?)?)?;
        let upper: Basic = log(&a2(x, &d2(&a2(b, &r)?, &two_a)?)?)?;
        return a2(&total, &m2(&d2(&rest, &r)?, &s2(&lower, &upper)?)?);
    }
    let r: Basic = sqrt(&delta)?;
    let argument: Basic = d2(&a2(&m2(&two_a, x)?, b)?, &r)?;
    a2(&total, &m2(&d2(&m2(&int(2), &rest)?, &r)?, &atan(&argument)?)?)
}

/// The roots of `a*x**n + c`: `(-c/a)**(1/n)` times the roots of unity,
/// the positive root first when `-c/a` is positive, and on the rays of
/// the odd multiples of `pi/n` when it is negative (`_binomial_roots`).
fn binomial_roots(n: i64, a: &Basic, c: &Basic, sample: Sample) -> PolyResult<Vec<Basic>> {
    let q: Basic = cancel(&ng(&d2(c, a)?)?)?;
    let i_pi: Basic = m2(&Basic::imaginary_unit(), &Basic::pi())?;
    let mut found: Vec<Basic> = Vec::new();
    if sign(&q, sample)? == Some(-1) {
        let rho: Basic = pw(&ng(&q)?, &rational(1, n))?;
        for j in 0..n {
            found.push(m2(&rho, &exp(&m2(&i_pi, &rational(2 * j + 1, n))?)?)?);
        }
        return Ok(found);
    }
    let rho: Basic = pw(&q, &rational(1, n))?;
    for j in 0..n {
        found.push(m2(&rho, &exp(&m2(&m2(&int(2), &i_pi)?, &rational(j, n))?)?)?);
    }
    Ok(found)
}

/// `Integral(N/D, x)` for a polynomial `D` of degree at least one which is
/// not a power and `N` of a lower degree (`_logarithmic`).
fn logarithmic(numerator: &Basic, big_d: &Basic, x: &Basic, sample: Sample) -> OptR {
    let (Some(d), Some(p)) = (poly(big_d, x)?, poly(numerator, x)?) else {
        return Ok(None);
    };
    let coefficients: Vec<Basic> = d.all_coeffs()?;
    let n: i64 = d.degree(0)?;
    if n == 1 {
        let (a, b) = (&coefficients[0], &coefficients[1]);
        let argument: Basic = if crate::core::assumptions::is_number(a) {
            big_d.clone()
        } else {
            a2(x, &d2(b, a)?)?
        };
        return Ok(Some(m2(&d2(numerator, a)?, &log(&argument)?)?));
    }
    if n == 2 {
        let (big_b, big_c) = (p.nth(&[1])?, p.nth(&[0])?);
        return Ok(Some(quadratic(
            &big_b,
            &big_c,
            &coefficients[0],
            &coefficients[1],
            &coefficients[2],
            x,
            sample,
        )?));
    }
    if n <= MAX_BINOMIAL && coefficients[1..coefficients.len() - 1].iter().all(is_zero) {
        let derivative: Basic = diff(big_d, x)?;
        let mut total: Basic = Basic::zero();
        for r in binomial_roots(n, &coefficients[0], &coefficients[coefficients.len() - 1], sample)? {
            let residue: Basic = d2(&subs(numerator, x, &r)?, &subs(&derivative, x, &r)?)?;
            total = a2(&total, &m2(&residue, &log(&s2(x, &r)?)?)?)?;
        }
        return Ok(Some(total));
    }
    Ok(None)
}

/// An antiderivative of the rational function `f` of `x` whose denominator
/// has, over the field of its coefficients, factors which are linear,
/// quadratic or binomials `A*x**n + C`, the parameters in the coefficients
/// kept; `None` for another denominator, or when `logarithms` is false and
/// the antiderivative is not rational. The forms follow the signs known
/// from the assumptions of the symbols, or read at the `sample`
/// (`rational_antiderivative`).
pub fn rational_antiderivative(f: &Basic, x: &Basic, logarithms: bool, sample: Sample) -> OptR {
    if !is_rational_function(f, x) {
        return Ok(None);
    }
    let Some(found) = terms(f, x)? else {
        return Ok(None);
    };
    let mut total: Basic = Basic::zero();
    for (numerator, big_d, k) in found {
        let piece: Option<Basic> = if k == 0 {
            polynomial_primitive(&numerator, x)?
        } else if k == 1 {
            if logarithms {
                logarithmic(&numerator, &big_d, x, sample)?
            } else {
                None
            }
        } else {
            match poly(&big_d, x)? {
                Some(d) if d.degree(0)? == 1 && !numerator.has(x) => {
                    let lead: Basic = d.nth(&[1])?;
                    let denominator: Basic = m2(&int(1 - k), &lead)?;
                    Some(d2(&m2(&numerator, &pw(&big_d, &int(1 - k))?)?, &denominator)?)
                }
                _ => None,
            }
        };
        let Some(piece) = piece else {
            return Ok(None);
        };
        total = a2(&total, &piece)?;
    }
    Ok(Some(total))
}

/// The factors of the polynomial `P` which contain `x`, each with its
/// multiplicity (`_squarefree_parts`).
fn squarefree_parts(big_p: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, i64)>>> {
    let Some((_, factors)) = soft(crate::polys::polytools::factor_list(big_p, std::slice::from_ref(x)))? else {
        return Ok(None);
    };
    let mut found: Vec<(Basic, i64)> = Vec::new();
    for (factor, m) in factors {
        if factor.has(x) {
            let Some(m) = small_int(&m) else {
                return Ok(None);
            };
            found.push((factor, m));
        }
    }
    Ok(Some(found))
}

/// An antiderivative of `f = c*log(P(x))*R(x)` by parts, for a polynomial
/// `P` and a rational function `R` with a rational antiderivative; `None`
/// for another shape, or when the rational integral left has a denominator
/// [`rational_antiderivative`] does not handle (`logarithm_times_rational`).
pub fn logarithm_times_rational(f: &Basic, x: &Basic, sample: Sample) -> OptR {
    let logarithms: Vec<Basic> = mul_args(f)
        .into_iter()
        .filter(|factor| is_fn(factor, Function::Log) && factor.has(x))
        .collect();
    if logarithms.len() != 1 {
        return Ok(None);
    }
    let node: &Basic = &logarithms[0];
    let big_p: &Basic = &node.args()[0];
    if !is_polynomial(big_p, x) {
        return Ok(None);
    }
    let r: Basic = cancel(&d2(f, node)?)?;
    if has_fn(&r, &[Function::Log]) || !is_rational_function(&r, x) || !r.has(x) {
        return Ok(None);
    }
    let Some(primitive) = rational_antiderivative(&r, x, false, None)? else {
        return Ok(None);
    };
    let Some(parts) = squarefree_parts(&expand(big_p)?, x)? else {
        return Ok(None);
    };
    if parts.is_empty() {
        return Ok(None);
    }
    let mut total: Basic = m2(&primitive, node)?;
    for (factor, m) in parts {
        let quotient: Basic = cancel(&d2(&m2(&m2(&int(m), &primitive)?, &diff(&factor, x)?)?, &factor)?)?;
        let Some(piece) = rational_antiderivative(&quotient, x, true, sample)? else {
            return Ok(None);
        };
        total = s2(&total, &piece)?;
    }
    Ok(Some(total))
}

/// `f` as `log(L)**n*R` with one logarithm of `x` at a positive integer
/// power and no `x` outside it but in the rational function `R`
/// (`_logarithm_power`).
struct LogarithmPower {
    /// the logarithm `log(L)`
    node: Basic,
    /// its power `n`
    power: i64,
    /// the rational function `R`
    rest: Basic,
}

/// `f` as a [`LogarithmPower`] (`_logarithm_power`).
fn logarithm_power(f: &Basic, x: &Basic) -> PolyResult<Option<LogarithmPower>> {
    let mut found: Option<(Basic, i64)> = None;
    let mut rest: Basic = Basic::one();
    for factor in mul_args(f) {
        let mut node: Option<Basic> = None;
        let mut power: i64 = 1;
        if is_fn(&factor, Function::Log) {
            node = Some(factor.clone());
        } else if factor.is_pow() && is_fn(&factor.args()[0], Function::Log) {
            if let Some(exponent) = small_int(&factor.args()[1]).filter(|n| *n > 0) {
                node = Some(factor.args()[0].clone());
                power = exponent;
            }
        }
        match node {
            Some(node) if node.has(x) => {
                if found.is_some() {
                    return Ok(None);
                }
                found = Some((node, power));
            }
            _ => rest = m2(&rest, &factor)?,
        }
    }
    let Some((node, power)) = found else {
        return Ok(None);
    };
    if has_fn(&rest, &[Function::Log]) || !is_rational_function(&rest, x) {
        return Ok(None);
    }
    Ok(Some(LogarithmPower { node, power, rest }))
}

/// `Integral(log(L)**n*R, x)` for `L = alpha*x + beta` (`node` is
/// `log(L)`) and a rational function `R` whose denominator has linear
/// factors only, over the field of its coefficients (`_polylogarithms`).
fn polylogarithms(big_r: &Basic, n: i64, node: &Basic, alpha: &Basic, beta: &Basic, x: &Basic) -> OptR {
    use crate::functions::special::zeta_functions::polylog;
    if n == 0 {
        return rational_antiderivative(big_r, x, true, None);
    }
    let Some(found) = terms(big_r, x)? else {
        return Ok(None);
    };
    let big_l: Basic = a2(&m2(alpha, x)?, beta)?;
    let mut primitive: Basic = Basic::zero();
    let mut total: Basic = Basic::zero();
    for (numerator, big_d, k) in found {
        if k == 0 {
            let Some(piece) = polynomial_primitive(&numerator, x)? else {
                return Ok(None);
            };
            primitive = a2(&primitive, &piece)?;
            continue;
        }
        let d: Poly = match poly(&big_d, x)? {
            Some(d) if d.degree(0)? == 1 && !numerator.has(x) => d,
            _ => return Ok(None),
        };
        if k > 1 {
            let piece: Basic = d2(
                &m2(&numerator, &pw(&big_d, &int(1 - k))?)?,
                &m2(&int(1 - k), &d.nth(&[1])?)?,
            )?;
            primitive = a2(&primitive, &piece)?;
            continue;
        }
        // a simple pole at r with the residue A, and c = L(r)
        let big_a: Basic = d2(&numerator, &d.nth(&[1])?)?;
        let r: Basic = cancel(&ng(&d2(&d.nth(&[0])?, &d.nth(&[1])?)?)?)?;
        let c: Basic = cancel(&a2(&m2(alpha, &r)?, beta)?)?;
        if is_zero(&c) {
            total = a2(&total, &d2(&m2(&big_a, &pw(node, &int(n + 1))?)?, &int(n + 1))?)?;
        } else if n == 1 && is(&c, Predicate::positive) == Some(true) {
            // (log(L/c) is log(L) - log(c) for a positive c: the form which is real for a positive L)
            let dilogarithm: Basic = polylog(&int(2), &cancel(&s2(&Basic::one(), &d2(&big_l, &c)?)?)?)?;
            let piece: Basic = s2(&m2(&log(&c)?, &log(&s2(x, &r)?)?)?, &dilogarithm)?;
            total = a2(&total, &m2(&big_a, &piece)?)?;
        } else {
            let u: Basic = cancel(&d2(&big_l, &c)?)?;
            let mut piece: Basic = m2(&pw(node, &int(n))?, &log(&s2(&Basic::one(), &u)?)?)?;
            let mut coefficient: i64 = 1;
            for j in 1..=n {
                coefficient *= n - j + 1;
                let sign: i64 = if (j - 1) % 2 == 0 { 1 } else { -1 };
                let term: Basic = crate::core::mul::mul(&[
                    int(sign * coefficient),
                    pw(node, &int(n - j))?,
                    polylog(&int(j + 1), &u)?,
                ])?;
                piece = a2(&piece, &term)?;
            }
            total = a2(&total, &m2(&big_a, &piece)?)?;
        }
    }
    if !is_zero(&primitive) {
        // by parts: Integral(log(L)**n*S', x) = S*log(L)**n - n*Integral(log(L)**(n - 1)*S*alpha/L, x)
        let Some(rest) = polylogarithms(
            &cancel(&d2(&m2(&primitive, alpha)?, &big_l)?)?,
            n - 1,
            node,
            alpha,
            beta,
            x,
        )?
        else {
            return Ok(None);
        };
        total = s2(
            &a2(&total, &m2(&primitive, &pw(node, &int(n))?)?)?,
            &m2(&int(n), &rest)?,
        )?;
    }
    Ok(Some(total))
}

/// An antiderivative of `f = c*log(alpha*x + beta)**n*R(x)` for a positive
/// integer `n` and a rational function `R` whose denominator has linear
/// factors only, over the field of its coefficients, in polylogarithms;
/// `None` for another shape (`logarithm_power_times_rational`).
///
/// The partial fractions of `R` leave polynomials and higher poles, which
/// are integrated by parts and lower `n`, and simple poles `A/(x - r)`:
/// with `L = alpha*x + beta`, `c = L(r)` and `u = L/c`, so that `1 - u =
/// -alpha*(x - r)/c`,
///
/// `∫ log(L)**n/(x - r) dx = log(L)**n*log(1 - u) + Σ_{j=1}^{n} (-1)**(j-1)
/// n!/(n - j)! log(L)**(n-j) Li_{j+1}(u)`,
///
/// as the derivative shows (`Li_{j+1}(u)' = Li_j(u)*u'/u` and `Li_1(u) =
/// -log(1 - u)`); for `c = 0` it is `log(L)**(n + 1)/(n + 1)`, and for `n =
/// 1` and a positive `c` the form `log(c)*log(x - r) - Li_2(1 - u)`, which
/// is real for `L > 0`, is written instead. The identity is one of
/// analytic functions off the cuts of the logarithms: no branch is chosen.
pub fn logarithm_power_times_rational(f: &Basic, x: &Basic) -> OptR {
    let Some(parts) = logarithm_power(f, x)? else {
        return Ok(None);
    };
    let argument: &Basic = &parts.node.args()[0];
    let linear: Poly = match poly(argument, x)? {
        Some(linear) if linear.degree(0)? == 1 => linear,
        _ => return Ok(None),
    };
    let mut constant: Basic = Basic::one();
    let mut rational: Basic = Basic::one();
    for factor in mul_args(&parts.rest) {
        if factor.has(x) {
            rational = m2(&rational, &factor)?;
        } else {
            constant = m2(&constant, &factor)?;
        }
    }
    let found: Option<Basic> = polylogarithms(
        &cancel(&rational)?,
        parts.power,
        &parts.node,
        &linear.nth(&[1])?,
        &linear.nth(&[0])?,
        x,
    )?;
    match found {
        None => Ok(None),
        Some(found) => Ok(Some(m2(&constant, &found)?)),
    }
}

/// The term as a list of products without a sum of logarithms,
/// arctangents or polylogarithms of `x` among their factors
/// (`_distributed`).
fn distributed(term: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let factors: Vec<Basic> = mul_args(term);
    for (i, factor) in factors.iter().enumerate() {
        if factor.is_add() && factor.has(x) && has_fn(factor, &[Function::Log, Function::Atan, Function::PolyLog]) {
            let mut others: Vec<Basic> = factors[..i].to_vec();
            others.extend_from_slice(&factors[i + 1..]);
            let rest: Basic = crate::core::mul::mul(&others)?;
            let mut found: Vec<Basic> = Vec::new();
            for part in factor.args() {
                found.extend(distributed(&m2(&rest, part)?, x)?);
            }
            return Ok(found);
        }
    }
    Ok(vec![term.clone()])
}

/// The coefficients of the polynomial `e` in `x` by their degrees, any
/// expressions free of `x`; `None` when `e` is not a polynomial in `x`
/// (`_coefficients`).
fn coefficients(e: &Basic, x: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    if !is_polynomial(e, x) {
        return Ok(None);
    }
    let mut found: Vec<(i64, Basic)> = Vec::new();
    for term in add_args(&expand(e)?) {
        let (c, power) = crate::core::expr::as_independent(&term, x, false)?;
        let n: i64 = if power == Basic::one() {
            0
        } else if power == *x {
            1
        } else if power.is_pow() && power.args()[0] == *x {
            match small_int(&power.args()[1]) {
                Some(n) if n > 0 => n,
                _ => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        match found.iter_mut().find(|(k, _)| *k == n) {
            Some(entry) => entry.1 = a2(&entry.1, &c)?,
            None => found.push((n, c)),
        }
    }
    Ok(Some(found))
}

/// The leading coefficient and the degree of the polynomial `e` in `x`;
/// `None` when `e` is not a polynomial in `x`, or is zero (`_leading`).
fn leading(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let Some(mut found) = coefficients(e, x)? else {
        return Ok(None);
    };
    found.sort_by_key(|a| std::cmp::Reverse(a.0));
    Ok(found.into_iter().find(|(_, c)| !is_zero(c)).map(|(n, c)| (c, n)))
}

/// Whether `e` is zero: at the `sample` of the parameters, to twenty
/// digits, when one is given; as an expression otherwise (`_vanishes`).
fn vanishes(e: &Basic, sample: Sample) -> PolyResult<Option<bool>> {
    if is_zero(e) {
        return Ok(Some(true));
    }
    let Some(sample) = sample else {
        return Ok(Some(is_zero(&cancel(e)?)));
    };
    let rule: HashMap<Basic, Basic> = sample.iter().cloned().collect();
    let at: Basic = crate::core::function::xreplace_evaluated(e, &rule)?;
    if !at.free_symbols().is_empty() || has_infinities(&at) {
        return Ok(None);
    }
    let Some((re, im)) = sampled_number(&at, &[])? else {
        return Ok(None);
    };
    Ok(Some(size(&re).max(size(&im)) < tiny()))
}

/// Whether the argument of the logarithm, a polynomial in `x` or its
/// absolute value, is zero at `x = point` (`_zero_argument`).
fn zero_argument(node: &Basic, x: &Basic, point: &Basic, sample: Sample) -> PolyResult<bool> {
    let argument: &Basic = &node.args()[0];
    let inner: &Basic = if is_fn(argument, Function::Abs) {
        &argument.args()[0]
    } else {
        argument
    };
    Ok(is_polynomial(inner, x) && vanishes(&subs(inner, x, point)?, sample)? == Some(true))
}

/// Whether `R`, built from rational functions, logarithms and
/// polylogarithms, is zero at `x = point` and has a finite derivative
/// there, both written without a singularity: `R = O(x - point)`
/// (`_vanishes_with_derivative`).
fn vanishes_with_derivative(r: &Basic, x: &Basic, point: &Basic, sample: Sample) -> PolyResult<bool> {
    if r.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(g) if *g != Function::Log && *g != Function::PolyLog))
    {
        return Ok(false);
    }
    let Some(value) = soft(subs(r, x, point))? else {
        return Ok(false);
    };
    let Some(slope) = soft(diff(r, x).and_then(|d| subs(&d, x, point)))? else {
        return Ok(false);
    };
    if has_infinities(&value) || has_infinities(&slope) {
        return Ok(false);
    }
    Ok(vanishes(&value, sample)? == Some(true))
}

/// `D/(x - point)` at `x = point` for a polynomial `D` in `x` which
/// vanishes there: the derivative of `D` at the point (`_deflated`).
fn deflated(big_d: &Basic, x: &Basic, point: &Basic) -> OptR {
    let Some(found) = coefficients(big_d, x)? else {
        return Ok(None);
    };
    let mut total: Basic = Basic::zero();
    for (n, c) in found {
        if n >= 1 {
            total = a2(&total, &m2(&m2(&int(n), &c)?, &pw(point, &int(n - 1))?)?)?;
        }
    }
    Ok(Some(total))
}

/// `(c, n)` for a rational function `R ~ c*x**n` at infinity (`_growth`).
fn growth(r: &Basic, x: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(r)?;
    let (Some(p), Some(q)) = (leading(&numerator, x)?, leading(&denominator, x)?) else {
        return Ok(None);
    };
    Ok(Some((d2(&p.0, &q.0)?, p.1 - q.1)))
}

/// The sign of `z` when it is known, or is once its square roots are taken
/// positive (their generic values); `None` otherwise (`_generic_sign`).
fn generic_sign(z: &Basic, sample: Sample) -> PolyResult<Option<i32>> {
    let known: Option<i32> = sign(z, sample)?;
    if known.is_some() || sample.is_some() {
        return Ok(known);
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in z.preorder() {
        if node.is_pow() && node.args()[1] == Basic::half() && !rule.contains_key(&node) {
            rule.insert(node.clone(), Dummy::new("r", &[(Predicate::positive, true)]).0);
        }
    }
    if rule.is_empty() {
        return Ok(None);
    }
    let positive: Basic = crate::core::function::xreplace_evaluated(z, &rule)?;
    if is(&positive, Predicate::positive) == Some(true) {
        return Ok(Some(1));
    }
    if is(&positive, Predicate::negative) == Some(true) {
        return Ok(Some(-1));
    }
    Ok(None)
}

/// The expansion of a factor at infinity: the coefficients of the powers of
/// `log(x)`, up to terms which vanish there (`_LogPolynomial`).
type LogPolynomial = BTreeMap<i64, Basic>;

/// `c` added to the coefficient of `log(x)**k`.
fn log_add(p: &mut LogPolynomial, k: i64, c: &Basic) -> PolyResult<()> {
    let before: Basic = p.get(&k).cloned().unwrap_or_else(Basic::zero);
    p.insert(k, a2(&before, c)?);
    Ok(())
}

/// The product of two expansions (`_log_product`).
fn log_product(p: &LogPolynomial, q: &LogPolynomial) -> PolyResult<LogPolynomial> {
    let mut product: LogPolynomial = BTreeMap::new();
    for (i, c) in p {
        for (j, d) in q {
            log_add(&mut product, i + j, &m2(c, d)?)?;
        }
    }
    Ok(product)
}

/// The `n`-th power of an expansion (`_log_power`).
fn log_power(p: &LogPolynomial, n: i64) -> PolyResult<LogPolynomial> {
    let mut power: LogPolynomial = BTreeMap::from([(0, Basic::one())]);
    for _ in 0..n {
        power = log_product(&power, p)?;
    }
    Ok(power)
}

/// The expansion at `oo` of a logarithm of a polynomial (or of its absolute
/// value), of a dilogarithm or a trilogarithm of a polynomial, of an
/// arctangent of a polynomial of degree one, or of a positive integer power
/// of one of them, in powers of `log(x)` up to terms which vanish; `None`
/// for another factor (`_expansion_at_infinity`).
fn expansion_at_infinity(factor: &Basic, x: &Basic, sample: Sample) -> PolyResult<Option<LogPolynomial>> {
    if factor.is_pow() {
        if let Some(n) = small_int(&factor.args()[1]).filter(|n| *n > 0) {
            return match expansion_at_infinity(&factor.args()[0], x, sample)? {
                None => Ok(None),
                Some(base) => Ok(Some(log_power(&base, n)?)),
            };
        }
    }
    if is_fn(factor, Function::Log) {
        let argument: &Basic = &factor.args()[0];
        let absolute: bool = is_fn(argument, Function::Abs);
        let inner: &Basic = if absolute { &argument.args()[0] } else { argument };
        let top = match leading(inner, x)? {
            Some(top) if top.1 >= 1 => top,
            _ => return Ok(None),
        };
        let inside: Basic = if absolute { abs_(&top.0)? } else { top.0.clone() };
        return Ok(Some(BTreeMap::from([(1, int(top.1)), (0, log(&inside)?)])));
    }
    if is_fn(factor, Function::PolyLog) {
        let (order, argument) = (&factor.args()[0], &factor.args()[1]);
        let top = match leading(argument, x)? {
            Some(top) if top.1 >= 1 && (*order == int(2) || *order == int(3)) => top,
            _ => return Ok(None),
        };
        // the inversion formulas, Li_s(1/u) vanishing at infinity: with w = log(-u), the principal value, which
        // is log(-c) + n*log(x) for u ~ c*x**n and a positive x, whatever the argument of c,
        //     Li_2(u) = -pi**2/6 - w**2/2 - Li_2(1/u),
        //     Li_3(u) = -pi**2*w/6 - w**3/6 + Li_3(1/u)
        // off the segment [0, 1] (on u > 1 the values of the principal branches, continuous from below, on both
        // sides)
        let w: LogPolynomial = BTreeMap::from([(1, int(top.1)), (0, log(&ng(&top.0)?)?)]);
        let pi_squared: Basic = pw(&Basic::pi(), &int(2))?;
        if *order == int(2) {
            let square: LogPolynomial = log_power(&w, 2)?;
            let mut inverted: LogPolynomial = BTreeMap::new();
            for (k, c) in &square {
                inverted.insert(*k, ng(&d2(c, &int(2))?)?);
            }
            log_add(&mut inverted, 0, &ng(&d2(&pi_squared, &int(6))?)?)?;
            return Ok(Some(inverted));
        }
        let cube: LogPolynomial = log_power(&w, 3)?;
        let mut inverted: LogPolynomial = BTreeMap::new();
        for (k, c) in &cube {
            inverted.insert(*k, ng(&d2(c, &int(6))?)?);
        }
        for (k, c) in &w {
            log_add(&mut inverted, *k, &ng(&d2(&m2(&pi_squared, c)?, &int(6))?)?)?;
        }
        return Ok(Some(inverted));
    }
    if is_fn(factor, Function::Atan) {
        let top = match leading(&factor.args()[0], x)? {
            Some(top) if top.1 == 1 => top,
            _ => return Ok(None),
        };
        let z: &Basic = &top.0;
        let direction: Basic = match generic_sign(z, sample)? {
            Some(s) => int(i64::from(s)),
            None => d2(z, &sqrt(&pw(z, &int(2))?)?)?,
        };
        let half_pi: Basic = d2(&Basic::pi(), &int(2))?;
        return Ok(Some(BTreeMap::from([(0, m2(&half_pi, &direction)?)])));
    }
    Ok(None)
}

/// The limit at `oo` of a sum of rational functions of `x` times logarithms
/// of polynomials (or of their absolute values), dilogarithms and
/// trilogarithms of polynomials and arctangents of polynomials of degree
/// one, with parameters in the coefficients: `log(D) = n*log(x) + log(A) +
/// o(1)` for `D` of degree `n` and leading coefficient `A`, the
/// polylogarithms by their inversion formulas (`polylog(2, u) = -pi**2/6 -
/// log(-u)**2/2 - polylog(2, 1/u)`), the coefficients of the powers of
/// `log(x)` must cancel and the constants are summed. `None` when the limit
/// is not finite or `F` is of another shape (`limit_at_infinity`).
pub fn limit_at_infinity(big_f: &Basic, x: &Basic, sample: Sample) -> OptR {
    let mut total: LogPolynomial = BTreeMap::new();
    for outer in add_args(big_f) {
        for term in distributed(&outer, x)? {
            if !term.has(x) {
                log_add(&mut total, 0, &term)?;
                continue;
            }
            let mut r: Basic = Basic::one();
            let mut expansion: LogPolynomial = BTreeMap::from([(0, Basic::one())]);
            for factor in mul_args(&term) {
                if !factor.has(x) || is_rational_function(&factor, x) {
                    r = m2(&r, &factor)?;
                    continue;
                }
                let Some(expanded) = expansion_at_infinity(&factor, x, sample)? else {
                    return Ok(None);
                };
                expansion = log_product(&expansion, &expanded)?;
            }
            let Some((c, n)) = growth(&r, x)? else {
                return Ok(None);
            };
            if n > 0 {
                return Ok(None);
            }
            if n == 0 {
                for (k, coefficient) in &expansion {
                    log_add(&mut total, *k, &m2(&c, coefficient)?)?;
                }
            }
        }
    }
    for (k, coefficient) in &total {
        if *k > 0 && vanishes(coefficient, sample)? != Some(true) {
            return Ok(None);
        }
    }
    Ok(Some(total.get(&0).cloned().unwrap_or_else(Basic::zero)))
}

/// The limit at the finite `point` from above (`'+'`) or below (`'-'`) of
/// a sum of rational functions of `x` times at most one logarithm of a
/// polynomial (or of its absolute value) or one arctangent, where
/// logarithms of polynomials with a simple zero at the point cancel;
/// `None` when the limit is not finite or `F` is of another shape
/// (`limit_at_point`).
pub fn limit_at_point(big_f: &Basic, x: &Basic, point: &Basic, direction: &str, sample: Sample) -> OptR {
    if direction != "+" && direction != "-" {
        return Err(PolyError::Value("the direction is '+' or '-'".to_string()));
    }
    let mut constant: Basic = Basic::zero();
    let mut logarithmic: Basic = Basic::zero();
    for outer in add_args(big_f) {
        for term in distributed(&outer, x)? {
            if !term.has(x) {
                constant = a2(&constant, &term)?;
                continue;
            }
            let special: Vec<Basic> = mul_args(&term)
                .into_iter()
                .filter(|factor| is_fn(factor, Function::Log) && factor.has(x))
                .collect();
            let special: Vec<Basic> = if special.len() > 1 {
                // (the logarithms at a zero of their arguments)
                let mut zeros: Vec<Basic> = Vec::new();
                for node in special {
                    if zero_argument(&node, x, point, sample)? {
                        zeros.push(node);
                    }
                }
                zeros
            } else {
                special
            };
            if special.len() == 1 {
                let node: &Basic = &special[0];
                let argument: &Basic = &node.args()[0];
                let absolute: bool = is_fn(argument, Function::Abs);
                let inner: &Basic = if absolute { &argument.args()[0] } else { argument };
                if is_polynomial(inner, x) && vanishes(&subs(inner, x, point)?, sample)? == Some(true) {
                    let r: Basic = d2(&term, node)?;
                    if !is_rational_function(&r, x) && vanishes_with_derivative(&r, x, point, sample)? {
                        // a factor which is zero at the point and has a derivative there is O(h), and h*log(h)
                        // tends to 0 (log(L)*log(1 - L/c) beside polylog(2, L/c), the antiderivative of
                        // log(L)/(x - r), at a zero of L)
                        continue;
                    }
                    let slope: Option<Basic> = deflated(inner, x, point)?;
                    let Some(slope) = slope else {
                        return Ok(None);
                    };
                    if !is_rational_function(&r, x) || vanishes(&slope, sample)? != Some(false) {
                        return Ok(None);
                    }
                    let Some(value) = soft(subs(&r, x, point))? else {
                        return Ok(None);
                    };
                    if has_infinities(&value) {
                        return Ok(None);
                    }
                    let side: Basic = if direction == "+" { slope } else { ng(&slope)? };
                    logarithmic = a2(&logarithmic, &value)?;
                    let inside: Basic = if absolute { abs_(&side)? } else { side };
                    constant = a2(&constant, &m2(&value, &log(&inside)?)?)?;
                    continue;
                }
            }
            let Some(value) = soft(subs(&term, x, point))? else {
                return Ok(None);
            };
            if has_infinities(&value) {
                return Ok(None);
            }
            constant = a2(&constant, &value)?;
        }
    }
    if vanishes(&logarithmic, sample)? != Some(true) {
        return Ok(None);
    }
    Ok(Some(constant))
}
