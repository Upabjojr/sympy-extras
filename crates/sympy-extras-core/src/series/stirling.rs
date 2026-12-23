//! Port of `sympy_extras/series/stirling.py`: asymptotic expansions at
//! infinity of products of gamma functions by Stirling's series.
//!
//! A product of powers `gamma(a_i*x + b_i)**k_i` (`a_i > 0`), of
//! exponentials `c_j**(s_j*x + t_j)` and of powers of `x` has the logarithm
//! `(alpha*x + gamma)*log(x) + beta*x + delta + sum(nu_m/x**m)`, so that the
//! product is `x**(alpha*x + gamma)*exp(beta*x)*C*(1 + p_1/x + ...)`. The
//! logarithms are added before the exponential is taken: the factors
//! `x**(alpha*x)` and `exp(beta*x)` of the single gamma functions cancel in
//! `binomial(2*n, n)/4**n`.

#![allow(clippy::mutable_key_type)]

// PORTED FROM SYMPY: none (original, through sympy_extras/series/stirling.py)

use std::collections::{BTreeMap, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, Int, Rat};

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}
fn add(terms: &[Basic]) -> R {
    crate::core::add::add(terms)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(factors: &[Basic]) -> R {
    crate::core::mul::mul(factors)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn half() -> Basic {
    Basic::half()
}
fn positive_dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[(Predicate::positive, true)]).0
}

/// Whether the error is one which the Python catches as
/// `(NotImplementedError, ValueError, PoleError)` (not a part which is not
/// ported).
fn expected_failure(e: &PolyError) -> bool {
    match e {
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::Value(_) | PolyError::Pole(_) => true,
        _ => false,
    }
}

/// `x**(alpha*x + gamma)*exp(beta*x)*constant*rest*(sum(coefficients[m]/x**m)
/// + O(x**(-len(coefficients))))` at `x = +oo`, `rest` being the factors
/// without gamma functions which are not powers of `x` or exponentials of
/// linear functions of it (`StirlingExpansion`).
pub struct StirlingExpansion {
    pub alpha: Basic,
    pub beta: Basic,
    pub gamma: Basic,
    pub constant: Basic,
    pub rest: Basic,
    pub coefficients: Vec<Basic>,
}

impl StirlingExpansion {
    /// Whether there is no factor `x**(alpha*x)` or `exp(beta*x)`.
    pub fn is_power_like(&self) -> bool {
        self.alpha == Basic::zero() && self.beta == Basic::zero()
    }

    pub fn prefactor(&self, x: &Basic) -> R {
        mul(&[
            pow(x, &add(&[mul(&[self.alpha.clone(), x.clone()])?, self.gamma.clone()])?)?,
            exp(&mul(&[self.beta.clone(), x.clone()])?)?,
            self.constant.clone(),
        ])
    }
}

const GAMMA_FUNCTIONS: [Function; 6] = [
    Function::Gamma,
    Function::Factorial,
    Function::Binomial,
    Function::RisingFactorial,
    Function::FallingFactorial,
    Function::Beta,
];

fn has_any(e: &Basic, functions: &[Function]) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(f) if functions.contains(f)))
}

/// Whether `e` has a gamma function or a function written with them
/// (`has_gamma_functions`).
pub fn has_gamma_functions(e: &Basic) -> bool {
    has_any(e, &GAMMA_FUNCTIONS)
}

/// `(a, b)` when `e = a*x + b` with `a` and `b` free of `x` (`_linear`).
fn linear(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let a: Basic = crate::core::function::diff(e, &[(x.clone(), 1)])?;
    if a.has(x) {
        return Ok(None);
    }
    let b: Basic = subs(e, x, &Basic::zero())?;
    if b.has(x) || expand(&sub(&sub(e, &mul(&[a.clone(), x.clone()])?)?, &b)?)? != Basic::zero() {
        return Ok(None);
    }
    Ok(Some((a, b)))
}

/// `log(c)`, that of a positive rational number by its prime factors
/// (`_log`: `2*log(2) - log(4)` must be seen to vanish).
fn rational_log(c: &Basic) -> R {
    let Some(r) = c.as_rational() else {
        return log(c);
    };
    if numer(r) <= Int::from(0) {
        return log(c);
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (value, sign) in [(numer(r), 1i64), (denom(r), -1)] {
        for (prime, multiplicity) in crate::ntheory::factor_::factorint(&value, None) {
            terms.push(mul(&[int(sign * multiplicity as i64), log(&Basic::integer(prime))?])?);
        }
    }
    add(&terms)
}

/// The coefficients of `t**0 .. t**(n-1)` of a polynomial in `t`; `None`
/// when a term is not `c*t**m` with `m < n` and `c` free of `t`.
fn power_coefficients(e: &Basic, t: &Basic, n: usize) -> PolyResult<Option<Vec<Basic>>> {
    let mut parts: Vec<Vec<Basic>> = vec![Vec::new(); n];
    for term in crate::core::expr::terms_of(&expand(e)?) {
        if term == Basic::zero() {
            continue;
        }
        let (c, power) = crate::core::expr::as_independent(&term, t, false)?;
        let degree: usize = if power == Basic::one() {
            0
        } else if power == *t {
            1
        } else if power.is_pow() && power.args()[0] == *t {
            match power.args()[1]
                .as_rational()
                .filter(|_| power.args()[1].is_integer_value())
            {
                Some(k) => match usize::try_from(&numer(k)) {
                    Ok(k) => k,
                    Err(_) => return Ok(None),
                },
                None => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        if degree >= n {
            return Ok(None);
        }
        parts[degree].push(c);
    }
    let mut result: Vec<Basic> = Vec::with_capacity(n);
    for p in parts {
        result.push(add(&p)?);
    }
    Ok(Some(result))
}

/// `(z - 1/2)*log(1 + b*t/a) - b` with `z = a/t + b`, and the terms of
/// Bernoulli's numbers up to `t**n`: the part of `log(gamma(a/t + b))`
/// which is analytic at `t = 0`.
fn bernoulli_terms(a: &Basic, b: &Basic, t: &Basic, n: usize) -> R {
    let shifted: Basic = sub(b, &half())?;
    let mut series: Basic = sub(
        &mul(&[
            add(&[div(a, t)?, shifted])?,
            log(&add(&[Basic::one(), div(&mul(&[b.clone(), t.clone()])?, a)?])?)?,
        ])?,
        b,
    )?;
    for k in 1..(n / 2 + 2) {
        let number: Rat = crate::functions::special::zeta_functions::bernoulli_number(2 * k as u64)?;
        let coefficient: Basic = div(&Basic::from_rational(number), &int((2 * k * (2 * k - 1)) as i64))?;
        let power: Basic = int(2 * k as i64 - 1);
        series = add(&[
            series,
            mul(&[
                coefficient,
                pow(t, &power)?,
                pow(
                    &add(&[a.clone(), mul(&[b.clone(), t.clone()])?])?,
                    &crate::core::mul::neg(&power)?,
                )?,
            ])?,
        ])?;
    }
    Ok(series)
}

/// The expansion of the product `e` with `n` coefficients; `None` when `e`
/// is not a product of powers (with exponents free of `x`) of gamma
/// functions of `a*x + b`, `a` a positive number, of which there is one at
/// least, and of factors without gamma functions (`stirling_expansion`).
pub fn stirling_expansion(e: &Basic, x: &Basic, n: usize) -> PolyResult<Option<StirlingExpansion>> {
    if n < 1 || !has_gamma_functions(e) {
        return Ok(None);
    }
    Ok(match product_expansion(e, x, n)? {
        Some((true, expansion)) => Some(expansion),
        _ => None,
    })
}

/// Whether the product `e` has a gamma function of `x`, and its expansion
/// ([`stirling_expansion`]), of the powers and the exponentials alone when
/// it has none (`_product_expansion`).
fn product_expansion(e: &Basic, x: &Basic, n: usize) -> PolyResult<Option<(bool, StirlingExpansion)>> {
    let e: Basic = if has_gamma_functions(e) {
        crate::core::rewriting::rewrite(e, &[], "gamma", &crate::core::rewriting::RewriteHints::default())?
    } else {
        e.clone()
    };
    if has_any(&e, &GAMMA_FUNCTIONS[1..]) {
        return Ok(None);
    }
    let t: Basic = positive_dummy("t");
    let mut alpha: Basic = Basic::zero();
    let mut beta: Basic = Basic::zero();
    let mut gamma: Basic = Basic::zero();
    let mut constants: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    // the part of the logarithm which is analytic at t = 1/x = 0 and
    // vanishes there
    let mut analytic: Vec<Basic> = Vec::new();
    let mut found: bool = false;
    for factor in crate::core::expr::factors_of(&e) {
        if !factor.has(x) {
            constants.push(factor);
            continue;
        }
        let (mut base, mut exponent) = crate::core::expr::as_base_exp(&factor)?;
        if factor.is_function(Function::Exp) {
            base = exp(&Basic::one())?;
            exponent = factor.args()[0].clone();
        }
        if base.is_function(Function::Gamma) && !exponent.has(x) {
            let Some((a, b)) = linear(&base.args()[0], x)? else {
                return Ok(None);
            };
            if is(&a, Predicate::positive) != Some(true) {
                return Ok(None);
            }
            found = true;
            alpha = add(&[alpha, mul(&[exponent.clone(), a.clone()])?])?;
            beta = add(&[
                beta,
                mul(&[exponent.clone(), sub(&mul(&[a.clone(), rational_log(&a)?])?, &a)?])?,
            ])?;
            let shifted: Basic = sub(&b, &half())?;
            gamma = add(&[gamma, mul(&[exponent.clone(), shifted.clone()])?])?;
            constants.push(pow(
                &mul(&[pow(&mul(&[int(2), Basic::pi()])?, &half())?, pow(&a, &shifted)?])?,
                &exponent,
            )?);
            let series: Basic = bernoulli_terms(&a, &b, &t, n)?;
            analytic.push(mul(&[exponent, series])?);
            continue;
        }
        if has_any(&factor, &[Function::Gamma]) {
            return Ok(None);
        }
        let line: Option<(Basic, Basic)> = linear(&exponent, x)?;
        if base == *x {
            if let Some((s, c)) = &line {
                alpha = add(&[alpha, s.clone()])?;
                gamma = add(&[gamma, c.clone()])?;
                continue;
            }
        }
        if !base.has(x) && is(&base, Predicate::positive) == Some(true) {
            if let Some((s, c)) = &line {
                beta = add(&[beta, mul(&[s.clone(), rational_log(&base)?])?])?;
                constants.push(pow(&base, c)?);
                continue;
            }
        }
        let (scale, variable) = crate::core::expr::as_independent(&base, x, false)?;
        if variable == *x && is(&scale, Predicate::positive) == Some(true) {
            if let Some((s, c)) = &line {
                // (c*x)**(s*x + t)
                alpha = add(&[alpha, s.clone()])?;
                gamma = add(&[gamma, c.clone()])?;
                beta = add(&[beta, mul(&[s.clone(), rational_log(&scale)?])?])?;
                constants.push(pow(&scale, c)?);
                continue;
            }
        }
        rest.push(factor);
    }
    let mut coefficients: Vec<Basic> = vec![Basic::zero(); n];
    coefficients[0] = Basic::one();
    if n > 1 && found {
        coefficients.truncate(1);
        let total: Basic = add(&analytic)?;
        let expanded: Basic =
            match crate::core::series::series(&total, Some(&t), &Basic::zero(), n as i64, "+", None, &Basic::one())
                .and_then(|s| crate::core::order::remove_o(&s))
            {
                Ok(s) => s,
                Err(err) if expected_failure(&err) => return Ok(None),
                Err(err) => return Err(err),
            };
        let Some(nu) = power_coefficients(&expanded, &t, n)? else {
            return Ok(None);
        };
        if nu[0] != Basic::zero() {
            return Ok(None);
        }
        // the exponential of the series: m*p_m = sum(j*nu_j*p_(m-j), 1 <= j <= m)
        for m in 1..n {
            let mut parts: Vec<Basic> = Vec::new();
            for j in 1..=m {
                parts.push(mul(&[int(j as i64), nu[j].clone(), coefficients[m - j].clone()])?);
            }
            coefficients.push(expand(&div(&add(&parts)?, &int(m as i64))?)?);
        }
    }
    let expansion: StirlingExpansion = StirlingExpansion {
        alpha: expand(&alpha)?,
        beta: expand(&beta)?,
        gamma: expand(&gamma)?,
        constant: mul(&constants)?,
        rest: mul(&rest)?,
        coefficients,
    };
    Ok(Some((found, expansion)))
}

fn inner_sum(found: &StirlingExpansion, x: &Basic, remainder: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (m, c) in found.coefficients.iter().enumerate() {
        terms.push(div(c, &pow(x, &int(m as i64))?)?);
    }
    terms.push(remainder.clone());
    add(&terms)
}

/// The asymptotic series of a product with gamma functions at `x = +oo` up
/// to `O(x**(-n))`, relative to the factors `x**(alpha*x +
/// gamma)*exp(beta*x)` when there are such; `None` when `e` is not such a
/// product or the order of its other factors is not found
/// (`stirling_series`).
pub fn stirling_series(e: &Basic, x: &Basic, n: i64) -> PolyResult<Option<Basic>> {
    if n < 1 || e.is_add() || !has_gamma_functions(e) {
        return Ok(None);
    }
    let remainder: Basic = crate::core::order::order(&pow(x, &int(-n))?, &[(x.clone(), Basic::oo())])?;
    let Some(first) = stirling_expansion(e, x, 1)? else {
        return Ok(None);
    };
    let full = |found: Option<StirlingExpansion>| -> PolyResult<Option<Basic>> {
        let Some(found) = found else {
            return Ok(None);
        };
        Ok(Some(mul(&[
            found.prefactor(x)?,
            found.rest.clone(),
            inner_sum(&found, x, &remainder)?,
        ])?))
    };
    if !first.is_power_like() {
        return full(stirling_expansion(e, x, n as usize)?);
    }
    // an ordinary expansion in powers of x: the terms down to x**(-n)
    let mut lead: Basic = first.gamma.clone();
    if first.rest != Basic::one() {
        let t: Basic = positive_dummy("t");
        let moved: Basic = subs(&first.rest, x, &div(&Basic::one(), &t)?)?;
        match crate::core::series::leadterm(&moved, &t, None, &Basic::one()) {
            Ok((_, exponent)) => lead = sub(&lead, &exponent)?,
            Err(err) if expected_failure(&err) => return Ok(None),
            Err(err) => return Err(err),
        }
    }
    let Some(l) = lead.as_rational().cloned() else {
        return full(stirling_expansion(e, x, n as usize)?);
    };
    // count = max(1, ceiling(n + lead))
    let (p, q) = (numer(&l), denom(&l));
    let top: Int = Int::from(n) * q.clone() + p;
    let ceiling: Int = -crate::numbers::div_floor(&(-top), &q);
    let count: i64 = i64::try_from(&ceiling).unwrap_or(i64::MAX).max(1);
    if count > 40 {
        return Ok(None);
    }
    let Some(found) = stirling_expansion(e, x, count as usize)? else {
        return Ok(None);
    };
    let name: String = match x.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => x.to_string(),
    };
    let positive: Basic = positive_dummy(&name);
    let mut terms: Vec<Basic> = Vec::new();
    for (m, c) in found.coefficients.iter().enumerate() {
        terms.push(div(c, &pow(&positive, &int(m as i64))?)?);
    }
    let truncated: Basic = mul(&[
        found.constant.clone(),
        pow(&positive, &found.gamma)?,
        subs(&found.rest, x, &positive)?,
        add(&terms)?,
    ])?;
    let series: Basic =
        match crate::core::series::series(&truncated, Some(&positive), &Basic::oo(), n, "+", None, &Basic::one()) {
            Ok(s) => s,
            Err(err) if expected_failure(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
    let value: Basic = subs(&crate::core::order::remove_o(&series)?, &positive, x)?;
    Ok(Some(add(&[value, remainder])?))
}

/// The limit at `x = +oo` of a product with gamma functions from the first
/// term of its expansion, `None` when it is not found (`stirling_limit`).
pub fn stirling_limit(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let e: &Basic = &if has_any(e, &[Function::LogGamma]) {
        as_gammas(e, x)?
    } else {
        e.clone()
    };
    if e.is_add() || !has_gamma_functions(e) {
        return Ok(None);
    }
    let Some(found) = stirling_expansion(e, x, 1)? else {
        return Ok(None);
    };
    if found.is_power_like() {
        let equivalent: Basic = mul(&[found.constant.clone(), pow(x, &found.gamma)?, found.rest.clone()])?;
        if has_gamma_functions(&equivalent) {
            return Ok(None);
        }
        let node: Basic = crate::core::limits::limit_node(&equivalent, x, &Basic::oo(), "+")?;
        let value: Basic = match crate::core::limits::doit(&node, false) {
            Ok(v) => v,
            Err(err) if expected_failure(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        let unevaluated: bool = value.preorder().iter().any(|n| matches!(n.head(), Head::Limit));
        return Ok(if unevaluated { None } else { Some(value) });
    }
    if found.rest != Basic::one() || is(&found.gamma, Predicate::real) != Some(true) {
        return Ok(None);
    }
    let sign: i64 = if is(&found.constant, Predicate::positive) == Some(true) {
        1
    } else if is(&found.constant, Predicate::negative) == Some(true) {
        -1
    } else {
        return Ok(None);
    };
    for rate in [&found.alpha, &found.beta] {
        if *rate == Basic::zero() {
            continue;
        }
        if is(rate, Predicate::positive) == Some(true) {
            return Ok(Some(if sign > 0 { Basic::oo() } else { Basic::negative_oo() }));
        }
        if is(rate, Predicate::negative) == Some(true) {
            return Ok(Some(Basic::zero()));
        }
        if !rate.free_symbols().is_empty() && is(rate, Predicate::real) == Some(true) {
            // (gamma(a*x)/gamma(x)**a, a > 0, is (a**a)**x: Gruntz's algorithm did not end)
            match sign_of(rate) {
                Ok(_) | Err(Stop::Undetermined) => {}
                Err(Stop::Error(e)) => return Err(e),
            }
        }
        return Ok(None);
    }
    Ok(None)
}

/// The most terms of Stirling's series written for the limit of a sum.
const MOST_TERMS: usize = 13;

/// The largest power of a logarithm in a term of a sum.
const MOST_LOGARITHMS: i64 = 6;

/// A truncated expansion: the coefficients of `x**p*log(x)**j` by `(p, j)`.
type Expansion = BTreeMap<(i64, i64), Basic>;

/// Why an expansion stops: the engine does not decide the limit
/// (`_Undetermined`), or an error.
enum Stop {
    Undetermined,
    Error(PolyError),
}

impl From<PolyError> for Stop {
    fn from(e: PolyError) -> Stop {
        Stop::Error(e)
    }
}

type Step<T> = Result<T, Stop>;

/// `x**(alpha*x)*exp(beta*x)*x**gamma*(sum of expansion[p, j]*x**p*log(x)**j
/// + o(x**known))`, the last up to powers of `log(x)` (`_Scale`): the terms
/// below `x**known` are not all there, the others are.
struct Scale {
    alpha: Basic,
    beta: Basic,
    gamma: Basic,
    expansion: Expansion,
    known: i64,
}

/// `into[key] += value`.
fn accumulate(into: &mut Expansion, key: (i64, i64), value: Basic) -> PolyResult<()> {
    let total: Basic = match into.get(&key) {
        Some(before) => add(&[before.clone(), value])?,
        None => value,
    };
    into.insert(key, total);
    Ok(())
}

/// The product of two expansions, of which the first `depth` powers of `x`
/// are known (`_product`).
fn product(first: &Expansion, second: &Expansion, depth: i64) -> PolyResult<Expansion> {
    let highest = |e: &Expansion| -> Option<i64> { e.keys().map(|(p, _)| *p).max() };
    let (Some(a), Some(b)) = (highest(first), highest(second)) else {
        return Ok(Expansion::new());
    };
    let mut found: Expansion = Expansion::new();
    for ((p, j), c) in first {
        for ((q, k), d) in second {
            if p + q > a + b - depth {
                accumulate(&mut found, (p + q, j + k), mul(&[c.clone(), d.clone()])?)?;
            }
        }
    }
    Ok(found)
}

/// The first `n` Taylor coefficients at `t = 0` (`_taylor`).
fn taylor(e: &Basic, t: &Basic, n: usize) -> Step<Vec<Basic>> {
    let expanded: Basic =
        match crate::core::series::series(e, Some(t), &Basic::zero(), n as i64, "+", None, &Basic::one())
            .and_then(|s| crate::core::order::remove_o(&s))
        {
            Ok(s) => s,
            Err(err) if expected_failure(&err) => return Err(Stop::Undetermined),
            Err(err) => return Err(Stop::Error(err)),
        };
    power_coefficients(&expanded, t, n)?.ok_or(Stop::Undetermined)
}

/// `(a, b)` when `e = a*x + b` with `a > 0` (`_positive_line`).
fn positive_line(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    Ok(linear(e, x)?.filter(|(a, _)| is(a, Predicate::positive) == Some(true)))
}

/// `(a, d, r)` when `e` is the polynomial `a*x**d*(1 + r(1/x))` with
/// `a > 0`, `d > 0` and a polynomial `r`, `r(0) = 0`, written in the
/// variable `x` itself (`_positive_polynomial`).
fn positive_polynomial(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, i64, Basic)>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    if let Some((a, b)) = positive_line(e, x)? {
        let r: Basic = mul(&[div(&b, &a)?, x.clone()])?;
        return Ok(Some((a, 1, r)));
    }
    if polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) != Some(true) {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = crate::polys::polytools::Poly::new(e, std::slice::from_ref(x))?.all_coeffs()?;
    let degree: usize = coefficients.len() - 1;
    if degree == 0 || degree > MOST_TERMS || is(&coefficients[0], Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let mut rest: Vec<Basic> = Vec::new();
    for (m, c) in coefficients.iter().enumerate().skip(1) {
        rest.push(mul(&[div(c, &coefficients[0])?, pow(x, &int(m as i64))?])?);
    }
    Ok(Some((coefficients[0].clone(), degree as i64, add(&rest)?)))
}

/// Whether `e` is a sum, or a product with a sum, with a power of a
/// function of `x` whose exponent is an expression in the parameters or an
/// irrational number: the order of its terms depends on it
/// (`has_symbolic_powers`).
pub fn has_symbolic_powers(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::factors_of(e).iter().any(|part| {
        part.is_add()
            && part.preorder().iter().any(|node| {
                node.is_pow() && node.args()[0].has(x) && !node.args()[1].has(x) && !node.args()[1].is_rational_class()
            })
    })
}

/// `log(a*x + b)` and `loggamma(a*x + b)`, `a > 0`, to `n` powers of `x`;
/// `None` for another function (`_logarithm_expansion`).
fn logarithm_expansion(node: &Basic, x: &Basic, n: usize) -> Step<Option<Expansion>> {
    let plain: bool = node.is_function(Function::Log);
    if (!plain && !node.is_function(Function::LogGamma)) || node.args().len() != 1 {
        return Ok(None);
    }
    let Some((a, b)) = positive_line(&node.args()[0], x)? else {
        return Ok(None);
    };
    let t: Basic = positive_dummy("t");
    let ratio: Basic = log(&add(&[Basic::one(), div(&mul(&[b.clone(), t.clone()])?, &a)?])?)?;
    let mut found: Expansion = Expansion::new();
    if plain {
        found.insert((0, 1), Basic::one());
        found.insert((0, 0), rational_log(&a)?);
        for (m, c) in taylor(&ratio, &t, n)?.into_iter().enumerate().skip(1) {
            if c != Basic::zero() {
                found.insert((-(m as i64), 0), c);
            }
        }
        return Ok(Some(found));
    }
    let shifted: Basic = sub(&b, &half())?;
    let log_a: Basic = rational_log(&a)?;
    found.insert((1, 1), a.clone());
    found.insert((0, 1), shifted.clone());
    found.insert((1, 0), sub(&mul(&[a.clone(), log_a.clone()])?, &a)?);
    found.insert(
        (0, 0),
        add(&[
            mul(&[shifted.clone(), log_a])?,
            mul(&[log(&mul(&[int(2), Basic::pi()])?)?, half()])?,
        ])?,
    );
    let series: Basic = bernoulli_terms(&a, &b, &t, n)?;
    for (m, c) in taylor(&series, &t, (n - 1).max(1))?.into_iter().enumerate() {
        if c != Basic::zero() {
            accumulate(&mut found, (-(m as i64), 0), c)?;
        }
    }
    Ok(Some(found))
}

/// The expansion of a product of gamma functions and their logarithms, of
/// logarithms and powers of linear functions and of exponentials, to `n`
/// powers of `x` (`_scale`).
fn scale(term: &Basic, x: &Basic, n: usize) -> Step<Scale> {
    let Some((_, first)) = product_expansion(term, x, n)? else {
        return Err(Stop::Undetermined);
    };
    for rate in [&first.alpha, &first.beta] {
        if !crate::core::assumptions::is_number(rate) || is(rate, Predicate::real) != Some(true) {
            return Err(Stop::Undetermined);
        }
    }
    let mut gamma: Basic = first.gamma.clone();
    let mut expansion: Expansion = Expansion::new();
    for (m, c) in first.coefficients.iter().enumerate() {
        expansion.insert((-(m as i64), 0), mul(&[first.constant.clone(), c.clone()])?);
    }
    let depth: i64 = n as i64;
    for factor in crate::core::expr::factors_of(&first.rest) {
        if factor == Basic::one() {
            continue;
        }
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        if let Some(logarithm) = logarithm_expansion(&base, x, n)? {
            let times: i64 = exponent
                .as_rational()
                .filter(|_| exponent.is_integer_value())
                .and_then(|r| i64::try_from(&numer(r)).ok())
                .filter(|p| 0 < *p && *p <= MOST_LOGARITHMS)
                .ok_or(Stop::Undetermined)?;
            for _ in 0..times {
                expansion = product(&expansion, &logarithm, depth)?;
            }
            continue;
        }
        let form: Option<(Basic, i64, Basic)> = positive_polynomial(&base, x)?;
        let Some((a, degree, rest)) = form.filter(|_| !exponent.has(x)) else {
            return Err(Stop::Undetermined);
        };
        let t: Basic = positive_dummy("t");
        let logarithm: Basic = log(&add(&[Basic::one(), subs(&rest, x, &t)?])?)?;
        let powers: Vec<Basic> = taylor(&exp(&mul(&[exponent.clone(), logarithm])?)?, &t, n)?;
        let mut second: Expansion = Expansion::new();
        for (m, c) in powers.into_iter().enumerate() {
            second.insert((-(m as i64), 0), mul(&[pow(&a, &exponent)?, c])?);
        }
        expansion = product(&expansion, &second, depth)?;
        gamma = add(&[gamma, mul(&[int(degree), exponent])?])?;
    }
    let top: i64 = expansion.keys().map(|(p, _)| *p).max().unwrap_or(0);
    Ok(Scale {
        alpha: first.alpha,
        beta: first.beta,
        gamma: expand(&gamma)?,
        expansion,
        known: top - depth + 1,
    })
}

/// The sign of a real number, or of an expression in the parameters: an
/// `UnknownSignError` names the one which is not known (`_sign_of`).
fn sign_of(e: &Basic) -> Step<i64> {
    if is(e, Predicate::positive) == Some(true) {
        return Ok(1);
    }
    if is(e, Predicate::negative) == Some(true) {
        return Ok(-1);
    }
    if is(e, Predicate::zero) == Some(true) || crate::core::limits::hidden_zero(e)? {
        return Ok(0);
    }
    if e.free_symbols().is_empty() {
        return Err(Stop::Undetermined);
    }
    Err(Stop::Error(crate::error::unknown_sign(format!(
        "Result depends on the sign of {}",
        without_positive_factors(e)?
    ))))
}

/// An expression of the sign of `e`, without its factors which are known
/// to be positive (`_without_positive_factors`).
fn without_positive_factors(e: &Basic) -> R {
    let factored: Basic = crate::polys::polytools::factor(e, &[], false, false)?;
    let parts: Vec<Basic> = crate::core::expr::factors_of(&factored)
        .into_iter()
        .filter(|part| is(part, Predicate::positive) != Some(true))
        .collect();
    mul(&parts)
}

/// Whether a coefficient is zero (`_vanishes`).
fn vanishes(e: &Basic) -> PolyResult<bool> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let total: Basic = expand(e)?;
    if total == Basic::zero() || crate::core::limits::hidden_zero(&total)? {
        return Ok(true);
    }
    let free: Vec<Basic> = total.free_symbols().into_iter().collect();
    if free.is_empty()
        || polynomial_like(&total, &free, PolynomialKind::Polynomial) == Some(true)
        || is(&total, Predicate::zero) == Some(false)
    {
        return Ok(false);
    }
    let options = crate::simplify::simplify::Options::default();
    Ok(crate::simplify::simplify::simplify(&total, &options)? == Basic::zero())
}

/// `e` with `exp(k*loggamma(a*x + b) + r)`, `a > 0`, written
/// `gamma(a*x + b)**k*exp(r)` (`_as_gammas`).
fn as_gammas(e: &Basic, x: &Basic) -> R {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Exp))) {
        if !has_any(&node, &[Function::LogGamma]) {
            continue;
        }
        let mut rest: Vec<Basic> = Vec::new();
        let mut factors: Vec<Basic> = Vec::new();
        for term in crate::core::expr::terms_of(&expand(&node.args()[0])?) {
            let (constant, function) = crate::core::expr::as_independent(&term, x, false)?;
            if function.is_function(Function::LogGamma) && positive_line(&function.args()[0], x)?.is_some() {
                let gamma: Basic = crate::functions::special::gamma_functions::gamma(&function.args()[0])?;
                factors.push(pow(&gamma, &constant)?);
            } else {
                rest.push(term);
            }
        }
        if !factors.is_empty() {
            factors.push(exp(&add(&rest)?)?);
            rules.insert(node, mul(&factors)?);
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// The limit at `x = +oo` of a sum of products with gamma functions and
/// their logarithms, of logarithms and powers of linear functions of `x`,
/// and of exponentials, from the expansions of the terms with the largest
/// factor `x**(alpha*x)*exp(beta*x)`: that of the first term
/// `c*x**r*log(x)**j` whose coefficient does not vanish. `None` when it is
/// not found; an `UnknownSignError` when it depends on a sign which the
/// assumptions of the parameters do not decide. The sums of powers alone
/// are taken when an exponent is not a rational number
/// ([`has_symbolic_powers`]): `(x + 1)**p - x**p`, of which Gruntz's
/// algorithm does not order the terms, has the first term `p*x**(p - 1)`
/// (`stirling_sum_limit`).
pub fn stirling_sum_limit(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let expanded: Basic = expand(&as_gammas(e, x)?)?;
    let with_logarithms: bool = has_any(&expanded, &[Function::LogGamma]);
    if !expanded.is_add() || !(has_gamma_functions(&expanded) || with_logarithms || has_symbolic_powers(&expanded, x)) {
        return Ok(None);
    }
    for node in expanded.atoms(Some(&|n: &Basic| n.is_function(Function::LogGamma))) {
        if node.args()[0].has(x) && positive_line(&node.args()[0], x)?.is_none() {
            return Ok(None);
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for part in expanded.args() {
        match scale(part, x, 1) {
            Ok(_) => terms.push(part.clone()),
            Err(Stop::Undetermined) => {
                if has_gamma_functions(part) || has_any(part, &[Function::LogGamma]) {
                    return Ok(None);
                }
                others.push(part.clone());
            }
            Err(Stop::Error(err)) => return Err(err),
        }
    }
    let value: Basic = match limit_of_terms(&terms, x)? {
        Some(value) if !others.is_empty() => value,
        found => return Ok(found),
    };
    let rest: Basic = match crate::core::limits::limit(&add(&others)?, x, &Basic::oo(), "+") {
        Ok(v) => v,
        Err(err) if expected_failure(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    if rest.preorder().iter().any(|n| matches!(n.head(), Head::Limit))
        || is(&rest, Predicate::finite) != Some(true)
        || rest.has(x)
    {
        return Ok(None);
    }
    Ok(Some(add(&[value, rest])?))
}

/// [`stirling_sum_limit`] of a sum all of whose `terms` have an expansion
/// (`_limit_of_terms`).
fn limit_of_terms(terms: &[Basic], x: &Basic) -> PolyResult<Option<Basic>> {
    if terms.is_empty() {
        return Ok(None);
    }
    let expanded: Basic = add(terms)?;
    let mut n: usize = 2;
    while n <= MOST_TERMS {
        let scales: Step<Vec<Scale>> = terms.iter().map(|term| scale(term, x, n)).collect();
        match scales.and_then(|scales| sum_limit(&scales)) {
            Ok(Some(found)) => return Ok(Some(found)),
            Ok(None) => {}
            Err(Stop::Undetermined) => return Ok(None),
            Err(Stop::Error(err)) => return Err(err),
        }
        n = if n < MOST_TERMS { (2 * n).min(MOST_TERMS) } else { n + 1 };
    }
    if has_any(&expanded, &[Function::LogGamma]) {
        return Ok(None);
    }
    let simplified: Basic = crate::simplify::gammasimp::gammasimp(&expanded)?;
    Ok((expand(&simplified)? == Basic::zero()).then(Basic::zero))
}

/// The limit of the sum of the expansions, `None` when the terms which are
/// known do not decide it (`_sum_limit`).
fn sum_limit(scales: &[Scale]) -> Step<Option<Basic>> {
    let difference = |a: &Basic, b: &Basic| -> Step<i64> { sign_of(&sub(a, b)?) };
    let (mut alpha, mut beta): (&Basic, &Basic) = (&scales[0].alpha, &scales[0].beta);
    for scale in &scales[1..] {
        let mut rate: i64 = difference(&scale.alpha, alpha)?;
        if rate == 0 {
            rate = difference(&scale.beta, beta)?;
        }
        if rate > 0 {
            alpha = &scale.alpha;
            beta = &scale.beta;
        }
    }
    let mut growth: i64 = sign_of(alpha)?;
    if growth == 0 {
        growth = sign_of(beta)?;
    }
    if growth < 0 {
        return Ok(Some(Basic::zero()));
    }
    let mut leading: Vec<&Scale> = Vec::new();
    for scale in scales {
        if difference(&scale.alpha, alpha)? == 0 && difference(&scale.beta, beta)? == 0 {
            leading.push(scale);
        }
    }
    let mut coefficients: Vec<((Basic, i64), Basic)> = Vec::new();
    for scale in &leading {
        for ((p, j), c) in scale.expansion.iter().rev() {
            let key: (Basic, i64) = (expand(&add(&[scale.gamma.clone(), int(*p)])?)?, *j);
            match coefficients.iter_mut().find(|(k, _)| *k == key) {
                Some((_, total)) => *total = add(&[total.clone(), c.clone()])?,
                None => coefficients.push((key, c.clone())),
            }
        }
    }
    let mut nonzero: Vec<((Basic, i64), Basic)> = Vec::new();
    for (key, c) in coefficients {
        if !vanishes(&c)? {
            nonzero.push((key, c));
        }
    }
    let mut bounds: Vec<Basic> = Vec::new();
    for scale in &leading {
        let bound: Basic = expand(&add(&[scale.gamma.clone(), int(scale.known)])?)?;
        if !bounds.contains(&bound) {
            bounds.push(bound);
        }
    }
    let all_below_one = |bounds: &[Basic]| -> Step<bool> {
        for bound in bounds {
            if difference(bound, &Basic::one())? >= 0 {
                return Ok(false);
            }
        }
        Ok(true)
    };
    if nonzero.is_empty() {
        // (a term below x**known is at most x**(known - 1) times powers of the logarithm)
        return Ok((growth == 0 && all_below_one(&bounds)?).then(Basic::zero));
    }
    let mut exponents: Vec<Basic> = Vec::new();
    for ((exponent, _), _) in &nonzero {
        if !exponents.contains(exponent) {
            exponents.push(exponent.clone());
        }
    }
    let top: Basic = largest(&exponents)?;
    if growth == 0 && is(&top, Predicate::negative) == Some(true) {
        return Ok(all_below_one(&bounds)?.then(Basic::zero));
    }
    for bound in &bounds {
        if difference(&top, bound)? < 0 {
            return Ok(None);
        }
    }
    let mut at_top: Vec<(i64, Basic)> = Vec::new();
    for ((exponent, j), c) in &nonzero {
        if difference(exponent, &top)? == 0 {
            at_top.push((*j, c.clone()));
        }
    }
    let power: i64 = at_top.iter().map(|(j, _)| *j).max().unwrap_or(0);
    let parts: Vec<Basic> = at_top
        .into_iter()
        .filter(|(j, _)| *j == power)
        .map(|(_, c)| c)
        .collect();
    let total: Basic = expand(&add(&parts)?)?;
    if growth == 0 {
        let order: i64 = sign_of(&top)?;
        if order < 0 {
            return Ok(Some(Basic::zero()));
        }
        if order == 0 && power == 0 {
            return Ok(Some(total));
        }
    }
    if is(&total, Predicate::positive) == Some(true) {
        return Ok(Some(Basic::oo()));
    }
    if is(&total, Predicate::negative) == Some(true) {
        return Ok(Some(Basic::negative_oo()));
    }
    if total.free_symbols().is_empty() {
        return Err(Stop::Undetermined);
    }
    let sign: Basic = crate::functions::elementary::complexes::sign(&without_positive_factors(&total)?)?;
    Ok(Some(mul(&[Basic::oo(), sign])?))
}

/// The largest of the exponents (`_largest`).
fn largest(values: &[Basic]) -> Step<Basic> {
    let mut largest: &Basic = &values[0];
    for value in &values[1..] {
        if sign_of(&expand(&sub(value, largest)?)?)? > 0 {
            largest = value;
        }
    }
    Ok(largest.clone())
}
