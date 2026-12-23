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

// PORTED FROM SYMPY: none (original, through sympy_extras/series/stirling.py)

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, rat, Int, Rat};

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
    crate::core::function::expand_default(e)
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

/// The expansion of the product `e` with `n` coefficients; `None` when `e`
/// is not a product of powers (with exponents free of `x`) of gamma
/// functions of `a*x + b`, `a` a positive number, of which there is one at
/// least, and of factors without gamma functions (`stirling_expansion`).
pub fn stirling_expansion(e: &Basic, x: &Basic, n: usize) -> PolyResult<Option<StirlingExpansion>> {
    if n < 1 || !has_gamma_functions(e) {
        return Ok(None);
    }
    let e: Basic = crate::core::rewriting::rewrite(e, &[], "gamma", &crate::core::rewriting::RewriteHints::default())?;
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
            if !a.free_symbols().is_empty() || is(&a, Predicate::positive) != Some(true) {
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
            // (z - 1/2)*log(1 + b/(a*x)) - b, and Bernoulli's terms, with z = a/t + b
            let mut series: Basic = sub(
                &mul(&[
                    add(&[div(&a, &t)?, shifted.clone()])?,
                    log(&add(&[Basic::one(), div(&mul(&[b.clone(), t.clone()])?, &a)?])?)?,
                ])?,
                &b,
            )?;
            for k in 1..(n / 2 + 2) {
                let number: Rat = crate::functions::special::zeta_functions::bernoulli_number(2 * k);
                let coefficient: Basic = div(&Basic::from_rational(number), &int((2 * k * (2 * k - 1)) as i64))?;
                let power: Basic = int(2 * k as i64 - 1);
                series = add(&[
                    series,
                    mul(&[
                        coefficient,
                        pow(&t, &power)?,
                        pow(
                            &add(&[a.clone(), mul(&[b.clone(), t.clone()])?])?,
                            &crate::core::mul::neg(&power)?,
                        )?,
                    ])?,
                ])?;
            }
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
    if !found {
        return Ok(None);
    }
    let mut coefficients: Vec<Basic> = vec![Basic::one()];
    if n > 1 {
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
    Ok(Some(StirlingExpansion {
        alpha: expand(&alpha)?,
        beta: expand(&beta)?,
        gamma: expand(&gamma)?,
        constant: mul(&constants)?,
        rest: mul(&rest)?,
        coefficients,
    }))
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
    if found.rest != Basic::one()
        || !found.constant.free_symbols().is_empty()
        || is(&found.gamma, Predicate::real) != Some(true)
    {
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
        return Ok(None);
    }
    Ok(None)
}

/// `(c, r)` when `e = c*x**r` with `c` free of `x` (`_power_term`).
fn power_term(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Rat)>> {
    let (constant, power) = crate::core::expr::as_independent(e, x, false)?;
    if power == Basic::one() {
        return Ok(Some((constant, Rat::ZERO)));
    }
    let (base, exponent) = crate::core::expr::as_base_exp(&power)?;
    Ok(match exponent.as_rational() {
        Some(r) if base == *x => Some((constant, r.clone())),
        _ => None,
    })
}

/// The coefficient of a power of `x` in a sum, added to the known ones.
fn add_coefficient(coefficients: &mut Vec<(Rat, Vec<Basic>)>, exponent: Rat, value: Basic) {
    match coefficients.iter_mut().find(|(r, _)| *r == exponent) {
        Some((_, values)) => values.push(value),
        None => coefficients.push((exponent, vec![value])),
    }
}

/// The limit at `x = +oo` of a sum of products with gamma functions and of
/// powers of `x` from their expansions down to `x**0`, of the terms with the
/// largest factor `x**(alpha*x)*exp(beta*x)`; `None` when it is not found.
/// Gruntz's algorithm took 7 s for `gamma(x + 1/2)/gamma(x) - sqrt(x)`
/// (`stirling_sum_limit`).
pub fn stirling_sum_limit(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let expanded: Basic = crate::core::function::expand_method(e)?;
    if !expanded.is_add() || !has_gamma_functions(&expanded) {
        return Ok(None);
    }
    for node in expanded.preorder() {
        if matches!(node.head(), Head::Function(f) if GAMMA_FUNCTIONS.contains(f))
            && !crate::core::assumptions::is_number(&subs(&node, x, &Basic::zero())?)
        {
            return Ok(None); // (with parameters: the generic algorithms)
        }
    }
    // the powers, and the products with gamma functions with their expansions and exponents
    let mut powers: Vec<(Basic, Rat)> = Vec::new();
    let mut products: Vec<(Basic, StirlingExpansion, Rat)> = Vec::new();
    for term in expanded.args() {
        if let Some(power) = power_term(term, x)? {
            powers.push(power);
            continue;
        }
        let Some(first) = stirling_expansion(term, x, 1)? else {
            return Ok(None);
        };
        let Some(exponent) = first.gamma.as_rational().cloned() else {
            return Ok(None);
        };
        if first.rest != Basic::one()
            || !crate::core::assumptions::is_number(&first.alpha)
            || !crate::core::assumptions::is_number(&first.beta)
        {
            return Ok(None);
        }
        products.push((term.clone(), first, exponent));
    }
    if products.is_empty() {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let (mut alpha, mut beta): (Basic, Basic) = (zero.clone(), zero.clone());
    let mut largest: bool = powers.is_empty();
    for (_, first, _) in &products {
        for difference in [sub(&first.alpha, &alpha)?, sub(&first.beta, &beta)?] {
            if difference == zero {
                continue;
            }
            let positive: bool = is(&difference, Predicate::positive) == Some(true);
            if !positive && is(&difference, Predicate::negative) != Some(true) {
                return Ok(None);
            }
            if positive || largest {
                alpha = first.alpha.clone();
                beta = first.beta.clone();
            }
            break;
        }
        largest = false;
    }
    let negative = |e: &Basic| is(e, Predicate::negative) == Some(true);
    if negative(&alpha) || (alpha == zero && negative(&beta)) {
        return Ok(Some(zero));
    }
    let plain: bool = alpha == zero && beta == zero;
    let leading: Vec<&(Basic, StirlingExpansion, Rat)> = products
        .iter()
        .filter(|(_, first, _)| first.alpha == alpha && first.beta == beta)
        .collect();
    let Some(top) = leading.iter().map(|(_, _, exponent)| exponent.clone()).max() else {
        return Ok(None);
    };
    if plain && top >= rat(12, 1) {
        return Ok(None);
    }
    let count: i64 = if plain {
        i64::try_from(&crate::numbers::rat_floor(&top)).map_or(1, |f| (f + 1).max(1))
    } else {
        4
    };
    let mut coefficients: Vec<(Rat, Vec<Basic>)> = Vec::new();
    if plain {
        for (constant, exponent) in powers {
            add_coefficient(&mut coefficients, exponent, constant);
        }
    }
    for (term, _, exponent) in leading {
        let Some(found) = stirling_expansion(term, x, count as usize)? else {
            return Ok(None);
        };
        for (m, coefficient) in found.coefficients.iter().enumerate() {
            add_coefficient(
                &mut coefficients,
                exponent - &rat(m as i64, 1),
                mul(&[found.constant.clone(), coefficient.clone()])?,
            );
        }
    }
    // the terms below are not all known
    let known: Rat = top - rat(count, 1);
    coefficients.sort_by(|a, b| b.0.cmp(&a.0));
    for (exponent, values) in coefficients {
        if exponent <= known || (plain && exponent < Rat::ZERO) {
            break;
        }
        let total: Basic = crate::core::function::expand_method(&add(&values)?)?;
        if total == zero || crate::core::limits::hidden_zero(&total)? {
            continue;
        }
        if plain && exponent == Rat::ZERO {
            return Ok(Some(total));
        }
        return Ok(if is(&total, Predicate::positive) == Some(true) {
            Some(Basic::oo())
        } else if negative(&total) {
            Some(Basic::negative_oo())
        } else {
            None
        });
    }
    if plain {
        return Ok(Some(zero));
    }
    let simplified: Basic = crate::simplify::gammasimp::gammasimp(&expanded)?;
    Ok(if crate::core::function::expand_method(&simplified)? == zero {
        Some(zero)
    } else {
        None
    })
}
