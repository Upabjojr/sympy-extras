//! The definite integrals of rational functions of exponentials with real
//! parameters, and the parameters at which an integrand is identically zero
//! (the part of `sympy_extras/integrals/definite.py` after `_cosine_cases`:
//! `_in_the_exponential`, `_exponential_cases`, `_parametric_exponential`
//! and their helpers, `_vanishing_values`, `_with_zero_integrand`).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use super::parameter_cases::{
    agrees, claimed_cases, known_real, parameter_cases, parameter_regions, quadrature, soft, to_rat,
    unevaluated_piecewise,
};
use super::{
    coefficients, exp, expand, fresh, gives_a_value, has_any_function, infinite, int, integer_of, is_false_b,
    is_true_b, is_unevaluated, log, mpf, mul_args, neg_oo, oo, parameters_of, point_value, rat, rational_function,
    rational_of, replace_where, sorted_symbols, true_b, verify_numerically, with, xr, OptCV, HYPERBOLIC,
};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_independent, as_numer_denom, coeff, is, polynomial_like, PolynomialKind};
use crate::core::logic::{and_, false_, not_, or_};
use crate::core::relational as rl;
use crate::error::PolyResult;
use crate::integrals::conditions::{ConditionalValue, Values};
use crate::integrals::expression::{ex, E};
use crate::integrals::parameterline::singular_polynomials;
use crate::numbers::{Int, Rat};
use crate::polys::polytools::{cancel, factor, factor_list};

type R = PolyResult<Basic>;

fn is_rational_number(e: &Basic) -> bool {
    e.is_number_node() && e.as_rational().is_some()
}

fn is_polynomial(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true)
}

/// `has(nan, zoo)`, and `oo` with `infinity`.
fn undefined(e: &Basic, infinity: bool) -> bool {
    e.preorder().iter().any(|n| match n.head() {
        Head::NaN | Head::ComplexInfinity => true,
        Head::Infinity => infinity,
        _ => false,
    })
}

/// The quarter of the time limit of the settings.
fn quarter_of_the_time() -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / 4.0)
}

/// A finite number at 20 digits, exactly.
fn number_of(e: &Basic) -> Option<Rat> {
    mpf(e).and_then(|p| point_value(&p).map(to_rat))
}

/// An integrand, its variable and the ends of the range.
pub(super) type Mapped = (Basic, Basic, Basic, Basic);

/// A rational function of `exp(c*x)`, its powers and `x` (a polynomial of
/// degree three at most in `x`), with an exponential in a denominator, as
/// `(g, u, lower, upper)` with `u = exp(c*x)` and `x = log(u)/c`, `lower <
/// upper` for `a < b`; `None` for another integrand, or ends which are not
/// rational or infinite (`_in_the_exponential`).
pub(super) fn in_the_exponential(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Mapped>> {
    if ![a, b].iter().all(|end| is_rational_number(end) || infinite(end))
        || !(has_any_function(f, &[Function::Exp]) || has_any_function(f, &HYPERBOLIC))
    {
        return Ok(None);
    }
    let hints = crate::core::rewriting::RewriteHints::default();
    let g: Basic = replace_where(
        f,
        &|n: &Basic| matches!(n.head(), Head::Function(h) if HYPERBOLIC.contains(h)) && n.has(x),
        &|n: &Basic| crate::core::rewriting::rewrite(n, &[], "exp", &hints),
    )?;
    let mut exponents: Vec<Basic> = Vec::new();
    if singular_polynomials(&g, x, Some(&mut exponents), false)?.is_some() {
        return Ok(None);
    }
    let mut slopes: Vec<(Basic, Basic)> = Vec::new();
    let (mut numerator, mut denominator): (i64, i64) = (0, 1);
    for node in g.atoms(Some(&|n: &Basic| n.is_function(Function::Exp) && n.has(x))) {
        let c: Basic = (ex(&node.args()[0]) / x).get()?;
        if !is_rational_number(&c) {
            return Ok(None);
        }
        let Some((p, q)) = rational_of(&c) else {
            return Ok(None);
        };
        numerator = super::gcd_i64(numerator, p).abs();
        denominator = denominator / super::gcd_i64(denominator, q).abs() * q;
        slopes.push((node, c));
    }
    if slopes.is_empty() {
        return Ok(None);
    }
    let generator: Basic = rat(numerator, denominator);
    let (u, ell) = (fresh("u", &[(Predicate::positive, true)]), fresh("l", &[]));
    let mut rule: Values = vec![(x.clone(), (ex(&ell) / &generator).get()?)];
    for (node, c) in &slopes {
        rule.push((node.clone(), ex(&u).pow(ex(c) / &generator).get()?));
    }
    let substituted = || -> R { cancel(&(ex(xr(&g, &rule)?) / (ex(&generator) * &u)).get()?, &[]) };
    let Some(h) = soft(substituted())? else {
        return Ok(None);
    };
    let (top, bottom) = as_numer_denom(&h)?;
    if h.has(x) || bottom.has(&ell) || !rational_function(&h, &[u.clone(), ell.clone()]) || !is_polynomial(&top, &ell) {
        return Ok(None);
    }
    let Some(powers) = coefficients(&top, &ell)?.filter(|powers| powers.len() <= 4) else {
        return Ok(None);
    };
    let mut total: E = ex(0);
    for (n, c) in (0i64..).zip(&powers) {
        if *c != Basic::zero() {
            let factored: Basic = factor(&cancel(&(ex(c) / &bottom).get()?, &[])?, &[], false, false)?;
            total = total + ex(log(&u)).pow(n) * &factored;
        }
    }
    let end_of = |end: &Basic| -> R {
        if *end == neg_oo() {
            Ok(Basic::zero())
        } else if *end == oo() {
            Ok(oo())
        } else {
            exp(&(ex(&generator) * end).get()?)
        }
    };
    Ok(Some((total.get()?, u, end_of(a)?, end_of(b)?)))
}

/// A rational function of exponentials of `x` with a real parameter in its
/// denominator, case by case on the line of the parameter after the change
/// of variable `u = exp(c*x)` ([`in_the_exponential`]): the poles of
/// `1/(a + exp(t))` enter the range `(0, 1)` at `a = -1` and leave it at `a = -E`
/// (the bug: the integral, `(log(a + 1) - log(a + E) + 1)/a` outside
/// `[-E, -1]`, came back unevaluated for every `a`) (`_exponential_cases`).
pub(super) fn exponential_cases(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    open_cells: &mut Vec<Basic>,
) -> OptCV {
    if parameters_of(f, x, a, b).is_empty() {
        return Ok(None);
    }
    let Some((g, u, lower, upper)) = in_the_exponential(f, x, a, b)? else {
        return parametric_exponential(f, x, a, b, assumptions, open_cells);
    };
    let (value, left): (Option<ConditionalValue>, Vec<Basic>) =
        if let Some(mut line) = parameter_cases(&g, &u, &lower, &upper, assumptions)? {
            let value: Option<ConditionalValue> = line.complete(&mut || Ok(None))?;
            (value, line.open_cells().to_vec())
        } else if let Some(mut regions) = parameter_regions(&g, &u, &lower, &upper, assumptions, false)? {
            let value: Option<ConditionalValue> = regions.complete(&mut || Ok(None))?;
            (value, regions.open_cells().to_vec())
        } else {
            return Ok(None);
        };
    let Some(value) = value else {
        return Ok(None);
    };
    if value.value.has(&u) || value.condition.has(&u) || is_unevaluated(&value.value) {
        return Ok(None);
    }
    open_cells.extend(left);
    Ok(Some(value))
}

/// `constant*exp(alpha*x)/(beta + gamma*exp(kappa*x))**n` with `ratio =
/// beta/gamma` and `m = alpha/kappa`.
struct Kernel {
    alpha: Basic,
    beta: Basic,
    gamma: Basic,
    kappa: Basic,
    n: i64,
    m: Basic,
    ratio: Basic,
}

impl Kernel {
    /// `-exp(kappa*end)`.
    fn pole_at(&self, end: &Basic) -> R {
        (-ex(exp(&(ex(&self.kappa) * end).get()?))).get()
    }

    /// `exp((alpha - k*kappa)*end)`.
    fn exponential(&self, k: i64, end: &Basic) -> R {
        exp(&((ex(&self.alpha) - ex(k) * &self.kappa) * end).get()?)
    }

    fn low_form(&self, end: &Basic) -> R {
        if infinite(end) {
            return Ok(Basic::zero());
        }
        let z: Basic = (ex(self.pole_at(end)) / &self.ratio).get()?;
        if self.n == 1 {
            let lerch: R = crate::functions::special::zeta_functions::lerchphi(&z, &Basic::one(), &self.m);
            return (ex(self.exponential(0, end)) / &self.beta * lerch).get();
        }
        let above: Basic = (ex(&self.m) + 1).get()?;
        let series: R = crate::functions::special::hyper::hyper(&[int(self.n), self.m.clone()], &[above], &z);
        (ex(self.exponential(0, end)) / (ex(&self.m) * ex(&self.beta).pow(self.n)) * series).get()
    }

    fn high_form(&self, end: &Basic) -> R {
        if infinite(end) {
            return Ok(Basic::zero());
        }
        let decay: Basic = exp(&(-ex(&self.kappa) * end).get()?)?;
        let z: Basic = (-ex(&self.ratio) * &decay).get()?;
        if self.n == 1 {
            let order: Basic = (ex(1) - &self.m).get()?;
            let lerch: R = crate::functions::special::zeta_functions::lerchphi(&z, &Basic::one(), &order);
            return (-ex(self.exponential(1, end)) / &self.gamma * lerch).get();
        }
        let gap: Basic = (ex(self.n) - &self.m).get()?;
        let above: Basic = (ex(&gap) + 1).get()?;
        let series: R = crate::functions::special::hyper::hyper(&[int(self.n), gap.clone()], &[above], &z);
        (-ex(self.exponential(self.n, end)) / (ex(&gap) * ex(&self.gamma).pow(self.n)) * series).get()
    }

    /// The primitive in `v = 1 - c/u` for `u = exp(sign*kappa*end)`, `over`
    /// in place of `gamma` and `power` of `m`.
    fn entire_form(&self, end: &Basic, over: &Basic, power: &Basic, sign: i64, c: &Basic) -> R {
        let n: i64 = self.n;
        let decay: Basic = exp(&(ex(-sign) * &self.kappa * end).get()?)?;
        let v: Basic = (ex(1) - ex(c) * &decay).get()?;
        let mut total: E = ex(0);
        let mut coefficient: Basic = Basic::one();
        for j in 0..n - 1 {
            total = total + ex(&coefficient) * ex(&v).pow(j - n + 1) / (j - n + 1);
            coefficient = (ex(&coefficient) * (ex(power) - n + 1 + j) / (j + 1)).get()?;
        }
        total = total + ex(&coefficient) * log(&v);
        let above: Basic = (ex(power) + 1).get()?;
        let series: R =
            crate::functions::special::hyper::hyper(&[Basic::one(), Basic::one(), above], &[int(2), int(n + 1)], &v);
        let tail: E = ex(&coefficient) * power / n * &v * series;
        (ex(c).pow(ex(power) - n) / ex(over).pow(n) * (total + tail)).get()
    }
}

/// `K*exp(alpha*x)/(beta + gamma*exp(kappa*x))**n` with a real parameter in
/// `alpha`, a rational `kappa`, a positive integer `n` and one of `beta` and
/// `gamma` a number, over a range with a finite end. With `u =
/// exp(kappa*x)` and `m = alpha/kappa` it is `K/kappa*u**(m - 1)/(beta +
/// gamma*u)**n`, whose primitives
///
/// - `u**m/(m*beta**n)*2F1(n, m; m + 1; -gamma*u/beta)`,
/// - `-u**(m - n)/((n - m)*gamma**n)*2F1(n, n - m; n - m + 1;
///   -beta/(gamma*u))`
///
/// (DLMF 15.6.1 with one integration; Lerch's transcendent `lerchphi(z, 1,
/// c)` is the hypergeometric function over `c` for `n = 1`) are analytic
/// where their arguments are below 1: with no pole in the range, the first
/// where `beta/gamma` is positive or the pole is above the range, the second
/// where the pole is below it. They vanish at `u = 0` for `m > 0` and at `u
/// = oo` for `m < n`, which are the conditions of convergence there. The
/// first is used for `m > 0` and the second for `m < n`, so that no lower
/// parameter is an integer below 1 (the bug: `exp(a*t)/(b + exp(t))` over
/// `(1, oo)` came back unevaluated for every `a` and `b`).
///
/// For `m >= n` and a pole `c = -beta/gamma` with `0 < c < u` the second
/// form has no value at the integers `m`. With `v = 1 - c/u` the integrand
/// is `c**(m - n)/gamma**n*(1 - v)**(n - 1 - m)/v**n`, and its primitive,
/// term by term in the binomial series with a `3F2(m + 1, 1, 1; n + 1, 2;
/// v)`, is entire in `m` (the bug: `exp(-a*t)/(a + exp(t))` over `(1, 2)`
/// came back unevaluated for `-E < a <= -1`). With `1/u` for `u` it is the
/// form for `m <= 0` and a pole above the range (`_parametric_exponential`).
pub(super) fn parametric_exponential(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    open_cells: &mut Vec<Basic>,
) -> OptCV {
    let (first, second) = (is_rational_number(a), is_rational_number(b));
    if !(first || infinite(a)) || !(second || infinite(b)) || !(first || second) {
        return Ok(None);
    }
    if *a == oo() || *b == neg_oo() {
        return Ok(None);
    }
    if let (true, Some(low), Some(high)) = (first && second, a.as_rational(), b.as_rational()) {
        if low >= high {
            return Ok(None);
        }
    }
    let mut constant: Basic = Basic::one();
    let mut alpha: Basic = Basic::zero();
    let mut found: Option<(Basic, i64)> = None;
    for node in mul_args(f) {
        if !node.has(x) {
            constant = (ex(&constant) * &node).get()?;
        } else if node.is_function(Function::Exp) {
            let argument: Basic = expand(&node.args()[0])?;
            let slope: Basic = coeff(&argument, x)?;
            let rest: Basic = expand(&(ex(&argument) - ex(&slope) * x).get()?)?;
            if slope.has(x) || rest.has(x) {
                return Ok(None);
            }
            alpha = (ex(&alpha) + &slope).get()?;
            constant = (ex(&constant) * exp(&rest)).get()?;
        } else {
            let order: Option<i64> = if node.is_pow() {
                integer_of(&node.args()[1]).filter(|n| *n < 0)
            } else {
                None
            };
            match order {
                Some(order) if found.is_none() => found = Some((node.args()[0].clone(), -order)),
                _ => return Ok(None),
            }
        }
    }
    let Some((base, n)) = found else {
        return Ok(None);
    };
    let (mut beta, moving) = as_independent(&expand(&base)?, x, true)?;
    let (mut gamma, exponential) = as_independent(&moving, x, false)?;
    if !exponential.is_function(Function::Exp) || gamma == Basic::zero() {
        return Ok(None);
    }
    let mut kappa: Basic = (ex(&exponential.args()[0]) / x).get()?;
    let mut free: BTreeSet<Basic> = f.free_symbols();
    free.remove(x);
    let parameters: Vec<Basic> = sorted_symbols(free);
    if !is_rational_number(&kappa) || alpha.free_symbols().is_empty() || !crate::settings::settings().numerical_checks {
        return Ok(None);
    }
    for p in &parameters {
        if !known_real(p, assumptions)? {
            return Ok(None);
        }
    }
    if !is_rational_number(&gamma) {
        if !is_rational_number(&beta) || beta == Basic::zero() {
            return Ok(None);
        }
        // (over exp(kappa*x)**n: the two coefficients change places)
        alpha = (ex(&alpha) - ex(n) * &kappa).get()?;
        kappa = (-ex(&kappa)).get()?;
        std::mem::swap(&mut beta, &mut gamma);
    }
    let kernel: Kernel = Kernel {
        m: expand(&(ex(&alpha) / &kappa).get()?)?,
        ratio: (ex(&beta) / &gamma).get()?,
        alpha,
        beta,
        gamma,
        kappa,
        n,
    };
    let (m, ratio, gamma) = (&kernel.m, &kernel.ratio, &kernel.gamma);
    // the ends of u, the lower one first
    let rising: bool = kernel.kappa.as_rational().is_some_and(|k| *k > Rat::ZERO);
    let (lower, upper) = if rising { (a, b) } else { (b, a) };
    let scale: Basic = (ex(&constant) / &kernel.kappa * if rising { 1 } else { -1 }).get()?;
    let (zero, power) = (Basic::zero(), int(n));
    let (at_zero, at_infinity) = (infinite(lower), infinite(upper));
    let below: Basic = if at_zero {
        true_b()
    } else {
        rl::gt(ratio, &kernel.pole_at(lower)?)?
    };
    let above: Basic = if at_infinity {
        false_()
    } else {
        rl::lt(ratio, &kernel.pole_at(upper)?)?
    };
    let mut candidates: Vec<(Basic, Basic)> = Vec::new();
    let mut left: Vec<Basic> = Vec::new();
    if !at_zero {
        let value: E = ex(&scale) * (ex(kernel.high_form(upper)) - kernel.high_form(lower));
        candidates.push((value.get()?, and_(&[below.clone(), rl::lt(m, &power)?])));
    }
    if !at_infinity {
        let value: E = ex(&scale) * (ex(kernel.low_form(upper)) - kernel.low_form(lower));
        let regular: Basic = or_(&[rl::gt(ratio, &zero)?, above.clone()]);
        candidates.push((value.get()?, and_(&[regular, rl::gt(m, &zero)?])));
        let no_pole: Basic = rl::eq(ratio, &zero)?;
        let over: Basic = (ex(gamma).pow(n) * (ex(m) - n)).get()?;
        let beyond: Basic = and_(&[no_pole.clone(), rl::gt(m, &power)?]);
        if at_zero {
            let value: E = ex(&scale) * kernel.exponential(n, upper) / &over;
            candidates.push((value.get()?, beyond));
        } else {
            let pole: Basic = (-ex(ratio)).get()?;
            let entire: E =
                ex(kernel.entire_form(upper, gamma, m, 1, &pole)) - kernel.entire_form(lower, gamma, m, 1, &pole);
            candidates.push((
                (ex(&scale) * entire).get()?,
                and_(&[below, rl::lt(ratio, &zero)?, rl::ge(m, &power)?]),
            ));
            let inverse: Basic = (ex(-1) / ratio).get()?;
            let gap: Basic = (ex(n) - m).get()?;
            let entire: E = ex(kernel.entire_form(lower, &kernel.beta, &gap, -1, &inverse))
                - kernel.entire_form(upper, &kernel.beta, &gap, -1, &inverse);
            candidates.push(((ex(&scale) * entire).get()?, and_(&[above, rl::le(m, &zero)?])));
            let growth: E = ex(kernel.exponential(n, upper)) - kernel.exponential(n, lower);
            candidates.push(((ex(&scale) * growth / &over).get()?, beyond));
            candidates.push((
                (ex(&constant) * (ex(b) - a) / ex(gamma).pow(n)).get()?,
                and_(&[no_pole, rl::eq(m, &power)?]),
            ));
        }
    }
    let mut thresholds: Vec<Basic> = Vec::new();
    for end in [lower, upper] {
        if is_rational_number(end) {
            thresholds.push(kernel.pole_at(end)?);
        }
    }
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (value, holds) in candidates {
        let Some(condition) = crate::integrals::conditions::decide(&holds, assumptions)? else {
            continue;
        };
        if undefined(&value, false) {
            continue;
        }
        let condition: Basic = tightest(&condition)?;
        if is_false_b(&condition) {
            continue;
        }
        let under: Vec<Basic> = with(assumptions, std::slice::from_ref(&condition));
        let points: Vec<Values> = threshold_samples(&parameters, &condition, &thresholds)?;
        let verdict: Option<bool> = crate::timeout::attempt_within(quarter_of_the_time(), || {
            if points.is_empty() {
                verify_numerically(&value, f, x, a, b, &under, 3, &[])
            } else {
                Ok(Some(holds_at_samples(&value, f, x, a, b, &points)?))
            }
        })?
        .flatten();
        if verdict != Some(true) {
            // (the integral converges there: named)
            left.push(condition);
            continue;
        }
        if is_true_b(&condition) {
            return Ok(Some(ConditionalValue::new(value, condition)));
        }
        pairs.push((value, condition));
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    open_cells.extend(left);
    Ok(Some(in_cases(pairs)))
}

/// The value with these cases, the one of a single case without them.
fn in_cases(mut pairs: Vec<(Basic, Basic)>) -> ConditionalValue {
    if pairs.len() == 1 {
        let (value, condition) = pairs.remove(0);
        return ConditionalValue::new(value, condition);
    }
    let conditions: Vec<Basic> = pairs.iter().map(|(_, condition)| condition.clone()).collect();
    ConditionalValue::new(unevaluated_piecewise(&pairs), or_(&conditions))
}

/// Rational values of one or two parameters at which the condition holds,
/// four at most, spread over a grid of small numbers and of numbers beside
/// and between the `thresholds` (the random samples fell in no narrow cell,
/// `-exp(-1) < b < 0` with `a <= -1`) (`_threshold_samples`).
fn threshold_samples(parameters: &[Basic], condition: &Basic, thresholds: &[Basic]) -> PolyResult<Vec<Values>> {
    if parameters.is_empty() || parameters.len() > 2 {
        return Ok(Vec::new());
    }
    let mut values: Vec<Basic> = [0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6]
        .iter()
        .map(|q| rat(*q, 2))
        .collect();
    let mut numbers: Vec<Rat> = thresholds.iter().filter_map(number_of).collect();
    if numbers.len() == 2 {
        numbers.push((&numbers[0] + &numbers[1]) / Rat::from(Int::from(2)));
    }
    for number in &numbers {
        for scale in [8i64, 16, 20] {
            let nearest: Int = (number * Rat::from(Int::from(scale))).round();
            let value: Basic = Basic::from_rational(Rat::from(nearest) / Rat::from(Int::from(16)));
            if !values.contains(&value) {
                values.push(value);
            }
        }
    }
    let mut points: Vec<Values> = vec![Vec::new()];
    for p in parameters {
        points = points
            .iter()
            .flat_map(|point| {
                values.iter().map(|value| {
                    let mut longer: Values = point.clone();
                    longer.push((p.clone(), value.clone()));
                    longer
                })
            })
            .collect();
    }
    let mut admitted: Vec<Values> = Vec::new();
    for at in points {
        if is_true_b(&xr(condition, &at)?) {
            admitted.push(at);
        }
    }
    if admitted.len() <= 4 {
        return Ok(admitted);
    }
    Ok((0..4).map(|i| admitted[i * (admitted.len() - 1) / 3].clone()).collect())
}

/// Whether `value` agrees with the quadrature at every one of the values of
/// the parameters (`_holds_at_samples`).
fn holds_at_samples(value: &Basic, f: &Basic, x: &Basic, a: &Basic, b: &Basic, points: &[Values]) -> PolyResult<bool> {
    for at in points {
        let Some(expected) = quadrature(&xr(f, at)?, x, a, b, &[], false)? else {
            return Ok(false);
        };
        if agrees(value, expected, at)? != Some(true) {
            return Ok(false);
        }
    }
    Ok(!points.is_empty())
}

/// A condition on one real parameter made of relations which are linear in
/// it, as the union of the intervals and points where it holds: `a <
/// -exp(2)` for `(-a > 0) & ((a > 0) | (a < -exp(2)))`; `None` for another
/// one (`_on_the_line`).
pub fn on_the_line(condition: &Basic) -> PolyResult<Option<Basic>> {
    let symbols: Vec<Basic> = sorted_symbols(condition.free_symbols());
    if symbols.len() != 1 || !matches!(condition.head(), Head::And | Head::Or) {
        return Ok(None);
    }
    let p: &Basic = &symbols[0];
    let close: Rat = Rat::ONE / Rat::from(Int::from(10u8).pow(9));
    let mut cuts: Vec<(Rat, Basic)> = Vec::new();
    for atom in condition.atoms(Some(&|n| matches!(n.head(), Head::Relational(_)))) {
        let difference: Basic = expand(&(ex(&atom.args()[0]) - &atom.args()[1]).get()?)?;
        let slope: Basic = coeff(&difference, p)?;
        let rest: Basic = expand(&(ex(&difference) - ex(&slope) * p).get()?)?;
        if !is_rational_number(&slope) || slope == Basic::zero() || rest.has(p) {
            return Ok(None);
        }
        let cut: Basic = (-ex(&rest) / &slope).get()?;
        let Some(number) = number_of(&cut) else {
            return Ok(None);
        };
        if cuts.iter().any(|(_, other)| *other == cut) {
            continue;
        }
        if cuts
            .iter()
            .any(|(other, _)| number < other + &close && number > other - &close)
        {
            return Ok(None);
        }
        cuts.push((number, cut));
    }
    if cuts.is_empty() {
        return Ok(None);
    }
    cuts.sort_by(|first, second| first.0.cmp(&second.0));
    let mut samples: Vec<Basic> = Vec::new();
    for i in 0..=cuts.len() {
        samples.push(if i == 0 {
            Basic::integer((&cuts[0].0 - Rat::ONE).floor())
        } else if i == cuts.len() {
            Basic::integer((&cuts[i - 1].0 + Rat::ONE).ceil())
        } else {
            Basic::from_rational((&cuts[i - 1].0 + &cuts[i].0) / Rat::from(Int::from(2)))
        });
        if let Some((_, cut)) = cuts.get(i) {
            samples.push(cut.clone());
        }
    }
    let mut holds: Vec<bool> = Vec::new();
    for sample in &samples {
        let verdict: Basic = xr(condition, &[(p.clone(), sample.clone())])?;
        if !is_true_b(&verdict) && !is_false_b(&verdict) {
            return Ok(None);
        }
        holds.push(is_true_b(&verdict));
    }
    let mut parts: Vec<Basic> = Vec::new();
    let mut i: usize = 0;
    while i < samples.len() {
        if !holds[i] {
            i += 1;
            continue;
        }
        let first: usize = i;
        while i + 1 < samples.len() && holds[i + 1] {
            i += 1;
        }
        if first == i && i % 2 == 1 {
            parts.push(rl::eq(p, &samples[i])?);
        } else {
            let mut bounds: Vec<Basic> = Vec::new();
            if first > 0 {
                bounds.push(if first % 2 == 1 {
                    rl::ge(p, &samples[first])?
                } else {
                    rl::gt(p, &samples[first - 1])?
                });
            }
            if i < samples.len() - 1 {
                bounds.push(if i % 2 == 1 {
                    rl::le(p, &samples[i])?
                } else {
                    rl::lt(p, &samples[i + 1])?
                });
            }
            parts.push(and_(&bounds));
        }
        i += 1;
    }
    Ok(Some(or_(&parts)))
}

/// A conjunction with one lower and one upper bound by a number for each
/// parameter: `a > -1` for `(a > -1) & (a > -E)` (`_tightest`).
pub fn tightest(condition: &Basic) -> R {
    if let Some(on_line) = on_the_line(condition)? {
        return Ok(on_line);
    }
    if !matches!(condition.head(), Head::And) {
        return Ok(condition.clone());
    }
    let mut kept: Vec<Basic> = Vec::new();
    // the parameter, whether the bound is a lower one, its number and its relation
    let mut bounds: Vec<(Basic, bool, Rat, Basic)> = Vec::new();
    for relation in condition.args() {
        let is_lower: Option<bool> = match relation.head() {
            Head::Relational(RelOp::Gt) => Some(true),
            Head::Relational(RelOp::Lt) => Some(false),
            _ => None,
        };
        let number: Option<Rat> = match is_lower {
            Some(_) if relation.args()[0].is_symbol() && super::is_number(&relation.args()[1]) => {
                number_of(&relation.args()[1])
            }
            _ => None,
        };
        let (Some(is_lower), Some(number)) = (is_lower, number) else {
            kept.push(relation.clone());
            continue;
        };
        let p: &Basic = &relation.args()[0];
        match bounds.iter_mut().find(|bound| bound.0 == *p && bound.1 == is_lower) {
            Some(bound) => {
                if (is_lower && number > bound.2) || (!is_lower && number < bound.2) {
                    bound.2 = number;
                    bound.3 = relation.clone();
                }
            }
            None => bounds.push((p.clone(), is_lower, number, relation.clone())),
        }
    }
    kept.extend(bounds.into_iter().map(|bound| bound.3));
    Ok(and_(&kept))
}

/// The base of a positive rational power (`integer`: of a positive integer
/// one), `node` itself otherwise.
fn base_of(node: &Basic, integer: bool) -> &Basic {
    let positive: bool = node.is_pow()
        && node.args()[1]
            .as_rational()
            .is_some_and(|q| *q > Rat::ZERO && (!integer || q.is_int()));
    if positive {
        &node.args()[0]
    } else {
        node
    }
}

/// The values `v` of a parameter `p` at which a factor of `f` without `x`
/// is zero and the rest, in which `p` occurs too, is defined for every value
/// of the other parameters, so that `f` is 0 for almost every `x`: `(b, 0)`
/// for `b/((x**2 - a**2)*(x**2 - b))`. (A parameter which is a factor and
/// nothing else gives no value: the integral is its multiple.)
/// (`_vanishing_values`)
pub fn vanishing_values(f: &Basic, x: &Basic) -> PolyResult<Values> {
    let split = || -> PolyResult<(Basic, Basic)> {
        let free: Vec<Basic> = f.free_symbols().into_iter().collect();
        if !rational_function(f, std::slice::from_ref(x)) || !rational_function(f, &free) {
            let factored: Basic = crate::core::exprtools::factor_terms(f, false, false, false, true)?;
            return as_independent(&factored, x, false);
        }
        let (numerator, denominator) = as_numer_denom(&cancel(f, &[])?)?;
        let mut content: E = ex(1);
        let mut rest: E = ex(1) / &denominator;
        for (part, m) in factor_list(&numerator, &[])?.1 {
            if part.has(x) {
                rest = rest * ex(&part).pow(&m);
            } else {
                content = content * &part;
            }
        }
        Ok((content.get()?, rest.get()?))
    };
    let Some((content, rest)) = soft(split())? else {
        return Ok(Vec::new());
    };
    let mut found: Values = Vec::new();
    for node in mul_args(&content) {
        let base: &Basic = base_of(&node, false);
        for p in sorted_symbols(base.free_symbols()) {
            if !rest.has(&p) || !is_polynomial(base, &p) {
                continue;
            }
            let Some(linear) = coefficients(base, &p)? else {
                continue;
            };
            if linear.len() != 2 || !linear[1].free_symbols().is_empty() {
                continue;
            }
            let v: Basic = (-ex(&linear[0]) / &linear[1]).get()?;
            let point: (Basic, Basic) = (p, v);
            let at: Basic = xr(&rest, std::slice::from_ref(&point))?;
            if undefined(&at, true) || found.contains(&point) {
                continue;
            }
            // (a denominator which is not zero for any value of the other parameters)
            let mut defined: bool = true;
            for inner in at.preorder() {
                let base: &Basic =
                    if (inner.is_pow() && base_of(&inner, true) == &inner) || inner.is_function(Function::Log) {
                        &inner.args()[0]
                    } else {
                        continue;
                    };
                if !base.free_symbols().is_empty() && !never_identically_zero(base, x)? {
                    defined = false;
                    break;
                }
            }
            if defined {
                found.push(point);
            }
        }
    }
    Ok(found)
}

/// Whether a polynomial in `x`, or each factor of a product of them, has a
/// coefficient which is a number other than 0 (`_never_identically_zero`).
fn never_identically_zero(u: &Basic, x: &Basic) -> PolyResult<bool> {
    for part in mul_args(u) {
        let Some(found) = coefficients(base_of(&part, true), x)? else {
            return Ok(false);
        };
        if !found.iter().any(|c| super::is_number(c) && *c != Basic::zero()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The value found with the case 0 where a factor of the integrand in the
/// real parameters vanishes and the integrand is identically 0
/// ([`vanishing_values`]), first, when the cases found do not cover it (the
/// bug: `b/((t**2 - a**2)*(t**2 - b))` over `(0, oo)`, which diverges for
/// almost all parameters, came back unevaluated, with nothing on `b = 0`)
/// (`_with_zero_integrand`).
pub(super) fn with_zero_integrand(
    found: Option<ConditionalValue>,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> OptCV {
    let parameters: Vec<Basic> = parameters_of(f, x, a, b);
    if parameters.is_empty()
        || found.as_ref().is_some_and(|value| is_true_b(&value.condition))
        || has_any_function(f, &[Function::DiracDelta])
    {
        return Ok(found);
    }
    let mut values: Values = vanishing_values(f, x)?;
    values.retain(|(p, _)| is(p, Predicate::integer) != Some(true));
    if values.is_empty() {
        return Ok(found);
    }
    for p in &parameters {
        if !known_real(p, assumptions)? {
            return Ok(found);
        }
    }
    let mut points: Vec<Basic> = Vec::new();
    for (p, v) in values {
        let point: Basic = rl::eq(&p, &v)?;
        if is_false_b(&point) {
            continue;
        }
        let verdict: Option<bool> =
            crate::timeout::attempt_within(Some(2.0), || crate::assumptions::ask::ask(&point, assumptions, None))?
                .flatten();
        if verdict == Some(false) {
            continue;
        }
        if let Some(value) = &found {
            // (covered when the conditions hold for every value of the other parameters)
            let conditions: Vec<Basic> = claimed_cases(Some(value))
                .into_iter()
                .filter(|(value, _)| gives_a_value(value))
                .map(|(_, condition)| condition)
                .collect();
            let covering: Basic = xr(&or_(&conditions), &[(p, v)])?;
            if is_true_b(&covering) {
                continue;
            }
            if !is_false_b(&covering) {
                use crate::assumptions::sat::{satisfiable, Sat};
                let elsewhere = crate::timeout::attempt_within(Some(2.0), || satisfiable(&not_(&covering), &[], None))?;
                if matches!(elsewhere, Some(Sat::Unsatisfiable)) {
                    continue;
                }
            }
        }
        points.push(point);
    }
    if points.is_empty() {
        return Ok(found);
    }
    let condition: Basic = or_(&points);
    let mut cases: Vec<(Basic, Basic)> = vec![(Basic::zero(), condition)];
    cases.extend(claimed_cases(found.as_ref()));
    Ok(Some(in_cases(cases)))
}

/// [`in_the_exponential`] for the bindings: the integrand and the ends, with
/// the symbol `u` given for its dummy.
pub fn exponential_form(f: &Basic, x: &Basic, a: &Basic, b: &Basic, u: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some((g, v, lower, upper)) = in_the_exponential(f, x, a, b)? else {
        return Ok(None);
    };
    let rule: HashMap<Basic, Basic> = HashMap::from([(v, u.clone())]);
    Ok(Some(vec![g.xreplace(&rule), lower, upper]))
}
