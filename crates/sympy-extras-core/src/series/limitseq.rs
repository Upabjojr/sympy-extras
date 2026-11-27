//! Port of `sympy_extras/series/limitseq.py` (SymPy's `limit_seq`): the
//! limit of a sequence at infinity by the Stolz–Cesàro theorem
//! (`difference_delta`, `dominant`), separately on the odd and the even
//! indices for an oscillating term.

#![allow(clippy::mutable_key_type)]

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Rat;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn has_accum_bounds(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::AccumBounds))
}
fn has_sum(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Sum))
}
fn xreplace(e: &Basic, old: &Basic, new: &Basic) -> R {
    let rule: std::collections::HashMap<Basic, Basic> = [(old.clone(), new.clone())].into_iter().collect();
    crate::core::function::xreplace_evaluated(e, &rule)
}

/// The forward difference `expr(n + step) - expr(n)` with the products,
/// powers and sums simplified (`difference_delta`).
pub fn difference_delta(expr: &Basic, n: &Basic, step: &Basic) -> R {
    if !crate::core::assumptions::is_number(step) || is(step, Predicate::finite) == Some(false) {
        return Err(PolyError::Value("Step should be a finite number.".to_string()));
    }
    if let Some(found) = difference_delta_rule(expr, n, step)? {
        if found != Basic::zero() {
            return Ok(found);
        }
    }
    s2(&subs(expr, n, &a2(n, step)?)?, expr)
}

fn difference_delta_rule(e: &Basic, n: &Basic, h: &Basic) -> OptR {
    if e.is_add() {
        let parts: Vec<Basic> = e
            .args()
            .iter()
            .map(|a| difference_delta(a, n, h))
            .collect::<PolyResult<_>>()?;
        return Ok(Some(crate::core::add::add(&parts)?));
    }
    if e.is_mul() {
        let first: &Basic = &e.args()[0];
        let rest: Basic = crate::core::mul::mul(&e.args()[1..])?;
        let shifted: Basic = subs(first, n, &a2(n, h)?)?;
        let left: Basic = m2(&shifted, &difference_delta(&rest, n, h)?)?;
        let right: Basic = m2(&difference_delta(first, n, h)?, &rest)?;
        return Ok(Some(a2(&left, &right)?));
    }
    if e.is_pow() {
        let (b, x) = (&e.args()[0], &e.args()[1]);
        if x.has(n) && !b.has(n) {
            let shifted: Basic = subs(x, n, &a2(n, h)?)?;
            let ratio: Basic = s2(&pw(b, &s2(&shifted, x)?)?, &Basic::one())?;
            return Ok(Some(m2(&ratio, e)?));
        }
        return Ok(None);
    }
    if matches!(e.head(), Head::Sum) {
        use crate::concrete::expr_with_limits::{limits, sum_};
        let lims = limits(e);
        let (k, lower, upper) = lims[lims.len() - 1].clone();
        // SymPy takes the new terms of the last limit only, with the
        // summand at n: wrong when the summand or the lower limit depends
        // on n too (sympy/sympy#31275, V213)
        if k == *n || lower.has(n) {
            return Ok(None);
        }
        let new_upper: Basic = subs(&upper, n, &a2(n, h)?)?;
        let tuple = |l: &(Basic, Basic, Basic)| Basic::new(Head::Tuple, vec![l.0.clone(), l.1.clone(), l.2.clone()]);
        let f: Basic = if lims.len() == 1 {
            e.args()[0].clone()
        } else {
            sum_(
                &e.args()[0],
                &lims[..lims.len() - 1].iter().map(tuple).collect::<Vec<_>>(),
            )?
        };
        let last: Basic = Basic::new(Head::Tuple, vec![k.clone(), a2(&upper, &Basic::one())?, new_upper]);
        let shifted: Basic = subs(&f, n, &a2(n, h)?)?;
        let new_terms: Basic = crate::core::function::doit(&sum_(&shifted, &[last])?)?;
        if !f.has(n) {
            return Ok(Some(new_terms));
        }
        let inner: Basic = difference_delta(&f, n, h)?;
        let whole: Basic = Basic::new(Head::Tuple, vec![k, lower, upper]);
        let rest: Basic = crate::core::function::doit(&sum_(&inner, &[whole])?)?;
        return Ok(Some(a2(&new_terms, &rest)?));
    }
    Ok(None)
}

/// The dominant term of a sum of terms, `None` when two are comparable
/// (`dominant`).
pub fn dominant(expr: &Basic, n: &Basic) -> OptR {
    dominant_at(expr, n, 0)
}

/// How deep [`dominant`] and the limit of a sequence may call each other
/// (`_MAX_DEPTH`).
const MAX_DEPTH: usize = 3;

fn dominant_at(expr: &Basic, n: &Basic, depth: usize) -> OptR {
    let mut hints = crate::core::function::Hints::DEFAULT;
    hints.func = true;
    let expanded: Basic = crate::core::function::expand_with(expr, true, hints)?;
    let terms: Vec<Basic> = crate::core::expr::terms_of(&expanded);
    let mut term0: Basic = terms[terms.len() - 1].clone();
    let mut comparable: Vec<Basic> = vec![term0.clone()];
    for t in &terms[..terms.len() - 1] {
        let r: Basic = d2(&term0, t)?;
        let mut e: Basic = crate::simplify::gammasimp::gammasimp_generic(&r)?;
        if e == r {
            e = crate::polys::polytools::factor(&r, &[], false, true)?;
        }
        let Some(lim) = limit_seq_of(&e, Some(n), 5, depth + 1)? else {
            return Ok(None);
        };
        if is(&lim, Predicate::zero) == Some(true) {
            term0 = t.clone();
            comparable = vec![term0.clone()];
        } else if !matches!(lim.head(), Head::Infinity | Head::NegativeInfinity) {
            comparable.push(t.clone());
        }
    }
    if comparable.len() > 1 {
        return Ok(None);
    }
    Ok(Some(term0))
}

fn limit_inf(expr: &Basic, n: &Basic) -> OptR {
    match crate::core::limits::limit(expr, n, &Basic::oo(), "+") {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Pole(_)) => Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `expr` with every factor `Sum(f(k), (k, a, n))` replaced by an
/// asymptotically equivalent `c*f(n)`, `None` when a sum is not a factor
/// (or a power of one with a constant exponent) or has no such equivalent
/// (`_asymptotic_factors`). When `f(n + 1)/f(n)` tends to `r` with
/// `|r| > 1`, the quotient of the sum and its last term tends to
/// `r/(r - 1)` (to 1 for an infinite `r`): the theorem of Stolz and Cesaro
/// for a sum of geometric growth.
fn asymptotic_factors(expr: &Basic, n: &Basic) -> OptR {
    if !has_sum(expr) {
        return Ok(Some(expr.clone()));
    }
    if expr.is_mul() {
        let mut factors: Vec<Basic> = Vec::new();
        for a in expr.args() {
            let Some(factor) = asymptotic_factors(a, n)? else {
                return Ok(None);
            };
            factors.push(factor);
        }
        return Ok(Some(crate::core::mul::mul(&factors)?));
    }
    if expr.is_pow() {
        let (b, x) = (&expr.args()[0], &expr.args()[1]);
        if x.has(n) || has_sum(x) {
            return Ok(None);
        }
        return Ok(match asymptotic_factors(b, n)? {
            None => None,
            Some(base) => Some(pw(&base, x)?),
        });
    }
    if matches!(expr.head(), Head::Sum) {
        let lims = crate::concrete::expr_with_limits::limits(expr);
        if lims.len() != 1 {
            return Ok(None);
        }
        let (k, lower, upper) = lims[0].clone();
        let f: &Basic = &expr.args()[0];
        if upper != *n || lower.has(n) || f.has(n) || has_sum(f) {
            return Ok(None);
        }
        let last: Basic = subs(f, &k, n)?;
        let next: Basic = subs(f, &k, &a2(n, &Basic::one())?)?;
        let Some(ratio) = limit_inf(&crate::simplify::gammasimp::gammasimp_generic(&d2(&next, &last)?)?, n)? else {
            return Ok(None);
        };
        if matches!(ratio.head(), Head::Infinity | Head::NegativeInfinity) {
            return Ok(Some(last));
        }
        let size: Basic = crate::functions::elementary::complexes::abs_(&ratio)?;
        if !crate::core::assumptions::is_number(&ratio)
            || is(&s2(&size, &Basic::one())?, Predicate::positive) != Some(true)
        {
            return Ok(None);
        }
        let c: Basic = d2(&ratio, &s2(&ratio, &Basic::one())?)?;
        return Ok(Some(m2(&c, &last)?));
    }
    Ok(None)
}

/// Whether `e` is built from `n` and constants by sums, products, powers with
/// a constant exponent or a constant positive base, exponentials and
/// logarithms (`_is_exp_log`): such functions form a Hardy field (every one,
/// and its difference `e(n + 1) - e(n)`, has a constant sign from some point
/// on).
pub(crate) fn is_exp_log(e: &Basic, n: &Basic, parameters: bool) -> PolyResult<bool> {
    if !e.has(n) {
        return Ok((parameters || e.free_symbols().is_empty()) && is(e, Predicate::real) == Some(true));
    }
    if e == n {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        for a in e.args() {
            if !is_exp_log(a, n, parameters)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let (b, x) = (&e.args()[0], &e.args()[1]);
        if !x.has(n) {
            if !(is(x, Predicate::real) == Some(true)
                && (parameters || x.free_symbols().is_empty())
                && is_exp_log(b, n, parameters)?)
            {
                return Ok(false);
            }
            return Ok(x.is_integer_value() || tends_to_positive(b, n)?);
        }
        return Ok(!b.has(n)
            && is(b, Predicate::positive) == Some(true)
            && (parameters || b.free_symbols().is_empty())
            && is_exp_log(x, n, parameters)?);
    }
    if e.is_function(Function::Exp) {
        return is_exp_log(&e.args()[0], n, parameters);
    }
    if e.is_function(Function::Log) {
        // a real logarithm: log(-n) is not one
        return Ok(is_exp_log(&e.args()[0], n, parameters)? && tends_to_positive(&e.args()[0], n)?);
    }
    Ok(false)
}

/// Whether the limit of `e` is a positive number or `oo`: a function of a
/// Hardy field is then positive from some point on (`_tends_to_positive`).
fn tends_to_positive(e: &Basic, n: &Basic) -> PolyResult<bool> {
    let Some(found) = limit_inf(e, n)? else {
        return Ok(false);
    };
    Ok(matches!(found.head(), Head::Infinity) || (!found.has(n) && is(&found, Predicate::positive) == Some(true)))
}

/// The closed form of `Sum(f, (k, lower, upper))` (integer limits, `lower
/// <= upper + 1`) for a polynomial `f` in sines and cosines of `alpha*k +
/// beta` with real numbers `alpha`, by Lagrange's identities after the
/// products are written as sums (`TR8`); `None` when `f` is not of this
/// form (`_trigonometric_sum`).
fn trigonometric_sum(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic) -> OptR {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let count: Basic = a2(&s2(upper, lower)?, &Basic::one())?;
    let mut total: Vec<Basic> = Vec::new();
    let written: Basic = crate::core::function::expand_default(&crate::simplify::fu::tr8(f, true)?)?;
    for term in crate::core::expr::terms_of(&written) {
        let (coefficient, wave) = crate::core::expr::as_independent(&term, k, false)?;
        if wave == Basic::one() {
            total.push(m2(&coefficient, &count)?);
            continue;
        }
        let is_sin: bool = wave.is_function(Function::Sin);
        if !is_sin && !wave.is_function(Function::Cos) {
            return Ok(None);
        }
        let argument: Basic = wave.args()[0].clone();
        let alpha: Basic = crate::core::function::diff(&argument, &[(k.clone(), 1)])?;
        let beta: Basic = subs(&argument, k, &Basic::zero())?;
        if !alpha.free_symbols().is_empty() || is(&alpha, Predicate::real) != Some(true) || beta.has(k) {
            return Ok(None);
        }
        if crate::core::function::expand_default(&s2(&s2(&argument, &m2(&alpha, k)?)?, &beta)?)? != Basic::zero() {
            return Ok(None);
        }
        let half: Basic = sin(&d2(&alpha, &Basic::int(2))?)?;
        if is(&half, Predicate::zero) != Some(false) {
            return Ok(None);
        }
        let middle: Basic = a2(&d2(&m2(&alpha, &a2(lower, upper)?)?, &Basic::int(2))?, &beta)?;
        let phase: Basic = if is_sin { sin(&middle)? } else { cos(&middle)? };
        let amplitude: Basic = sin(&d2(&m2(&alpha, &count)?, &Basic::int(2))?)?;
        total.push(d2(&crate::core::mul::mul(&[coefficient, amplitude, phase])?, &half)?);
    }
    Ok(Some(crate::core::add::add(&total)?))
}

/// `expr` with the sums of [`trigonometric_sum`] in closed form
/// (`_with_trigonometric_sums`).
fn with_trigonometric_sums(expr: &Basic) -> R {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in expr.atoms(Some(&|e: &Basic| matches!(e.head(), Head::Sum))) {
        let lims = crate::concrete::expr_with_limits::limits(&node);
        let f: &Basic = &node.args()[0];
        let trigonometric: bool = f
            .preorder()
            .iter()
            .any(|e| e.is_function(Function::Sin) || e.is_function(Function::Cos));
        if lims.len() != 1 || !trigonometric {
            continue;
        }
        let (k, lower, upper) = lims[0].clone();
        if is(&lower, Predicate::integer) != Some(true)
            || is(&upper, Predicate::integer) != Some(true)
            || lower.has(&k)
            || upper.has(&k)
        {
            continue;
        }
        if is(&a2(&s2(&upper, &lower)?, &Basic::one())?, Predicate::nonnegative) != Some(true) {
            continue;
        }
        if let Some(closed) = trigonometric_sum(f, &k, &lower, &upper)? {
            rules.insert(node.clone(), closed);
        }
    }
    if rules.is_empty() {
        return Ok(expr.clone());
    }
    crate::core::function::xreplace_evaluated(expr, &rules)
}

/// For `Sum(f(k), (k, a, u(n)))` of positive terms with `u` growing by a
/// positive integer at each step: whether it is known to be unbounded;
/// `None` for another sum (`_positive_sum`).
fn positive_sum(node: &Basic, n: &Basic) -> PolyResult<Option<bool>> {
    if !matches!(node.head(), Head::Sum) {
        return Ok(None);
    }
    let lims = crate::concrete::expr_with_limits::limits(node);
    if lims.len() != 1 {
        return Ok(None);
    }
    let (k, lower, upper) = lims[0].clone();
    let f: &Basic = &node.args()[0];
    if k == *n || lower.has(n) || f.has(n) || has_sum(f) || is(&lower, Predicate::integer) != Some(true) {
        return Ok(None);
    }
    let step: Basic = crate::core::function::expand_default(&s2(&subs(&upper, n, &a2(n, &Basic::one())?)?, &upper)?)?;
    if !step.is_integer_value() || is(&step, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let j: Basic =
        crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    if is(&subs(f, &k, &a2(&lower, &j)?)?, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let budget: Option<f64> = crate::settings::settings().timeout;
    let verdict = crate::timeout::attempt_within(budget, || {
        crate::concrete::convergence::is_convergent(f, &k, &[], &lower)
    })?
    .flatten();
    Ok(Some(verdict == Some(false)))
}

/// Whether `den` is known to be strictly monotone from some point on and
/// unbounded, what the theorem of Stolz and Cesaro asks of the denominator
/// (`_monotone_unbounded`).
fn monotone_unbounded(den: &Basic, n: &Basic) -> PolyResult<bool> {
    let mut plain: Vec<Basic> = Vec::new();
    let mut unbounded: bool = false;
    for factor in crate::core::expr::factors_of(den) {
        if !has_sum(&factor) {
            plain.push(factor);
            continue;
        }
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        if !exponent.is_integer_value() || is(&exponent, Predicate::positive) != Some(true) {
            return Ok(false);
        }
        let Some(verdict) = positive_sum(&base, n)? else {
            return Ok(false);
        };
        unbounded = unbounded || verdict;
    }
    let rest: Basic = crate::core::mul::mul(&plain)?;
    if !rest.has(n) {
        return Ok(unbounded
            && rest.free_symbols().is_empty()
            && is(&rest, Predicate::real) == Some(true)
            && is(&rest, Predicate::zero) == Some(false));
    }
    if !is_exp_log(&rest, n, false)? {
        return Ok(false);
    }
    Ok(limit_inf(&rest, n)?.is_some_and(|l| matches!(l.head(), Head::Infinity | Head::NegativeInfinity)))
}

/// The limit of `g(n)*Sum(f(k), (k, a, n))**p` (`p` a rational number;
/// positive terms `f` unless `p` is 1 or -1) by the theorem of Stolz and
/// Cesaro on the sum against `b(n) = g(n)**(-1/p)` (`_stolz_cesaro`): when
/// `b`, a function of exponentials and logarithms, tends to an infinity and
/// `f(n + 1)/(b(n + 1) - b(n))` has the limit `L`, the expression is `L**p`.
/// `None` when this does not apply.
fn stolz_cesaro(expr: &Basic, n: &Basic) -> OptR {
    let mut sums: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    let mut power: Rat = Rat::from(1);
    for factor in crate::core::expr::factors_of(expr) {
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        let exponent_rational: Option<Rat> = exponent.as_rational().cloned();
        if matches!(base.head(), Head::Sum) && exponent_rational.as_ref().is_some_and(|r| *r != Rat::from(0)) {
            sums.push(base);
            power = exponent_rational.expect("checked");
        } else if has_sum(&factor) {
            return Ok(None);
        } else {
            others.push(factor);
        }
    }
    if sums.len() != 1 {
        return Ok(None);
    }
    let total: &Basic = &sums[0];
    let lims = crate::concrete::expr_with_limits::limits(total);
    if lims.len() != 1 {
        return Ok(None);
    }
    let (k, lower, upper) = lims[0].clone();
    let f: &Basic = &total.args()[0];
    if upper != *n || lower.has(n) || f.has(n) || has_sum(f) {
        return Ok(None);
    }
    // the sum against b: g*Sum**p is (Sum/b)**p with b = g**(-1/p)
    let rest: Basic = crate::core::mul::mul(&others)?;
    let one: Rat = Rat::from(1);
    let plain: bool = power == one || power == -one.clone();
    let inverse: Rat = -(one.clone() / power.clone());
    let b: Basic = pw(&rest, &Basic::from_rational(inverse))?;
    // with real parameters in the constants (Sum(k**a, (k, 1, n))/n**(a +
    // 1) for a symbol a > -1)
    if !is_exp_log(&b, n, true)? {
        return Ok(None);
    }
    let Some(at_infinity) = limit_inf(&b, n)? else {
        return Ok(None);
    };
    let positive_infinity: bool = matches!(at_infinity.head(), Head::Infinity);
    if !(positive_infinity || matches!(at_infinity.head(), Head::NegativeInfinity)) {
        return Ok(None);
    }
    if !plain
        && !(positive_infinity
            && is(f, Predicate::positive) == Some(true)
            && is(&lower, Predicate::integer) == Some(true))
    {
        // another power is that of a positive quotient
        return Ok(None);
    }
    let next: Basic = subs(&b, n, &a2(n, &Basic::one())?)?;
    let quotient: Basic = d2(&subs(f, &k, &a2(n, &Basic::one())?)?, &s2(&next, &b)?)?;
    let Some(found) = limit_inf(&quotient, n)? else {
        return Ok(None);
    };
    if matches!(found.head(), Head::Limit) || found.has(n) || has_accum_bounds(&found) {
        // bounds of the quotient are no limit
        return Ok(None);
    }
    if power == one {
        return Ok(Some(found));
    }
    let infinite: bool = matches!(found.head(), Head::Infinity | Head::NegativeInfinity);
    let power_basic: Basic = Basic::from_rational(power.clone());
    if infinite {
        if power < Rat::from(0) {
            return Ok(Some(Basic::zero()));
        }
        if plain {
            return Ok(Some(found));
        }
        return Ok(if matches!(found.head(), Head::NegativeInfinity) {
            None
        } else {
            Some(found)
        });
    }
    if crate::core::assumptions::is_number(&found)
        && is(&found, Predicate::finite) == Some(true)
        && (is(&found, Predicate::positive) == Some(true) || (plain && is(&found, Predicate::zero) == Some(false)))
    {
        return Ok(Some(pw(&found, &power_basic)?));
    }
    if !plain && is(&found, Predicate::zero) == Some(true) {
        // a positive quotient which tends to 0
        return Ok(Some(if power > Rat::from(0) {
            Basic::zero()
        } else {
            Basic::oo()
        }));
    }
    Ok(None)
}

fn limit_seq_trials(expr: &Basic, n: &Basic, trials: usize, depth: usize) -> OptR {
    let mut expr: Basic = expr.clone();
    if has_sum(&expr) {
        // not SymPy's: the sums which are factors by their last terms
        if let Some(equivalent) = asymptotic_factors(&expr, n)? {
            if !has_sum(&equivalent) {
                if let Some(result) = limit_inf(&crate::simplify::gammasimp::gammasimp_generic(&equivalent)?, n)? {
                    return Ok(Some(result));
                }
            }
        }
        // and the sums with a closed form
        let closed: Basic = crate::core::function::doit(&with_trigonometric_sums(&expr)?)?;
        if !has_sum(&closed) {
            if let Some(result) = limit_inf(&closed, n)? {
                return Ok(Some(result));
            }
        }
        // and a sum which is the only one, a factor, against the rest
        if let Some(result) = stolz_cesaro(&expr, n)? {
            return Ok(Some(result));
        }
    }
    // the quotient of the differences is the limit when the denominator is
    // strictly monotone and unbounded and the quotient has a limit (Stolz
    // and Cesaro): bounds of the quotient are not taken
    let mut differenced: bool = false;
    for _ in 0..trials {
        crate::timeout::check()?;
        if !has_sum(&expr) {
            if let Some(result) = limit_inf(&expr, n)? {
                return Ok(if differenced && has_accum_bounds(&result) {
                    None
                } else {
                    Some(result)
                });
            }
        }
        let (num, den) = crate::core::expr::as_numer_denom(&expr)?;
        if !den.has(n) || !num.has(n) {
            return limit_inf(&crate::core::function::doit(&expr)?, n);
        }
        if has_sum(&expr) {
            if !monotone_unbounded(&den, n)? {
                return Ok(None);
            }
            differenced = true;
        }
        let one: Basic = Basic::one();
        let num: Basic = difference_delta(&crate::core::function::expand_default(&num)?, n, &one)?;
        let den: Basic = difference_delta(&crate::core::function::expand_default(&den)?, n, &one)?;
        expr = crate::simplify::gammasimp::gammasimp_generic(&d2(&num, &den)?)?;
        if !has_sum(&expr) {
            if let Some(result) = limit_inf(&expr, n)? {
                return Ok(if differenced && has_accum_bounds(&result) {
                    None
                } else {
                    Some(result)
                });
            }
        }
        let (num, den) = crate::core::expr::as_numer_denom(&expr)?;
        let Some(dominant_num) = dominant_at(&num, n, depth)? else {
            return Ok(None);
        };
        let Some(dominant_den) = dominant_at(&den, n, depth)? else {
            return Ok(None);
        };
        expr = crate::simplify::gammasimp::gammasimp_generic(&d2(&dominant_num, &dominant_den)?)?;
    }
    Ok(None)
}

fn fibonacci_as_golden_ratio(e: &Basic) -> R {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.preorder() {
        if matches!(node.head(), Head::Function(Function::Fibonacci)) && node.args().len() == 1 {
            let k: &Basic = &node.args()[0];
            let phi: Basic = Basic::atom(Head::GoldenRatio);
            let first: Basic = pw(&phi, k)?;
            let second: Basic = d2(&Basic::one(), &pw(&crate::core::mul::neg(&phi)?, k)?)?;
            let value: Basic = d2(&s2(&first, &second)?, &s2(&m2(&Basic::int(2), &phi)?, &Basic::one())?)?;
            rules.insert(node.clone(), value);
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// The limit of the sequence `expr` at `n -> oo`, `None` when it is not
/// found (`limit_seq`).
pub fn limit_seq(expr: &Basic, n: Option<&Basic>, trials: usize) -> OptR {
    limit_seq_of(expr, n, trials, 0)
}

/// [`limit_seq`] at a depth of the mutual recursion with [`dominant`]
/// (`_limit_seq_of`): the comparison of two terms with sums is the limit of
/// a quotient with the same sums, whose differences have them again
/// (SymPy's functions call each other without end on
/// `Sum(a)/(Sum(b)*Sum(c))`, sympy/sympy#31275 V214). Beyond `MAX_DEPTH`
/// the limit is not found.
fn limit_seq_of(expr: &Basic, n: Option<&Basic>, trials: usize, depth: usize) -> OptR {
    if depth > MAX_DEPTH {
        return Ok(None);
    }
    let free: Vec<Basic> = expr
        .free_symbols()
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_)))
        .collect();
    let n: Basic = match n {
        None => {
            if free.len() == 1 {
                free[0].clone()
            } else if free.is_empty() {
                return Ok(Some(expr.clone()));
            } else {
                return Err(PolyError::Value(
                    "Expression has more than one variable. Please specify a variable.".to_string(),
                ));
            }
        }
        Some(n) => {
            if !expr.free_symbols().contains(n) {
                return Ok(Some(expr.clone()));
            }
            n.clone()
        }
    };
    let e: Basic = fibonacci_as_golden_ratio(expr)?;
    let e: Basic = crate::core::rewriting::rewrite(
        &e,
        &[Function::Factorial, Function::Subfactorial],
        "gamma",
        &crate::core::rewriting::RewriteHints::default(),
    )?;
    let dummy = |p: Predicate| crate::core::symbol::Dummy::new("n", &[(p, true), (Predicate::positive, true)]).0;
    let n_: Basic = dummy(Predicate::integer);
    let n1: Basic = dummy(Predicate::odd);
    let n2: Basic = dummy(Predicate::even);
    let oscillating: bool = e
        .preorder()
        .iter()
        .any(|p| p.is_pow() && is(&p.args()[0], Predicate::negative) == Some(true) && p.args()[1].has(&n))
        || e.preorder()
            .iter()
            .any(|p| matches!(p.head(), Head::Function(Function::Cos | Function::Sin)));
    let first: Option<Basic> = if oscillating {
        let first = limit_seq_trials(&xreplace(&e, &n, &n1)?, &n1, trials, depth)?;
        if let Some(f) = &first {
            let second = limit_seq_trials(&xreplace(&e, &n, &n2)?, &n2, trials, depth)?;
            if second.as_ref() != Some(f) {
                if let Some(s) = &second {
                    if crate::core::expr::is_comparable(f) && crate::core::expr::is_comparable(s) {
                        let lo: Basic = crate::functions::elementary::miscellaneous::min_(&[f.clone(), s.clone()])?;
                        let hi: Basic = crate::functions::elementary::miscellaneous::max_(&[f.clone(), s.clone()])?;
                        return Ok(Some(crate::core::accumbounds::accum_bounds(&lo, &hi)?));
                    }
                }
                return Ok(None);
            }
        }
        first
    } else {
        limit_seq_trials(&xreplace(&e, &n, &n_)?, &n_, trials, depth)?
    };
    if first.is_some() {
        return Ok(first);
    }
    if e.is_add() {
        let mut found: Vec<Basic> = Vec::new();
        for term in e.args() {
            let Some(result) = limit_seq_of(term, Some(&n), trials, depth)? else {
                return Ok(None);
            };
            found.push(result);
        }
        return Ok(Some(crate::core::add::add(&found)?));
    }
    if !has_sum(&e) {
        let absolute: Basic = crate::functions::elementary::complexes::abs_(&xreplace(&e, &n, &n_)?)?;
        if let Some(lim) = limit_seq_trials(&absolute, &n_, trials, depth)? {
            if is(&lim, Predicate::zero) == Some(true) {
                return Ok(Some(Basic::zero()));
            }
        }
    }
    Ok(None)
}
