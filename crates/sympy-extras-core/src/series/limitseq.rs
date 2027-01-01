//! Port of `sympy_extras/series/limitseq.py` (SymPy's `limit_seq`): the
//! limit of a sequence at infinity by the Stolz–Cesàro theorem
//! (`difference_delta`, `dominant`), separately on the odd and the even
//! indices for an oscillating term. Not SymPy's: the oscillating terms with a
//! simple form on the classes of `n` modulo a period, the density of the other
//! oscillations ([`crate::series::sequenceclasses`]), the combinatorial
//! numbers ([`crate::series::sequencenumbers`]), n-th roots by the quotients
//! of consecutive terms (Cauchy), and the sums over ranges which move with
//! `n` (Riemann sums, poles inside the range).

#![allow(clippy::mutable_key_type)]

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, SeriesClass};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{rat, Rat};
use crate::series::sequences::{RecursiveSeq, Seq};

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
        // not SymPy's: a limit which stays is not found (it would leave with
        // the dummy index of the caller)
        Ok(v) if has_limit(&v) => Ok(None),
        // not SymPy's: the bounds of a function of a real variable are those of the sequence only when its
        // oscillations are dense at the integers (sin(pi*sqrt(n**2 + 1)) tends to 0, and AccumBounds(-1, 1) was
        // returned; n*sin(2*pi*E*n!) tends to 2*pi)
        Ok(v) if has_accum_bounds(&v) && !crate::series::sequenceclasses::dense_oscillations(expr, n)? => Ok(None),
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
        // not SymPy's: a function of frac(alpha*k + beta) has the mean of the function over [0, 1) (Weyl), and the
        // sum is that mean times the number of terms, when the mean is not 0
        if let Some(mean) = mean_of_fractional_parts(f, &k)? {
            if is(&mean, Predicate::zero) != Some(false) {
                return Ok(None);
            }
            return Ok(Some(m2(&mean, &a2(&s2(n, &lower)?, &Basic::one())?)?));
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

/// `constant + sum(coefficients[s]*s)` for the sums `s` (`_Affine`).
struct Affine {
    constant: Basic,
    coefficients: Vec<(Basic, Basic)>,
}

/// The value of a sum in a list of pairs.
fn value_of<'a>(values: &'a [(Basic, Basic)], node: &Basic) -> PolyResult<&'a Basic> {
    values
        .iter()
        .find(|(known, _)| known == node)
        .map(|(_, value)| value)
        .ok_or_else(|| PolyError::Arithmetic(format!("no expansion of {}", node)))
}

impl Affine {
    /// The value with these values of the sums (`main`).
    fn main(&self, values: &[(Basic, Basic)]) -> R {
        let mut terms: Vec<Basic> = vec![self.constant.clone()];
        for (node, c) in &self.coefficients {
            terms.push(m2(c, value_of(values, node)?)?);
        }
        crate::core::add::add(&terms)
    }

    /// The coefficients times the bounds of the remainders which are not 0.
    fn errors(&self, bounds: &[(Basic, Basic)]) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        for (node, c) in &self.coefficients {
            let bound: &Basic = value_of(bounds, node)?;
            if *bound != Basic::zero() {
                found.push(m2(c, bound)?);
            }
        }
        Ok(found)
    }
}

/// `e` as an affine function of the `nodes` (each term of the expanded `e` with
/// at most one of them, as a factor), `None` when it is not (`_affine_in`).
fn affine_in(e: &Basic, nodes: &[Basic]) -> PolyResult<Option<Affine>> {
    let mut constant: Vec<Basic> = Vec::new();
    let mut coefficients: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for term in crate::core::expr::terms_of(&crate::core::function::expand_default(e)?) {
        let mut found: Option<Basic> = None;
        let mut rest: Vec<Basic> = Vec::new();
        for factor in crate::core::expr::factors_of(&term) {
            if found.is_none() && nodes.contains(&factor) {
                found = Some(factor);
            } else if nodes.iter().any(|node| factor.has(node)) {
                return Ok(None);
            } else {
                rest.push(factor);
            }
        }
        let Some(node) = found else {
            constant.push(term);
            continue;
        };
        let coefficient: Basic = crate::core::mul::mul(&rest)?;
        match coefficients.iter_mut().find(|(known, _)| *known == node) {
            Some(entry) => entry.1.push(coefficient),
            None => coefficients.push((node, vec![coefficient])),
        }
    }
    Ok(Some(Affine {
        constant: crate::core::add::add(&constant)?,
        coefficients: coefficients
            .into_iter()
            .map(|(node, terms)| Ok((node, crate::core::add::add(&terms)?)))
            .collect::<PolyResult<_>>()?,
    }))
}

/// Whether every expression tends to 0 after division by `scale`
/// (`_tends_to_zero`).
fn all_negligible(errors: &[Basic], scale: &Basic, n: &Basic) -> PolyResult<bool> {
    for r in errors {
        if !limit_inf(&d2(r, scale)?, n)?.is_some_and(|found| is(&found, Predicate::zero) == Some(true)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the free symbols of `e` are `n` alone.
fn depends_on_only(e: &Basic, n: &Basic) -> bool {
    let free = e.free_symbols();
    free.len() == 1 && free.contains(n)
}

/// The outcome of an attempt of [`limit_by_euler_maclaurin`].
enum Step {
    /// the limit
    Found(Basic),
    /// the remainders are not proved negligible (higher orders may do)
    Next,
    /// the limit depends on the symbols of the constants
    Constant,
    Stop,
}

/// The limit of a quotient of affine functions of sums `Sum(f(k), (k, a,
/// u(n)))` (`f` free of `n`, `u` tending to infinity) by the expansions of the
/// sums with their constants
/// ([`crate::series::eulermaclaurin::sum_expansion`]): `Sum(log(k), (k, 1, n)) -
/// n*log(n) + n - log(n)/2` tends to `log(2*pi)/2`. With `S = T + R`, `|R| <=
/// K*b` (`T` the expansion, `b` the order of its remainder) and `E = U/V`, the
/// limit of the expansions `U_T/V_T` is that of `E` when the coefficients of the
/// sums times `b` are `o(V_T)` (`o(U_T)` and `o(V_T)` for an infinite limit);
/// else the expansions are taken to higher orders. `None` when a sum is not of
/// this form or the limit is not found (`_limit_by_euler_maclaurin`).
fn limit_by_euler_maclaurin(expr: &Basic, n: &Basic) -> OptR {
    let mut nodes: Vec<Basic> = Vec::new();
    for node in sum_atoms(expr) {
        if !node.has(n) {
            continue;
        }
        let lims = crate::concrete::expr_with_limits::limits(&node);
        let [(_, lower, upper)] = lims.as_slice() else {
            return Ok(None);
        };
        let function: &Basic = &node.args()[0];
        if function.has(n)
            || lower.has(n)
            || !crate::core::expr::is_integer_class(lower)
            || has_sum(function)
            || !limit_inf(upper, n)?.is_some_and(|l| matches!(l.head(), Head::Infinity))
            || !depends_on_only(upper, n)
        {
            return Ok(None);
        }
        nodes.push(node);
    }
    if nodes.is_empty() {
        return Ok(None);
    }
    // first with symbols for the constants (whose sums take time): a limit free of them does not need them. The
    // sum of a convergent series up to oo is the constant of the expansion of its partial sums: the same symbol
    const ORDERS: [i64; 3] = [1, 3, 6];
    let mut first: i64 = 1;
    for order in ORDERS {
        first = order;
        match euler_maclaurin_attempt(expr, n, &nodes, order, true)? {
            Step::Found(found) => return Ok(Some(found)),
            Step::Stop => return Ok(None),
            Step::Constant => break,
            Step::Next => {}
        }
    }
    // the infinite sums in their closed forms, as in the constants of the expansions (which then cancel)
    let mut constants: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in sum_atoms(expr) {
        if node.has(n) {
            continue;
        }
        let lims = crate::concrete::expr_with_limits::limits(&node);
        if let [(k, lower, upper)] = lims.as_slice() {
            if matches!(upper.head(), Head::Infinity) {
                let closed: Basic = crate::series::eulermaclaurin::infinite_sum(&node.args()[0], k, lower)?;
                if !has_sum(&closed) {
                    constants.insert(node.clone(), closed);
                }
            }
        }
    }
    let expr: Basic = if constants.is_empty() {
        expr.clone()
    } else {
        crate::core::function::xreplace_evaluated(expr, &constants)?
    };
    for order in ORDERS.into_iter().filter(|order| *order >= first) {
        match euler_maclaurin_attempt(&expr, n, &nodes, order, false)? {
            Step::Found(found) => return Ok(Some(found)),
            Step::Stop => return Ok(None),
            Step::Constant | Step::Next => {}
        }
    }
    Ok(None)
}

/// One attempt of [`limit_by_euler_maclaurin`] with the expansions to `order`
/// (with symbols for their constants when `symbolic`)
/// (`_euler_maclaurin_attempt`).
fn euler_maclaurin_attempt(expr: &Basic, n: &Basic, nodes: &[Basic], order: i64, symbolic: bool) -> PolyResult<Step> {
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    let mut bounds: Vec<(Basic, Basic)> = Vec::new();
    // the unevaluated sums of the constants converge (the summands less their divergent parts)
    let mut convergent: Vec<Basic> = Vec::new();
    let mut placeholders: Vec<Basic> = Vec::new();
    let mut whole: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in nodes {
        let lims = crate::concrete::expr_with_limits::limits(node);
        let (k, lower, upper) = &lims[0];
        let function: &Basic = &node.args()[0];
        let placeholder: Option<Basic> =
            symbolic.then(|| crate::core::symbol::Dummy::new("C", &[(Predicate::real, true)]).0);
        let Some(expansion) =
            crate::series::eulermaclaurin::sum_expansion(function, k, lower, upper, order, placeholder.as_ref())?
        else {
            return Ok(Step::Stop);
        };
        if let Some(placeholder) = placeholder {
            if expansion.convergent {
                let limits = [(k.clone(), lower.clone(), Basic::oo())];
                let series: Basic = crate::concrete::expr_with_limits::node(Head::Sum, function, &limits)?;
                whole.insert(series, placeholder.clone());
            }
            placeholders.push(placeholder);
        }
        values.push((node.clone(), expansion.truncated()?));
        convergent.extend(sum_atoms(&expansion.constant));
        let bound: Basic = if expansion.exact {
            Basic::zero()
        } else {
            expansion.bound()?
        };
        bounds.push((node.clone(), bound));
    }
    let expr: Basic = if whole.is_empty() {
        expr.clone()
    } else {
        crate::core::function::xreplace_evaluated(expr, &whole)?
    };
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&expr)?;
    let (Some(top), Some(bottom)) = (affine_in(&numerator, nodes)?, affine_in(&denominator, nodes)?) else {
        return Ok(Step::Stop);
    };
    let (u_t, v_t): (Basic, Basic) = (top.main(&values)?, bottom.main(&values)?);
    let result: Option<Basic> = limit_inf(&d2(&u_t, &v_t)?, n)?;
    if symbolic
        && !result
            .as_ref()
            .is_some_and(|found| !placeholders.iter().any(|c| found.has(c)))
    {
        return Ok(Step::Constant);
    }
    let Some(result) = result.filter(|found| !has_accum_bounds(found) && !found.has(n)) else {
        return Ok(Step::Stop);
    };
    let (errors, errors_below) = (top.errors(&bounds)?, bottom.errors(&bounds)?);
    let above: &Basic = if matches!(result.head(), Head::Infinity | Head::NegativeInfinity) {
        &u_t
    } else if is_finite_number(&result, &convergent) {
        &v_t
    } else {
        return Ok(Step::Stop);
    };
    if all_negligible(&errors, above, n)? && all_negligible(&errors_below, &v_t, n)? {
        return Ok(Step::Found(result));
    }
    Ok(Step::Next)
}

/// Whether `e` is a finite number: known to be, or a constant without infinities
/// whose unevaluated sums and products are among the `convergent` ones (a
/// derivative of `zeta` at a point, a `Subs`, is not known finite to the core,
/// nor a number) (`_is_finite_number`).
fn is_finite_number(e: &Basic, convergent: &[Basic]) -> bool {
    if is(e, Predicate::finite) == Some(true) {
        return true;
    }
    if !e.free_symbols().is_empty() || has_infinities(e) || has_accum_bounds(e) {
        return false;
    }
    sums_and_products(e).iter().all(|node| convergent.contains(node))
}

/// The sums and the products in an expression (`e.atoms(Sum, Product)`).
fn sums_and_products(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|node: &Basic| matches!(node.head(), Head::Sum | Head::Product)))
}

/// The limit of a product of powers (constant exponents) of products
/// `Product(f(k), (k, a, u(n)))` of positive factors and of other factors, by
/// the expansions of the products
/// ([`crate::series::eulermaclaurin::product_expansion`]): each is `P = F*(1 +
/// e)` with `e` tending to 0, so that the limit is that of the expression with
/// `F`. `None` when it is not of this form (`_limit_by_product_expansions`).
fn limit_by_product_expansions(expr: &Basic, n: &Basic) -> OptR {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    // the unevaluated sums and products of the constants converge
    let mut convergent: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(expr) {
        let (base, exponent): (Basic, Basic) = if factor.is_pow() {
            (factor.args()[0].clone(), factor.args()[1].clone())
        } else {
            (factor, Basic::one())
        };
        if !has_product(&base) {
            continue;
        }
        if !is_product(&base) || exponent.has(n) || !exponent.free_symbols().is_empty() {
            return Ok(None);
        }
        let lims = crate::concrete::expr_with_limits::limits(&base);
        let [(k, lower, upper)] = lims.as_slice() else {
            return Ok(None);
        };
        let function: &Basic = &base.args()[0];
        if function.has(n)
            || !crate::core::expr::is_integer_class(lower)
            || !depends_on_only(upper, n)
            || !limit_inf(upper, n)?.is_some_and(|l| matches!(l.head(), Head::Infinity))
        {
            return Ok(None);
        }
        let point: Basic = crate::core::symbol::Dummy::new("N", &[(Predicate::positive, true)]).0;
        let Some(expansion) = crate::series::eulermaclaurin::product_expansion(function, k, lower, &point, 1)? else {
            return Ok(None);
        };
        let equivalent: Basic = subs(&expansion.prefactor()?, &point, upper)?;
        rules.insert(base.clone(), equivalent);
        convergent.extend(sums_and_products(&expansion.constant));
    }
    if rules.is_empty() {
        return Ok(None);
    }
    let replaced: Basic = crate::core::function::xreplace_evaluated(expr, &rules)?;
    if has_product(&replaced) {
        return Ok(None);
    }
    Ok(limit_inf(&replaced, n)?.filter(|found| {
        !has_accum_bounds(found)
            && !found.has(n)
            && (is_finite_number(found, &convergent) || matches!(found.head(), Head::Infinity | Head::NegativeInfinity))
    }))
}

/// The mean over the integers `k` of `f = F(frac(alpha*k + beta))`, `F` a
/// polynomial, `alpha` and `beta` real: with an irrational `alpha` (a symbol
/// counts as irrational) the values of the fractional part are equidistributed
/// in `[0, 1)` (Weyl) and the mean is the integral of `F` over `[0, 1]`; with
/// `alpha = p/q` the mean of the `q` values of a period. `None` for another
/// summand (`_mean_of_fractional_parts`).
fn mean_of_fractional_parts(f: &Basic, k: &Basic) -> OptR {
    let nodes: Vec<Basic> = f.atoms(Some(&|node: &Basic| node.is_function(Function::Frac)));
    if nodes.len() != 1 {
        return Ok(None);
    }
    let argument: &Basic = &nodes[0].args()[0];
    let alpha: Basic = crate::core::function::derivative(argument, k)?;
    let beta: Basic = subs(argument, k, &Basic::zero())?;
    if alpha.has(k)
        || beta.has(k)
        || is(&alpha, Predicate::extended_real) != Some(true)
        || is(&beta, Predicate::extended_real) != Some(true)
        || is(&alpha, Predicate::zero) != Some(false)
        || expanded(&s2(&s2(argument, &m2(&alpha, k)?)?, &beta)?)? != Basic::zero()
    {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::real, true)]).0;
    let polynomial: Basic = xreplace(f, &nodes[0], &t)?;
    if polynomial.has(k) || !is_of_kind(&polynomial, &t, crate::core::expr::PolynomialKind::Polynomial) {
        return Ok(None);
    }
    if let Some(slope) = alpha.as_rational() {
        let q: crate::numbers::Int = crate::numbers::denom(slope);
        let mut values: Vec<Basic> = Vec::new();
        let mut j: crate::numbers::Int = crate::numbers::Int::ZERO;
        while j < q {
            crate::timeout::check()?;
            let at: Basic = a2(&m2(&alpha, &Basic::integer(j.clone()))?, &beta)?;
            values.push(subs(
                &polynomial,
                &t,
                &crate::functions::elementary::integers::frac(&at)?,
            )?);
            j += crate::numbers::Int::ONE;
        }
        return Ok(Some(d2(&crate::core::add::add(&values)?, &Basic::integer(q))?));
    }
    if is(&alpha, Predicate::rational) == Some(true) {
        return Ok(None);
    }
    let coefficients: Vec<Basic> =
        crate::polys::polytools::Poly::new(&polynomial, std::slice::from_ref(&t))?.all_coeffs()?;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().rev().enumerate() {
        terms.push(d2(c, &Basic::int(i as i64 + 1))?);
    }
    Ok(Some(crate::core::add::add(&terms)?))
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
    let written: Basic = crate::core::function::expand_method(&crate::simplify::fu::tr8(f, true)?)?;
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
        if crate::core::function::expand_method(&s2(&s2(&argument, &m2(&alpha, k)?)?, &beta)?)? != Basic::zero() {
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
    let step: Basic = crate::core::function::expand_method(&s2(&subs(&upper, n, &a2(n, &Basic::one())?)?, &upper)?)?;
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

fn has_limit(e: &Basic) -> bool {
    e.preorder().iter().any(|p| matches!(p.head(), Head::Limit))
}

fn expanded(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}

fn budget() -> Option<f64> {
    crate::settings::settings().timeout
}

fn convergent(f: &Basic, k: &Basic, lower: &Basic) -> PolyResult<Option<bool>> {
    Ok(crate::timeout::attempt_within(budget(), || {
        crate::concrete::convergence::is_convergent(f, k, &[], lower)
    })?
    .flatten())
}

/// The sums of an expression by their convergence (`_Sums`): `expr` with
/// every convergent `Sum(f(k), (k, a, u(n)))` (`u` tending to infinity)
/// replaced by a dummy constant, `values` the infinite sums of the dummies
/// (their closed forms when there are), `undecided` whether a sum is left
/// whose convergence is not known.
struct Sums {
    expr: Basic,
    values: Vec<(Basic, Basic)>,
    undecided: bool,
}

/// A sum over a range which moves with `n` as `factor` (a function of `n`)
/// times a sequence with the finite limit `value` (`_MovingSum`).
struct MovingSum {
    factor: Basic,
    value: Basic,
    /// the sequence is `value` itself, not only its limit
    exact: bool,
}

fn sum_atoms(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for p in e.preorder() {
        if matches!(p.head(), Head::Sum) && !found.contains(&p) {
            found.push(p);
        }
    }
    found
}

/// `_split_sums`.
fn split_sums(expr: &Basic, n: &Basic) -> PolyResult<Sums> {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    let mut undecided: bool = false;
    let mut nodes: Vec<Basic> = sum_atoms(expr);
    nodes.sort_by_cached_key(|node| node.to_string());
    for node in nodes {
        if !node.has(n) {
            continue;
        }
        let lims = crate::concrete::expr_with_limits::limits(&node);
        if lims.len() != 1 {
            undecided = true;
            continue;
        }
        let (k, lower, upper) = lims[0].clone();
        let f: Basic = node.args()[0].clone();
        if (lower.has(n) || f.has(n)) && !has_sum(&f) {
            // not SymPy's: a sum over a range which moves with n
            let Some(moving) = moving_sum(&f, &k, &lower, &upper, n)? else {
                undecided = true;
                continue;
            };
            let mut pieces: Vec<Basic> = Vec::new();
            for piece in moving {
                if piece.exact {
                    // (the logarithm of a sum with a pole: it cancels a log(n) outside)
                    pieces.push(m2(&piece.factor, &piece.value)?);
                    continue;
                }
                let limit_value: Basic = crate::core::symbol::Dummy::new("s", &[]).0;
                pieces.push(m2(&piece.factor, &limit_value)?);
                values.push((limit_value, piece.value));
            }
            rules.insert(node.clone(), crate::core::add::add(&pieces)?);
            continue;
        }
        if lower.has(n) || f.has(n) || has_sum(&f) || !upper.has(n) || is(&lower, Predicate::integer) != Some(true) {
            undecided = true;
            continue;
        }
        if !limit_inf(&upper, n)?.is_some_and(|l| matches!(l.head(), Head::Infinity)) {
            undecided = true;
            continue;
        }
        // a trigonometric series with a closed form (a Fourier series of a Bernoulli polynomial): its
        // convergence is not decided below with a symbol in the frequency, and it has no other closed form
        if let Some(series) = crate::concrete::fouriersums::fourier_series_sum(&f, &k, &lower)? {
            if !has_infinities(&series) {
                let constant: Basic = crate::core::symbol::Dummy::new("s", &[]).0;
                rules.insert(node.clone(), constant.clone());
                values.push((constant, series));
                continue;
            }
        }
        let verdict: Option<bool> = convergent(&f, &k, &lower)?;
        match verdict {
            None => {
                undecided = true;
                continue;
            }
            Some(false) => {
                // a divergent sum of a rational function with a closed form in the polygamma functions:
                // Sum(1/(k + 1/3), (k, 1, n)) - log(n) (the summation has none)
                if let Some(closed_form) = polygamma_sum(&f, &k, &lower, &upper, n)? {
                    rules.insert(node.clone(), closed_form);
                }
                continue;
            }
            Some(true) => {}
        }
        // the terms from the lower limit on: a sum of positive terms is positive
        let j: Basic =
            crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
        let shifted: Basic = subs(&f, &k, &a2(&lower, &j)?)?;
        let constant: Basic = if is(&shifted, Predicate::positive) == Some(true) {
            crate::core::symbol::Dummy::new("s", &[(Predicate::positive, true)]).0
        } else if is(&shifted, Predicate::negative) == Some(true) {
            crate::core::symbol::Dummy::new("s", &[(Predicate::negative, true)]).0
        } else {
            crate::core::symbol::Dummy::new("s", &[]).0
        };
        let limits: Basic = Basic::new(Head::Tuple, vec![k.clone(), lower.clone(), Basic::oo()]);
        let whole: Basic = crate::concrete::expr_with_limits::sum_(&f, &[limits])?;
        let closed: Option<Basic> = crate::timeout::attempt_within(budget(), || crate::core::function::doit(&whole))?;
        let mut value: Basic = whole.clone();
        if let Some(c) = closed {
            if !has_sum(&c) && !has_limit(&c) && is(&c, Predicate::finite) == Some(true) {
                value = c;
            }
        }
        rules.insert(node.clone(), constant.clone());
        values.push((constant, value));
    }
    if rules.is_empty() {
        return Ok(Sums {
            expr: expr.clone(),
            values,
            undecided,
        });
    }
    let replaced: Basic = crate::core::function::xreplace_evaluated(expr, &rules)?;
    let unreplaced: bool = has_unreplaced(&replaced);
    Ok(Sums {
        expr: replaced,
        values,
        undecided: undecided || unreplaced,
    })
}

fn has_infinities(e: &Basic) -> bool {
    e.preorder().iter().any(|p| {
        matches!(
            p.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    })
}

/// `Sum(f, (k, lower, upper))` whose summand or lower limit has `n`, as a
/// sum of factors times convergent sequences; `None` when it is not found
/// (`_moving_sum`). The terms of a convergent series between two limits
/// which tend to infinity tend to 0 (Cauchy's criterion); a Riemann sum
/// tends to an integral (`riemann_sum`), with real parameters in the
/// integrand when it is continuous at every value of them; a Riemann sum
/// with waves (`oscillating_sum`); a sum of nearly equal terms is their
/// number times one of them (`squeezed_sum`).
fn moving_sum(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic, n: &Basic) -> PolyResult<Option<Vec<MovingSum>>> {
    if k == n || lower.free_symbols().contains(k) || upper.free_symbols().contains(k) {
        return Ok(None);
    }
    let infinite =
        |e: &Basic| -> PolyResult<bool> { Ok(limit_inf(e, n)?.is_some_and(|l| matches!(l.head(), Head::Infinity))) };
    if !f.has(n) && infinite(lower)? && infinite(upper)? && convergent(f, k, &Basic::one())? == Some(true) {
        return Ok(Some(vec![MovingSum {
            factor: Basic::one(),
            value: Basic::zero(),
            exact: false,
        }]));
    }
    if let Some(found_pieces) = riemann_sum(f, k, lower, upper, n)? {
        return Ok(Some(found_pieces));
    }
    if let Some(waves) = oscillating_sum(f, k, lower, upper, n)? {
        return Ok(Some(waves));
    }
    if let Some(found) = squeezed_sum(f, k, lower, upper, n)? {
        return Ok(Some(vec![found]));
    }
    if let Some(closed) = polygamma_sum(f, k, lower, upper, n)? {
        return Ok(Some(vec![MovingSum {
            factor: Basic::one(),
            value: closed,
            exact: true,
        }]));
    }
    if let Some(poles) = interior_pole_sum(f, k, lower, upper, n)? {
        return Ok(Some(poles));
    }
    split_poles_sum(f, k, lower, upper, n)
}

/// The partial fractions in `x` of one over the polynomial `dependent`;
/// `None` when they are not found.
fn inverse_apart(dependent: &Basic, x: &Basic) -> OptR {
    crate::timeout::attempt_within(budget(), || {
        crate::polys::partfrac::apart(&d2(&Basic::one(), dependent)?, Some(x), false)
    })
}

/// The sum of `N(k, n)/D(k, n)` whose numerator is no rational function of
/// `k` and whose denominator is a polynomial in `k` with several factors:
/// by the partial fractions of `1/D`, each with the numerator `N`, so that
/// every sum has the poles of one factor.
/// `Sum(n*cos(k/n)/((k + n)*(k - n/2 + 1/3)), (k, 1, n))` is `n/(3*n/2 - 1/3)` times the difference of the
/// sums with `1/(k - n/2 + 1/3)` (a pole inside the range) and with `1/(k +
/// n)` (a Riemann sum) (`_split_poles_sum`).
fn split_poles_sum(
    f: &Basic,
    k: &Basic,
    lower: &Basic,
    upper: &Basic,
    n: &Basic,
) -> PolyResult<Option<Vec<MovingSum>>> {
    use crate::core::expr::{as_independent, PolynomialKind};
    if !f.has(k) || is_of_kind(f, k, PolynomialKind::Rational) {
        return Ok(None);
    }
    let (numerator, denominator) = exponentials_above(crate::core::expr::as_numer_denom(f)?)?;
    let (free, dependent) = as_independent(&denominator, k, false)?;
    if !dependent.has(k) || !is_of_kind(&dependent, k, PolynomialKind::Polynomial) {
        return Ok(None);
    }
    let Some(parts) = inverse_apart(&dependent, k)?.filter(|p| p.is_add() && p.args().iter().all(|t| t.has(k))) else {
        return Ok(None);
    };
    let mut found: Vec<MovingSum> = Vec::new();
    for term in parts.args() {
        let (outside, inside) = as_independent(term, k, false)?;
        let Some(pieces) = moving_sum(&m2(&numerator, &inside)?, k, lower, upper, n)? else {
            return Ok(None);
        };
        for piece in pieces {
            found.push(MovingSum {
                factor: d2(&m2(&piece.factor, &outside)?, &free)?,
                value: piece.value,
                exact: piece.exact,
            });
        }
    }
    Ok(Some(found))
}

/// A term `coefficient/(k - root)**order` of the partial fractions in `k`
/// of a summand, `root = slope*n + shift` with real numbers `slope` and
/// `shift` (`_LinearRoot`).
struct LinearRoot {
    coefficient: Basic,
    slope: Basic,
    shift: Basic,
    order: i64,
}

/// `(slope, shift)` when `e = slope*n + shift` with real numbers
/// (`_real_linear`).
fn real_linear(e: &Basic, n: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let slope: Basic = crate::core::function::derivative(e, n)?;
    let shift: Basic = subs(e, n, &Basic::zero())?;
    if !is_real_number(&slope) || !is_real_number(&shift) {
        return Ok(None);
    }
    let rest: Basic = s2(&s2(e, &m2(&slope, n)?)?, &shift)?;
    if crate::core::function::expand_method(&rest)? != Basic::zero() {
        return Ok(None);
    }
    Ok(Some((slope, shift)))
}

/// One term `coefficient/(alpha*k + beta)**order` with `-beta/alpha =
/// slope*n + shift`, else `None` (`_linear_root`).
fn linear_root(term: &Basic, k: &Basic, n: &Basic) -> PolyResult<Option<LinearRoot>> {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(term)?;
    if numerator.has(k) {
        return Ok(None);
    }
    let (free, dependent) = crate::core::expr::as_independent(&denominator, k, false)?;
    let (base, exponent) = crate::core::expr::as_base_exp(&dependent)?;
    let Some(order) = exponent
        .as_rational()
        .filter(|r| crate::numbers::denom(r) == crate::numbers::Int::ONE)
        .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
        .filter(|p| *p >= 1)
    else {
        return Ok(None);
    };
    let alpha: Basic = crate::core::function::derivative(&base, k)?;
    if alpha.has(k) || alpha.has(n) || !is_real_number(&alpha) || is(&alpha, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let at_zero: Basic = subs(&base, k, &Basic::zero())?;
    let Some((slope, shift)) = real_linear(&d2(&crate::core::mul::neg(&at_zero)?, &alpha)?, n)? else {
        return Ok(None);
    };
    let coefficient: Basic = d2(&numerator, &m2(&free, &pw(&alpha, &Basic::int(order))?)?)?;
    Ok(Some(LinearRoot {
        coefficient,
        slope,
        shift,
        order,
    }))
}

/// A rational summand as `polynomial` (in `k`) plus the terms `roots`
/// (`_PartialFractions`).
struct PartialFractions {
    roots: Vec<LinearRoot>,
    polynomial: Basic,
}

/// Whether `e` is a rational function of `k` (`e.is_rational_function(k)`),
/// or a polynomial in `k` (`e.is_polynomial(k)`).
fn is_of_kind(e: &Basic, k: &Basic, kind: crate::core::expr::PolynomialKind) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(k), kind) == Some(true)
}

/// The summand as a polynomial in `k` plus terms `coefficient/(k -
/// root)**order` whose roots are `slope*n + shift` with real numbers;
/// `None` when it is not one (no rational function of `k`, a factor of the
/// denominator of a higher degree) (`_partial_fractions`).
fn partial_fractions(f: &Basic, k: &Basic, n: &Basic) -> PolyResult<Option<PartialFractions>> {
    use crate::core::expr::PolynomialKind;
    if !f.has(k) || !is_of_kind(f, k, PolynomialKind::Rational) {
        return Ok(None);
    }
    if let Some(single) = linear_root(f, k, n)? {
        return Ok(Some(PartialFractions {
            roots: vec![single],
            polynomial: Basic::zero(),
        }));
    }
    let parts: Option<Basic> =
        match crate::timeout::attempt_within(budget(), || crate::polys::partfrac::apart(f, Some(k), false)) {
            Ok(parts) => parts,
            Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                return Err(PolyError::NotImplemented(m))
            }
            Err(
                PolyError::Polys(..)
                | PolyError::HeuristicGCDFailed(_)
                | PolyError::NotImplemented(_)
                | PolyError::Value(_)
                | PolyError::Type(_),
            ) => return Ok(None),
            Err(e) => return Err(e),
        };
    let Some(parts) = parts else {
        return Ok(None);
    };
    let mut found: Vec<LinearRoot> = Vec::new();
    let mut polynomial: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&parts) {
        if is_of_kind(&term, k, PolynomialKind::Polynomial) {
            // (k/(n*(k - n + 1/3)) is 1/n + (n - 1/3)/(n*(k - n + 1/3)): the sum was not found)
            polynomial.push(term);
            continue;
        }
        let Some(root) = linear_root(&term, k, n)? else {
            return Ok(None);
        };
        found.push(root);
    }
    Ok(Some(PartialFractions {
        roots: found,
        polynomial: crate::core::add::add(&polynomial)?,
    }))
}

/// The roots of [`partial_fractions`], at least one (`_linear_roots`).
fn linear_roots(f: &Basic, k: &Basic, n: &Basic) -> PolyResult<Option<Vec<LinearRoot>>> {
    Ok(partial_fractions(f, k, n)?
        .map(|parts| parts.roots)
        .filter(|roots| !roots.is_empty()))
}

/// `polygamma(order, argument)` for `argument = slope*n + shift` in a form
/// whose arguments do not tend to `-oo`: with a negative integer `slope`
/// and a `shift` which is no integer, by the reflection formula (DLMF
/// 5.15.6 for the derivatives)
///
/// `psi^(j)(z) = (-1)**j*psi^(j)(1 - z) - d^j/dz^j (pi*cot(pi*z))`,
///
/// whose last term has the period 1 and is the number at `z = shift`.
/// `None` when a pole of the function is met (an integer `shift` which is
/// reached) or the slope is negative and no integer (the last term then
/// depends on the class of `n`: [`classes_of_the_roots`])
/// (`_polygamma_at`).
fn polygamma_at(order: i64, argument: &Basic, n: &Basic) -> OptR {
    use crate::functions::special::gamma_functions::polygamma;
    let Some((slope, shift)) = real_linear(argument, n)? else {
        return Ok(None);
    };
    if is(&slope, Predicate::positive) == Some(true) {
        return Ok(Some(polygamma(&Basic::int(order), argument)?));
    }
    if is(&slope, Predicate::zero) == Some(true) {
        if is(&shift, Predicate::positive) == Some(true) || is(&shift, Predicate::integer) == Some(false) {
            return Ok(Some(polygamma_number(order, &shift)?));
        }
        return Ok(None);
    }
    if is(&slope, Predicate::negative) != Some(true)
        || !slope.is_integer_value()
        || is(&shift, Predicate::integer) != Some(false)
    {
        return Ok(None);
    }
    let y: Basic = crate::core::symbol::Dummy::new("y", &[(Predicate::real, true)]).0;
    let pi: Basic = Basic::pi();
    let mut periodic: Basic = m2(&pi, &crate::functions::elementary::trigonometric::cot(&m2(&pi, &y)?)?)?;
    for _ in 0..order {
        periodic = crate::core::function::derivative(&periodic, &y)?;
    }
    let sign: Basic = Basic::int(if order % 2 == 0 { 1 } else { -1 });
    let reflected: Basic = polygamma(&Basic::int(order), &s2(&Basic::one(), argument)?)?;
    Ok(Some(s2(&m2(&sign, &reflected)?, &subs(&periodic, &y, &shift)?)?))
}

/// `polygamma(order, z)` at a number which is no integer below 1, for a
/// rational one with the argument brought into `(0, 1]` by `psi^(m)(z + 1)
/// = psi^(m)(z) + (-1)**m*m!/z**(m + 1)` (DLMF 5.15.5): one constant for
/// every argument of a class modulo 1, so that `polygamma(1, 3/2)` is
/// `pi**2/2 - 4` and cancels (the node does not evaluate there, and the
/// limit of `n` times a hidden zero was `nan`) (`_polygamma_number`).
fn polygamma_number(order: i64, z: &Basic) -> R {
    use crate::functions::special::gamma_functions::polygamma;
    let order_: Basic = Basic::int(order);
    let rational: Option<&Rat> = if z.is_integer_value() { None } else { z.as_rational() };
    let Some(value) = rational.filter(|_| order != 0) else {
        return polygamma(&order_, z);
    };
    let steps_: crate::numbers::Int = crate::numbers::rat_floor(value);
    let steps: i64 = match i64::try_from(&steps_) {
        Ok(steps) if steps.abs() <= 64 => steps,
        _ => return polygamma(&order_, z),
    };
    let base: Basic = s2(z, &Basic::int(steps))?;
    let mut factorial: i64 = 1;
    for i in 2..=order {
        factorial *= i;
    }
    let factor: Basic = Basic::int(if order % 2 == 0 { factorial } else { -factorial });
    let power: Basic = Basic::int(order + 1);
    let mut terms: Vec<Basic> = vec![polygamma(&order_, &base)?];
    for i in 0..steps {
        terms.push(d2(&factor, &pw(&a2(&base, &Basic::int(i))?, &power)?)?);
    }
    for i in 1..(-steps + 1) {
        terms.push(crate::core::mul::neg(&d2(
            &factor,
            &pw(&s2(&base, &Basic::int(i))?, &power)?,
        )?)?);
    }
    crate::core::add::add(&terms)
}

/// The sum of a rational function of `k` whose partial fractions are
/// terms `c/(k - root)**m` with roots `slope*n + shift`, between limits
/// which are linear in `n`, in closed form:
///
/// `sum(1/(k - r)**m, k = L ... U) = (-1)**(m + 1)*(psi^(m - 1)(U + 1 - r) - psi^(m - 1)(L - r))/(m - 1)!`
///
/// with the polygamma functions written by [`polygamma_at`], so that the
/// limit is found from their expansions at `+oo`. A root between the
/// limits which is no integer is a pole inside the range of the points
/// `k/n`: `Sum(1/(k - n + 1/3), (k, 1, 2*n))` is `psi(n + 4/3) - psi(n -
/// 1/3) + pi*cot(pi/3)`, which tends to `pi/sqrt(3)` (the principal value
/// `log(1)` of the integral of `1/(x - 1)` over `(0, 2)` and the term of
/// the position of the points with respect to the pole). `None` when a
/// term of the sum is not defined (an integer root in the range), or the
/// form is not this one (`_polygamma_sum`).
fn polygamma_sum(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic, n: &Basic) -> OptR {
    let parts: Option<PartialFractions> = partial_fractions(f, k, n)?;
    let width: Option<(Basic, Basic)> = real_linear(&s2(upper, lower)?, n)?;
    let (Some(parts), Some(width)) = (parts, width) else {
        return Ok(None);
    };
    if parts.roots.is_empty() || is(&width.0, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    if real_linear(lower, n)?.is_none() {
        return Ok(None);
    }
    let mut terms: Vec<Basic> = Vec::new();
    if parts.polynomial != Basic::zero() {
        // the polynomial part by the sums of the powers
        let limits: Basic = Basic::new(Head::Tuple, vec![k.clone(), lower.clone(), upper.clone()]);
        let powers: Basic = summed(&crate::concrete::expr_with_limits::sum_(&parts.polynomial, &[limits])?)?;
        if has_sum(&powers) {
            return Ok(None);
        }
        terms.push(powers);
    }
    for root in &parts.roots {
        let position: Basic = a2(&m2(&root.slope, n)?, &root.shift)?;
        let above: Option<Basic> = polygamma_at(root.order - 1, &s2(&a2(upper, &Basic::one())?, &position)?, n)?;
        let below: Option<Basic> = polygamma_at(root.order - 1, &s2(lower, &position)?, n)?;
        let (Some(above), Some(below)) = (above, below) else {
            return Ok(None);
        };
        let mut factorial: i64 = 1;
        for i in 2..root.order {
            factorial *= i;
        }
        let sign: Basic = Basic::int(if (root.order + 1) % 2 == 0 { 1 } else { -1 });
        let term: Basic = d2(
            &crate::core::mul::mul(&[root.coefficient.clone(), sign, s2(&above, &below)?])?,
            &Basic::int(factorial),
        )?;
        terms.push(term);
    }
    Ok(Some(crate::core::add::add(&terms)?))
}

/// A summand `numerator/(k - root)**order` whose numerator is no rational
/// function of `k`: `root = slope*n + shift` (`_SimplePole`).
struct SimplePole {
    numerator: Basic,
    slope: Basic,
    shift: Basic,
    order: i64,
}

/// The summand as `N(k, n)/(k - root)**m` when its denominator has one factor
/// with `k`, linear, with a root `slope*n + shift`, and it is no rational
/// function of `k` (those have their partial fractions) (`_simple_pole`).
fn simple_pole(f: &Basic, k: &Basic, n: &Basic) -> PolyResult<Option<SimplePole>> {
    if !f.has(k) || is_of_kind(f, k, crate::core::expr::PolynomialKind::Rational) {
        return Ok(None);
    }
    let (numerator, denominator) = exponentials_above(crate::core::expr::as_numer_denom(f)?)?;
    let (free, dependent) = crate::core::expr::as_independent(&denominator, k, false)?;
    if !dependent.has(k) {
        return Ok(None);
    }
    let Some(root) = linear_root(&d2(&Basic::one(), &dependent)?, k, n)? else {
        return Ok(None);
    };
    Ok(Some(SimplePole {
        numerator: d2(&m2(&numerator, &root.coefficient)?, &free)?,
        slope: root.slope,
        shift: root.shift,
        order: root.order,
    }))
}

/// `Sum(N(k, n)/(k - r), (k, lower, upper))` with `r = slope*n + shift`
/// strictly inside the range and `N(n*x, n) = c(n)*g(x)` with `g`
/// continuously differentiable on the interval `[a, b]` of the points
/// `k/n`: the summand is
///
/// `(N(k) - N(r))/(k - r) + N(r)/(k - r)`.
///
/// The first part is `c(n)/n` times the divided difference `(g(x) -
/// g(y))/(x - y)` at `x = k/n`, `y = r/n`, a continuous function of both,
/// so that its sums tend to the integral of `(g(x) - g(slope))/(x - slope)`
/// over `[a, b]` (taken on each side of `slope`, where the integrand has
/// its removable singularity); the second is `N(r)` times the sum of
/// [`polygamma_sum`], the principal value and the term of the position of
/// the points with respect to the pole. `Sum(cos(k/n)/(k - n + 1/3), (k, 1,
/// 2*n))` tends to `cos(1)*pi/sqrt(3) - 2*sin(1)*Si(1)`.
///
/// With a root outside `[a, b]` the sum tends to the integral of `g(x)/(x -
/// slope)`, `r/n` tending to `slope`. With `(k - r)**m`, `m >= 2`, and `r`
/// inside, the first part is `O(log(n)/n)` and the sum tends to `g(slope)`
/// times the one of `1/(k - r)**m` (`_interior_pole_sum`).
fn interior_pole_sum(
    f: &Basic,
    k: &Basic,
    lower: &Basic,
    upper: &Basic,
    n: &Basic,
) -> PolyResult<Option<Vec<MovingSum>>> {
    let Some(pole) = simple_pole(f, k, n)? else {
        return Ok(None);
    };
    let Some(shape) = riemann_shape(&d2(&pole.numerator, n)?, k, lower, upper, n)? else {
        return Ok(None);
    };
    let RiemannData { factor, g, x, a, b, .. } = shape;
    if g.free_symbols() != std::iter::once(x.clone()).collect() {
        return Ok(None);
    }
    let slope: &Basic = &pole.slope;
    let positive = |u: &Basic, v: &Basic| -> PolyResult<bool> { Ok(is(&s2(u, v)?, Predicate::positive) == Some(true)) };
    let outside: bool = positive(&a, slope)? || positive(slope, &b)?;
    if outside && pole.order != 1 {
        return Ok(None);
    }
    if !outside && !(positive(slope, &a)? && positive(&b, slope)?) {
        return Ok(None);
    }
    // the points k/n lie in [a, b], or in a neighbourhood of it
    let mut inside: bool = true;
    for margin in [s2(lower, &m2(&a, n)?)?, s2(&m2(&b, n)?, upper)?] {
        let distance: Basic = expanded(&margin)?;
        if distance.has(n) || is(&distance, Predicate::nonnegative) != Some(true) {
            inside = false;
        }
    }
    let margin: Basic = if inside {
        Basic::zero()
    } else {
        Basic::from_rational(crate::numbers::rat(1, 1000))
    };
    let domain: Basic = crate::sets::sets::interval(&s2(&a, &margin)?, &a2(&b, &margin)?, false, false)?;
    for function in [g.clone(), crate::core::function::derivative(&g, &x)?] {
        let continuous: Option<bool> = crate::timeout::attempt_within(budget(), || {
            crate::assumptions::analysis::continuous_on(&function, &x, &domain)
        })?;
        if continuous != Some(true) {
            return Ok(None);
        }
    }
    if outside {
        let whole: Option<Basic> = riemann_value(&RiemannData {
            factor: Basic::one(),
            g: d2(&g, &s2(&x, slope)?)?,
            x,
            a,
            b,
            proper: true,
        })?;
        return Ok(whole.map(|value| {
            vec![MovingSum {
                factor,
                value,
                exact: false,
            }]
        }));
    }
    let root: Basic = a2(&m2(slope, n)?, &pole.shift)?;
    let (low, high) = (real_linear(lower, n)?, real_linear(upper, n)?);
    let (Some(ratio), Some(low), Some(high)) = (slope.as_rational(), low, high) else {
        return Ok(None);
    };
    let classes: i64 = match i64::try_from(&crate::numbers::denom(ratio)) {
        Ok(q) if q <= MAX_CLASSES => q,
        _ => return Ok(None),
    };
    if !low.0.is_integer_value() || !high.0.is_integer_value() {
        return Ok(None);
    }
    let at_the_pole: Basic = subs(&pole.numerator, k, &root)?;
    let simple: Basic = d2(&Basic::one(), &pw(&s2(k, &root)?, &Basic::int(pole.order))?)?;
    let is_finite = |value: &Basic| is_real_number(value) && is(value, Predicate::finite) == Some(true);
    let of_the_pole: MovingSum = if classes == 1 {
        let Some(mut principal) = polygamma_sum(&simple, k, lower, upper, n)? else {
            return Ok(None);
        };
        if pole.order > 1 {
            let Some(settled) = limit_inf(&principal, n)?.filter(is_finite) else {
                return Ok(None);
            };
            principal = settled;
        }
        MovingSum {
            factor: at_the_pole,
            value: principal,
            exact: true,
        }
    } else {
        // a fractional slope: the position of the points with respect to the pole, and the limit of the
        // sum of 1/(k - root), depend on the class of n modulo its denominator
        let index: Basic =
            crate::core::symbol::Dummy::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let mut limits: Vec<Basic> = Vec::new();
        for j in 0..classes {
            let written: Basic = a2(&m2(&Basic::int(classes), &index)?, &Basic::int(j))?;
            let principal: Option<Basic> = polygamma_sum(
                &xreplace(&simple, n, &written)?,
                k,
                &xreplace(lower, n, &written)?,
                &xreplace(upper, n, &written)?,
                &index,
            )?;
            let of_class: Option<Basic> = match principal {
                Some(principal) => limit_inf(&principal, &index)?,
                None => None,
            };
            match of_class {
                Some(value) if is_finite(&value) => limits.push(value),
                _ => return Ok(None),
            }
        }
        let Some(bounds) = bounds_of_the_classes(&limits)? else {
            return Ok(None);
        };
        MovingSum {
            factor: at_the_pole,
            value: bounds,
            exact: false,
        }
    };
    if pole.order > 1 {
        // (the rest is o(factor): the numerator at the slope, not at the root, which may be smaller)
        return Ok(Some(vec![MovingSum {
            factor,
            value: m2(&subs(&g, &x, slope)?, &of_the_pole.value)?,
            exact: false,
        }]));
    }
    let difference: Basic = d2(&s2(&subs(&g, &x, &a2(&x, slope)?)?, &subs(&g, &x, slope)?)?, &x)?;
    let difference: Basic = collected_by_constants(&angle_sums_expanded(&difference, &x)?, &x)?;
    let side = |from: Basic, to: Basic| {
        riemann_value(&RiemannData {
            factor: Basic::one(),
            g: difference.clone(),
            x: x.clone(),
            a: from,
            b: to,
            proper: true,
        })
    };
    let below: Option<Basic> = side(s2(&a, slope)?, Basic::zero())?;
    let above: Option<Basic> = side(Basic::zero(), s2(&b, slope)?)?;
    let (Some(below), Some(above)) = (below, above) else {
        return Ok(None);
    };
    Ok(Some(vec![
        MovingSum {
            factor,
            value: expanded(&a2(&below, &above)?)?,
            exact: false,
        },
        of_the_pole,
    ]))
}

/// The least `q` such that the roots in `k` of the summands of the sums of
/// `e` ([`linear_roots`]) and the limits of these sums have integer slopes
/// in `N` once `n = q*N + j`; 1 when there is no such sum or a slope is
/// irrational or `q` is above 12 (`_classes_of_the_roots`).
fn classes_of_the_roots(e: &Basic, n: &Basic) -> PolyResult<i64> {
    let mut q: crate::numbers::Int = crate::numbers::Int::ONE;
    for node in sum_atoms(e) {
        let lims = crate::concrete::expr_with_limits::limits(&node);
        let function: &Basic = &node.args()[0];
        if lims.len() != 1 || !function.has(n) {
            continue;
        }
        let (k, lower, upper) = lims[0].clone();
        if has_sum(function) {
            continue;
        }
        let roots: Option<Vec<LinearRoot>> = linear_roots(function, &k, n)?;
        let low: Option<(Basic, Basic)> = real_linear(&lower, n)?;
        let high: Option<(Basic, Basic)> = real_linear(&upper, n)?;
        let (Some(roots), Some(low), Some(high)) = (roots, low, high) else {
            continue;
        };
        let mut slopes: Vec<Basic> = roots.iter().map(|root| root.slope.clone()).collect();
        slopes.push(low.0);
        slopes.push(high.0);
        for slope in &slopes {
            let Some(r) = slope.as_rational() else {
                return Ok(1);
            };
            q = crate::numbers::lcm(&q, &crate::numbers::denom(r));
        }
    }
    Ok(match i64::try_from(&q) {
        Ok(q) if q <= 12 => q,
        _ => 1,
    })
}

/// The functions whose nodes [`periodic_waves`] reads.
fn is_wave(node: &Basic) -> bool {
    matches!(
        node.head(),
        Head::Function(Function::Sin | Function::Cos | Function::Tan | Function::Cot | Function::Sec | Function::Csc)
    )
}

/// A node `f(slope*n + shift)` of a trigonometric function with `slope` a
/// rational multiple of `pi` and `shift` free of `n`: over the integers it
/// has the period `period` in `n` (`_PeriodicWave`).
struct PeriodicWave {
    node: Basic,
    slope: Basic,
    shift: Basic,
    period: i64,
}

impl PeriodicWave {
    /// The value of the node at every `n` of the class `residue` modulo a
    /// multiple of the period (`at`).
    fn at(&self, residue: i64) -> R {
        use crate::functions::elementary::trigonometric::{cos, cot, csc, sec, sin, tan};
        let argument: Basic = a2(
            &m2(&self.slope, &Basic::int(residue.rem_euclid(self.period)))?,
            &self.shift,
        )?;
        match self.node.head() {
            Head::Function(Function::Sin) => sin(&argument),
            Head::Function(Function::Cos) => cos(&argument),
            Head::Function(Function::Tan) => tan(&argument),
            Head::Function(Function::Cot) => cot(&argument),
            Head::Function(Function::Sec) => sec(&argument),
            _ => csc(&argument),
        }
    }
}

/// The trigonometric nodes of `e` which are periodic sequences of the
/// integer `n` (outside the sums over an index: their summands are not
/// sequences of `n` alone) (`_periodic_waves`). A node whose period does
/// not fit in an `i64` has more classes than are taken: `i64::MAX`.
fn periodic_waves(e: &Basic, n: &Basic) -> PolyResult<Vec<PeriodicWave>> {
    let mut inside: std::collections::HashSet<Basic> = std::collections::HashSet::new();
    for node in sum_atoms(e) {
        inside.extend(node.atoms(Some(&is_wave)));
    }
    let mut nodes: Vec<Basic> = e.atoms(Some(&is_wave));
    nodes.retain(|node| !inside.contains(node));
    nodes.sort_by_cached_key(|node| node.to_string());
    let mut found: Vec<PeriodicWave> = Vec::new();
    for node in nodes {
        if node.args().len() != 1 || !node.has(n) {
            continue;
        }
        let argument: Basic = node.args()[0].clone();
        let slope: Basic = crate::core::function::derivative(&argument, n)?;
        let ratio: Basic = d2(&slope, &Basic::pi())?;
        let Some(ratio) = ratio.as_rational().filter(|r| **r != Rat::ZERO) else {
            continue;
        };
        let shift: Basic = expanded(&s2(&argument, &m2(&slope, n)?)?)?;
        if shift.has(n) {
            continue;
        }
        // the least N with slope*N a multiple of the period of the function (pi or 2*pi)
        let half: bool = matches!(node.head(), Head::Function(Function::Tan | Function::Cot));
        let q: crate::numbers::Int = crate::numbers::denom(ratio);
        let whole: crate::numbers::Int = if half { q } else { q * crate::numbers::int(2) };
        let period: crate::numbers::Int = &whole / crate::numbers::gcd(&whole, &crate::numbers::numer(ratio));
        found.push(PeriodicWave {
            period: i64::try_from(&period).unwrap_or(i64::MAX),
            node,
            slope,
            shift,
        });
    }
    Ok(found)
}

/// Whether `node` is a sine or cosine of `alpha*k + beta` with a real
/// `alpha` which has neither `k` nor `n` and is not the number zero, and a
/// real `beta` without `k` and `n` (`_is_fast_wave`).
fn is_fast_wave(node: &Basic, k: &Basic, n: &Basic) -> PolyResult<bool> {
    if !node.is_function(Function::Sin) && !node.is_function(Function::Cos) {
        return Ok(false);
    }
    let argument: &Basic = &node.args()[0];
    if !argument.free_symbols().contains(k) {
        return Ok(false);
    }
    let alpha: Basic = crate::core::function::diff(argument, &[(k.clone(), 1)])?;
    let beta: Basic = subs(argument, k, &Basic::zero())?;
    if alpha.has(k)
        || alpha.has(n)
        || is(&alpha, Predicate::real) != Some(true)
        || beta.has(n)
        || is(&beta, Predicate::real) != Some(true)
    {
        return Ok(false);
    }
    let zero: Option<bool> = is(&alpha, Predicate::zero);
    if zero == Some(true) || (zero.is_none() && alpha.free_symbols().is_empty()) {
        return Ok(false);
    }
    Ok(expanded(&s2(&s2(argument, &m2(&alpha, k)?)?, &beta)?)? == Basic::zero())
}

/// The mean of `sin(alpha*k + beta)` or `cos(alpha*k + beta)` over the
/// integers `k`: 0 when `alpha` is no multiple of `2*pi`, the constant
/// value of the wave at a multiple; with a symbol in `alpha` the two
/// cases; `None` when it is not decided which holds for a number
/// (`_mean_of_wave`).
fn mean_of_wave(wave: &crate::concrete::fouriersums::Wave) -> OptR {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let constant: Basic = if wave.sine { sin(&wave.beta)? } else { cos(&wave.beta)? };
    let half: Basic = sin(&d2(&wave.alpha, &Basic::int(2))?)?;
    match is(&half, Predicate::zero) {
        Some(true) => return Ok(Some(constant)),
        Some(false) => return Ok(Some(Basic::zero())),
        None => {}
    }
    if wave.alpha.free_symbols().is_empty() {
        return Ok(None);
    }
    if constant == Basic::zero() {
        return Ok(Some(Basic::zero()));
    }
    let condition: Basic = crate::core::relational::eq(&half, &Basic::zero())?;
    Ok(Some(crate::functions::elementary::piecewise::piecewise(&[
        (constant, condition),
        (Basic::zero(), crate::core::logic::true_()),
    ])?))
}

/// A Riemann sum with waves (`_oscillating_sum`): `f` a polynomial in sines
/// and cosines of `alpha*k + beta` (`alpha` real, without `n`) and in
/// `(-1)**k` whose coefficients are summands of Riemann sums; the products
/// of waves are written as sums of waves `w`, and `sum(w(k)*g(k/n))/n`
/// tends to `mean(w)*integral(g)` (Abel's summation: the wave less its mean
/// has bounded partial sums). `None` when `f` is not of this kind.
fn oscillating_sum(
    f: &Basic,
    k: &Basic,
    lower: &Basic,
    upper: &Basic,
    n: &Basic,
) -> PolyResult<Option<Vec<MovingSum>>> {
    use crate::concrete::fouriersums::{alternating_sign, waves_of_product};
    let mut trigonometric: Vec<Basic> = Vec::new();
    let mut alternating: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        if (node.is_function(Function::Sin) || node.is_function(Function::Cos))
            && !trigonometric.contains(&node)
            && is_fast_wave(&node, k, n)?
        {
            trigonometric.push(node);
        } else if matches!(node.head(), Head::Pow)
            && !alternating.contains(&node)
            && !node.has(n)
            && alternating_sign(&node, k)?.is_some()
        {
            alternating.push(node);
        }
    }
    trigonometric.sort_by_cached_key(|node| node.to_string());
    alternating.sort_by_cached_key(|node| node.to_string());
    let waves: Vec<Basic> = trigonometric.into_iter().chain(alternating).collect();
    if waves.is_empty() {
        return Ok(None);
    }
    let names: Vec<Basic> = waves
        .iter()
        .map(|_| crate::core::symbol::Dummy::new("w", &[]).0)
        .collect();
    let hidden: std::collections::HashMap<Basic, Basic> = waves.iter().cloned().zip(names.iter().cloned()).collect();
    let shown: std::collections::HashMap<Basic, Basic> = names.iter().cloned().zip(waves.iter().cloned()).collect();
    let polynomial: Basic = expanded(&crate::core::function::xreplace_evaluated(f, &hidden)?)?;
    let terms: Vec<Basic> = if polynomial.is_add() {
        polynomial.args().to_vec()
    } else {
        vec![polynomial]
    };
    let mut by_monomial: Vec<(Basic, Basic)> = Vec::new();
    for term in terms {
        let mut coefficient: Vec<Basic> = Vec::new();
        let mut monomial: Vec<Basic> = Vec::new();
        for factor in crate::core::expr::factors_of(&term) {
            if names.iter().any(|w| factor.has(w)) {
                monomial.push(factor);
            } else {
                coefficient.push(factor);
            }
        }
        let monomial: Basic = crate::core::mul::mul(&monomial)?;
        if !is_monomial_in(&monomial, &names)? {
            return Ok(None);
        }
        let coefficient: Basic = crate::core::mul::mul(&coefficient)?;
        match by_monomial.iter_mut().find(|(m, _)| *m == monomial) {
            Some(entry) => entry.1 = a2(&entry.1, &coefficient)?,
            None => by_monomial.push((monomial, coefficient)),
        }
    }
    let mut found: Vec<MovingSum> = Vec::new();
    for (monomial, h) in by_monomial {
        if h == Basic::zero() {
            continue;
        }
        let mut factors: Vec<Basic> = Vec::new();
        for factor in crate::core::expr::factors_of(&monomial) {
            let factor: Basic = crate::core::function::xreplace_evaluated(&factor, &shown)?;
            if factor != Basic::one() {
                factors.push(factor);
            }
        }
        let Some(product) = waves_of_product(&factors, k)? else {
            return Ok(None);
        };
        let mut means: Vec<Basic> = Vec::new();
        for (weight, wave) in product {
            match wave {
                None => means.push(weight),
                Some(wave) => {
                    let Some(mean) = mean_of_wave(&wave)? else {
                        return Ok(None);
                    };
                    means.push(m2(&weight, &mean)?);
                }
            }
        }
        let mean_value: Basic = crate::core::add::add(&means)?;
        let Some(data) = riemann_data(&h, k, lower, upper, n)? else {
            return Ok(None);
        };
        if mean_value == Basic::zero() && data.proper {
            found.push(MovingSum {
                factor: data.factor,
                value: Basic::zero(),
                exact: false,
            });
            continue;
        }
        let Some(value) = riemann_value(&data)? else {
            return Ok(None);
        };
        found.push(MovingSum {
            factor: data.factor,
            value: m2(&mean_value, &value)?,
            exact: false,
        });
    }
    if found.is_empty() {
        found.push(MovingSum {
            factor: Basic::one(),
            value: Basic::zero(),
            exact: false,
        });
    }
    Ok(Some(found))
}

/// A sum of terms which are equal up to a relative error which vanishes
/// uniformly (`_squeezed_sum`): for a real summand monotone in `k`, the sum
/// of the `N = upper - lower + 1` terms lies between `N*f(lower)` and
/// `N*f(upper)`; when `f(upper)/f(lower)` tends to 1 it is `N*f(lower)`
/// times a sequence which tends to 1.
fn squeezed_sum(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic, n: &Basic) -> PolyResult<Option<MovingSum>> {
    let count: Basic = expanded(&a2(&s2(upper, lower)?, &Basic::one())?)?;
    let Some(many) = limit_inf(&count, n)? else {
        return Ok(None);
    };
    if !(matches!(many.head(), Head::Infinity)
        || (crate::core::assumptions::is_number(&many) && is(&many, Predicate::positive) == Some(true)))
    {
        return Ok(None);
    }
    if is(lower, Predicate::real) != Some(true) || is(upper, Predicate::real) != Some(true) {
        return Ok(None);
    }
    let x: Basic = if is(lower, Predicate::positive) == Some(true) {
        crate::core::symbol::Dummy::new("x", &[(Predicate::positive, true)]).0
    } else {
        crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0
    };
    let fx: Basic = subs(f, k, &x)?;
    if is(&fx, Predicate::real) != Some(true) {
        return Ok(None);
    }
    let derivative: Basic = crate::core::function::diff(&fx, &[(x.clone(), 1)])?;
    let signed = |d: &Basic| is(d, Predicate::nonnegative) == Some(true) || is(d, Predicate::nonpositive) == Some(true);
    let mut monotone: bool = signed(&derivative);
    if !monotone {
        let together: Basic = crate::polys::rationaltools::together(&derivative, false, true)?;
        monotone = signed(&together);
    }
    if !monotone {
        let factored: Basic = crate::polys::polytools::factor(&derivative, &[], false, true)?;
        monotone = signed(&factored);
    }
    if !monotone {
        return Ok(None);
    }
    let first: Basic = subs(f, k, lower)?;
    let last: Basic = subs(f, k, upper)?;
    let ratio: Option<Basic> = limit_inf(&d2(&last, &first)?, n)?;
    if ratio != Some(Basic::one()) {
        return Ok(None);
    }
    Ok(Some(MovingSum {
        factor: m2(&count, &first)?,
        value: Basic::one(),
        exact: false,
    }))
}

fn is_real_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e) && is(e, Predicate::real) == Some(true) && e.free_symbols().is_empty()
}

/// The Riemann sum of `moving_sum` (`_riemann_sum`): when `n*f(n*x, n)` is
/// `c(n)*g(x)`, the sum is `c(n)` times `sum(g(k/n)/n)`, which tends to the
/// integral of `g` over `[a, b]` for `lower/n` and `upper/n` tending to
/// `a <= b` and `g` continuous on a neighbourhood of `[a, b]` (on `[a, b]`
/// when every `k/n` lies in it).
fn riemann_sum(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic, n: &Basic) -> PolyResult<Option<Vec<MovingSum>>> {
    let Some(data) = riemann_data(f, k, lower, upper, n)? else {
        return riemann_sum_with_poles(f, k, lower, upper, n);
    };
    let Some(value) = riemann_value(&data)? else {
        // (an improper integral which diverges: a pole at an end)
        return if data.proper {
            Ok(None)
        } else {
            riemann_sum_with_poles(f, k, lower, upper, n)
        };
    };
    Ok(Some(vec![MovingSum {
        factor: data.factor,
        value,
        exact: false,
    }]))
}

/// The sums of `factor(n)*g(k/n)/n` over the points `k/n` from `a + c/n`
/// to `b - d/n` when `g` has a pole at an end which the points keep off
/// (`c > 0` at `a`, `d > 0` at `b`) and is continuous elsewhere on
/// `[a, b]` but for removable singularities: with the residues `r` at `a`
/// and `s` at `b`,
///
/// `h(x) = g(x) - r/(x - a) - s/(x - b)`
///
/// has Riemann sums which tend to its integral, and the sums of the poles
/// are those of the harmonic series: `1/(k/n - a)/n = 1/(k - a*n)` over
/// `k - a*n = c, c + 1, ..., (b - a)*n - d` is `psi((b - a)*n - d + 1) -
/// psi(c) = log(n) + log(b - a) - psi(c) + o(1)`, and likewise at `b` with
/// the other sign. The sum is
///
/// `factor*((r - s)*log(n) + r*(log(b - a) - psi(c)) - s*(log(b - a) - psi(d)) + integral(h) + o(1))`.
///
/// `Sum(cos(k/n)/k, (k, 1, n))` is `log(n) + Ci(1) + o(1)`.
///
/// A pole of the order `m = 2, 3, 4` likewise, its part `r/(x - a)**m`
/// subtracted too (then those of the lower orders): its sums are `n**(m -
/// 1)` times the sums of `1/j**m` over `j = c, ..., N` with
/// `N = (b - a)*n - d`, which are `zeta(m, c) - zeta(m, N + 1)`, and `zeta(m, N + 1) =
/// N**(1 - m)/(m - 1) + O(N**(-m))` (the tail of the series against its
/// integral; DLMF 25.11.43), so that they are
///
/// `r*(zeta(m, c)*n**(m - 1) - (b - a)**(1 - m)/(m - 1)) + o(1)`
///
/// (at `b`, where `x - b` is negative, times `(-1)**m`, with `d`).
/// `Sum(n*cos(k/n)/k**2, (k, 1, n))` is `pi**2*n/6 - cos(1) - Si(1) +
/// o(1)` (`_riemann_sum_with_poles`).
fn riemann_sum_with_poles(
    f: &Basic,
    k: &Basic,
    lower: &Basic,
    upper: &Basic,
    n: &Basic,
) -> PolyResult<Option<Vec<MovingSum>>> {
    use crate::functions::elementary::exponential::log;
    use crate::functions::special::gamma_functions::digamma;
    let Some(shape) = riemann_shape(f, k, lower, upper, n)? else {
        return Ok(None);
    };
    let RiemannData { factor, g, x, a, b, .. } = shape;
    if is(&s2(&b, &a)?, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let below: Basic = expanded(&s2(lower, &m2(&a, n)?)?)?;
    let above: Basic = expanded(&s2(&m2(&b, n)?, upper)?)?;
    if [&below, &above]
        .iter()
        .any(|m| !is_real_number(m) || is(m, Predicate::nonnegative) != Some(true))
    {
        return Ok(None);
    }
    let mut h: Basic = g.clone();
    let mut logarithm: Basic = Basic::zero();
    let mut constant: Basic = Basic::zero();
    // the coefficients of n**(m - 1), m = 2, 3, ...
    let mut powers: std::collections::BTreeMap<i64, Basic> = std::collections::BTreeMap::new();
    for (point, margin, side) in [(&a, &below, 1i64), (&b, &above, -1i64)] {
        if is(margin, Predicate::positive) != Some(true) {
            continue;
        }
        let direction: &str = if side == 1 { "+" } else { "-" };
        let mut order: i64 = 0;
        for m in 1..=MAX_POLE_ORDER {
            if let Some(leading) = coefficient_at(&g, &x, point, direction, m)? {
                order = if is(&leading, Predicate::zero) != Some(true) {
                    m
                } else {
                    0
                };
                break;
            }
        }
        let mut rest: Basic = g.clone();
        for m in (1..=order).rev() {
            let Some(coefficient) = coefficient_at(&rest, &x, point, direction, m)? else {
                return Ok(None);
            };
            if is(&coefficient, Predicate::zero) == Some(true) {
                continue;
            }
            let part: Basic = d2(&coefficient, &pw(&s2(&x, point)?, &Basic::int(m))?)?;
            rest = s2(&rest, &part)?;
            h = s2(&h, &part)?;
            if m == 1 {
                logarithm = a2(&logarithm, &m2(&Basic::int(side), &coefficient)?)?;
                constant = a2(
                    &constant,
                    &m2(
                        &m2(&Basic::int(side), &coefficient)?,
                        &s2(&log(&s2(&b, &a)?)?, &digamma(margin)?)?,
                    )?,
                )?;
                continue;
            }
            let signed: Basic = m2(&Basic::int(side.pow(m as u32)), &coefficient)?;
            let previous: Basic = powers.get(&m).cloned().unwrap_or_else(Basic::zero);
            powers.insert(
                m,
                a2(
                    &previous,
                    &m2(
                        &signed,
                        &crate::functions::special::zeta_functions::zeta(&Basic::int(m), Some(margin))?,
                    )?,
                )?,
            );
            constant = s2(
                &constant,
                &d2(
                    &m2(&signed, &pw(&s2(&b, &a)?, &Basic::int(1 - m))?)?,
                    &Basic::int(m - 1),
                )?,
            )?;
        }
    }
    if logarithm == Basic::zero() && constant == Basic::zero() && powers.is_empty() {
        return Ok(None);
    }
    h = crate::polys::polytools::cancel(&crate::polys::rationaltools::together(&h, false, true)?, &[])?;
    let interval: Basic = crate::sets::sets::interval(&a, &b, false, false)?;
    let continuous: Option<bool> = crate::timeout::attempt_within(budget(), || {
        crate::assumptions::analysis::continuous_on(&h, &x, &interval)
    })?;
    if continuous != Some(true) && !removable_singularities(&h, &x, &a, &b, &below, &above)? {
        return Ok(None);
    }
    let data: RiemannData = RiemannData {
        factor: Basic::one(),
        g: h,
        x,
        a,
        b,
        proper: true,
    };
    let Some(value) = riemann_value(&data)? else {
        return Ok(None);
    };
    let mut pieces: Vec<MovingSum> = vec![MovingSum {
        factor: factor.clone(),
        value: a2(&value, &constant)?,
        exact: false,
    }];
    if logarithm != Basic::zero() {
        pieces.push(MovingSum {
            factor: m2(&factor, &log(n)?)?,
            value: logarithm,
            exact: true,
        });
    }
    for (m, coefficient) in &powers {
        if *coefficient != Basic::zero() {
            pieces.push(MovingSum {
                factor: m2(&factor, &pw(n, &Basic::int(m - 1))?)?,
                value: coefficient.clone(),
                exact: true,
            });
        }
    }
    Ok(Some(pieces))
}

/// The highest order of a pole at an end of a Riemann sum
/// (`_MAX_POLE_ORDER`).
const MAX_POLE_ORDER: i64 = 4;

/// The limit of `(x - point)**m*g` at `point` when it is a finite number,
/// else `None` (`_coefficient_at`).
fn coefficient_at(g: &Basic, x: &Basic, point: &Basic, direction: &str, m: i64) -> PolyResult<Option<Basic>> {
    let scaled: Basic = m2(&pw(&s2(x, point)?, &Basic::int(m))?, g)?;
    let found: Basic = match crate::core::limits::limit(&scaled, x, point, direction) {
        Ok(r) => r,
        Err(PolyError::NotImplemented(message)) if !message.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Ok(None)
        }
        Err(PolyError::Value(_) | PolyError::Pole(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if matches!(found.head(), Head::Limit) || found.has(x) || is(&found, Predicate::finite) != Some(true) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// A summand `f(k, n) = factor(n)*g(k/n)/n` whose sums over the points
/// `k/n` tend to `factor` times the integral of `g` over `(a, b)`; `proper`
/// when `g` is continuous on the closed interval (`_RiemannData`).
struct RiemannData {
    factor: Basic,
    g: Basic,
    x: Basic,
    a: Basic,
    b: Basic,
    proper: bool,
}

/// The summand as `factor(n)*g(k/n)/n` and the limits `a <= b` of the
/// ends of the points `k/n`, `g` with real parameters only; nothing is
/// said of the convergence of the sums (`proper` is not meant)
/// (`_riemann_shape`).
fn riemann_shape(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic, n: &Basic) -> PolyResult<Option<RiemannData>> {
    let (Some(a), Some(b)) = (limit_inf(&d2(lower, n)?, n)?, limit_inf(&d2(upper, n)?, n)?) else {
        return Ok(None);
    };
    if !is_real_number(&a) || !is_real_number(&b) || is(&s2(&b, &a)?, Predicate::nonnegative) != Some(true) {
        return Ok(None);
    }
    let x: Basic = crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0;
    let scaled: Basic = m2(n, &subs(f, k, &m2(n, &x)?)?)?;
    let mut split: Option<(Basic, Basic)> = None;
    for attempt_number in 0..3 {
        let candidate: Basic = match attempt_number {
            0 => scaled.clone(),
            1 => crate::polys::polytools::factor(&scaled, &[], false, true)?,
            _ => crate::simplify::simplify::simplify(&scaled, &crate::simplify::simplify::Options::default())?,
        };
        let (factor, g) = crate::core::expr::as_independent(&candidate, &x, false)?;
        if !g.has(n) {
            split = Some((factor, g));
            break;
        }
    }
    let Some((factor, g)) = split else {
        return Ok(None);
    };
    // real parameters: the sums converge at every value of them when g is continuous in x at every one
    let real_symbol =
        |s: &Basic| matches!(s.head(), Head::Symbol(_) | Head::Dummy(..)) && is(s, Predicate::real) == Some(true);
    if g.free_symbols().iter().any(|s| *s != x && !real_symbol(s)) {
        return Ok(None);
    }
    Ok(Some(RiemannData {
        factor,
        g,
        x,
        a,
        b,
        proper: false,
    }))
}

/// The Riemann sum of `moving_sum`, before its integral (`_riemann_data`).
fn riemann_data(f: &Basic, k: &Basic, lower: &Basic, upper: &Basic, n: &Basic) -> PolyResult<Option<RiemannData>> {
    let Some(shape) = riemann_shape(f, k, lower, upper, n)? else {
        return Ok(None);
    };
    let RiemannData { factor, g, x, a, b, .. } = shape;
    let parameters: bool = g.free_symbols().iter().any(|s| *s != x);
    // the points k/n of the sum lie in [a, b], or in a neighbourhood of it from some n on
    let below: Basic = s2(lower, &m2(&a, n)?)?;
    let above: Basic = s2(&m2(&b, n)?, upper)?;
    let mut inside: bool = true;
    for margin in [&below, &above] {
        let distance: Basic = expanded(margin)?;
        if distance.has(n) || is(&distance, Predicate::nonnegative) != Some(true) {
            inside = false;
        }
    }
    let margin: Basic = if inside {
        Basic::zero()
    } else {
        Basic::from_rational(crate::numbers::rat(1, 1000))
    };
    let domain: Basic = crate::sets::sets::interval(&s2(&a, &margin)?, &a2(&b, &margin)?, false, false)?;
    let continuous: Option<bool> = crate::timeout::attempt_within(budget(), || {
        crate::assumptions::analysis::continuous_on(&g, &x, &domain)
    })?;
    let mut proper: bool = true;
    if continuous != Some(true) {
        if inside && removable_singularities(&g, &x, &a, &b, &below, &above)? {
            // g is continuous on [a, b] once it has its limits at these points, which no k/n is
            return Ok(Some(RiemannData {
                factor,
                g,
                x,
                a,
                b,
                proper: true,
            }));
        }
        if parameters || !improper_riemann_sum(&g, &x, &a, &b, &below, &above)? {
            return Ok(None);
        }
        proper = false;
    }
    Ok(Some(RiemannData {
        factor,
        g,
        x,
        a,
        b,
        proper,
    }))
}

/// The integral of the Riemann sum, `None` when it is not found (or is not
/// finite) (`_riemann_value`).
fn riemann_value(data: &RiemannData) -> OptR {
    let (g, x, a, b) = (&data.g, &data.x, &data.a, &data.b);
    if a == b {
        return Ok(Some(Basic::zero()));
    }
    if let Some(by_poles) = integral_by_poles(g, x, a, b)? {
        return Ok(Some(by_poles));
    }
    // from the other end too: the integral of sin(pi*x)/(1 - x) over (0, 1), whose removable singularity is
    // at the upper end, is not found (in 5 s), that of sin(pi*x)/x is; the end where g is defined first
    let reflected: Basic = subs(g, x, &s2(&a2(a, b)?, x)?)?;
    let mirrored: Basic = crate::core::function::expand_with(
        &reflected,
        true,
        crate::core::function::Hints {
            log: false,
            trig: true,
            ..crate::core::function::Hints::DEFAULT
        },
    )?;
    // (the mirrored one over its denominator first: the terms of (cos(pi*x)**2 - 1)/x**2 have no integral
    // one by one, and the expanded form was not integrated)
    // (and with the sines and cosines of sums only expanded: cos(2 - 2*x) as cos(2)*cos(2*x) + sin(2)*sin(2*x),
    // not in powers of cos(x), which were not integrated over x**2)
    // (and the products and powers of sines and cosines as sums first: sin(1 - x)**2 and its pole part with
    // sin(1)**2 and sin(2) have the constants cos(2) and sin(2) in common then)
    let moved: Basic = reflected;
    let collected: Basic =
        collected_by_constants(&angle_sums_expanded(&crate::simplify::fu::tr8(&moved, true)?, x)?, x)?;
    let mut integrands: Vec<Basic> = vec![g.clone(), collected];
    if undefined_at(g, x, b)? && !undefined_at(g, x, a)? {
        integrands.reverse();
    }
    for other in [
        collected_by_constants(&angle_sums_expanded(&moved, x)?, x)?,
        collected_by_constants(&mirrored, x)?,
        mirrored,
    ] {
        if !integrands.contains(&other) {
            integrands.push(other);
        }
    }
    let mut found: Option<Basic> = None;
    for integrand in &integrands {
        let value: Option<Basic> = crate::timeout::attempt_within(budget(), || {
            crate::integrals::definite::definite_integral(
                integrand,
                x,
                a,
                b,
                &[],
                &crate::integrals::definite::Options::default(),
            )
        })?;
        let value: Option<Basic> = match value {
            Some(v) => Some(cases_of_a_real_parameter(&v, integrand, x, a, b)?),
            None => None,
        };
        if let Some(v) = value {
            if !crate::integrals::definite::is_unevaluated(&v) && !v.has(x) {
                found = Some(v);
                break;
            }
        }
    }
    let Some(value) = found else {
        return Ok(None);
    };
    if has_infinities(&value) {
        return Ok(None);
    }
    if g.free_symbols().iter().any(|s| s != x) {
        // the integral of a function which is continuous on [a, b] at every value of the parameters
        if !data.proper || !agrees_on_every_side(&value, g, x, a, b)? {
            return Ok(None);
        }
        return Ok(Some(value));
    }
    if !crate::core::assumptions::is_number(&value) || is(&value, Predicate::finite) != Some(true) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// The integral over `[a, b]` of `N(x)/D(x)`, `N` no rational function and
/// `D` a polynomial whose roots are real numbers outside `[a, b]`: by the
/// partial fractions of `1/D`, each term `N(x)/(x - p)**m` in the distance
/// from its pole, `cos(x)/(x + 1)` over `[0, 1]` as `(cos(1)*cos(u) +
/// sin(1)*sin(u))/u` over `[1, 2]` (the integrator found it in this form
/// only, after 100 s in the other one). `None` when the form is not this one
/// (`_integral_by_poles`).
fn integral_by_poles(g: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptR {
    use crate::core::expr::PolynomialKind;
    if g.free_symbols() != std::iter::once(x.clone()).collect() || is_of_kind(g, x, PolynomialKind::Rational) {
        return Ok(None);
    }
    let (numerator, denominator) = exponentials_above(crate::core::expr::as_numer_denom(g)?)?;
    let (free, dependent) = crate::core::expr::as_independent(&denominator, x, false)?;
    if !dependent.has(x) || !is_of_kind(&dependent, x, PolynomialKind::Polynomial) {
        return Ok(None);
    }
    let Some(parts) = inverse_apart(&dependent, x)? else {
        return Ok(None);
    };
    let index: Basic = crate::core::symbol::Dummy::new("n", &[]).0;
    let positive = |u: &Basic, v: &Basic| -> PolyResult<bool> { Ok(is(&s2(u, v)?, Predicate::positive) == Some(true)) };
    let mut roots: Vec<(LinearRoot, bool)> = Vec::new();
    for term in crate::core::expr::terms_of(&parts) {
        // (of the form slope*n + shift with the slope 0)
        let Some(root) = linear_root(&term, x, &index)? else {
            return Ok(None);
        };
        let below: bool = positive(a, &root.shift)?;
        if !below && !positive(&root.shift, b)? {
            return Ok(None);
        }
        roots.push((root, below));
    }
    if roots
        .iter()
        .all(|(root, _)| is(&root.shift, Predicate::zero) == Some(true))
    {
        return Ok(None);
    }
    let mut total: Vec<Basic> = Vec::new();
    for (root, below) in &roots {
        let side: Basic = Basic::int(if *below { 1 } else { -1 });
        let order: Basic = Basic::int(root.order);
        let there: Basic = subs(&numerator, x, &a2(&root.shift, &m2(&side, x)?)?)?;
        let moved: Basic = d2(
            &crate::core::mul::mul(&[there, root.coefficient.clone(), pw(&side, &order)?])?,
            &m2(&free, &pw(x, &order)?)?,
        )?;
        let (low, high) = if *below {
            (s2(a, &root.shift)?, s2(b, &root.shift)?)
        } else {
            (s2(&root.shift, b)?, s2(&root.shift, a)?)
        };
        let integrand: Basic = collected_by_constants(&angle_sums_expanded(&moved, x)?, x)?;
        let value: Option<Basic> = crate::timeout::attempt_within(budget(), || {
            crate::integrals::definite::definite_integral(
                &integrand,
                x,
                &low,
                &high,
                &[],
                &crate::integrals::definite::Options::default(),
            )
        })?;
        match value {
            Some(v)
                if !crate::integrals::definite::is_unevaluated(&v)
                    && !v.has(x)
                    && is(&v, Predicate::finite) == Some(true) =>
            {
                total.push(v)
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(crate::core::add::add(&total)?))
}

/// `e` with `sin(c + u)` and `cos(c + u)`, `c` free of `x` and `u` not,
/// written by the addition formulas (`_angle_sums_expanded`).
pub fn angle_sums_expanded(e: &Basic, x: &Basic) -> R {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.preorder() {
        let is_sin: bool = node.is_function(Function::Sin);
        if !is_sin && !node.is_function(Function::Cos) {
            continue;
        }
        let argument: &Basic = &node.args()[0];
        let (constant, moving) =
            crate::core::expr::as_independent(&crate::core::function::expand_method(argument)?, x, true)?;
        if constant == Basic::zero() || moving == Basic::zero() {
            continue;
        }
        let value: Basic = if is_sin {
            a2(
                &m2(&sin(&constant)?, &cos(&moving)?)?,
                &m2(&cos(&constant)?, &sin(&moving)?)?,
            )?
        } else {
            s2(
                &m2(&cos(&constant)?, &cos(&moving)?)?,
                &m2(&sin(&constant)?, &sin(&moving)?)?,
            )?
        };
        rules.insert(node, value);
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// A quotient `(numerator, denominator)` with the exponential factors of its
/// denominator above: `(exp(-x) - 1)/x` has an integral which is found, `(1 -
/// exp(x))/(x*exp(x))` was not integrated (`_exponentials_above`).
fn exponentials_above(quotient: (Basic, Basic)) -> PolyResult<(Basic, Basic)> {
    let (mut numerator, mut denominator) = quotient;
    for factor in crate::core::expr::factors_of(&denominator) {
        if factor.is_function(Function::Exp) {
            numerator = d2(&numerator, &factor)?;
            denominator = d2(&denominator, &factor)?;
        }
    }
    Ok((numerator, denominator))
}

/// `e` as `sum(c*N_c)/D` with `N/D` its numerator and denominator and the
/// terms of `N` collected by their constant factors `c` which are not
/// rational numbers: `(cos(1)*(cos(x) - 1) + sin(1)*(sin(x) - x))/x**2`,
/// whose two parts have integrals over `(0, 1)` (`cos(1)*cos(x)/x**2`,
/// `sin(1)*sin(x)/x**2`, `-sin(1)/x` and `-cos(1)/x**2` have none)
/// (`_collected_by_constants`).
pub fn collected_by_constants(e: &Basic, x: &Basic) -> R {
    let quotient: Basic = crate::polys::rationaltools::together(e, false, true)?;
    let (numerator, denominator) = exponentials_above(crate::simplify::radsimp::fraction(&quotient)?)?;
    let denominator: Basic = crate::core::function::expand_method(&denominator)?;
    // (the groups in the order of their first term, as Python's dict)
    let mut groups: Vec<(Basic, Basic)> = Vec::new();
    for term in crate::core::expr::terms_of(&crate::core::function::expand_method(&numerator)?) {
        let (constant, moving) = crate::core::expr::as_independent(&term, x, false)?;
        let (number, rest) = crate::core::expr::as_coeff_mul(&constant);
        let part: Basic = m2(&number, &moving)?;
        match groups.iter_mut().find(|(r, _)| *r == rest) {
            Some(entry) => entry.1 = a2(&entry.1, &part)?,
            None => groups.push((rest, a2(&Basic::zero(), &part)?)),
        }
    }
    let mut total: Basic = Basic::zero();
    for (rest, group) in &groups {
        total = a2(&total, &m2(rest, &d2(group, &denominator)?)?)?;
    }
    Ok(total)
}

fn undefined_at(g: &Basic, x: &Basic, point: &Basic) -> PolyResult<bool> {
    Ok(has_infinities(&subs(g, x, point)?))
}

/// The values of the real symbol `t` at which `condition` fails when it is
/// a conjunction of `Abs(arg(E**m)) <= 0` with `E` real and linear in `t`
/// and `m` an even integer which is not 0 (the power is positive unless
/// `E` is 0, where it is 0 or infinite): the zeros of the `E`; `None` for
/// another condition (`_nonzero_points`).
fn nonzero_points(condition: &Basic, t: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let parts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let mut points: Vec<Basic> = Vec::new();
    for part in &parts {
        if !matches!(part.head(), Head::Relational(crate::core::basic::RelOp::Le)) || part.args()[1] != Basic::zero() {
            return Ok(None);
        }
        let modulus: &Basic = &part.args()[0];
        if !modulus.is_function(Function::Abs) || !modulus.args()[0].is_function(Function::Arg) {
            return Ok(None);
        }
        let power: &Basic = &modulus.args()[0].args()[0];
        if !power.is_pow() {
            return Ok(None);
        }
        let Some(m) = power.args()[1].as_rational().filter(|_| {
            matches!(
                power.args()[1].head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            )
        }) else {
            return Ok(None);
        };
        let m: crate::numbers::Int = crate::numbers::numer(m);
        if m == crate::numbers::Int::ZERO || (m.clone() % crate::numbers::Int::from(2)) != crate::numbers::Int::ZERO {
            return Ok(None);
        }
        let base: &Basic = &power.args()[0];
        let slope: Basic = crate::core::function::diff(base, &[(t.clone(), 1)])?;
        let single: std::collections::BTreeSet<Basic> = std::iter::once(t.clone()).collect();
        if is(base, Predicate::real) != Some(true)
            || base.free_symbols() != single
            || slope.has(t)
            || is(&slope, Predicate::zero) != Some(false)
        {
            return Ok(None);
        }
        let point: Basic = crate::core::mul::neg(&d2(&subs(base, t, &Basic::zero())?, &slope)?)?;
        if crate::core::function::expand_method(&subs(base, t, &point)?)? != Basic::zero() {
            return Ok(None);
        }
        points.push(point);
    }
    Ok(Some(points))
}

/// `value`, an integral of `g` over `(a, b)`, without its unevaluated last
/// case when the cases before it cover every value of the one real
/// parameter `t` of `g`: equations `t = c` and then a case which only asks
/// that real linear expressions of `t` are not 0 ([`nonzero_points`]). A
/// zero which has no case of its own gets the integral at that value of
/// the parameter, unless the general case has that value there.
///
/// The integral of `(cos(t*x) - 1)/x**2` over `(0, 1)` comes as `-t*Si(t)
/// - cos(t) + 1` under `Abs(arg(t**(-2))) <= 0` and unevaluated otherwise,
/// that is at `t = 0`, where it is 0 (`_cases_of_a_real_parameter`).
fn cases_of_a_real_parameter(value: &Basic, g: &Basic, x: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::integrals::definite::is_unevaluated;
    let parameters: Vec<Basic> = g
        .free_symbols()
        .into_iter()
        .filter(|s| s != x && matches!(s.head(), Head::Symbol(_) | Head::Dummy(..)))
        .collect();
    if !matches!(value.head(), Head::Piecewise) || parameters.len() != 1 || value.args().len() < 2 {
        return Ok(value.clone());
    }
    let t: &Basic = &parameters[0];
    let pairs: Vec<&Basic> = value
        .args()
        .iter()
        .filter(|p| matches!(p.head(), Head::ExprCondPair))
        .collect();
    if pairs.len() != value.args().len() {
        return Ok(value.clone());
    }
    let last: &Basic = pairs[pairs.len() - 1];
    if !matches!(last.args()[1].head(), Head::BooleanTrue) || !is_unevaluated(&last.args()[0]) {
        return Ok(value.clone());
    }
    let general: &Basic = pairs[pairs.len() - 2];
    let (general_expr, general_cond) = (&general.args()[0], &general.args()[1]);
    let Some(points) = nonzero_points(general_cond, t)? else {
        return Ok(value.clone());
    };
    if is_unevaluated(general_expr) {
        return Ok(value.clone());
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let mut covered: Vec<Basic> = Vec::new();
    for pair in &pairs[..pairs.len() - 2] {
        let (expr, condition) = (&pair.args()[0], &pair.args()[1]);
        if !matches!(condition.head(), Head::Relational(crate::core::basic::RelOp::Eq))
            || condition.args()[0] != *t
            || is_unevaluated(expr)
        {
            return Ok(value.clone());
        }
        let point: &Basic = &condition.args()[1];
        if crate::core::logic::is_boolean(point) || !point.free_symbols().is_empty() {
            return Ok(value.clone());
        }
        covered.push(point.clone());
        cases.push((expr.clone(), condition.clone()));
    }
    for point in &points {
        if covered.contains(point) {
            continue;
        }
        let at_point: Basic = subs(g, t, point)?;
        let special: Option<Basic> = crate::timeout::attempt_within(budget(), || {
            crate::integrals::definite::definite_integral(
                &at_point,
                x,
                a,
                b,
                &[],
                &crate::integrals::definite::Options::default(),
            )
        })?;
        let Some(special) = special else {
            return Ok(value.clone());
        };
        if is_unevaluated(&special) || special.has(x) || is(&special, Predicate::finite) != Some(true) {
            return Ok(value.clone());
        }
        let there: Basic = subs(general_expr, t, point)?;
        if there != special {
            cases.push((special, crate::core::relational::eq(t, point)?));
        }
        covered.push(point.clone());
    }
    if cases.is_empty() {
        return Ok(general_expr.clone());
    }
    cases.push((general_expr.clone(), Basic::atom(Head::BooleanTrue)));
    crate::functions::elementary::piecewise::piecewise(&cases)
}

/// Whether `value` has the values of a quadrature of `g` over `(a, b)` at
/// samples of the parameters on each side of 0 which their assumptions
/// allow.
///
/// The integral of `(exp(t*x) - 1)/x` over `(0, 1)` for a real `t` came as
/// `Ei(t) - log(t) - EulerGamma`, which is right for a positive `t` only
/// (`log(Abs(t))`; SymPy 1.14 answers the same): a closed form in a
/// parameter is not taken where it was not compared
/// (`_agrees_on_every_side`).
fn agrees_on_every_side(value: &Basic, g: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let mut parameters: Vec<Basic> = g
        .free_symbols()
        .into_iter()
        .filter(|s| s != x && matches!(s.head(), Head::Symbol(_) | Head::Dummy(..)))
        .collect();
    let name = |s: &Basic| -> String {
        match s.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => s.to_string(),
        }
    };
    parameters.sort_by_key(|s| name(s));
    let undecided: Vec<Basic> = parameters
        .into_iter()
        .filter(|s| is(s, Predicate::positive).is_none() && is(s, Predicate::negative).is_none())
        .collect();
    if undecided.len() > 3 {
        return Ok(false);
    }
    for mask in 0..(1usize << undecided.len()) {
        let mut sides: Vec<Basic> = Vec::new();
        for (i, s) in undecided.iter().enumerate() {
            sides.push(if (mask >> i) & 1 == 1 {
                crate::core::relational::gt(s, &Basic::zero())?
            } else {
                crate::core::relational::lt(s, &Basic::zero())?
            });
        }
        let verdict: Option<bool> = crate::timeout::attempt_within(budget(), || {
            crate::integrals::definite::verify_numerically(value, g, x, a, b, &sides, 2, &[])
        })?
        .flatten();
        if verdict != Some(true) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `g` is continuous on `[a, b]` but for removable singularities at
/// points which no `k/n` of the sum is, at every value of its real
/// parameters: `sin(t*x)/x` at `x = 0` for the sums over `k` from 1 on
/// (`Sum(sin(k*t/n)/k, (k, 1, n))` tends to `Si(t)`).
///
/// `g = N/D` with `N` and its first derivatives continuous on `[a, b]`;
/// the factors of `D` do not vanish there, or are powers of polynomials in
/// `x` with numerical coefficients, whose real zeros `c` in `[a, b]`, of
/// the multiplicity `m` in `D`, are found; `N` and its derivatives of the
/// orders below `m` vanish at `c` identically in the parameters, so that
/// `N/(x - c)**m` is continuous there by Taylor's formula with the
/// integral remainder (`N` has `m` continuous derivatives). A point `c` is
/// an end which the points of the sum keep off (a positive distance over
/// `n`) or an irrational number inside (the `k/n` are rational; at a
/// rational point the summand is undefined for some `n`). The Riemann sums
/// of the continuous extension of `g` tend to its integral
/// (`_removable_singularities`).
fn removable_singularities(
    g: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    below: &Basic,
    above: &Basic,
) -> PolyResult<bool> {
    use crate::assumptions::analysis::{continuous_on, is_rational_in, real_zeros_in};
    if is(&s2(b, a)?, Predicate::positive) != Some(true) {
        return Ok(false);
    }
    let margins: [Basic; 2] = [expanded(below)?, expanded(above)?];
    if margins
        .iter()
        .any(|m| !is_real_number(m) || is(m, Predicate::nonnegative) != Some(true))
    {
        return Ok(false);
    }
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(g, false, true)?)?;
    let closed: Basic = crate::sets::sets::interval(a, b, false, false)?;
    let mut orders: Vec<(Basic, i64)> = Vec::new();
    let made: Vec<Basic> = if denominator.is_mul() {
        denominator.args().to_vec()
    } else {
        vec![denominator.clone()]
    };
    for factor in &made {
        let reciprocal: Basic = d2(&Basic::one(), factor)?;
        if crate::timeout::attempt_within(budget(), || continuous_on(&reciprocal, x, &closed))? == Some(true) {
            continue;
        }
        let (base, exponent) = crate::core::expr::as_base_exp(factor)?;
        let single: std::collections::BTreeSet<Basic> = std::iter::once(x.clone()).collect();
        let power: Option<i64> = exponent
            .as_rational()
            .filter(|_| {
                matches!(
                    exponent.head(),
                    Head::Rational {
                        integer_class: true,
                        ..
                    }
                )
            })
            .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok());
        let Some(power) = power.filter(|p| *p > 0) else {
            return Ok(false);
        };
        if base.free_symbols() != single || !is_rational_in(&base, x) {
            return Ok(false);
        }
        let (known, zeros) = real_zeros_in(&base, x, &closed)?;
        if !known || zeros.is_empty() {
            return Ok(false);
        }
        for c in &zeros {
            let mut multiplicity: i64 = 0;
            let mut derivative: Basic = base.clone();
            loop {
                let at: Basic = crate::core::function::expand_method(&subs(&derivative, x, c)?)?;
                if is(&at, Predicate::zero) != Some(true) {
                    if is(&at, Predicate::zero).is_some() {
                        break;
                    }
                    let Some(number) = crate::numeric::reliable_value(&at, 20, &[]) else {
                        return Ok(false);
                    };
                    let (re, im) = crate::core::evalf::parts(&number);
                    let zero = crate::core::evalf::Real::ZERO;
                    if re == zero && im == zero {
                        return Ok(false);
                    }
                    break;
                }
                multiplicity += 1;
                derivative = crate::core::function::diff(&derivative, &[(x.clone(), 1)])?;
            }
            if multiplicity == 0 {
                return Ok(false);
            }
            match orders.iter_mut().find(|(point, _)| point == c) {
                Some(entry) => entry.1 += multiplicity * power,
                None => orders.push((c.clone(), multiplicity * power)),
            }
        }
    }
    if orders.is_empty() {
        return Ok(false);
    }
    for (c, _) in &orders {
        if c == a {
            if is(&margins[0], Predicate::positive) != Some(true) {
                return Ok(false);
            }
        } else if c == b {
            if is(&margins[1], Predicate::positive) != Some(true) {
                return Ok(false);
            }
        } else if is(c, Predicate::rational) != Some(false) {
            return Ok(false);
        }
    }
    let highest: i64 = orders.iter().map(|(_, m)| *m).max().unwrap_or(0);
    let mut derivative: Basic = numerator;
    for j in 0..=highest {
        if crate::timeout::attempt_within(budget(), || continuous_on(&derivative, x, &closed))? != Some(true) {
            return Ok(false);
        }
        for (c, m) in &orders {
            if j < *m {
                let at: Basic = subs(&derivative, x, c)?;
                if is(&at, Predicate::zero) != Some(true)
                    && is(
                        &crate::simplify::simplify::simplify(&at, &crate::simplify::simplify::Options::default())?,
                        Predicate::zero,
                    ) != Some(true)
                {
                    return Ok(false);
                }
            }
        }
        derivative = crate::core::function::diff(&derivative, &[(x.clone(), 1)])?;
    }
    Ok(true)
}

/// Whether the sums of `g(k/n)/n` over the points `k/n` from `a + below/n`
/// to `b - above/n` tend to the improper integral of `g` over `(a, b)`
/// (`_improper_riemann_sum`): `g` is continuous on the interval without
/// one end or both, the points keep a positive distance over `n` from an
/// end which is left out, and `g` is monotone next to it.
fn improper_riemann_sum(g: &Basic, x: &Basic, a: &Basic, b: &Basic, below: &Basic, above: &Basic) -> PolyResult<bool> {
    let step: Basic = Basic::from_rational(crate::numbers::rat(1, 1000));
    let width: Basic = s2(&s2(b, a)?, &m2(&Basic::int(2), &step)?)?;
    if is(&width, Predicate::positive) != Some(true) {
        return Ok(false);
    }
    let margins: [Basic; 2] = [expanded(below)?, expanded(above)?];
    if margins
        .iter()
        .any(|m| m.has(x) || !is_real_number(m) || is(m, Predicate::nonnegative) != Some(true))
    {
        return Ok(false);
    }
    let derivative: Basic = crate::core::function::diff(g, &[(x.clone(), 1)])?;
    for (open_a, open_b) in [(true, false), (false, true), (true, true)] {
        if (open_a && is(&margins[0], Predicate::positive) != Some(true))
            || (open_b && is(&margins[1], Predicate::positive) != Some(true))
        {
            continue;
        }
        let domain: Basic = crate::sets::sets::interval(a, b, open_a, open_b)?;
        let continuous: Option<bool> =
            crate::timeout::attempt_within(budget(), || crate::assumptions::analysis::continuous_on(g, x, &domain))?;
        if continuous != Some(true) {
            continue;
        }
        let mut ends: Vec<Basic> = Vec::new();
        if open_a {
            ends.push(crate::sets::sets::interval(a, &a2(a, &step)?, true, false)?);
        }
        if open_b {
            ends.push(crate::sets::sets::interval(&s2(b, &step)?, b, false, true)?);
        }
        let mut monotone: bool = true;
        for end in &ends {
            let signs = crate::timeout::attempt_within(budget(), || {
                crate::assumptions::analysis::sign_on(&derivative, x, end, 1)
            })?
            .flatten();
            match signs {
                None => monotone = false,
                Some(s) if s.contains(&1) && s.contains(&-1) => monotone = false,
                Some(_) => {}
            }
        }
        if monotone {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether a sum with a replaced one inside is left (`_has_unreplaced`).
fn has_unreplaced(expr: &Basic) -> bool {
    sum_atoms(expr).iter().any(|node| {
        node.free_symbols()
            .iter()
            .any(|s| matches!(s.head(), Head::Dummy(d, _) if d.name == "s"))
    })
}

/// The polynomial `p` in the constants as its coefficients, functions of
/// `n`, by monomial; `None` when it is not one (`_by_monomials`).
fn by_monomials(p: &Basic, constants: &[Basic], n: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for term in crate::core::expr::terms_of(&expanded(p)?) {
        let has_constant = |e: &Basic| constants.iter().any(|c| e.has(c));
        let (coefficient, monomial): (Basic, Basic) = if term.is_mul() {
            let (dependent, independent): (Vec<Basic>, Vec<Basic>) = crate::core::expr::factors_of(&term)
                .into_iter()
                .partition(|f| has_constant(f));
            (crate::core::mul::mul(&independent)?, crate::core::mul::mul(&dependent)?)
        } else if has_constant(&term) {
            (Basic::one(), term.clone())
        } else {
            (term.clone(), Basic::one())
        };
        if monomial.has(n) || !is_monomial_in(&monomial, constants)? {
            return Ok(None);
        }
        match found.iter_mut().find(|(m, _)| *m == monomial) {
            Some(entry) => entry.1 = a2(&entry.1, &coefficient)?,
            None => found.push((monomial, coefficient)),
        }
    }
    Ok(Some(found.into_iter().filter(|(_, c)| *c != Basic::zero()).collect()))
}

/// Whether a product of factors with the constants is a monomial in them.
fn is_monomial_in(monomial: &Basic, constants: &[Basic]) -> PolyResult<bool> {
    for factor in crate::core::expr::factors_of(monomial) {
        if factor == Basic::one() {
            continue;
        }
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        if !constants.contains(&base)
            || !exponent.is_integer_value()
            || is(&exponent, Predicate::positive) != Some(true)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The sign (1, -1) of an expression in the constants which is not zero at
/// their values, 0 when it is not known (`_constant_sign`).
fn constant_sign(e: &Basic, values: &[(Basic, Basic)]) -> PolyResult<i32> {
    if is(e, Predicate::positive) == Some(true) {
        return Ok(1);
    }
    if is(e, Predicate::negative) == Some(true) {
        return Ok(-1);
    }
    let rules: std::collections::HashMap<Basic, Basic> = values.iter().cloned().collect();
    let value = crate::timeout::attempt_within(budget(), || {
        let at: Basic = crate::core::function::xreplace_evaluated(e, &rules)?;
        Ok(crate::numeric::reliable_value(&at, 15, &[]))
    })?
    .flatten();
    let Some(value) = value else {
        return Ok(0);
    };
    let (re, im) = crate::core::evalf::parts(&value);
    let zero = crate::core::evalf::Real::ZERO;
    if im != zero {
        return Ok(0);
    }
    Ok(if re > zero {
        1
    } else if re < zero {
        -1
    } else {
        0
    })
}

fn is_finite_limit(found: &Option<Basic>, n: &Basic) -> bool {
    match found {
        None => false,
        Some(f) => {
            !matches!(f.head(), Head::AccumBounds)
                && !f.has(n)
                && crate::core::assumptions::is_number(f)
                && is(f, Predicate::finite) == Some(true)
        }
    }
}

/// The limit of an expression whose convergent sums are replaced by
/// constants `s` (their partial sums are `s + o(1)`), `None` when it is not
/// found (`_limit_with_constants`): a quotient of polynomials in the
/// constants whose coefficients have finite limits after division by one
/// coefficient of the denominator, the limit of the denominator not zero,
/// is the quotient of the limits; one term with an infinite coefficient
/// over one term is the infinity of the sign of the quotient of the
/// monomials.
fn limit_with_constants(sums: &Sums, n: &Basic, trials: usize, depth: usize) -> OptR {
    let mut sorted: Vec<(Basic, Basic)> = sums.values.clone();
    sorted.sort_by_key(|(c, _)| match c.head() {
        Head::Dummy(_, index) => *index,
        _ => 0,
    });
    let constants: Vec<Basic> = sorted.iter().map(|(c, _)| c.clone()).collect();
    let rules: std::collections::HashMap<Basic, Basic> = sums.values.iter().cloned().collect();
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&sums.expr)?;
    let (Some(top), Some(bottom)) = (
        by_monomials(&numerator, &constants, n)?,
        by_monomials(&denominator, &constants, n)?,
    ) else {
        return Ok(None);
    };
    if bottom.is_empty() {
        return Ok(None);
    }
    if top.is_empty() {
        return Ok(Some(Basic::zero()));
    }
    let mut normalisers: Vec<Basic> = Vec::new();
    for (_, coefficient) in &bottom {
        if !normalisers.contains(coefficient) {
            normalisers.push(coefficient.clone());
        }
    }
    'normalisers: for normaliser in &normalisers {
        let mut parts: [Vec<Basic>; 2] = [Vec::new(), Vec::new()];
        for (target, source) in parts.iter_mut().zip([&top, &bottom]) {
            for (monomial, coefficient) in source {
                let quotient: Basic = d2(coefficient, normaliser)?;
                let found: Option<Basic> = if !quotient.has(n) {
                    Some(quotient)
                } else {
                    limit_seq_of(&quotient, Some(n), trials, depth + 1)?
                };
                if !is_finite_limit(&found, n) {
                    continue 'normalisers;
                }
                target.push(m2(&found.expect("finite"), monomial)?);
            }
        }
        let [above, below] = parts;
        let limit_below: Basic = crate::core::add::add(&below)?;
        if is(&limit_below, Predicate::zero) != Some(false) && constant_sign(&limit_below, &sums.values)? == 0 {
            continue;
        }
        let quotient: Basic = d2(&crate::core::add::add(&above)?, &limit_below)?;
        return Ok(Some(crate::core::function::xreplace_evaluated(&quotient, &rules)?));
    }
    if bottom.len() == 1 {
        // one term with an infinite coefficient, the others with finite ones (log(n) + s, the sums of
        // cos(k/n)/k: the sums with a pole at an end of the points k/n)
        let (m2_, c2) = &bottom[0];
        let mut infinite: Vec<(Basic, Basic)> = Vec::new();
        for (m1, c1) in &top {
            let found: Option<Basic> = limit_seq_of(&d2(c1, c2)?, Some(n), trials, depth + 1)?;
            match &found {
                Some(f) if matches!(f.head(), Head::Infinity | Head::NegativeInfinity) => {
                    infinite.push((m1.clone(), f.clone()));
                }
                _ => {
                    if !is_finite_limit(&found, n) {
                        return Ok(None);
                    }
                }
            }
        }
        if infinite.len() == 1 {
            let (m1, f) = &infinite[0];
            let sign: i32 = constant_sign(m1, &sums.values)? * constant_sign(m2_, &sums.values)?;
            if sign != 0 {
                return Ok(Some(if sign > 0 { f.clone() } else { crate::core::mul::neg(f)? }));
            }
        }
    }
    Ok(None)
}

/// The limit of `Sum(f(k), (k, a, n))` by itself when it is a
/// trigonometric series with a closed form (`_fourier_series`):
/// `Sum(cos(k*x)/k, (k, 1, n))` tends to `-log(2*abs(sin(x/2)))`, and to
/// infinity where `x` is a multiple of `2*pi`.
fn fourier_series(expr: &Basic, n: &Basic) -> OptR {
    if !matches!(expr.head(), Head::Sum) {
        return Ok(None);
    }
    let lims = crate::concrete::expr_with_limits::limits(expr);
    if lims.len() != 1 {
        return Ok(None);
    }
    let (k, lower, upper) = &lims[0];
    let function: &Basic = &expr.args()[0];
    if upper != n || function.has(n) || k == n {
        return Ok(None);
    }
    crate::concrete::fouriersums::fourier_series_sum(function, k, lower)
}

/// `expr.doit()`, or `expr` when the summation meets a domain of
/// polynomials without the operation it needs (a term with `sqrt(2)` in a shift:
/// `CoercionFailed` came out of `limit_seq`) (`_summed`).
fn summed(expr: &Basic) -> R {
    match crate::core::function::doit(expr) {
        Ok(done) => Ok(done),
        Err(PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_)) => Ok(expr.clone()),
        Err(e) => Err(e),
    }
}

/// The limit of `closed`, a closed form of sums, with its polygamma functions
/// of an argument which tends to `-oo` written by [`polygamma_at`]; `None`
/// when one of them is not (their limit was taken as that of `log`: the closed
/// form of `Sum(n/((k + n)*(k - n + 1/3)), (k, 1, 2*n))`, with `polygamma(0,
/// 4/3 - n)`, gave `-log(3)/2` without the term `sqrt(3)*pi/6` of the pole at
/// `k = n - 1/3`) (`_limit_of_closed_form`).
fn limit_of_closed_form(closed: &Basic, n: &Basic) -> OptR {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in closed.atoms(Some(&|e: &Basic| {
        matches!(
            e.head(),
            Head::Function(Function::PolyGamma | Function::DiGamma | Function::TriGamma)
        )
    })) {
        if !node.has(n) {
            continue;
        }
        let (order, argument): (Basic, &Basic) = match node.head() {
            Head::Function(Function::PolyGamma) => (node.args()[0].clone(), &node.args()[1]),
            Head::Function(Function::DiGamma) => (Basic::zero(), &node.args()[0]),
            _ => (Basic::one(), &node.args()[0]),
        };
        if let Some((slope, _)) = real_linear(argument, n)? {
            if is(&slope, Predicate::positive) == Some(true) {
                continue;
            }
        }
        let order: Option<i64> = if crate::core::expr::is_integer_class(&order) {
            order
                .as_rational()
                .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
        } else {
            None
        };
        let Some(order) = order.filter(|m| *m >= 0) else {
            return Ok(None);
        };
        let Some(reflected) = polygamma_at(order, argument, n)? else {
            return Ok(None);
        };
        rules.insert(node.clone(), reflected);
    }
    if rules.is_empty() {
        return limit_inf(closed, n);
    }
    limit_inf(&crate::core::function::xreplace_evaluated(closed, &rules)?, n)
}

/// The limit of `a(n)**x(n)` with `n*x(n)` tending to a number `c` (not 0) and
/// `a(n) > 0`, by the quotients of consecutive terms: when `a(n + 1)/a(n)`
/// tends to `r`, `a(n)**(1/n)` tends to `r` (Cauchy's theorem on the n-th
/// roots, d'Alembert's quotients), and the sequence to `r**c`. `None` when it
/// is not of this form or the limit of the quotients is not found. The quotient
/// of gamma functions loses the exponential of `loggamma` which made Gruntz's
/// algorithm give `oo` for `(n**n/n!)**(1/n)`, whose limit is `E`
/// (`_root_by_ratio`).
fn root_by_ratio(expr: &Basic, n: &Basic, trials: usize, depth: usize) -> OptR {
    use crate::core::assumptions::is_number;
    if !expr.is_pow() {
        return Ok(None);
    }
    let (a, x) = (&expr.args()[0], &expr.args()[1]);
    if !x.has(n) || !a.has(n) || is(a, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    let Some(c) = limit_inf(&m2(n, x)?, n)? else {
        return Ok(None);
    };
    if !is_number(&c) || is(&c, Predicate::finite) != Some(true) || is(&c, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let next: Basic = subs(a, n, &a2(n, &Basic::one())?)?;
    let ratio: Basic = crate::simplify::gammasimp::gammasimp_generic(&d2(&next, a)?)?;
    let Some(r) = limit_seq_of(&ratio, Some(n), trials, depth + 1)? else {
        return Ok(None);
    };
    if has_accum_bounds(&r) || !is_number(&r) || is(&r, Predicate::extended_nonnegative) != Some(true) {
        return Ok(None);
    }
    let positive: bool = is(&c, Predicate::positive) == Some(true);
    let negative: bool = is(&c, Predicate::negative) == Some(true);
    if matches!(r.head(), Head::Infinity) {
        return Ok(if positive {
            Some(r)
        } else if negative {
            Some(Basic::zero())
        } else {
            None
        });
    }
    if is(&r, Predicate::zero) == Some(true) {
        return Ok(if positive {
            Some(Basic::zero())
        } else if negative {
            Some(Basic::oo())
        } else {
            None
        });
    }
    Ok(Some(pw(&r, &c)?))
}

fn has_gamma(e: &Basic) -> bool {
    e.preorder().iter().any(|node| node.is_function(Function::Gamma))
}

fn limit_seq_trials(expr: &Basic, n: &Basic, trials: usize, depth: usize) -> OptR {
    let mut expr: Basic = expr.clone();
    if !has_sum(&expr) && has_gamma(&expr) {
        // not SymPy's: n-th roots of gamma functions by the quotients of consecutive terms
        if let Some(root) = root_by_ratio(&expr, n, trials, depth)? {
            return Ok(Some(root));
        }
    }
    if has_sum(&expr) {
        // not SymPy's: a trigonometric series by itself, with the cases where it diverges
        if let Some(series) = fourier_series(&expr, n)? {
            return Ok(Some(series));
        }
        // the sums which are factors by their last terms
        if let Some(equivalent) = asymptotic_factors(&expr, n)? {
            if !has_sum(&equivalent) {
                if let Some(result) = limit_inf(&crate::simplify::gammasimp::gammasimp_generic(&equivalent)?, n)? {
                    return Ok(Some(result));
                }
            }
        }
        // and the sums with a closed form
        let closed: Basic = summed(&with_trigonometric_sums(&expr)?)?;
        if !has_sum(&closed) {
            if let Some(result) = limit_of_closed_form(&closed, n)? {
                return Ok(Some(result));
            }
        }
        // not SymPy's: the sums by their Euler-Maclaurin expansions, with their constants (zeta values,
        // Stieltjes constants, derivatives of zeta)
        if let Some(result) = limit_by_euler_maclaurin(&expr, n)? {
            return Ok(Some(result));
        }
        // and the convergent sums are constants in the limit. The quotient of
        // the differences below is the limit only when the denominator is
        // unbounded (Stolz and Cesaro): on a quotient of convergent sums it
        // gave the limit of the quotient of their terms, so that nothing
        // else is tried on them
        let sums: Sums = split_sums(&expr, n)?;
        if !sums.values.is_empty() || (sums.expr != expr && !has_sum(&sums.expr)) {
            // (every sum may be replaced by a closed form without a constant: polygamma_sum)
            return if sums.undecided {
                Ok(None)
            } else {
                limit_with_constants(&sums, n, trials, depth)
            };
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
            if let Some(result) = limit_of_closed_form(&expr, n)? {
                return Ok(if differenced && has_accum_bounds(&result) {
                    None
                } else {
                    Some(result)
                });
            }
        }
        let (num, den) = crate::core::expr::as_numer_denom(&expr)?;
        if !den.has(n) || !num.has(n) {
            return limit_of_closed_form(&summed(&expr)?, n);
        }
        if has_sum(&expr) {
            if !monotone_unbounded(&den, n)? {
                return Ok(None);
            }
            differenced = true;
        } else if limit_inf(&den, n)?
            .is_some_and(|bound| crate::core::expr::is(&bound, Predicate::finite) == Some(true))
        {
            // not SymPy's: nor without sums when the denominator is bounded: fibonacci(n)**(1/n) has the
            // numerator (GoldenRatio**(2*n) + 1)**(1/n) and the denominator ((2*GoldenRatio - 1)*
            // GoldenRatio**n)**(1/n), which tends to GoldenRatio, and its limit was 0, that of the quotient of
            // the differences (SymPy has the same)
            return Ok(None);
        }
        let one: Basic = Basic::one();
        let num: Basic = difference_delta(&crate::core::function::expand_method(&num)?, n, &one)?;
        let den: Basic = difference_delta(&crate::core::function::expand_method(&den)?, n, &one)?;
        expr = crate::simplify::gammasimp::gammasimp_generic(&d2(&num, &den)?)?;
        if !has_sum(&expr) {
            if let Some(result) = limit_of_closed_form(&expr, n)? {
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

/// A sequence is not split into more classes of its index than this
/// (`_MAX_CLASSES`).
const MAX_CLASSES: i64 = 24;

fn simplified(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}

/// Whether two limits are the same number: equal, or with a difference which
/// simplifies to 0 (the even and the odd terms of
/// `fibonacci(n + 1)/fibonacci(n)` both tend to `GoldenRatio`, written in two
/// ways) (`_same_value`).
fn same_value(a: &Basic, b: &Basic) -> PolyResult<bool> {
    use crate::core::accumbounds::is_bounds;
    use crate::core::expr::is_comparable;
    if a == b {
        return Ok(true);
    }
    if is_bounds(a) || is_bounds(b) || !is_comparable(a) || !is_comparable(b) {
        return Ok(false);
    }
    Ok(simplified(&s2(a, b)?)? == Basic::zero())
}

/// The limit of a sequence whose classes of the index have the limits
/// `values`: the common one, else the bounds of all of them (bounds of a
/// class included); `None` when they are not compared
/// (`_bounds_of_the_classes`).
fn bounds_of_the_classes(values: &[Basic]) -> OptR {
    if values.iter().all(|value| *value == values[0]) {
        return Ok(Some(values[0].clone()));
    }
    let mut same: bool = true;
    for value in values {
        same = same && same_value(value, &values[0])?;
    }
    if same {
        return Ok(Some(simplified(&values[0])?));
    }
    let mut lows: Vec<Basic> = Vec::new();
    let mut highs: Vec<Basic> = Vec::new();
    for value in values {
        let (low, high): (Basic, Basic) = if crate::core::accumbounds::is_bounds(value) {
            (value.args()[0].clone(), value.args()[1].clone())
        } else {
            (value.clone(), value.clone())
        };
        if !crate::core::expr::is_comparable(&low) || !crate::core::expr::is_comparable(&high) {
            return Ok(None);
        }
        lows.push(low);
        highs.push(high);
    }
    let lo: Basic = crate::functions::elementary::miscellaneous::min_(&lows)?;
    let hi: Basic = crate::functions::elementary::miscellaneous::max_(&highs)?;
    Ok(Some(crate::core::accumbounds::accum_bounds(&lo, &hi)?))
}

fn is_product(node: &Basic) -> bool {
    matches!(node.head(), Head::Product)
}
fn has_product(e: &Basic) -> bool {
    e.preorder().iter().any(is_product)
}

/// `e` with the products over a range which depends on `n` in their closed
/// forms where they have one (`Product(1 + k/n, (k, 1, n))` is
/// `RisingFactorial(n + 1, n)/n**n`: its n-th root is then found by the
/// quotients of consecutive terms, [`root_by_ratio`]) (`_products_evaluated`).
fn products_evaluated(e: &Basic, n: &Basic) -> R {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.atoms(Some(&is_product)) {
        if !node.has(n) {
            continue;
        }
        let closed: Option<Basic> = crate::timeout::attempt_within(budget(), || crate::core::function::doit(&node))?;
        if let Some(closed) = closed.filter(|closed| !has_product(closed)) {
            rules.insert(node, closed);
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// `Product(f(k), (k, a, oo))` for `Product(f(k), (k, a, u(n)))` with `u`
/// tending to infinity, `f` free of `n`, positive from `a` on, and `f(k) - 1`
/// of one sign with a convergent sum: then the partial products tend to that
/// infinite product, which is not 0. `None` for another node
/// (`_infinite_product`).
fn infinite_product(node: &Basic, n: &Basic) -> OptR {
    if !is_product(node) {
        return Ok(None);
    }
    let lims = crate::concrete::expr_with_limits::limits(node);
    if lims.len() != 1 {
        return Ok(None);
    }
    let (k, lower, upper) = lims[0].clone();
    let f: &Basic = &node.args()[0];
    if f.has(n) || lower.has(n) || is(&lower, Predicate::integer) != Some(true) {
        return Ok(None);
    }
    if !limit_inf(&upper, n)?.is_some_and(|bound| matches!(bound.head(), Head::Infinity)) {
        return Ok(None);
    }
    let j: Basic =
        crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    let shifted: Basic = subs(f, &k, &a2(&lower, &j)?)?;
    let step: Basic = s2(&shifted, &Basic::one())?;
    if is(&shifted, Predicate::positive) != Some(true)
        || (is(&step, Predicate::positive) != Some(true) && is(&step, Predicate::negative) != Some(true))
    {
        return Ok(None);
    }
    if convergent(&s2(f, &Basic::one())?, &k, &lower)? != Some(true) {
        return Ok(None);
    }
    Ok(Some(crate::concrete::expr_with_limits::node(
        Head::Product,
        f,
        &[(k, lower, Basic::oo())],
    )?))
}

/// `e` with the convergent products of [`infinite_product`] which are factors
/// (or bases of powers with bounded exponents) replaced by the infinite
/// products (asymptotically equivalent factors); `None` when a product of `n`
/// stands elsewhere or does not converge (`_products_as_factors`).
fn products_as_factors(e: &Basic, n: &Basic) -> OptR {
    if !e.atoms(Some(&is_product)).iter().any(|node| node.has(n)) {
        return Ok(Some(e.clone()));
    }
    if is_product(e) {
        return infinite_product(e, n);
    }
    if e.is_mul() {
        let mut factors: Vec<Basic> = Vec::new();
        for a in e.args() {
            let Some(found) = products_as_factors(a, n)? else {
                return Ok(None);
            };
            factors.push(found);
        }
        return Ok(Some(crate::core::mul::mul(&factors)?));
    }
    if e.is_pow() && !has_product(&e.args()[1]) {
        let exponent: &Basic = &e.args()[1];
        let bound: Option<Basic> = if exponent.has(n) {
            limit_inf(exponent, n)?
        } else {
            Some(exponent.clone())
        };
        let bounded: bool =
            bound.is_some_and(|b| crate::core::assumptions::is_number(&b) && is(&b, Predicate::finite) == Some(true));
        if !bounded {
            return Ok(None);
        }
        return Ok(match products_as_factors(&e.args()[0], n)? {
            None => None,
            Some(base) => Some(pw(&base, exponent)?),
        });
    }
    Ok(None)
}

/// `e` with the powers of negative numbers to an even or odd exponent written
/// with the positive base: `(-b)**m = (-1)**m*b**m` (the core keeps
/// `(-GoldenRatio)**(-n)` for an odd `n`, and the limit of
/// `fibonacci(n)**(1/n)` met a logarithm of a negative number)
/// (`_powers_of_a_parity`).
fn powers_of_a_parity(e: &Basic) -> R {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.atoms(Some(&Basic::is_pow)) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if is(base, Predicate::negative) != Some(true) || !crate::core::assumptions::is_number(base) {
            continue;
        }
        let even: bool = is(exponent, Predicate::even) == Some(true);
        if !even && is(exponent, Predicate::odd) != Some(true) {
            continue;
        }
        let positive: Basic = pw(&crate::core::mul::neg(base)?, exponent)?;
        let value: Basic = if even {
            positive
        } else {
            crate::core::mul::neg(&positive)?
        };
        rules.insert(node.clone(), value);
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// SymPy's `rewrite(fibonacci, GoldenRatio)`: Binet's formula
/// (`_fibonacci_as_golden_ratio`).
fn fibonacci_as_golden_ratio(e: &Basic) -> R {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.preorder() {
        if matches!(node.head(), Head::Function(Function::Fibonacci)) && node.args().len() == 1 {
            let value: Basic = crate::functions::elementary::pow_rewrites::fibonacci_golden_ratio(&node.args()[0])?;
            rules.insert(node.clone(), value);
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// The limit of the sequence `expr` as the integer `n` tends to positive
/// infinity, `None` when it is not found (the algorithm is designed for
/// rational functions, indefinite sums and products, and terms of alternating
/// sign) (`limit_seq`).
///
/// A sequence without a limit gives the bounds of its terms, `AccumBounds(a,
/// b)`: on the classes of `n` modulo a period where an oscillating term has a
/// simple form there (`sin(pi*sqrt(n**2 + 1))` tends to 0, `frac(n/2)` takes
/// the values 0 and 1/2, `n*sin(2*pi*E*n!)` tends to `2*pi`:
/// [`crate::series::sequenceclasses`]); the bounds of the limit of the function
/// of a real variable only when its oscillations are dense at the integers
/// (`sin(n**2)`, `sin(sqrt(n))`; a symbol or a number whose rationality is not
/// known counts as irrational), else `None` (`sin(2**n)`). The Lucas, Genocchi
/// and Bernoulli numbers are written in exact forms, the Euler, Andre, Bell,
/// tribonacci and partition numbers which are factors by asymptotic equivalents
/// ([`crate::series::sequencenumbers`]), and a convergent product up to `n`
/// without a closed form which is a factor by the infinite product,
/// unevaluated. See `docs/conventions.md`.
///
/// Not SymPy's: indefinite sums `Sum(f(k), (k, a, n))` with a summand free of
/// `n` by their Euler–Maclaurin expansions with their constants
/// ([`crate::series::eulermaclaurin::sum_expansion`]: zeta values, Stieltjes
/// constants, `Subs(Derivative(zeta(s), s), s, a)`), products without closed
/// form by the expansions of their logarithms, and a recursive sequence `a(n) =
/// f(a(n - 1))` (the node of a [`RecursiveSeq`]) by a fixed point of `f` which
/// attracts it: proved by interval arithmetic (the terms enter an interval
/// around the fixed point where `|f'| < 1`).
pub fn limit_seq(expr: &Basic, n: Option<&Basic>, trials: usize) -> OptR {
    let _evaluating = crate::core::parameters::evaluating();
    if matches!(expr.head(), Head::Series(SeriesClass::RecursiveSeq)) {
        if let Seq::Recursive(sequence) = Seq::from_basic(expr)? {
            return limit_of_recursive(&sequence);
        }
    }
    // not SymPy's: within the time limit of the settings (the differences of Abs(sin(n))*log(n)/n grow
    // at every trial and the limits of their quotients did not return)
    let mut found: Option<Basic> =
        crate::timeout::within_time_limit(budget(), || limit_seq_of(expr, n, trials, 0))?.flatten();
    if let Some(f) = &found {
        if !crate::core::accumbounds::is_bounds(f) && has_accum_bounds(f) {
            found = Some(combined_bounds(f)?);
        }
    }
    // (oo times the sign of a constant which is a zero that is not seen: no limit was found)
    match found.filter(|f| !matches!(f.head(), Head::NaN)) {
        None => Ok(None),
        Some(found) => Ok(Some(tidy_number(&found)?)),
    }
}

/// Rational numbers below and above the real number `e` (or the ends of the
/// bounds `e`), from its reliable value widened by a margin far larger than its
/// error (`_rational_bounds`).
fn rational_bounds(e: &Basic) -> PolyResult<Option<(Rat, Rat)>> {
    let margin: Rat = Rat::ONE / rat(10, 1).pow(20);
    let widened = |end: &Basic, side: i64| -> PolyResult<Option<Rat>> {
        let Some(value) = crate::numeric::reliable_value(end, 30, &[]) else {
            return Ok(None);
        };
        let (re, im) = crate::core::evalf::parts(&value);
        if im != crate::core::evalf::Real::ZERO || !re.repr().is_finite() {
            return Ok(None);
        }
        let middle: Rat = crate::core::evalf::real_to_fraction(&re)?;
        let size: Rat = if crate::numbers::rat_is_negative(&middle) {
            -middle.clone()
        } else {
            middle.clone()
        };
        Ok(Some(middle + rat(side, 1) * &margin * (Rat::ONE + size)))
    };
    let (low, high): (&Basic, &Basic) = if crate::core::accumbounds::is_bounds(e) {
        (&e.args()[0], &e.args()[1])
    } else {
        (e, e)
    };
    Ok(match (widened(low, -1)?, widened(high, 1)?) {
        (Some(low), Some(high)) => Some((low, high)),
        _ => None,
    })
}

/// The bounds `AccumBounds(low, high)` with rational ends.
fn interval(low: &Rat, high: &Rat) -> Basic {
    crate::core::accumbounds::bounds_node(&Basic::from_rational(low.clone()), &Basic::from_rational(high.clone()))
}

/// The limit of `a(n) = f(a(n - 1))` (`f` free of `n`, one real initial value)
/// when it is a fixed point `L` of `f` (a root of `f(t) = t` found by the solver
/// and checked) with an interval `K = [c - d, c + d]`, `|c - L| < d/4`, on which
/// the interval arithmetic of the core bounds `|f'|` by `q < 1`: `f` is a
/// contraction of `[L - 3*d/4, L + 3*d/4]` into itself, and the terms, enclosed
/// by rational intervals computed with the same arithmetic, enter `[c - d/2, c +
/// d/2]`, inside it. `None` otherwise: no such fixed point (a fixed point
/// without a closed form, as that of `cos`; a repelling one), or the terms do
/// not enter the interval in 200 steps (`_limit_of_recursive`).
fn limit_of_recursive(sequence: &RecursiveSeq) -> OptR {
    use crate::solvers::solvers::{checksol, solve_equation_cases};
    let [first] = sequence.initial.as_slice() else {
        return Ok(None);
    };
    if sequence.degree != 1 {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::real, true)]).0;
    let previous: Basic = Basic::new(sequence.yn.head().clone(), vec![s2(&sequence.n, &Basic::one())?]);
    let f: Basic = subs(&sequence.recurrence, &previous, &t)?;
    let applied: bool = f
        .preorder()
        .iter()
        .any(|node| matches!(node.head(), Head::Undefined(_)));
    if f.has(&sequence.n) || applied || f.free_symbols().iter().any(|s| *s != t) || !first.free_symbols().is_empty() {
        return Ok(None);
    }
    let equation: Basic = s2(&f, &t)?;
    if checksol(&equation, &t, first)? == Some(true) {
        // a fixed point from the start
        return Ok(Some(first.clone()));
    }
    let Some((mut low, mut high)) = rational_bounds(first)? else {
        return Ok(None);
    };
    let candidates: Vec<Basic> =
        crate::timeout::attempt_within(budget(), || solve_equation_cases(&equation, &t, false))?
            .flatten()
            .unwrap_or_default();
    let derivative: Basic = crate::core::function::derivative(&f, &t)?;
    // the attracting fixed points with their intervals (centre, half width)
    let mut attracting: Vec<(Basic, Rat, Rat)> = Vec::new();
    for fixed in candidates {
        if !fixed.free_symbols().is_empty()
            || has_accum_bounds(&fixed)
            || checksol(&equation, &t, &fixed)? != Some(true)
        {
            continue;
        }
        let at_fixed: Option<(Rat, Rat)> = rational_bounds(&fixed)?;
        let size: Basic = crate::functions::elementary::complexes::abs_(&subs(&derivative, &t, &fixed)?)?;
        let slope: Option<(Rat, Rat)> = rational_bounds(&size)?;
        let (Some(at_fixed), Some(slope)) = (at_fixed, slope) else {
            continue;
        };
        if slope.1 >= Rat::ONE {
            continue;
        }
        let c: Rat = (at_fixed.0 + at_fixed.1) / rat(2, 1);
        for j in 1..40 {
            let d: Rat = Rat::ONE / rat(1i64 << j, 1);
            let around: Basic = interval(&(&c - &d), &(&c + &d));
            let Some(bounds) = crate::timeout::attempt_within(budget(), || subs(&derivative, &t, &around))? else {
                continue;
            };
            if rational_bounds(&bounds)?.is_some_and(|(least, most)| -Rat::ONE < least && most < Rat::ONE) {
                attracting.push((fixed, c, d));
                break;
            }
        }
    }
    if attracting.is_empty() {
        return Ok(None);
    }
    // the terms, in rational intervals
    for _ in 0..200 {
        for (fixed, c, d) in &attracting {
            let half: Rat = d / rat(2, 1);
            if c - &half <= low && high <= c + &half {
                return Ok(Some(fixed.clone()));
            }
        }
        let point: Basic = interval(&low, &high);
        let Some(image) = crate::timeout::attempt_within(budget(), || subs(&f, &t, &point))? else {
            return Ok(None);
        };
        let Some(step) = rational_bounds(&image)? else {
            return Ok(None);
        };
        if &step.1 - &step.0 > rat(1_000_000, 1) {
            return Ok(None);
        }
        (low, high) = step;
    }
    Ok(None)
}

/// A limit which is a number with `GoldenRatio`, the imaginary unit or a gamma
/// function in its shortest form among itself and its simplifications (with
/// `GoldenRatio` written as `(1 + sqrt(5))/2`): `sqrt(5)/(2*GoldenRatio - 1)`
/// is 1, `1/(gamma(1 - I)*gamma(1 + I))` is `sinh(pi)/pi`, `8/((sqrt(3) -
/// 3*I)*(sqrt(3) + 3*I))` is 2/3 (`_tidy_number`).
fn tidy_number(found: &Basic) -> R {
    let concerned: bool = found.preorder().iter().any(|node| {
        matches!(
            node.head(),
            Head::GoldenRatio | Head::ImaginaryUnit | Head::Function(Function::Gamma)
        )
    });
    if crate::core::accumbounds::is_bounds(found) || !found.free_symbols().is_empty() || !concerned {
        return Ok(found.clone());
    }
    let root: Basic = pw(&Basic::int(5), &Basic::half())?;
    let golden: Basic = d2(&a2(&Basic::one(), &root)?, &Basic::int(2))?;
    let mut candidates: Vec<Basic> = vec![found.clone()];
    for form in [found.clone(), subs(found, &Basic::golden_ratio(), &golden)?] {
        let simpler: Option<Basic> = crate::timeout::attempt_within(Some(2.0), || simplified(&form))?;
        candidates.extend(simpler.filter(|simpler| simpler.free_symbols().is_empty()));
    }
    let mut best: Basic = found.clone();
    let mut least: Option<(i64, usize)> = None;
    for candidate in candidates {
        let size: (i64, usize) = (
            crate::core::function::count_ops(&candidate)?,
            candidate.to_string().chars().count(),
        );
        if !least.is_some_and(|least| least <= size) {
            least = Some(size);
            best = candidate;
        }
    }
    Ok(best)
}

/// A sum of numbers and of numbers times bounds as bounds: `cos(1/2)*
/// AccumBounds(-sqrt(3)*pi, sqrt(3)*pi/3) - 2*sin(1/2)*Si(1/2)` stays a sum
/// when the sign of the factor is not known to the core; it is read from
/// its numerical value. `e` itself for another expression
/// (`_combined_bounds`).
fn combined_bounds(e: &Basic) -> R {
    use crate::core::accumbounds::is_bounds;
    use crate::core::evalf::Real;
    let mut low: Vec<Basic> = Vec::new();
    let mut high: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(e) {
        if !has_accum_bounds(&term) {
            if !is_real_number(&term) {
                return Ok(e.clone());
            }
            low.push(term.clone());
            high.push(term);
            continue;
        }
        let (bounds, others): (Vec<Basic>, Vec<Basic>) =
            crate::core::expr::factors_of(&term).into_iter().partition(is_bounds);
        let coefficient: Basic = crate::core::mul::mul(&others)?;
        if bounds.len() != 1 || has_accum_bounds(&coefficient) || !is_real_number(&coefficient) {
            return Ok(e.clone());
        }
        let Some(value) = crate::numeric::reliable_value(&coefficient, 30, &[]) else {
            return Ok(e.clone());
        };
        let (re, im) = crate::core::evalf::parts(&value);
        if im != Real::ZERO || re == Real::ZERO {
            return Ok(e.clone());
        }
        let first: Basic = m2(&coefficient, &bounds[0].args()[0])?;
        let second: Basic = m2(&coefficient, &bounds[0].args()[1])?;
        let (from, to): (Basic, Basic) = if re < Real::ZERO {
            (second, first)
        } else {
            (first, second)
        };
        low.push(from);
        high.push(to);
    }
    crate::core::accumbounds::accum_bounds(&crate::core::add::add(&low)?, &crate::core::add::add(&high)?)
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
    let free: Vec<Basic> = expr.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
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
    // not SymPy's: the Lucas, Genocchi and Bernoulli numbers in exact forms, and the Euler, Bell, ... numbers
    // which are factors by asymptotic equivalents (sequencenumbers)
    let e: Basic = crate::series::sequencenumbers::exact_number_forms(&e, &n)?;
    let e: Basic = crate::series::sequencenumbers::number_equivalents(&e, &n)?.unwrap_or(e);
    let e: Basic = products_evaluated(&e, &n)?;
    let e: Basic = products_as_factors(&e, &n)?.unwrap_or(e);
    if e.atoms(Some(&is_product)).iter().any(|node| node.has(&n)) {
        // not SymPy's: products without a closed form by the expansions of their logarithms
        if let Some(by_expansions) = limit_by_product_expansions(&e, &n)? {
            return Ok(Some(by_expansions));
        }
    }
    let e: Basic = crate::core::rewriting::rewrite(
        &e,
        &[
            Function::Factorial,
            Function::Subfactorial,
            Function::RisingFactorial,
            Function::FallingFactorial,
        ],
        "gamma",
        &crate::core::rewriting::RewriteHints::default(),
    )?;
    let of_roots: i64 = if has_sum(&e) { classes_of_the_roots(&e, &n)? } else { 1 };
    // not SymPy's: sin, cos, tan, ... of pi*n*p/q + c take finitely many values over the integers, one for
    // each class of n modulo the period (cot(pi*n - pi/3) is the constant -sqrt(3)/3, and the limit of the
    // function of a real variable, AccumBounds(-oo, oo), was returned; the even and the odd terms alone do
    // not separate the values of sin(pi*n/2))
    let mut waves: Vec<PeriodicWave> = periodic_waves(&e, &n)?;
    // not SymPy's: and the nodes with a form on each class of n (sequenceclasses): sin(pi*sqrt(n**2 + 1)) is
    // (-1)**n*sin(pi*(sqrt(n**2 + 1) - n)), frac(n/2) takes the values 0 and 1/2, sin(2*pi*E*n!) is
    // sin(2*pi*(1/(n + 1) + ...)), bernoulli(n) is 0 at the odd n
    let handled: std::collections::HashSet<Basic> = waves.iter().map(|wave| wave.node.clone()).collect();
    let mut forms: Vec<crate::series::sequenceclasses::ClassForm> =
        crate::series::sequenceclasses::class_forms(&e, &n, &handled)?;
    let mut common: crate::numbers::Int = crate::numbers::int(of_roots);
    for wave in &waves {
        common = crate::numbers::lcm(&common, &crate::numbers::int(wave.period));
    }
    for form in &forms {
        common = crate::numbers::lcm(&common, &form.period());
    }
    let classes: i64 = match i64::try_from(&common) {
        Ok(classes) if classes <= MAX_CLASSES => classes,
        _ => {
            waves.clear();
            forms.clear();
            of_roots
        }
    };
    if classes > 1 || !waves.is_empty() || !forms.is_empty() {
        // a pole of the summand at k = n/2 - 1/3: the position of the points with respect to it depends on
        // the class of n modulo 2, and each class has its limit
        let index: Basic =
            crate::core::symbol::Dummy::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let mut values: Vec<Basic> = Vec::new();
        for j in 0..classes {
            let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
            for wave in &waves {
                rules.insert(wave.node.clone(), wave.at(j)?);
            }
            for form in &forms {
                rules.insert(form.node().clone(), form.at(j)?);
            }
            let of_class: Basic = if rules.is_empty() {
                e.clone()
            } else {
                crate::core::function::xreplace_evaluated(&e, &rules)?
            };
            if rules
                .values()
                .any(|value| matches!(value.head(), Head::NaN | Head::ComplexInfinity))
            {
                // a pole of a wave at every term of the class: the sequence is not defined
                return Ok(None);
            }
            let written: Basic = a2(&m2(&Basic::int(classes), &index)?, &Basic::int(j))?;
            let value: Option<Basic> = limit_seq_of(
                &xreplace(&of_class, &n, &written)?,
                Some(&index),
                trials,
                depth + usize::from(of_roots > 1),
            )?;
            match value {
                // (a limit which depends on the error term of a form is not found)
                Some(v)
                    if !matches!(v.head(), Head::Limit)
                        && !forms.iter().any(|form| form.errors().iter().any(|error| v.has(error))) =>
                {
                    values.push(v)
                }
                _ => return Ok(None),
            }
        }
        return bounds_of_the_classes(&values);
    }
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
        let mut first = limit_seq_trials(&powers_of_a_parity(&xreplace(&e, &n, &n1)?)?, &n1, trials, depth)?;
        if let Some(f) = first.clone() {
            let f: &Basic = &f;
            let second = limit_seq_trials(&powers_of_a_parity(&xreplace(&e, &n, &n2)?)?, &n2, trials, depth)?;
            let same: bool = match &second {
                Some(s) => same_value(f, s)?,
                None => false,
            };
            if !same {
                if let Some(s) = &second {
                    if crate::core::expr::is_comparable(f) && crate::core::expr::is_comparable(s) {
                        let lo: Basic = crate::functions::elementary::miscellaneous::min_(&[f.clone(), s.clone()])?;
                        let hi: Basic = crate::functions::elementary::miscellaneous::max_(&[f.clone(), s.clone()])?;
                        return Ok(Some(crate::core::accumbounds::accum_bounds(&lo, &hi)?));
                    }
                }
                return Ok(None);
            }
            if second.as_ref() != Some(f) {
                first = Some(simplified(f)?);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sequence(source: &dyn Fn(&Basic) -> R) -> Option<String> {
        let n: Basic =
            crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        limit_seq(&source(&n).unwrap(), Some(&n), 5)
            .unwrap()
            .map(|found| found.to_string())
    }

    /// `frac(n/2)` takes the values 0 and 1/2, `sin(2**n)` has no limit found.
    #[test]
    fn oscillations_on_the_classes() {
        let half = |n: &Basic| crate::functions::elementary::integers::frac(&m2(&Basic::half(), n)?);
        assert_eq!(sequence(&half).as_deref(), Some("AccumBounds(0, 1/2)"));
        let power = |n: &Basic| crate::functions::elementary::trigonometric::sin(&pw(&Basic::int(2), n)?);
        assert_eq!(sequence(&power), None);
    }

    /// `(n**n/n!)**(1/n)` tends to `E` (it was `oo`).
    #[test]
    fn root_by_consecutive_terms() {
        let root = |n: &Basic| {
            let factorial: Basic = crate::functions::combinatorial::factorials::factorial(n)?;
            pw(&d2(&pw(n, n)?, &factorial)?, &pw(n, &Basic::negative_one())?)
        };
        assert_eq!(sequence(&root).as_deref(), Some("E"));
    }

    /// `a(n) = 1 + 1/a(n - 1)` tends to the golden ratio, `2*a(n - 1)` has no
    /// limit.
    #[test]
    fn recursive_sequences() {
        let n: Basic =
            crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let y = std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]));
        let at = |index: &Basic| y.apply(vec![index.clone()]).unwrap();
        let limit = |recurrence: &Basic| {
            let initial = [Basic::one()];
            let sequence = RecursiveSeq::new(recurrence, &at(&n), &n, Some(&initial), &Basic::zero()).unwrap();
            limit_seq(&Seq::Recursive(sequence).as_basic(), None, 5).unwrap()
        };
        let previous: Basic = at(&s2(&n, &Basic::one()).unwrap());
        let root: Basic = pw(&Basic::int(5), &Basic::half()).unwrap();
        let golden: Basic = d2(&a2(&Basic::one(), &root).unwrap(), &Basic::int(2)).unwrap();
        let fraction: Basic = a2(&Basic::one(), &d2(&Basic::one(), &previous).unwrap()).unwrap();
        let found: Basic = limit(&fraction).unwrap();
        assert_eq!(expanded(&s2(&found, &golden).unwrap()).unwrap(), Basic::zero());
        assert_eq!(limit(&m2(&Basic::int(2), &previous).unwrap()), None);
    }

    #[test]
    fn simpler_forms_of_numbers() {
        let root: Basic = pw(&Basic::int(5), &Basic::half()).unwrap();
        let denominator: Basic = s2(&m2(&Basic::int(2), &Basic::golden_ratio()).unwrap(), &Basic::one()).unwrap();
        assert_eq!(tidy_number(&d2(&root, &denominator).unwrap()).unwrap(), Basic::one());
    }
}
