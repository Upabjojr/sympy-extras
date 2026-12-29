//! Port of `sympy_extras/concrete/summations.py`: the evaluation of
//! `Sum(f, (i, a, b))` (`eval_sum`, `sum_doit`, `summation`): direct sums,
//! telescoping, powers by Bernoulli polynomials and harmonic numbers,
//! geometric sums, Gosper's algorithm with the special parameter values,
//! hypergeometric sums through `hyperexpand`, sums of rational functions
//! by residues, the Hurwitz zeta function. Not SymPy's either, in the
//! hypergeometric method: a sum of an integer number of terms whose series from
//! the lower limit has a condition (its first terms 0 for some parameters) is
//! summed in the reverse order too, a series which ends at the upper limit is
//! the sum whatever the terms beyond, and the closed forms are written with
//! factorials and binomials ([`super::presentation`]): Vandermonde's sum is
//! `binomial(m + n, n)` for every nonnegative `m`.

#![allow(clippy::type_complexity, clippy::mutable_key_type)]

use crate::concrete::delta::Limit;
use crate::core::assumptions::{facts_of, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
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
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn is_true(b: &Basic) -> bool {
    *b == crate::core::logic::true_()
}
fn true_() -> Basic {
    crate::core::logic::true_()
}
fn is_nan(e: &Basic) -> bool {
    matches!(e.head(), Head::NaN)
}
/// `nan` or `zoo`.
fn undefined(e: &Basic) -> bool {
    matches!(e.head(), Head::NaN | Head::ComplexInfinity)
}
fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
fn is_neg_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}
fn as_int(e: &Basic) -> Option<i64> {
    match e.head() {
        Head::Rational {
            integer_class: true, ..
        } => i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok(),
        _ => None,
    }
}
fn tuple(l: &Limit) -> Basic {
    Basic::new(Head::Tuple, vec![l.0.clone(), l.1.clone(), l.2.clone()])
}
fn has_head(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn is_piecewise(e: &Basic) -> bool {
    matches!(e.head(), Head::Piecewise)
}
fn pairs(pw_: &Basic) -> Vec<(Basic, Basic)> {
    pw_.args()
        .iter()
        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
        .collect()
}
fn piecewise(p: &[(Basic, Basic)]) -> R {
    crate::functions::elementary::piecewise::piecewise(p)
}
fn wild(name: &str, exclude: &[Basic]) -> Basic {
    crate::core::symbol::Wild::new(name, exclude.to_vec(), Vec::new(), &[]).0
}
fn matched(e: &Basic, pattern: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    crate::core::matching::match_pattern(e, pattern, &[], false)
}
fn get(found: &[(Basic, Basic)], w: &Basic) -> Option<Basic> {
    found.iter().find(|(k, _)| k == w).map(|(_, v)| v.clone())
}
fn is_not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}
fn swallowed(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(_)) && !is_not_ported(e)
}
fn two_terms(e: &Basic) -> PolyResult<(Basic, Basic)> {
    let args: &[Basic] = e.args();
    let rest: Basic = if e.is_add() {
        add_all(&args[1..])?
    } else {
        mul_all(&args[1..])?
    };
    Ok((args[0].clone(), rest))
}
fn truthy(e: &Option<Basic>) -> bool {
    // Python's `if s:` of an expression: not None and not zero
    matches!(e, Some(v) if !(v.is_number_node() && *v == int(0)))
}
fn a_gt_b(a: &Basic, b: &Basic) -> PolyResult<bool> {
    Ok(crate::core::expr::is_comparable(a)
        && crate::core::expr::is_comparable(b)
        && is_true(&crate::core::relational::gt(a, b)?))
}
fn apart(e: &Basic, i: &Basic) -> R {
    match crate::polys::partfrac::apart(e, Some(i), false) {
        Ok(r) => Ok(r),
        Err(PolyError::Polys(..) | PolyError::Value(_)) => Ok(e.clone()),
        Err(err) => Err(err),
    }
}

fn shift_candidates(e: &Basic, m: &Basic) -> PolyResult<Vec<Basic>> {
    match crate::polys::rationalsolve::solveset_rational(e, m)? {
        None => crate::concrete::delta::solve(e, m),
        Some((solutions, excluded)) => Ok(solutions.into_iter().filter(|s| !excluded.contains(s)).collect()),
    }
}

/// The sum of `L + R` when `R` is `-L` shifted by `n`; `None` for an infinite
/// range on which the limit of the term at the infinite end is not shown to be
/// finite (`telescopic_direct`).
fn telescopic_direct(l: &Basic, r: &Basic, n: i64, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    let mut terms: Vec<Basic> = Vec::new();
    if is_oo(b) || is_neg_oo(a) {
        // not SymPy's, which writes the term 1/(c + oo) when nothing is known of c, and takes the term at oo by
        // substitution: -x**(oo + 1)/(oo + 1) is 0, so that the sum of x**k/k - x**(k + 1)/(k + 1) from 2 was
        // x**2/2 for every x, also where |x| > 1 and the sum diverges
        let mut condition: Basic = true_();
        let mut parts: Vec<Basic> = Vec::new();
        if is_neg_oo(a) {
            let start: Basic = match finite_limit(l, i, a)? {
                Some(start) => start,
                None => {
                    let Some(vanishing) = vanishing_condition(&subs(l, i, &neg(i)?)?, i)? else {
                        return Ok(None);
                    };
                    condition = vanishing;
                    int(0)
                }
            };
            parts.push(m2(&int(n), &start)?);
        } else {
            for m in 0..n {
                parts.push(subs(l, i, &a2(a, &int(m))?)?);
            }
        }
        let first: Basic = add_all(&parts)?;
        let mut parts: Vec<Basic> = Vec::new();
        if is_oo(b) {
            // (the term at oo vanishes where its geometric part does not grow: -x**(k + 1)/(k + 1) for |x| <= 1, and
            // the sum of x**k/k - x**(k + 1)/(k + 1) from 2 is x**2/2 there, not the hypergeometric series it was)
            let end: Basic = match finite_limit(r, i, b)? {
                Some(end) => end,
                None => {
                    let Some(vanishing) = vanishing_condition(r, i)? else {
                        return Ok(None);
                    };
                    condition = crate::core::logic::and_(&[vanishing, condition]);
                    int(0)
                }
            };
            parts.push(m2(&int(n), &end)?);
        } else {
            for m in 0..n {
                parts.push(subs(r, i, &s2(b, &int(m))?)?);
            }
        }
        let total: Basic = a2(&first, &add_all(&parts)?)?;
        if is_true(&condition) {
            return Ok(Some(total));
        }
        let left: Basic = crate::concrete::expr_with_limits::sum_(&a2(l, r)?, &[tuple(limits)])?;
        return Ok(Some(piecewise(&[(total, condition), (left, true_())])?));
    }
    for m in 0..n {
        terms.push(a2(&subs(l, i, &a2(a, &int(m))?)?, &subs(r, i, &s2(b, &int(m))?)?)?);
    }
    Ok(Some(add_all(&terms)?))
}

/// The condition on the parameters under which `e`, a product of powers
/// `c**(p*i + q)` (`c`, `p` and `q` free of `i`), of a rational function of `i`
/// and of factors free of `i`, tends to 0 as `i` tends to oo: `Abs(r) <= 1`,
/// `r` the product of the `c**p`, where the rational function tends to 0,
/// `Abs(r) < 1` otherwise; `None` for another `e` or without powers
/// (`_vanishing_condition`).
fn vanishing_condition(e: &Basic, i: &Basic) -> OptR {
    use crate::core::basic::RelOp;
    let mut ratio: Basic = int(1);
    let mut rest: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(e) {
        if !factor.free_symbols().contains(i) {
            continue;
        }
        if factor.is_pow() && !factor.args()[0].free_symbols().contains(i) {
            let exponent: Basic = crate::core::function::expand_method(&factor.args()[1])?;
            let slope: Basic = crate::core::function::derivative(&exponent, i)?;
            if slope.free_symbols().contains(i) {
                return Ok(None);
            }
            ratio = m2(&ratio, &pw(&factor.args()[0], &slope)?)?;
        } else {
            rest.push(factor);
        }
    }
    if ratio == int(1) || ratio.free_symbols().contains(i) {
        return Ok(None);
    }
    let h: Basic = mul_all(&rest)?;
    if !rational_in(&h, i) {
        return Ok(None);
    }
    let op: RelOp = if finite_limit(&h, i, &Basic::oo())?.is_some_and(|tail| tail == int(0)) {
        RelOp::Le
    } else {
        RelOp::Lt
    };
    let size: Basic = Basic::new(Head::Function(Function::Abs), vec![ratio]);
    Ok(Some(crate::core::relational::rel(op, &size, &int(1))))
}

/// Whether `e` is a rational function of `i`.
fn rational_in(e: &Basic, i: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(i), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}

/// The limit of `e` at `point` (an infinity) when it is shown to be a finite
/// number or expression, `None` otherwise (`_finite_limit`).
fn finite_limit(e: &Basic, i: &Basic, point: &Basic) -> OptR {
    let found: Basic = match crate::core::limits::limit(e, i, point, "+") {
        Ok(found) => found,
        Err(e) if is_not_ported(&e) => return Err(e),
        Err(PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Pole(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let open = |n: &Basic| matches!(n.head(), Head::Limit | Head::AccumBounds | Head::NaN);
    if !yes(&found, Predicate::finite) || has_head(&found, &open) || found.free_symbols().contains(i) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The sum of `L + R` when `R` is `-L` shifted by an integer (`telescopic`).
pub fn telescopic(l: &Basic, r: &Basic, limits: &Limit) -> OptR {
    let (i, _, _) = limits;
    if l.is_add() || r.is_add() {
        return Ok(None);
    }
    let k: Basic = wild("k", &[]);
    let mut s: Option<i64> = None;
    if let Some(sol) = matched(&neg(r)?, &subs(l, i, &a2(i, &k)?)?)? {
        if let Some(v) = get(&sol, &k) {
            if let Some(n) = as_int(&v) {
                if a2(&subs(l, i, &a2(i, &v)?)?, r)? == int(0) {
                    s = Some(n);
                }
            }
        }
    }
    if s.is_none() {
        let m: Basic = crate::core::symbol::Dummy::new("m", &[]).0;
        let found = match shift_candidates(&a2(&subs(l, i, &a2(i, &m)?)?, r)?, &m) {
            Ok(f) => f,
            Err(e) if swallowed(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut good: Vec<i64> = Vec::new();
        for si in found {
            if let Some(n) = as_int(&si) {
                let check: Basic = crate::core::function::expand_default(&a2(&subs(l, i, &a2(i, &si)?)?, r)?)?;
                if yes(&check, Predicate::zero) {
                    good.push(n);
                }
            }
        }
        if good.len() != 1 {
            return Ok(None);
        }
        s = Some(good[0]);
    }
    let s: i64 = s.expect("a shift");
    if s < 0 {
        return telescopic_direct(r, l, -s, limits);
    }
    if s > 0 {
        return telescopic_direct(l, r, s, limits);
    }
    Ok(None)
}

/// Dixon's identity: the sum over every integer `i` of
/// `(-1)**i*binomial(a + b, a + i)*binomial(b + c, b + i)*binomial(c + a, c + i)`
/// is `gamma(a + b + c + 1)/(gamma(a + 1)*gamma(b + 1)*gamma(c + 1))` for
/// nonnegative `a`, `b`, `c` (sympy/sympy#31275 V302: it was two
/// hypergeometric functions at 1); `None` for another summand
/// (`_dixon_sum`).
fn dixon_sum(f: &Basic, i: &Basic) -> OptR {
    use crate::core::function::expand_default as expand;
    use crate::functions::combinatorial::factorials::factorial;
    let mut constant: Basic = int(1);
    let mut sign: Basic = int(1);
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for factor in crate::core::expr::factors_of(f) {
        if factor.is_function(Function::Binomial) {
            let (upper, lower) = (factor.args()[0].clone(), &factor.args()[1]);
            if upper.has(i) {
                return Ok(None);
            }
            let mut shift: Basic = expand(&s2(lower, i)?)?;
            if shift.has(i) {
                // binomial(n, m - i) = binomial(n, n - m + i)
                shift = expand(&s2(&s2(&upper, lower)?, i)?)?;
            }
            if shift.has(i) {
                return Ok(None);
            }
            pairs.push((upper, shift));
        } else if factor.has(i) {
            sign = m2(&sign, &factor)?;
        } else {
            constant = m2(&constant, &factor)?;
        }
    }
    if pairs.len() != 3 || !sign.is_pow() || sign.args()[0] != int(-1) {
        return Ok(None);
    }
    let mut left: Basic = expand(&s2(&sign.args()[1], i)?)?;
    if left.has(i) {
        left = expand(&a2(&sign.args()[1], i)?)?;
    }
    if left.has(i) {
        return Ok(None);
    }
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let [(n1, a), (n2, b), (n3, c)] = order.map(|k: usize| &pairs[k]);
        let closes =
            |n: &Basic, u: &Basic, v: &Basic| -> PolyResult<bool> { Ok(expand(&s2(&s2(n, u)?, v)?)? == int(0)) };
        if closes(n1, a, b)?
            && closes(n2, b, c)?
            && closes(n3, c, a)?
            && [a, b, c]
                .iter()
                .all(|p| yes(p, Predicate::extended_nonnegative) && yes(p, Predicate::finite))
        {
            let top: Basic = factorial(&expand(&add_all(&[a.clone(), b.clone(), c.clone()])?)?)?;
            let below: Basic = mul_all(&[factorial(a)?, factorial(b)?, factorial(c)?])?;
            return mul_all(&[constant, pw(&int(-1), &left)?, d2(&top, &below)?]).map(Some);
        }
    }
    Ok(None)
}

/// The sum over one limit, `None` when it is not found; with
/// `special_values` a case for the isolated values of the parameters at which
/// the closed form is undefined (`eval_sum`).
pub fn eval_sum(f: &Basic, limits: &Limit, special_values: bool) -> OptR {
    let (i, a, b) = limits;
    if yes(f, Predicate::zero) {
        return Ok(Some(int(0)));
    }
    if !f.free_symbols().contains(i) {
        return Ok(Some(m2(f, &a2(&s2(b, a)?, &int(1))?)?));
    }
    if a == b {
        return Ok(Some(subs(f, i, a)?));
    }
    let f: &Basic = &binomials_as_polynomials(f, i)?;
    if a_gt_b(a, b)? && whole_or_infinite(&s2(a, b)?) {
        // Karr's convention: minus the sum over (i, b + 1, a - 1)
        // (sympy/sympy#31275, V46). Limits which differ by no integer are
        // taken in the closed form, in either order: reversed, (5/2, 1) went
        // to (2, 3/2) and back, a RecursionError (sympy/sympy#32058 SE11)
        if s2(a, b)? == int(1) {
            return Ok(Some(int(0)));
        }
        return match eval_sum(f, &(i.clone(), a2(b, &int(1))?, s2(a, &int(1))?), special_values)? {
            Some(r) => Ok(Some(neg(&r)?)),
            None => Ok(None),
        };
    }
    let depends = |node: &Basic| pairs(node).iter().any(|(_, c)| c.free_symbols().contains(i));
    let mut f: Basic = f.clone();
    if !is_piecewise(&f) {
        // a factor with cases which the index does not decide (exp(-i*l1)*Piecewise((i + 1, Eq(exp(-l2), 1)), ...),
        // the inner sum of sympy/sympy#5953): the cases outside
        let nodes: Vec<Basic> = f.atoms(Some(&is_piecewise));
        if !nodes.is_empty() && !nodes.iter().any(depends) {
            let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(&f, None)?;
            if is_piecewise(&folded) {
                f = folded;
            }
        }
    }
    if is_piecewise(&f) && !depends(&f) {
        let mut newargs: Vec<(Basic, Basic)> = Vec::new();
        let mut summed: bool = false;
        for (e, c) in pairs(&f) {
            match eval_sum(&e, limits, special_values)? {
                Some(newexpr) => {
                    summed = true;
                    newargs.push((newexpr, c));
                }
                // the branch stays a sum, the others are summed: the outer
                // sum of Wester's R23, whose inner sum is a Piecewise with
                // the sum itself in its last branch, stayed whole
                // (sympy/sympy#31275 V303)
                None => newargs.push((crate::concrete::expr_with_limits::sum_(&e, &[tuple(limits)])?, c)),
            }
        }
        return if summed {
            piecewise(&newargs).map(Some)
        } else {
            Ok(None)
        };
    }
    if has_head(&f, &|e| matches!(e.head(), Head::Function(Function::KroneckerDelta))) {
        f = crate::core::function::replace_where(&f, &|e| matches!(e.head(), Head::Sum), &|e| {
            crate::polys::polytools::factor(e, &[], false, true)
        })?;
        if crate::concrete::delta::has_simple_delta(&f, i)? {
            return Ok(Some(crate::concrete::delta::deltasummation(&f, limits, false)?));
        }
    }
    let dif: Basic = s2(b, a)?;
    let definite: Option<i64> = as_int(&dif);
    if definite.is_some_and(|d| d < 100) {
        return eval_sum_direct(&f, limits);
    }
    if is_piecewise(&f) {
        return Ok(None);
    }
    if let Some(finite) = finite_support_sum(&f, limits)? {
        return Ok(Some(finite));
    }
    if is_neg_oo(a) && is_oo(b) {
        if let Some(value) = dixon_sum(&f, i)? {
            return Ok(Some(value));
        }
    }
    let found: Option<Basic> = match summed_whole(&f, limits)? {
        Some(value) => Some(value),
        None => match eval_sum_symbolic(&crate::core::function::expand_default(&f)?, limits)? {
            Some(value) => Some(value),
            // (not SymPy's: the methods of concrete/sum_methods)
            None => super::sum_methods::sum_by_methods(&f, i, a, b)?,
        },
    };
    if let Some(value) = found {
        let value: Basic = match checked_value(&value, &f, limits, special_values) {
            // (a function evaluated by a check at a point where it raises: the checks take tribonacci(-1),
            // fibonacci(0, x), ... as undefined, see sum_checks::term_at; another such point leaves the sum
            // unevaluated rather than unchecked, or an error)
            Err(PolyError::Value(_)) => return Ok(None),
            other => other?,
        };
        // (a pole in the range whatever the parameters: not evaluated)
        let unevaluated: Basic = crate::concrete::expr_with_limits::sum_(&f, &[tuple(limits)])?;
        return Ok(if value == unevaluated { None } else { Some(value) });
    }
    if let Some((powers, back)) = exponentials_as_powers(&f, i)? {
        if let Some(found) = eval_sum(&powers, limits, special_values)? {
            return Ok(Some(found.xreplace(&back)));
        }
    }
    if definite.is_some() {
        return eval_sum_direct(&f, limits);
    }
    Ok(None)
}

/// Whether the difference `d` of two limits is an integer or infinite
/// (`_whole_or_infinite`).
fn whole_or_infinite(d: &Basic) -> bool {
    is_oo(d) || is_neg_oo(d) || crate::core::expr::is_integer_class(d) || yes(d, Predicate::integer)
}

/// `value`, the sum of `f` over `limits` found by a method of [`eval_sum`], with
/// the cases of [`crate::concrete::sum_checks`]: the limits below the range, the
/// poles, the isolated values of the parameters, the ends of the range, the
/// redundant cases dropped (`_checked_value`).
fn checked_value(value: &Basic, f: &Basic, limits: &Limit, special_values: bool) -> R {
    use crate::concrete::sum_checks::{
        joined_cases, with_cases_at_joint_points, with_cases_at_the_ends, with_cases_at_zero_powers,
        with_cases_below_a_bound, with_cases_on_reversed_ranges, with_constant_below, with_point_cases,
        with_pole_cases, with_range_condition, without_redundant_cases,
    };
    let (i, a, b) = limits;
    // (the sum of z**k*(k + 1)*binomial(n, k) from 2 was the sum of two Piecewise, without a case at z = 0)
    let mut value: Basic = joined_cases(&merge_point_cases(value)?, f, i, a, b)?;
    value = with_range_condition(&with_cases_below_a_bound(&value, f, i, a, b)?, f, i, a, b, false)?;
    value = with_pole_cases(&value, f, i, a, b, special_values)?;
    value = with_point_cases(&value, f, i, a, b, special_values)?;
    if special_values {
        value = with_cases_at_zero_powers(&value, f, i, a, b)?;
        value = with_cases_on_reversed_ranges(&value, f, i, a, b)?;
        value = with_cases_at_joint_points(&value, f, i, a, b)?;
    }
    // (the sum of rf(1/2, k)/factorial(k + 1) from 0 to n had cases at n = -2 and n = -3 only, nan below)
    value = with_constant_below(&value, f, i, a, b)?;
    value = without_undefined_branches(&with_cases_at_the_ends(&value, f, i, a, b)?, f, limits)?;
    // (the cases of the q-Chu-Vandermonde sum at c = 0, n = 1 and n = 2 had the value of the general branch)
    without_redundant_cases(&value)
}

/// `f` with its exponentials of the index written as powers of new symbols,
/// with the substitution back: in each term the exponentials multiply to
/// `exp(c*i + d)`, which is `exp(d)*X**i` with `X` a symbol for `exp(c)`
/// (`exp(u)**(i + 1)` is `exp(u*(i + 1))`, the index being an integer); the
/// methods find the sums of the powers and not those of the exponentials
/// (sympy/sympy#5953: `exp(-l1*i - l2*j)` summed over `j <= i` and `i`).
/// `None` when `f` has no such exponential or one whose exponent is not
/// linear in `i` (`_exponentials_as_powers`).
fn exponentials_as_powers(
    f: &Basic,
    i: &Basic,
) -> PolyResult<Option<(Basic, std::collections::HashMap<Basic, Basic>)>> {
    use crate::core::function::{derivative, expand_default as expand};
    use crate::core::symbol::Dummy;
    use crate::functions::elementary::exponential::exp;
    use std::collections::HashMap;
    let is_exp = |e: &Basic| e.is_function(Function::Exp);
    let exponential = |e: &Basic| is_exp(e) && e.has(i);
    let exponential_power = |e: &Basic| e.is_pow() && is_exp(&e.args()[0]) && e.args()[1].has(i);
    if !has_head(f, &|e| exponential(e) || exponential_power(e)) {
        return Ok(None);
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.atoms(Some(&exponential_power)) {
        // (an integer exponent p*i + q, the index being an integer)
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let step: Basic = derivative(exponent, i)?;
        if as_int(&step).is_none() || as_int(&expand(&s2(exponent, &m2(&step, i)?)?)?).is_none() {
            return Ok(None);
        }
        rule.insert(node.clone(), exp(&m2(&base.args()[0], exponent)?)?);
    }
    let mut g: Basic = if rule.is_empty() { f.clone() } else { f.xreplace(&rule) };
    // each exponential exp(c*i + d) as exp(d)*Y**i, a symbol Y for each c
    let mut slopes: Vec<(Basic, Basic)> = Vec::new();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in g.atoms(Some(&exponential)) {
        let exponent: Basic = expand(&node.args()[0])?;
        let c: Basic = derivative(&exponent, i)?;
        if c.has(i) || c == int(0) {
            return Ok(None);
        }
        let known: Option<Basic> = slopes.iter().find(|(_, k)| *k == c).map(|(y, _)| y.clone());
        let y: Basic = known.unwrap_or_else(|| {
            let y: Basic = Dummy::new("Y", &[]).0;
            slopes.push((y.clone(), c.clone()));
            y
        });
        let rest: Basic = expand(&s2(&exponent, &m2(&c, i)?)?)?;
        rule.insert(node.clone(), m2(&exp(&rest)?, &pw(&y, i)?)?);
    }
    g = g.xreplace(&rule);
    if has_head(&g, &exponential) {
        return Ok(None);
    }
    // the powers of the symbols in a term as one power: Y1**i*Y2**i is X**i with X for exp(c1 + c2)
    let mut symbols: Vec<(Basic, Basic)> = Vec::new();
    let mut terms: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(&g)?) {
        let mut slope: Basic = int(0);
        let mut others: Vec<Basic> = Vec::new();
        for factor in crate::core::expr::factors_of(&term) {
            let of_symbol: Option<&Basic> = if factor.is_pow() && factor.args()[1] == *i {
                slopes.iter().find(|(y, _)| *y == factor.args()[0]).map(|(_, c)| c)
            } else {
                None
            };
            match of_symbol {
                Some(c) => slope = a2(&slope, c)?,
                None => others.push(factor),
            }
        }
        if others.iter().any(|factor| {
            let free = factor.free_symbols();
            slopes.iter().any(|(y, _)| free.contains(y))
        }) {
            return Ok(None);
        }
        if slope == int(0) {
            terms.push(mul_all(&others)?);
            continue;
        }
        let slope: Basic = expand(&slope)?;
        let known: Option<Basic> = symbols.iter().find(|(c, _)| *c == slope).map(|(_, x)| x.clone());
        let x: Basic = known.unwrap_or_else(|| {
            let x: Basic = Dummy::new("X", &[(Predicate::nonzero, true)]).0;
            symbols.push((slope.clone(), x.clone()));
            x
        });
        terms.push(m2(&mul_all(&others)?, &pw(&x, i)?)?);
    }
    if symbols.is_empty() {
        return Ok(None);
    }
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for (c, x) in &symbols {
        back.insert(x.clone(), exp(c)?);
    }
    Ok(Some((add_all(&terms)?, back)))
}

/// The longest support of a summand summed term by term by
/// [`finite_support_sum`] (`_MAX_SUPPORT`).
const MAX_SUPPORT: i64 = 100;

/// `(s0, s1)` when `f` is zero at every integer `i` outside `s0 <= i <= s1`
/// and finite at every integer: a product of factors `binomial(N, i + c)` or
/// `binomial(N, c - i)`, `N >= 0` and `c` integers (zero outside `0 <= i + c
/// <= N`), the other factors polynomials in `i` or powers whose base is free
/// of it; `None` otherwise (`_support`).
fn support(f: &Basic, i: &Basic) -> PolyResult<Option<(i64, i64)>> {
    use crate::core::expr::{factors_of, polynomial_like, PolynomialKind};
    let polynomial = |e: &Basic| polynomial_like(e, std::slice::from_ref(i), PolynomialKind::Polynomial) == Some(true);
    let mut found: Option<(i64, i64)> = None;
    for factor in factors_of(f) {
        if !factor.free_symbols().contains(i) {
            continue;
        }
        if factor.is_function(Function::Binomial) {
            let (n, j): (&Basic, &Basic) = (&factor.args()[0], &factor.args()[1]);
            let c: Basic = subs(j, i, &int(0))?;
            let slope: Basic = crate::core::function::expand_default(&s2(j, &c)?)?;
            let (Some(n), Some(c)) = (as_int(n).filter(|n| *n >= 0), as_int(&c)) else {
                return Ok(None);
            };
            let (s0, s1): (i64, i64) = if slope == *i {
                (-c, n - c)
            } else if slope == neg(i)? {
                (c - n, c)
            } else {
                return Ok(None);
            };
            found = Some(match found {
                None => (s0, s1),
                Some((lo, hi)) => (lo.max(s0), hi.min(s1)),
            });
            continue;
        }
        if polynomial(&factor)
            || (factor.is_pow() && !factor.args()[0].free_symbols().contains(i) && polynomial(&factor.args()[1]))
        {
            continue;
        }
        return Ok(None);
    }
    Ok(found)
}

/// The sum of a summand zero outside a finite range of integers
/// ([`support`]) between symbolic limits: `T(b) - T(a - 1)`, `T(m)` the sum
/// from the start of the support to `m`, a `Piecewise` of the partial sums,
/// `0` below the support and the whole sum above it (Karr's convention
/// whatever the order of the limits). The conditions compare the limit with
/// integers: the sum is over the integers `k` with `a <= k <= b` also for a
/// limit which is not an integer. The sum of `binomial(6, k)` from `0` to `m`
/// was left unevaluated (sympy/sympy#31943) (`_finite_support_sum`).
fn finite_support_sum(f: &Basic, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    if (as_int(a).is_some() && as_int(b).is_some()) || is_oo(a) || is_neg_oo(b) {
        return Ok(None);
    }
    let Some((s0, s1)) = support(f, i)? else {
        return Ok(None);
    };
    if s1 < s0 {
        return Ok(Some(int(0)));
    }
    if s1 - s0 > MAX_SUPPORT {
        return Ok(None);
    }
    let mut partial: Vec<Basic> = Vec::new();
    let mut running: Basic = int(0);
    for k in s0..=s1 {
        let term: Basic = subs(f, i, &int(k))?;
        if has_head(&term, &undefined) {
            return Ok(None);
        }
        running = a2(&running, &term)?;
        partial.push(running.clone());
    }
    let whole: &Basic = &partial[partial.len() - 1];
    let up_to = |m: &Basic| -> R {
        if is_oo(m) {
            return Ok(whole.clone());
        }
        if is_neg_oo(m) {
            return Ok(int(0));
        }
        let below = |k: i64| crate::core::relational::lt(m, &int(k));
        let mut cases: Vec<(Basic, Basic)> = vec![(int(0), below(s0)?)];
        for (k, value) in (s0..s1).zip(&partial) {
            let last: usize = cases.len() - 1;
            if *value == cases[last].0 {
                cases[last].1 = below(k + 1)?;
            } else {
                cases.push((value.clone(), below(k + 1)?));
            }
        }
        let last: usize = cases.len() - 1;
        if *whole == cases[last].0 {
            cases[last].1 = true_();
        } else {
            cases.push((whole.clone(), true_()));
        }
        piecewise(&cases)
    };
    s2(&up_to(b)?, &up_to(&s2(a, &int(1))?)?).map(Some)
}

/// The largest lower index of a binomial coefficient written as a polynomial
/// of its upper one (`_POLYNOMIAL_BINOMIALS`).
const POLYNOMIAL_BINOMIALS: i64 = 8;

/// `f` with each `binomial(u, j)`, `u` with the index `i` and `j` an integer
/// from 1 to [`POLYNOMIAL_BINOMIALS`], written as the polynomial `u*(u -
/// 1)*...*(u - j + 1)/j!`, which it is for every `u`. Gosper's algorithm
/// divided by the zeros of the binomial: the sum of `binomial(k, 3)*x**k` from
/// 0 to `n` had the factor `binomial(n, 3)/(n*(n - 1)*(n - 2))`, which was
/// `nan` at `n = 2`, where the sum is 0 (and took a minute)
/// (`_binomials_as_polynomials`).
fn binomials_as_polynomials(f: &Basic, i: &Basic) -> R {
    use crate::core::function::{expand_method, expand_with, Hints};
    use crate::functions::combinatorial::factorials::{factorial, ff};
    let hints: Hints = Hints {
        log: false,
        func: true,
        ..Hints::DEFAULT
    };
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in f.preorder() {
        if !node.is_function(Function::Binomial) || rules.contains_key(&node) {
            continue;
        }
        let (u, j): (&Basic, &Basic) = (&node.args()[0], &node.args()[1]);
        if as_int(j).is_some_and(|j| (1..=POLYNOMIAL_BINOMIALS).contains(&j)) && u.free_symbols().contains(i) {
            let falling: Basic = expand_with(&ff(u, j)?, true, hints)?;
            let value: Basic = expand_method(&d2(&falling, &factorial(j)?)?)?;
            rules.insert(node.clone(), value);
        }
    }
    if rules.is_empty() {
        return Ok(f.clone());
    }
    Ok(f.xreplace(&rules))
}

/// The sum of `f` before it is expanded into its terms: two terms which
/// telescope, a hypergeometric term with factorials, binomials, gamma
/// functions or a sign `(-1)**k` by Gosper's algorithm (over a finite range);
/// `None` otherwise. Not SymPy's: the expanded terms are summed one by one,
/// each as a hypergeometric series, and the sum of `-k*rf(a, k)/k! + (k +
/// 1)*rf(a, k + 1)/(k + 1)!` from 0 to `n` took minutes, that of
/// `(-1)**k*(2*k + a + 1)/((k + a)*(k + a + 1))` 90 seconds
/// (`_summed_whole`).
fn summed_whole(f: &Basic, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    if f.is_add() && f.args().len() == 2 {
        let (l, r) = two_terms(f)?;
        if let Some(telescoped) = telescopic(&l, &r, limits)? {
            return Ok(Some(telescoped));
        }
    }
    if infinite_part(a)
        || infinite_part(b)
        || !combinatorial_or_alternating(f, i)?
        || is_hypergeometric(f, i)? != Some(true)
    {
        return Ok(None);
    }
    gosper_summed(f, f, limits)
}

/// Whether `f` has a factorial, binomial, rising or falling factorial or
/// gamma function of `i`, or a power of a negative number with `i` in the
/// exponent and a denominator with `i` (`_combinatorial_or_alternating`).
fn combinatorial_or_alternating(f: &Basic, i: &Basic) -> PolyResult<bool> {
    for node in f.preorder() {
        if matches!(
            node.head(),
            Head::Function(
                Function::Binomial
                    | Function::Factorial
                    | Function::FallingFactorial
                    | Function::RisingFactorial
                    | Function::Gamma
            )
        ) && node.has(i)
        {
            return Ok(true);
        }
        if node.is_pow() && node.args()[1].has(i) && yes(&node.args()[0], Predicate::negative) {
            // (a rational function times the sign: a power alone, (-1)**(2*k), is a geometric sum)
            return Ok(crate::core::expr::as_numer_denom(f)?.1.has(i));
        }
    }
    Ok(false)
}

/// `value` with the unevaluated sum for each of its branches (all of it if it
/// is no `Piecewise`) which has `zoo` or `nan` among its terms, for upper
/// limits which are symbols: the sum of `1/(k*(k - 1))` from 1 to `n` was `zoo
/// - 1/n`, also at `n = 0`, the empty sum; that of `a**k` from -1 to `n` had
/// the branch `zoo + 0**(n + 1)` at `a = 0`, also at `n = -2`. The infinite
/// sums are left alone (`_without_undefined_branches`).
fn without_undefined_branches(value: &Basic, f: &Basic, limits: &Limit) -> R {
    fn undefined_outside(e: &Basic) -> bool {
        // (outside the inner Piecewise, whose undefined branches may never be taken)
        undefined(e) || (!is_piecewise(e) && e.args().iter().any(undefined_outside))
    }
    let (_, low, high) = limits;
    if (as_int(low).is_some() && as_int(high).is_some()) || infinite_part(low) || infinite_part(high) {
        // (and the infinite sums: nan for the divergent Sum(k, (k, -oo, oo)) as in SymPy)
        return Ok(value.clone());
    }
    let left: Basic = crate::concrete::expr_with_limits::sum_(f, &[tuple(limits)])?;
    if is_piecewise(value) {
        let kept: Vec<(Basic, Basic)> = pairs(value)
            .into_iter()
            .map(|(e, c)| (if undefined_outside(&e) { left.clone() } else { e }, c))
            .collect();
        return piecewise(&kept);
    }
    Ok(if undefined_outside(value) { left } else { value.clone() })
}

/// Whether `e` has an infinity (`_infinite_part`).
fn infinite_part(e: &Basic) -> bool {
    has_head(e, &|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    })
}

/// The sum term by term over a definite range (`eval_sum_direct`).
pub fn eval_sum_direct(expr: &Basic, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    let dif: Basic = s2(b, a)?;
    if expr.is_mul() {
        let (without_i, with_i) = crate::core::expr::as_independent(expr, i, false)?;
        if without_i != int(1) {
            let s = eval_sum_direct(&with_i, limits)?;
            if truthy(&s) {
                let r: Basic = m2(&without_i, &s.expect("a sum"))?;
                if !is_nan(&r) {
                    return Ok(Some(r));
                }
            }
        } else {
            let (l, r) = two_terms(expr)?;
            if !l.has(i) {
                let s = eval_sum_direct(&r, limits)?;
                if truthy(&s) {
                    return Ok(Some(m2(&l, &s.expect("a sum"))?));
                }
            }
            if !r.has(i) {
                let s = eval_sum_direct(&l, limits)?;
                if truthy(&s) {
                    return Ok(Some(m2(&s.expect("a sum"), &r)?));
                }
            }
        }
    }
    let expr: Basic = apart(expr, i)?;
    if expr.is_add() {
        let (without_i, with_i) = crate::core::expr::as_independent(&expr, i, true)?;
        if without_i != int(0) {
            let s = eval_sum_direct(&with_i, limits)?;
            if truthy(&s) {
                let r: Basic = a2(&m2(&without_i, &a2(&dif, &int(1))?)?, &s.expect("a sum"))?;
                if !is_nan(&r) {
                    return Ok(Some(r));
                }
            }
        } else {
            let (l, r) = two_terms(&expr)?;
            let lsum = eval_sum_direct(&l, limits)?;
            let rsum = eval_sum_direct(&r, limits)?;
            if let (Some(ls), Some(rs)) = (lsum, rsum) {
                let total: Basic = a2(&ls, &rs)?;
                if !is_nan(&total) {
                    return Ok(Some(total));
                }
            }
        }
    }
    let n: i64 = as_int(&dif).ok_or_else(|| PolyError::Value("an integer range".to_string()))?;
    let terms: Vec<Basic> = (0..=n)
        .map(|j| subs(&expr, i, &a2(a, &int(j))?))
        .collect::<PolyResult<_>>()?;
    Ok(Some(add_all(&terms)?))
}

/// The sum by the symbolic methods (`eval_sum_symbolic`).
pub fn eval_sum_symbolic(f: &Basic, limits: &Limit) -> OptR {
    let f_orig: Basic = f.clone();
    let (i, a, b) = limits;
    if !f.has(i) {
        return Ok(Some(m2(f, &a2(&s2(b, a)?, &int(1))?)?));
    }
    let divergent = divergent_polynomial(f, limits)?;
    if divergent.is_some() {
        return Ok(divergent);
    }
    if f.is_mul() {
        let (without_i, with_i) = crate::core::expr::as_independent(f, i, false)?;
        if without_i != int(1) {
            let s = eval_sum_symbolic(&with_i, limits)?;
            if truthy(&s) {
                let r: Basic = m2(&without_i, &s.expect("a sum"))?;
                if !is_nan(&r) {
                    return Ok(Some(r));
                }
            }
        } else {
            let (l, r) = two_terms(f)?;
            if !l.has(i) {
                let s = eval_sum_symbolic(&r, limits)?;
                if truthy(&s) {
                    return Ok(Some(m2(&l, &s.expect("a sum"))?));
                }
            }
            if !r.has(i) {
                let s = eval_sum_symbolic(&l, limits)?;
                if truthy(&s) {
                    return Ok(Some(m2(&s.expect("a sum"), &r)?));
                }
            }
        }
    }
    let f: Basic = apart(f, i)?;
    if f.is_add() {
        let (l, r) = two_terms(&f)?;
        let lrsum = telescopic(&l, &r, limits)?;
        if truthy(&lrsum) {
            return Ok(lrsum);
        }
        let (without_i, with_i) = crate::core::expr::as_independent(&f, i, true)?;
        if without_i != int(0) {
            let s = eval_sum_symbolic(&with_i, limits)?;
            if truthy(&s) {
                let r: Basic = a2(&m2(&without_i, &a2(&s2(b, a)?, &int(1))?)?, &s.expect("a sum"))?;
                if !is_nan(&r) {
                    return Ok(Some(r));
                }
            }
        } else {
            let lsum = eval_sum_symbolic(&l, limits)?;
            let rsum = eval_sum_symbolic(&r, limits)?;
            if let (Some(ls), Some(rs)) = (lsum, rsum) {
                let total: Basic = a2(&ls, &rs)?;
                // (two divergent parts whose infinities do not cancel by numbers: the partial fractions of a
                // convergent sum, A/(n + 1) - A/(n + 5/2) with a symbolic A, were summed to oo*(10/9 - 4*a/9)
                // + oo*(8*a/9 - 20/9) + ...; SymPy has the same)
                let uncancelled: bool = infinite_part(&ls)
                    && infinite_part(&rs)
                    && !matches!(
                        total.head(),
                        Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
                    );
                if !is_nan(&total) && !uncancelled {
                    return Ok(Some(total));
                }
            }
        }
    }
    let nw: Basic = wild("n", &[]);
    if let Some(result) = matched(&f, &pw(i, &nw)?)? {
        if let Some(n) = get(&result, &nw).as_ref().and_then(as_int) {
            if n >= 0 {
                if is_oo(b) && !is_neg_oo(a) {
                    return Ok(Some(Basic::oo()));
                }
                if is_neg_oo(a) && !is_oo(b) {
                    // (not SymPy's oo for the odd powers too, sympy/sympy#31288 S2)
                    return Ok(Some(signed_infinity(n % 2 != 0)));
                }
                let bern = |x: &Basic| crate::functions::combinatorial::numbers::bernoulli(&int(n + 1), Some(x));
                let value: Basic = d2(&s2(&bern(&a2(b, &int(1))?)?, &bern(a)?)?, &int(n + 1))?;
                return Ok(Some(crate::core::function::expand_default(&value)?));
            }
            if as_int(a).is_some_and(|v| v >= 1) {
                let harmonic = |x: &Basic, m: Option<&Basic>| crate::functions::combinatorial::numbers::harmonic(x, m);
                let a1: Basic = s2(a, &int(1))?;
                if n == -1 {
                    return Ok(Some(s2(&harmonic(b, None)?, &harmonic(&a1, None)?)?));
                }
                let m: Basic = int(n.abs());
                return Ok(Some(s2(&harmonic(b, Some(&m))?, &harmonic(&a1, Some(&m))?)?));
            }
        }
    }
    let infinite_bound = |e: &Basic| has_head(e, &|n| matches!(n.head(), Head::Infinity | Head::NegativeInfinity));
    if !(infinite_bound(a) || infinite_bound(b)) {
        let (c1, c2, c3) = (
            wild("c1", std::slice::from_ref(i)),
            wild("c2", std::slice::from_ref(i)),
            wild("c3", std::slice::from_ref(i)),
        );
        let wexp: Basic = wild("wexp", &[]);
        // zoo**k is 1 at k = 0 and zoo after: no geometric sum (it was 0)
        let geometric = |e: &Vec<(Basic, Basic)>| {
            get(e, &c1).map_or(true, |base| {
                crate::core::expr::is(&base, Predicate::zero) != Some(true)
                    && crate::core::expr::is(&base, Predicate::infinite) != Some(true)
            })
        };
        let mut powers = matched(&crate::simplify::powsimp::powsimp_default(&f)?, &pw(&c1, &wexp)?)?;
        if let Some(e) = powers.as_mut() {
            if get(e, &c1).is_none() {
                // a summand equal to 1 matches with wexp = 0 and c1 left free
                // (SymPy's subs leaves c1 and finds q = 1); it raised KeyError
                e.push((c1.clone(), int(1)));
            }
        }
        if let Some(e) = powers.filter(geometric) {
            let exponent: Basic = get(&e, &wexp).unwrap_or_else(|| int(0));
            let mut rest: Vec<(Basic, Basic)> = e.iter().filter(|(k, _)| *k != wexp).cloned().collect();
            let linear: Basic = a2(&m2(&c2, i)?, &c3)?;
            if let Some(e_exp) = matched(&crate::core::function::expand_default(&exponent)?, &linear)? {
                for (k, v) in e_exp {
                    match rest.iter_mut().find(|(key, _)| *key == k) {
                        Some(entry) => entry.1 = v,
                        None => rest.push((k, v)),
                    }
                }
                let p: Basic = crate::core::subs::subs_pairs(&pw(&c1, &c3)?, &rest)?;
                let q: Basic = crate::core::subs::subs_pairs(&pw(&c1, &c2)?, &rest)?;
                let r: Basic = d2(
                    &m2(&p, &s2(&pw(&q, a)?, &pw(&q, &a2(b, &int(1))?)?)?)?,
                    &s2(&int(1), &q)?,
                )?;
                let l: Basic = m2(&p, &a2(&s2(b, a)?, &int(1))?)?;
                return Ok(Some(piecewise(&[
                    (l, crate::core::relational::eq(&q, &int(1))?),
                    (r, true_()),
                ])?));
            }
        }
        if let Some(gosper) = gosper_summed(&f, &f_orig, limits)? {
            return Ok(Some(gosper));
        }
    }
    if let Some(h) = eval_sum_hyper(&f_orig, limits)? {
        return Ok(Some(h));
    }
    // (not SymPy's, summation round task SA: eval_sum_residue, the cotangents of complex poles in real functions)
    if let Some(rr) = super::rational::residue_sum(&f_orig, &limits.0, &limits.1, &limits.2)? {
        return Ok(Some(rr));
    }
    let factored: Basic = crate::polys::polytools::factor(&f_orig, &[], false, true)?;
    if factored != f_orig {
        return eval_sum_symbolic(&factored, limits);
    }
    Ok(None)
}

fn signed_infinity(negative: bool) -> Basic {
    if negative {
        Basic::atom(Head::NegativeInfinity)
    } else {
        Basic::oo()
    }
}

/// The sum of a polynomial in the index with a leading coefficient of known
/// sign over a range with an infinite bound, by the sign of the leading term
/// there (`k**3 + k**2` from `-oo` is `-oo`, whose two terms diverge to
/// infinities of different signs); `None` for another summand and when the two
/// ends of `(-oo, oo)` have different signs (`_divergent_polynomial`).
fn divergent_polynomial(f: &Basic, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    let (left, right) = (is_neg_oo(a), is_oo(b));
    let polynomial = || {
        crate::core::expr::polynomial_like(
            f,
            std::slice::from_ref(i),
            crate::core::expr::PolynomialKind::Polynomial,
        ) == Some(true)
    };
    if !(left || right) || is_oo(a) || is_neg_oo(b) || !polynomial() {
        return Ok(None);
    }
    let Some(p) = upoly_of(f, i)? else {
        return Ok(None);
    };
    if p.degree() < 1 || !(0..=p.degree()).all(|j| yes(&p.nth(j), Predicate::finite)) {
        return Ok(None);
    }
    let odd: bool = p.degree() % 2 == 1;
    if left && right && odd {
        return Ok(None);
    }
    let lc: Basic = p.lc();
    if yes(&lc, Predicate::positive) {
        return Ok(Some(signed_infinity(left && odd)));
    }
    if yes(&lc, Predicate::negative) {
        return Ok(Some(signed_infinity(!(left && odd))));
    }
    Ok(None)
}

/// The sum of `f` (the summand `f_orig` before its partial fractions) by
/// Gosper's algorithm, with the cases of the poles of the certificate and of
/// the denominator of the value in the parameters; `None` when `f` is not
/// Gosper-summable (`_gosper_sum`).
fn gosper_summed(f: &Basic, f_orig: &Basic, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    let Some(certificate) = crate::concrete::gosper::gosper_term(f, i)? else {
        return Ok(None);
    };
    let Some(g) = crate::concrete::gosper::gosper_definite(f, &certificate, i, a, b)? else {
        return Ok(None);
    };
    let mut cases: Vec<(Basic, Basic)> = certificate_cases(f_orig, &certificate, &g, limits)?;
    if g.is_mul() || g.is_add() {
        let bound: std::collections::BTreeSet<Basic> = a.free_symbols().into_iter().chain(b.free_symbols()).collect();
        let non_limit: Vec<Basic> = g.free_symbols().into_iter().filter(|s| !bound.contains(s)).collect();
        let den: Basic =
            crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(&g, false, true)?)?.1;
        let den_free = den.free_symbols();
        let den_sym: Vec<Basic> =
            crate::core::sorting::ordered(non_limit.into_iter().filter(|s| den_free.contains(s)).collect());
        for v in den_sym {
            let sols = match crate::concrete::delta::solve(&den, &v) {
                Ok(s) => s,
                Err(e) if swallowed(&e) => continue,
                Err(e) => return Err(e),
            };
            // (not SymPy's, which takes the first solution only: k*binomial(a, k)/binomial(n, k) summed from 1
            // to n has the denominator (a - n - 2)*(a - n - 1), and the value was nan on a = n + 2)
            for sol in sols {
                let inner: Basic = crate::concrete::expr_with_limits::sum_(&subs(f_orig, &v, &sol)?, &[tuple(limits)])?;
                let value: Basic = if matches!(inner.head(), Head::Sum) {
                    sum_doit(&inner, true)?
                } else {
                    inner
                };
                if !has_head(&value, &undefined) {
                    // (not SymPy's: a term 1/0 at the point)
                    cases.push((value, crate::core::relational::eq(&v, &sol)?));
                }
            }
            break;
        }
        cases.push((g, true_()));
        return Ok(Some(piecewise(&cases)?));
    }
    if is_nan(&g) {
        return Ok(None);
    }
    if cases.is_empty() {
        return Ok(Some(g));
    }
    cases.push((g, true_()));
    Ok(Some(piecewise(&cases)?))
}

pub(crate) fn allowed_value(v: &Basic, r: &Basic) -> bool {
    if yes(v, Predicate::integer) && is(r, Predicate::integer) == Some(false) {
        return false;
    }
    if yes(v, Predicate::real) && is(r, Predicate::real) == Some(false) {
        return false;
    }
    let refuted = [
        (Predicate::nonnegative, Predicate::negative),
        (Predicate::positive, Predicate::nonpositive),
        (Predicate::nonpositive, Predicate::positive),
        (Predicate::negative, Predicate::nonnegative),
    ];
    !refuted.iter().any(|(fact, test)| yes(v, *fact) && yes(r, *test))
}

fn certificate_cases(f: &Basic, certificate: &Basic, value: &Basic, limits: &Limit) -> PolyResult<Vec<(Basic, Basic)>> {
    let (i, a, b) = limits;
    let den: Basic =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(certificate, false, true)?)?.1;
    if den.free_symbols().iter().all(|s| s == i) {
        return Ok(Vec::new());
    }
    let factors = match crate::polys::polytools::factor_list(&den, &[]) {
        Ok((_, fs)) => fs,
        Err(PolyError::Polys(..)) => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let mut seen: Vec<(Basic, Basic)> = Vec::new();
    for (fac, _) in factors {
        if fac.has(i) || fac.free_symbols().is_empty() {
            continue;
        }
        for v in crate::core::sorting::ordered(fac.free_symbols().into_iter().collect()) {
            let sols = match crate::concrete::delta::solve(&fac, &v) {
                Ok(s) => s,
                Err(e) if swallowed(&e) => continue,
                Err(e) => return Err(e),
            };
            for r in sols {
                if seen.contains(&(v.clone(), r.clone())) || !allowed_value(&v, &r) {
                    continue;
                }
                seen.push((v.clone(), r.clone()));
                let limit: Basic = Basic::new(Head::Tuple, vec![i.clone(), subs(a, &v, &r)?, subs(b, &v, &r)?]);
                let inner: Basic = crate::concrete::expr_with_limits::sum_(&subs(f, &v, &r)?, &[limit])?;
                let at: Basic = if matches!(inner.head(), Head::Sum) {
                    sum_doit(&inner, true)?
                } else {
                    inner
                };
                if matches!(at.head(), Head::Sum) || has_head(&at, &undefined) {
                    // (zoo: a term 1/0 at the point)
                    continue;
                }
                let generic: Basic = subs(value, &v, &r)?;
                if !has_head(&generic, &is_nan) && crate::core::function::expand_default(&s2(&at, &generic)?)? == int(0)
                {
                    continue;
                }
                cases.push((at, crate::core::relational::eq(&v, &r)?));
            }
            break;
        }
    }
    Ok(cases)
}

fn merge_point_cases(value: &Basic) -> R {
    if is_piecewise(value) || !has_head(value, &is_piecewise) {
        return Ok(value.clone());
    }
    let mut points: Vec<(Basic, Basic)> = Vec::new();
    let mut pieces: Vec<Basic> = Vec::new();
    for n in value.preorder() {
        if is_piecewise(&n) && !pieces.contains(&n) {
            pieces.push(n);
        }
    }
    let mut generic_rule: Vec<(Basic, Basic)> = Vec::new();
    for p in &pieces {
        let ps: Vec<(Basic, Basic)> = pairs(p);
        if !is_true(&ps[ps.len() - 1].1) {
            return Ok(value.clone());
        }
        for (e, cond) in &ps[..ps.len() - 1] {
            if !matches!(cond.head(), Head::Relational(crate::core::basic::RelOp::Eq)) {
                return Ok(value.clone());
            }
            let (v, c) = (&cond.args()[0], &cond.args()[1]);
            if !v.is_symbol() || !crate::core::assumptions::is_number(c) || has_head(e, &is_piecewise) {
                return Ok(value.clone());
            }
            if !points.contains(&(v.clone(), c.clone())) {
                points.push((v.clone(), c.clone()));
            }
        }
        generic_rule.push((p.clone(), ps[ps.len() - 1].0.clone()));
    }
    let map: std::collections::HashMap<Basic, Basic> = generic_rule.into_iter().collect();
    let generic: Basic = crate::core::function::xreplace_evaluated(value, &map)?;
    if has_head(&generic, &is_piecewise) {
        return Ok(value.clone());
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (v, c) in points {
        let at: Basic = subs(value, &v, &c)?;
        if has_head(&at, &is_piecewise) || has_head(&at, &is_nan) {
            return Ok(value.clone());
        }
        if crate::core::function::expand_default(&s2(&at, &subs(&generic, &v, &c)?)?)? != int(0) {
            cases.push((at, crate::core::relational::eq(&v, &c)?));
        }
    }
    cases.push((generic, true_()));
    piecewise(&cases)
}

fn coeff_mul(e: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<Basic>)> {
    if !e.is_mul() {
        return Ok(if e.has(x) {
            (int(1), vec![e.clone()])
        } else {
            (e.clone(), Vec::new())
        });
    }
    let free: Vec<Basic> = e.args().iter().filter(|a| !a.has(x)).cloned().collect();
    Ok((mul_all(&free)?, e.args().iter().filter(|a| a.has(x)).cloned().collect()))
}

/// The terms 0 at the start of a series looked at before its term is
/// simplified (`_LEADING_ZEROS`).
const LEADING_ZEROS: i64 = 64;

/// The sum of `f` from `a` to `oo` as a hypergeometric function expanded, with
/// its condition of convergence; `None` when `f` is not a hypergeometric term
/// of the needed form (`_eval_sum_hyper`).
fn sum_hyper_at(f: &Basic, i: &Basic, a: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if *a != int(0) {
        // (a new index which is only nonnegative: the index of the sum from a = 1 is positive, and its assumptions
        // simplified the ratio of the terms from 0: binomial(2, k + 2)/binomial(2, k + 1) is 0 for k >= 1, and the sum
        // of x**k*binomial(2, k) from 1 was 2*x instead of 2*x + x**2)
        let name: String = match i.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => i.to_string(),
        };
        let j: Basic =
            crate::core::symbol::Dummy::new(&name, &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
        return sum_hyper_at(&subs(f, i, &a2(&j, a)?)?, &j, &int(0));
    }
    if subs(f, i, &int(0))? == int(0) {
        // not SymPy's, which shifts by one and simplifies the term at each step: the first term which is not 0
        // is looked for at the integers (a term 0 at every one of them, rf(0, k), made the recursion run for
        // minutes)
        for first in 1..=LEADING_ZEROS {
            if subs(f, i, &int(first))? != int(0) {
                return sum_hyper_at(&subs(f, i, &a2(i, &int(first))?)?, i, &int(0));
            }
        }
        let positive: Basic =
            crate::core::symbol::Dummy::new("i", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let simplified: Basic = crate::simplify::simplify::simplify(
            &subs(f, i, &positive)?,
            &crate::simplify::simplify::Options::default(),
        )?;
        if simplified == int(0) {
            return Ok(Some((int(0), true_())));
        }
        return Ok(None);
    }
    let Some(hs) = crate::concrete::gosper::hypersimp(f, i)? else {
        return Ok(None);
    };
    let hs: Basic = if hs.is_float() {
        crate::simplify::nsimplify::nsimplify(&hs, &[], None, false, None, "base10")?
    } else {
        hs
    };
    let (numer, denom) = crate::simplify::radsimp::fraction(&crate::polys::polytools::factor(&hs, &[], false, true)?)?;
    let (top, topl) = coeff_mul(&numer, i)?;
    let (bot, botl) = coeff_mul(&denom, i)?;
    let mut ab: [Basic; 2] = [top, bot];
    let mut params: [Vec<Basic>; 2] = [Vec::new(), Vec::new()];
    for (k, facs) in [topl, botl].iter().enumerate() {
        for fac in facs {
            let (mut fac, mut multiplicity) = (fac.clone(), 1i64);
            if fac.is_pow() {
                let Some(m) = as_int(&fac.args()[1]) else {
                    return Ok(None);
                };
                multiplicity = m;
                fac = fac.args()[0].clone();
            }
            let p = match crate::concrete::gosper::UPoly::of(&fac, i) {
                Ok(p) => p,
                Err(PolyError::Value(_)) => return Ok(None),
                Err(e) => return Err(e),
            };
            if p.degree() != 1 {
                return Ok(None);
            }
            let (m, n) = (p.nth(1), p.nth(0));
            ab[k] = m2(&ab[k], &pw(&m, &int(multiplicity))?)?;
            let ratio: Basic = d2(&n, &m)?;
            for _ in 0..multiplicity.max(0) {
                params[k].push(ratio.clone());
            }
        }
    }
    let mut ap: Vec<Basic> = params[0].clone();
    ap.push(int(1));
    let bq: Vec<Basic> = params[1].clone();
    let x: Basic = d2(&ab[0], &ab[1])?;
    let h: Basic = crate::functions::special::hyper::hyper(&ap, &bq, &x)?;
    let statement: Basic = if matches!(h.head(), Head::Hyper) {
        crate::functions::special::hyper::convergence_statement(&h)?
    } else {
        true_()
    };
    let mut head: Basic = subs(&crate::simplify::gammasimp::combsimp_generic(f)?, i, &int(0))?;
    if head == int(0) {
        // (not the first term of the summand simplified for a generic index where it is 0 and the term is a number
        // which is not: binomial(k - 1, k) is 0 for k >= 1, and its sum from 0 was 0 instead of its first term
        // binomial(-1, 0) = 1; a first term with a parameter, binomial(n, n + 1) in a tail, stays generic, see
        // under_the_condition)
        let first: Basic = subs(f, i, &int(0))?;
        if crate::core::assumptions::is_number(&first) {
            head = first;
        }
    }
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    Ok(Some((
        m2(&head, &hyperexpand(&h, false, Rewrite::Default, None)?)?,
        statement,
    )))
}

fn count_illegal(e: &Basic) -> usize {
    e.preorder()
        .iter()
        .filter(|n| {
            matches!(
                n.head(),
                Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
            )
        })
        .count()
}

fn is_hypergeometric(f: &Basic, i: &Basic) -> PolyResult<Option<bool>> {
    if has_head(f, &is_piecewise) {
        return Ok(None);
    }
    Ok(Some(crate::concrete::gosper::consecutive_ratio(f, i)?.is_some()))
}

/// The sum of a hypergeometric term through `hyperexpand` (`eval_sum_hyper`).
/// The cases of the sum of `f` from `a` to `b` at the values of a symbol of
/// `b` with `b = a - 1, a - 2, a - 3` where the closed form `closed` (valid
/// under `cond`) is shown not to have the value of the sum (it is not a
/// number there, or has another numerical value at sample values of the
/// symbols): 0 for `b = a - 1` and `-(f(b + 1) + ... + f(a - 1))` below
/// (Karr's convention) (`_short_sum_cases`). The closed form is an
/// expansion for generic parameters: `Sum(x**i/factorial(i), (i, 0, n))`
/// was `exp(x)` at `n = -1`, an empty sum.
fn short_sum_cases(
    f: &Basic,
    i: &Basic,
    a: &Basic,
    b: &Basic,
    closed: &Basic,
    cond: &Basic,
) -> PolyResult<Vec<(Basic, Basic)>> {
    use crate::core::function::expand_default as expand;
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let mut symbols: Vec<Basic> = b.free_symbols().into_iter().filter(|s| s != i).collect();
    symbols.sort_by_cached_key(crate::core::sorting::sort_key);
    for below in 0..3i64 {
        let length: Basic = expand(&a2(&s2(b, a)?, &int(1 + below))?)?;
        for sym in &symbols {
            let slope: Basic = crate::core::function::derivative(&length, sym)?;
            if slope.as_rational().is_none() || slope == Basic::zero() {
                continue;
            }
            let point: Basic = expand(&s2(sym, &crate::core::mul::div(&length, &slope)?)?)?;
            if point.free_symbols().contains(sym) {
                continue;
            }
            if yes(sym, Predicate::integer) && crate::core::expr::is(&point, Predicate::integer) == Some(false) {
                break;
            }
            let at_where: Basic = crate::core::relational::eq(sym, &point)?;
            let false_b: Basic = Basic::atom(Head::BooleanFalse);
            if at_where == false_b || subs(cond, sym, &point)? == false_b {
                break;
            }
            let mut terms: Vec<Basic> = Vec::new();
            for t in 1..=below {
                terms.push(subs(f, i, &s2(a, &int(t))?)?);
            }
            // (also the symbol of the summand, and of the lower limit)
            let value: Basic = subs(&neg(&crate::core::add::add(&terms)?)?, sym, &point)?;
            let at_point: Basic = subs(closed, sym, &point)?;
            if count_illegal(&value) == 0
                && at_point != value
                && expand(&s2(&at_point, &value)?)? != Basic::zero()
                && numerically_different(&at_point, &value)
            {
                cases.push((value, at_where));
            }
            break;
        }
    }
    Ok(cases)
}

/// Whether `u` is not a number (`nan`, an infinity) or the two expressions
/// have different reliable numerical values at a sample point of their
/// symbols (integers for the integer symbols); `false` when no values are
/// found (`_numerically_different`).
pub(crate) fn numerically_different(u: &Basic, v: &Basic) -> bool {
    if count_illegal(u) > 0 {
        return true;
    }
    let mut symbols: Vec<Basic> = u.free_symbols().into_iter().chain(v.free_symbols()).collect();
    symbols.sort_by_cached_key(crate::core::sorting::sort_key);
    symbols.dedup();
    for start in [3i64, 8] {
        let values: Vec<(Basic, Basic)> = symbols
            .iter()
            .enumerate()
            .map(|(index, sym)| {
                let index: i64 = index as i64;
                let value: Basic = if yes(sym, Predicate::integer) {
                    int(start + 2 * index)
                } else {
                    Basic::rational(
                        crate::numbers::Int::from(7 * (start + index) + 2),
                        crate::numbers::Int::from(5),
                    )
                    .unwrap_or_else(|_| int(start))
                };
                (sym.clone(), value)
            })
            .collect();
        let first = crate::numeric::reliable_complex(u, 25, &values);
        let second = crate::numeric::reliable_complex(v, 25, &values);
        if let (Some(x), Some(y)) = (first, second) {
            let size = |z: (f64, f64)| z.0.hypot(z.1);
            let gap: f64 = (x.0 - y.0).hypot(x.1 - y.1);
            if gap > 1e-12 * size(x).max(size(y)).max(1.0) {
                return true;
            }
        }
    }
    false
}

/// The sum of a hypergeometric term by [`hyperexpanded_sum`], checked
/// ([`crate::concrete::sum_checks`]): SymPy's is `nan` for `Sum(1/((k +
/// 1/2)*(k + 2)), (k, 0, oo))` (`eval_sum_hyper`).
pub fn eval_sum_hyper(f: &Basic, limits: &Limit) -> OptR {
    let (i, a, b) = limits;
    if is_hypergeometric(f, i)? == Some(false) || s2(b, a)?.is_integer_value() {
        return Ok(None);
    }
    let closed: Option<Basic> = hyperexpanded_sum(f, limits)?;
    if is_neg_oo(a) {
        return Ok(closed);
    }
    use crate::concrete::sum_checks::{checked_closed_form, with_regular_gammas, with_rising_factorials};
    match checked_closed_form(f, i, a, b, closed)? {
        // (not SymPy's: the quotients of gamma functions at integers as factorials and binomials, gamma(2*n + 1)/
        // gamma(n + 1)**2 as binomial(2*n, n), concrete.presentation)
        Some(closed) => {
            let regular: Basic = with_rising_factorials(&with_regular_gammas(&closed, b)?, b)?;
            super::presentation::combinatorial_form(&regular).map(Some)
        }
        None => Ok(None),
    }
}

/// The condition of convergence of a series in `1/z` with its relations
/// multiplied by their denominators: `1/Abs(z) < 1` as `Abs(z) > 1` and
/// `Ne(1/z, -1)` as `Ne(z, -1)`, which have a truth value at `z = 0` too
/// (`zoo < 1` raises `TypeError`) (`_without_moduli_in_denominators`).
fn without_moduli_in_denominators(c: &Basic) -> R {
    use crate::core::basic::RelOp;
    use crate::core::relational::{le, lt, ne};
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for relation in c.preorder() {
        let Head::Relational(op) = relation.head() else {
            continue;
        };
        let op: RelOp = *op;
        if !matches!(op, RelOp::Lt | RelOp::Le | RelOp::Ne) {
            continue;
        }
        let (lhs, rhs): (&Basic, &Basic) = (&relation.args()[0], &relation.args()[1]);
        if !rhs.is_integer_value() || *rhs == int(0) {
            continue;
        }
        let (numerator, denominator) = crate::core::expr::as_numer_denom(lhs)?;
        if denominator.free_symbols().is_empty() {
            continue;
        }
        let other: Basic = m2(&denominator, rhs)?;
        if op == RelOp::Ne {
            rule.insert(relation.clone(), ne(&other, &numerator)?);
        } else if yes(&denominator, Predicate::extended_nonnegative) {
            let compared: Basic = if op == RelOp::Lt {
                lt(&numerator, &other)?
            } else {
                le(&numerator, &other)?
            };
            rule.insert(relation.clone(), compared);
        }
    }
    if rule.is_empty() {
        return Ok(c.clone());
    }
    Ok(c.xreplace(&rule))
}

/// `head - tail` (the series from the lower limit and from `b + 1`) and its
/// condition `cond`; the head alone for `n >= 0`, on its own condition
/// `of_head`, when the tail vanishes for the nonnegative values of an integer
/// symbol `n` of `b`.
///
/// The factor `binomial(n, n + 1)` is 0 for `n >= 0` and 1 for `n = -1`: it
/// stayed in the sum of `(-1)**k*binomial(n, k)/(k + z)` for an integer `n`
/// of unknown sign, which was `nan` at `z = -4`, `n = 3`
/// (`_under_the_condition`).
fn under_the_condition(
    head: &Basic,
    tail: &Basic,
    b: &Basic,
    of_head: &Basic,
    cond: Basic,
) -> PolyResult<(Basic, Basic)> {
    use crate::core::symbol::Dummy;
    let mut symbols: Vec<Basic> = b.free_symbols().into_iter().collect();
    symbols.sort_by_cached_key(crate::core::sorting::sort_key);
    for s in symbols {
        let name: String = match s.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => continue,
        };
        if !yes(&s, Predicate::integer) || is(&s, Predicate::nonnegative).is_some() {
            continue;
        }
        let of_sign = |sign: Predicate| Dummy::new(&name, &[(Predicate::integer, true), (sign, true)]).0;
        let n: Basic = of_sign(Predicate::nonnegative);
        if subs(tail, &s, &n)? == int(0) {
            let below: Basic = subs(of_head, &s, &of_sign(Predicate::negative))?;
            if matches!(below.head(), Head::BooleanFalse) {
                return Ok((head.clone(), of_head.clone()));
            }
            let holds: Basic = subs(&subs(of_head, &s, &n)?, &n, &s)?;
            let sign: Basic = crate::core::relational::ge(&s, &int(0))?;
            return Ok((head.clone(), crate::core::logic::and_(&[holds, sign])));
        }
    }
    Ok((s2(head, tail)?, cond))
}

/// `None` for a `TypeError` (a comparison of a number which is not real).
fn type_soft(r: R) -> OptR {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Type(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The polynomial `e` in `i`, `None` when it is not one.
fn upoly_of(e: &Basic, i: &Basic) -> PolyResult<Option<crate::concrete::gosper::UPoly>> {
    match crate::concrete::gosper::UPoly::of(e, i) {
        Ok(p) => Ok(Some(p)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The condition on the symbols of `start` under which the series of `f` from
/// `start`, written by the ratio of its consecutive terms from the first one
/// ([`sum_hyper_at`]), is the sum of its terms: no pole of the ratio `f(i +
/// 1)/f(i)` at an integer `i >= start`, where a term `0` may be followed by
/// nonzero ones. The ratio of `binomial(n, k)**2/2**k` has its pole at `k =
/// -1`: the series from `n`, `binomial(n, n)**2/2**n`, is the sum from `n` for
/// `n >= -1` only, and the sum from 0 to `n - 1`, `hyper((-n, -n), (1,), 1/2)
/// - binomial(n, n)**2/2**n`, was `104` at `n = -3` instead of 0 (Karr's
/// convention, the terms at negative `k` being 0). For a number `start`
/// `false` when a term from `start` to the pole is not 0 (the leading zeros are
/// skipped): the series of `(k - 10)/((k - 1)*k*(k + 2))` from 2 ends at its
/// zero `k = 10`, and the sum to `oo` was `-76/55`, that of the terms from 2 to
/// 9, instead of `-4/3`. With `parametric` (a finite sum, whose terms beyond a
/// pole of the term are not in the range) also the condition that a pole which
/// depends on the parameters is not such an integer: the sum of
/// `2**k*k**2*binomial(n, k)/RisingFactorial(a + 1, k)` from 0 to `n - 1` was
/// 1.7293... at `a = -2, n = 1`, where it is 0 (`_tail_from`).
fn tail_from(f: &Basic, i: &Basic, start: &Basic, parametric: bool) -> R {
    use crate::core::function::{derivative, expand_method};
    use crate::core::logic::{and_, false_, not_};
    use crate::core::relational::{ge, gt};
    let of_start = start.free_symbols();
    if !of_start.is_empty() && !of_start.iter().any(|s| yes(s, Predicate::integer)) {
        return Ok(true_());
    }
    let Some(ratio) = crate::concrete::gosper::hypersimp(f, i)? else {
        return Ok(true_());
    };
    let mut holds: Vec<Basic> = Vec::new();
    let factorial_zeros: Vec<Basic> = if parametric {
        rising_factorial_zeros(f, i)?
    } else {
        Vec::new()
    };
    let factored: Basic = crate::polys::polytools::factor(&ratio, &[], false, true)?;
    let denominator: Basic = crate::simplify::radsimp::fraction(&factored)?.1;
    for fac in crate::core::expr::factors_of(&denominator) {
        let fac: Basic = if fac.is_pow() { fac.args()[0].clone() } else { fac };
        if !fac.has(i) {
            continue;
        }
        let Some(p) = upoly_of(&fac, i)?.filter(|p| p.degree() == 1) else {
            continue;
        };
        let pole: Basic = d2(&neg(&p.nth(0))?, &p.nth(1))?;
        if parametric && !pole.free_symbols().is_empty() && !pole.has(i) {
            // (only the zeros of the rising factorials in the denominator: a pole of the term itself, k + z in its
            // denominator, has the cases of with_pole_cases, and 1/factorial(b + k) is 0 before the pole)
            let mut of_factorial: bool = false;
            for r in &factorial_zeros {
                of_factorial = of_factorial || expand_method(&s2(&pole, r)?)? == int(0);
            }
            if of_factorial {
                if let Some(inside) = type_soft(crate::concrete::sum_checks::integer_in_range(
                    &pole,
                    &pole,
                    start,
                    &Basic::oo(),
                ))? {
                    holds.push(not_(&inside));
                }
            }
            continue;
        }
        if !crate::core::expr::is_integer_class(&pole) {
            continue;
        }
        // (the first index past the pole is a start which is no longer reached: start > pole)
        let length: Basic = expand_method(&s2(start, &pole)?)?;
        if crate::core::expr::is_integer_class(&length) {
            if yes(&length, Predicate::positive) {
                continue;
            }
            let Some(back) = as_int(&length).filter(|l| *l >= -60) else {
                return Ok(false_());
            };
            for j in 0..=-back {
                if !yes(&subs(f, i, &a2(start, &int(j))?)?, Predicate::zero) {
                    return Ok(false_());
                }
            }
            continue;
        }
        let symbols: Vec<Basic> = length.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
        if let [s] = symbols.as_slice() {
            if yes(s, Predicate::integer) && derivative(&length, s)? == int(1) {
                holds.push(ge(s, &expand_method(&a2(&s2(s, &length)?, &int(1))?)?)?);
                continue;
            }
        }
        holds.push(gt(&length, &int(0))?);
    }
    Ok(and_(&holds))
}

/// The poles `-c - d` of the ratio of consecutive terms of `f` which come from
/// a factor `RisingFactorial(c, i + d)` of its denominator (`c` free of `i`):
/// past them the factor is 0 when `c` is a nonpositive integer
/// (`_rising_factorial_zeros`).
fn rising_factorial_zeros(f: &Basic, i: &Basic) -> PolyResult<Vec<Basic>> {
    let mut zeros: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(f) {
        for factor in crate::core::expr::factors_of(&term) {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            if !base.is_function(Function::RisingFactorial)
                || !crate::core::expr::is_integer_class(&exponent)
                || !yes(&exponent, Predicate::negative)
            {
                continue;
            }
            let (c, m): (&Basic, &Basic) = (&base.args()[0], &base.args()[1]);
            if c.has(i) || crate::core::function::derivative(m, i)? != int(1) {
                continue;
            }
            zeros.push(crate::core::function::expand_method(&s2(&neg(c)?, &s2(m, i)?)?)?);
        }
    }
    Ok(zeros)
}

/// The condition on the parameters under which no zero of a factor linear in
/// `i` of the numerator of `f` which depends on them is an integer from `a` to
/// `b`: the series by the ratio of the terms ends there ([`tail_from`]), and a
/// zero beyond `b` ends the series of the tail too. The sum of `(k*(a - 2) +
/// 5/4)/((a + k)*(k + 2)*(a + k + 1))` from 0 to `oo` was `10/21` at `a = 3/4`,
/// where the term is 0 at `k = 1`, instead of 0.2295907547...
/// (`_no_zero_inside`).
fn no_zero_inside(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::core::expr::{as_numer_denom, factors_of, polynomial_like, PolynomialKind};
    use crate::core::logic::{and_, not_};
    // (the polynomial factors: (a/2)**k*(a + k*(a - 2) + 2) is 0 at k = 3 for a = 1)
    let joined: Basic = crate::polys::rationaltools::together(f, false, true)?;
    let polynomial: Vec<Basic> = factors_of(&as_numer_denom(&joined)?.0)
        .into_iter()
        .filter(|g| polynomial_like(g, std::slice::from_ref(i), PolynomialKind::Polynomial) == Some(true))
        .collect();
    let numerator: Basic = mul_all(&polynomial)?;
    if !numerator.has(i) {
        return Ok(true_());
    }
    use crate::error::PolysErrorKind;
    let factors = match crate::polys::polytools::factor_list(&numerator, std::slice::from_ref(i)) {
        Ok((_, factors)) => factors,
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed | PolysErrorKind::PolynomialError, _)) => {
            return Ok(true_())
        }
        Err(e) if swallowed(&e) => return Ok(true_()),
        Err(e) => return Err(e),
    };
    let mut holds: Vec<Basic> = Vec::new();
    for (fac, _) in factors {
        let Some(p) = upoly_of(&fac, i)?.filter(|p| p.degree() == 1) else {
            continue;
        };
        let zero: Basic = crate::polys::polytools::cancel(&d2(&neg(&p.nth(0))?, &p.nth(1))?, &[])?;
        if zero.free_symbols().is_empty() || zero.has(i) {
            continue;
        }
        if let Some(inside) = type_soft(crate::concrete::sum_checks::integer_in_range(&zero, &zero, a, b))? {
            holds.push(not_(&inside));
        }
    }
    Ok(and_(&holds))
}

/// A finite sum found by [`difference_of_series`].
struct SeriesDifference {
    /// The cases of the short sums below the range ([`short_sum_cases`]).
    short: Vec<(Basic, Basic)>,
    closed: Basic,
    /// The condition under which `closed` is the sum.
    cond: Basic,
}

/// The finite sum of `f` from `a` to `b` (a symbolic number of terms) as the
/// series from `a` less the series from `b + 1`: the cases of the short sums
/// below the range ([`short_sum_cases`]), the closed form and the condition
/// under which it is the sum; `None` when a series is not found, or with an
/// infinity which `f` has not, or never converges (SymPy's `eval_sum_hyper` for
/// a finite range) (`_difference_of_series`).
fn difference_of_series(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<SeriesDifference>> {
    use crate::core::logic::{and_, false_};
    let had: usize = count_illegal(f);
    let Some((r1, c1)) = sum_hyper_at(f, i, a)?.filter(|(r, _)| count_illegal(r) <= had) else {
        return Ok(None);
    };
    let after: Basic = a2(b, &int(1))?;
    let tail: Option<(Basic, Basic)> = sum_hyper_at(f, i, &after)?.filter(|(r, _)| count_illegal(r) <= had);
    let of_head: Basic = without_moduli_in_denominators(&c1)?;
    let (closed, cond): (Basic, Basic) = match tail {
        Some((r2, c2)) => {
            let cond: Basic = and_(&[of_head.clone(), without_moduli_in_denominators(&c2)?]);
            if cond == false_() {
                return Ok(None);
            }
            under_the_condition(&r1, &r2, b, &of_head, cond)?
        }
        // (not SymPy's: the series from a ends at b, the ratio of the terms being 0 there, and is the sum for b >= a
        // whatever the terms beyond: those of binomial(n, k)**2/binomial(2*n, 2*k) are 0/0, the series from n + 1 nan,
        // and the sum from 0 to n, 4**n/binomial(2*n, n), was left alone. Only for an integer b - a: the series from a
        // reaches b then)
        None if yes(&s2(b, a)?, Predicate::integer) && ends_at(f, i, b)? => {
            (r1, and_(&[of_head, crate::core::relational::ge(b, a)?]))
        }
        None => return Ok(None),
    };
    // (the short sums below the range by the terms, then the closed form where its tail is the series)
    let short: Vec<(Basic, Basic)> = short_sum_cases(f, i, a, b, &closed, &cond)?;
    let cond: Basic = and_(&[cond, terms_condition(f, i, a, b)?]);
    Ok(Some(SeriesDifference { short, closed, cond }))
}

/// The part of the condition of [`difference_of_series`] which needs no series:
/// the series from `a` and from `b + 1` are the sums of their terms
/// ([`tail_from`]) and no term from `a` to `b` is a zero which ends them
/// ([`no_zero_inside`]). The whole condition is `true` only when this part is
/// (`_terms_condition`).
fn terms_condition(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    Ok(crate::core::logic::and_(&[
        tail_from(f, i, a, true)?,
        tail_from(f, i, &a2(b, &int(1))?, true)?,
        no_zero_inside(f, i, a, b)?,
    ]))
}

/// Whether [`terms_condition`] is `true`: its parts one by one, the cheapest
/// first (no ratio of the terms), until one is not (`_terms_hold`).
fn terms_hold(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    Ok(is_true(&no_zero_inside(f, i, a, b)?)
        && is_true(&tail_from(f, i, &a2(b, &int(1))?, true)?)
        && is_true(&tail_from(f, i, a, true)?))
}

/// Whether the ratio `f(i + 1)/f(i)` of the terms has the factor `i - b` in its
/// numerator, `b` symbolic: the series of the terms by their ratio has no term
/// after `f(b)` (`_ends_at`).
fn ends_at(f: &Basic, i: &Basic, b: &Basic) -> PolyResult<bool> {
    use crate::core::function::expand_method as expand;
    if b.free_symbols().is_empty() {
        return Ok(false);
    }
    let Some(ratio) = crate::concrete::gosper::hypersimp(f, i)? else {
        return Ok(false);
    };
    let factored: Basic = crate::polys::polytools::factor(&ratio, &[], false, true)?;
    let (numerator, _) = crate::simplify::radsimp::fraction(&factored)?;
    let distance: Basic = s2(i, b)?;
    for fac in crate::core::expr::factors_of(&numerator) {
        let (base, _) = crate::core::expr::as_base_exp(&fac)?;
        if base.has(i) && (expand(&s2(&base, &distance)?)? == int(0) || expand(&a2(&base, &distance)?)? == int(0)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// An infinite (or symbolic) sum of a hypergeometric term by hyperexpand,
/// as a `Piecewise` on the condition of convergence; a sum of an integer number
/// of terms whose series from the lower limit has a condition is summed in the
/// reverse order too (not SymPy's), and that closed form is taken when it holds
/// for all the parameters (`_hyperexpanded_sum`).
fn hyperexpanded_sum(f: &Basic, limits: &Limit) -> OptR {
    use crate::core::logic::{and_, false_};
    let (i, a, b) = limits;
    if is_hypergeometric(f, i)? == Some(false) {
        return Ok(None);
    }
    if as_int(&s2(b, a)?).is_some() {
        return Ok(None);
    }
    let old_sum: Basic = crate::concrete::expr_with_limits::sum_(f, &[tuple(limits)])?;
    if !is_oo(b) {
        if is_neg_oo(a) {
            let reflected: Basic = subs(f, i, &neg(i)?)?;
            if crate::core::expr::is_integer_class(b) {
                // (the reflected series from -b is the sum of its terms only up to a zero of the term which ends it:
                // the sum of k*2**k from -oo to 3 was 34, the terms from 3 down to 1, instead of 32,
                // sympy/sympy#32058 SE2)
                return match series_of_terms(&reflected, i, &neg(b)?)?.filter(|(_, c)| *c != false_()) {
                    Some((r, c)) => piecewise(&[(r, c), (old_sum, true_())]).map(Some),
                    None => Ok(None),
                };
            }
            return Ok(match sum_hyper_at(&reflected, i, &neg(b)?)? {
                Some((r, c)) => Some(piecewise(&[
                    (r, without_moduli_in_denominators(&c)?),
                    (old_sum, true_()),
                ])?),
                None => None,
            });
        }
        let mut found: Option<SeriesDifference> = difference_of_series(f, i, a, b)?;
        if !found.as_ref().is_some_and(|d| is_true(&d.cond)) && yes(&s2(b, a)?, Predicate::integer) {
            // (not SymPy's: the terms in the reverse order, f(a + b - i), where the condition of the series from a is
            // not always met. The sum of binomial(n, k)*binomial(m, n - k) from 0 to n, Vandermonde's binomial(m + n,
            // n) for all nonnegative integers m, n, was left a sum for m < n: its series from 0 has the lower
            // parameter m - n + 1, a nonpositive integer there, its first terms being 0 up to k = n - m, and only the
            // series of hypergeometric terms which start at their first nonzero term are their sums. In the reverse
            // order the series starts at binomial(n, n)*binomial(m, 0) = 1. The order is reversed for an integer
            // number of terms b - a + 1 only: for another b the two series are two continuations of the sum which
            // differ, and Karr's sum over a reversed range is minus the sum of the reversed terms there too)
            let backwards: Basic = subs(f, i, &s2(&a2(a, b)?, i)?)?;
            let no_sum: bool = found.as_ref().map_or(true, |d| d.cond == false_());
            // (beside a series from a with a condition, the reversed one is taken only under no condition: its
            // series are summed only when the conditions which need no series hold, and they are a part of its
            // condition: the reversed series of every sum whose condition was not True took a third of the time of
            // the sums of z**k*p(k)*binomial(n, k), and were never taken)
            let other: Option<SeriesDifference> = if backwards == *f || !(no_sum || terms_hold(&backwards, i, a, b)?) {
                None
            } else {
                difference_of_series(&backwards, i, a, b)?
            };
            // (when the series from a has no sum, or the reversed one is a closed form for all the parameters: a
            // terminating series in the reverse order is no better, and the two closed forms side by side as branches
            // lose the cases of the isolated values of the parameters (with_point_cases))
            if let Some(other) = other
                .filter(|d| no_sum || (is_true(&d.cond) && !has_head(&d.closed, &|n| matches!(n.head(), Head::Hyper))))
            {
                found = Some(other);
            }
        }
        let Some(SeriesDifference { short, closed, cond }) = found else {
            return Ok(None);
        };
        let mut pieces: Vec<(Basic, Basic)> = short;
        pieces.push((closed, cond));
        pieces.push((old_sum, true_()));
        return Ok(Some(piecewise(&pieces)?));
    }
    if is_neg_oo(a) {
        // (each half is the sum of its terms up to a zero of the term which ends it, as from a number)
        let (Some((r1, c1)), Some((r2, c2))) = (
            series_of_terms(&subs(f, i, &neg(i)?)?, i, &int(1))?,
            series_of_terms(f, i, &int(0))?,
        ) else {
            return Ok(None);
        };
        let cond: Basic = and_(&[c1, c2]);
        if cond == false_() || as_set_is_empty(&cond)? {
            return Ok(None);
        }
        return Ok(Some(piecewise(&[(a2(&r1, &r2)?, cond), (old_sum, true_())])?));
    }
    let Some((r, c)) = series_of_terms(f, i, a)? else {
        return Ok(None);
    };
    if c == false_() {
        if crate::core::assumptions::is_number(&r) {
            let positive: Basic =
                crate::core::symbol::Dummy::new("i", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
            let shifted: Basic = subs(f, i, &a2(&positive, a)?)?;
            if yes(&shifted, Predicate::positive) || yes(&shifted, Predicate::zero) {
                return Ok(Some(Basic::oo()));
            }
            if yes(&shifted, Predicate::negative) {
                return Ok(Some(neg(&Basic::oo())?));
            }
        }
        return Ok(None);
    }
    Ok(Some(piecewise(&[
        (r, without_moduli_in_denominators(&c)?),
        (old_sum, true_()),
    ])?))
}

/// The most terms before the last integer pole of the ratio of the terms which
/// [`series_of_terms`] adds one by one (`_TERMS_BEFORE_POLE`).
const TERMS_BEFORE_POLE: i64 = 100;

/// The sum of `f` from `a` to `oo` by the hypergeometric series of its terms
/// ([`sum_hyper_at`]) and the condition under which it is the sum:
/// convergence, no pole of the ratio of the terms past `a` ([`tail_from`]), no
/// zero of the term which ends the series ([`no_zero_inside`]); `false` for a
/// series which does not converge, `None` when there is no series. From an
/// integer `a` the terms up to the last integer pole of the ratio `f(i +
/// 1)/f(i)` are added one by one and the series starts after it: past a zero
/// term the terms start again, which the series written by the ratio from `a`
/// does not see (the sum of `k/2**k` from -2 was left unevaluated, and the one
/// of `k*2**k` from -oo to 3, the reflected series from -3, was 34, the terms
/// down to 1, instead of 32, sympy/sympy#32058 SE2) (`_series_of_terms`).
fn series_of_terms(f: &Basic, i: &Basic, a: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    use crate::core::logic::{and_, false_};
    if crate::core::expr::is_integer_class(a) {
        if let (Some(start), Some(last)) = (as_int(a), last_integer_pole(f, i, a)?) {
            if last - start >= TERMS_BEFORE_POLE {
                return Ok(None);
            }
            let mut terms: Vec<Basic> = (start..=last).map(|k| subs(f, i, &int(k))).collect::<PolyResult<_>>()?;
            if terms.iter().any(|t| count_illegal(t) > 0) {
                return Ok(None);
            }
            let after: Basic = int(last + 1);
            let Some((rest, c)) = series_of_terms(f, i, &after)? else {
                return Ok(None);
            };
            if count_illegal(&subs(f, i, &after)?) > 0 {
                return Ok(None);
            }
            terms = vec![add_all(&terms)?, rest];
            return Ok(Some((add_all(&terms)?, c)));
        }
    }
    let Some((r, c)) = sum_hyper_at(f, i, a)? else {
        return Ok(None);
    };
    let head: Basic = tail_from(f, i, a, false)?;
    if head == false_() {
        return Ok(None);
    }
    let holds: Basic = and_(&[
        without_moduli_in_denominators(&c)?,
        head,
        no_zero_inside(f, i, a, &Basic::oo())?,
    ]);
    Ok(Some((r, holds)))
}

/// The largest integer `p >= a` at which the ratio `f(i + 1)/f(i)` of the terms
/// of `f` has a pole, `None` when there is none (`_last_integer_pole`).
fn last_integer_pole(f: &Basic, i: &Basic, a: &Basic) -> PolyResult<Option<i64>> {
    let Some(first) = as_int(a) else {
        return Ok(None);
    };
    let Some(ratio) = crate::concrete::gosper::hypersimp(f, i)? else {
        return Ok(None);
    };
    let factored: Basic = crate::polys::polytools::factor(&ratio, &[], false, true)?;
    let denominator: Basic = crate::simplify::radsimp::fraction(&factored)?.1;
    let mut last: Option<i64> = None;
    for fac in crate::core::expr::factors_of(&denominator) {
        let base: Basic = crate::core::expr::as_base_exp(&fac)?.0;
        if !base.has(i) {
            continue;
        }
        let Some(p) = upoly_of(&base, i)?.filter(|p| p.degree() == 1) else {
            continue;
        };
        let pole: Basic = d2(&neg(&p.nth(0))?, &p.nth(1))?;
        if !crate::core::expr::is_integer_class(&pole) {
            continue;
        }
        if let Some(pole) = as_int(&pole).filter(|p| *p >= first) {
            last = Some(last.map_or(pole, |known| known.max(pole)));
        }
    }
    Ok(last)
}

fn as_set_is_empty(cond: &Basic) -> PolyResult<bool> {
    if *cond == true_() || *cond == crate::core::logic::false_() {
        return Ok(*cond == crate::core::logic::false_());
    }
    let free = cond.free_symbols();
    let symbols: Vec<Basic> = free.iter().filter(|s| s.is_symbol()).cloned().collect();
    if symbols.len() != 1 || free.len() != 1 {
        return Ok(false);
    }
    let name: String = match symbols[0].head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => return Ok(false),
    };
    let plain: Basic = crate::core::symbol::Dummy::new(&name, &[]).0;
    let map: std::collections::HashMap<Basic, Basic> = [(symbols[0].clone(), plain.clone())].into_iter().collect();
    let relaxed: Basic = crate::core::function::xreplace_evaluated(cond, &map)?;
    if !crate::core::logic::is_boolean(&relaxed) {
        return Ok(false);
    }
    let reals: Basic = crate::sets::sets::reals();
    let found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::assumptions::solve::solve(
            std::slice::from_ref(&relaxed),
            Some(std::slice::from_ref(&plain)),
            &[],
            Some(&reals),
            false,
        )
    })?;
    if let Some(found) = found {
        if !has_head(&found, &|n| matches!(n.head(), Head::ConditionSet)) {
            return Ok(matches!(found.head(), Head::EmptySet));
        }
    }
    Ok(false)
}

fn distinct_roots(denom: &crate::concrete::gosper::UPoly, i: &Basic) -> PolyResult<Vec<Basic>> {
    let rational: bool = denom.c.iter().all(|c| c.is_rational_class());
    let found: Vec<Basic> = if rational {
        crate::polys::complexrootof::all_roots(&denom.as_expr(i)?, Some(i), true)?
    } else {
        let mut sqf = denom.clone();
        if denom.degree() > 2 {
            sqf = denom.quo(&denom.gcd(&denom.diff()?)?)?;
        }
        let found = crate::polys::polyroots::ex_roots(&sqf.as_expr(i)?, i)?;
        if found.len() as i64 != sqf.degree() {
            return Err(PolyError::NotImplemented(format!(
                "sorted roots of {} are not supported",
                denom.as_expr(i)?
            )));
        }
        found
    };
    let mut distinct: Vec<Basic> = Vec::new();
    for r in found {
        if !distinct.contains(&r) {
            distinct.push(r);
        }
    }
    Ok(distinct)
}

fn multiplicity(denom: &crate::concrete::gosper::UPoly, r: &Basic) -> PolyResult<i64> {
    let Head::ComplexRootOf(data) = r.head() else {
        return Err(PolyError::Type("a ComplexRootOf".to_string()));
    };
    let ascending: Vec<Basic> = data
        .coefficients
        .iter()
        .rev()
        .map(|c| Basic::from_rational(c.clone()))
        .collect();
    let minimal = crate::concrete::gosper::UPoly::new(&ascending)?;
    let mut k: i64 = 0;
    let mut p = denom.clone();
    loop {
        let (q, remainder) = p.divmod(&minimal)?;
        if !remainder.is_zero() {
            return Ok(k);
        }
        k += 1;
        p = q;
    }
}

fn algebraic_residue(
    numer: &crate::concrete::gosper::UPoly,
    denom: &crate::concrete::gosper::UPoly,
    kernel: &Basic,
    z: &Basic,
    r: &Basic,
    m: i64,
) -> R {
    if m == 1 {
        return d2(
            &m2(&numer.as_expr(r)?, &subs(kernel, z, r)?)?,
            &denom.diff()?.as_expr(r)?,
        );
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let mut quotient: Vec<Basic> = denom.c.clone();
    for _ in 0..m {
        let top: usize = quotient.len() - 1;
        let mut out: Vec<Basic> = vec![int(0); top];
        let mut carry: Basic = int(0);
        for k in (1..=top).rev() {
            carry = a2(&quotient[k], &m2(&carry, &t)?)?;
            out[k - 1] = carry.clone();
        }
        quotient = out;
    }
    let reduced: Basic = add_all(
        &quotient
            .iter()
            .enumerate()
            .map(|(k, c)| m2(c, &pw(z, &int(k as i64))?))
            .collect::<PolyResult<Vec<_>>>()?,
    )?;
    let mut g: Basic = d2(&m2(&numer.as_expr(z)?, kernel)?, &reduced)?;
    for _ in 0..m - 1 {
        g = crate::core::function::derivative(&g, z)?;
    }
    let value: Basic = d2(
        &subs(&g, z, &t)?,
        &crate::functions::combinatorial::factorials::factorial(&int(m - 1))?,
    )?;
    subs(&value, &t, r)
}

/// The sum of a rational function over the integers by the residues of
/// `cot(pi z)` or `csc(pi z)` (`eval_sum_residue`).
pub fn eval_sum_residue(f: &Basic, limits: &Limit) -> OptR {
    use crate::concrete::gosper::UPoly;
    let (i, a, b) = limits;
    if a_gt_b(a, b)? {
        // Karr's convention, with the sign (see eval_sum)
        if s2(a, b)? == int(1) {
            return Ok(Some(int(0)));
        }
        return match eval_sum_residue(f, &(i.clone(), a2(b, &int(1))?, s2(a, &int(1))?))? {
            Some(r) => Ok(Some(neg(&r)?)),
            None => Ok(None),
        };
    }
    let is_even_function = |numer: &UPoly, denom: &UPoly| -> bool {
        let nm: Vec<usize> = numer
            .c
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != int(0))
            .map(|(k, _)| k)
            .collect();
        let dm: Vec<usize> = denom
            .c
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != int(0))
            .map(|(k, _)| k)
            .collect();
        (nm.iter().all(|k| k % 2 == 0) && dm.iter().all(|k| k % 2 == 0))
            || (nm.iter().all(|k| k % 2 == 1) && dm.iter().all(|k| k % 2 == 1))
    };
    let match_rational = |g: &Basic| -> PolyResult<Option<(UPoly, UPoly)>> {
        let (numer, denom) = crate::core::expr::as_numer_denom(g)?;
        match (UPoly::of(&numer, i), UPoly::of(&denom, i)) {
            (Ok(n), Ok(d)) => Ok(Some((n, d))),
            (Err(PolyError::Value(_)), _) | (_, Err(PolyError::Value(_))) => Ok(None),
            (Err(e), _) | (_, Err(e)) => Err(e),
        }
    };
    let get_poles = |denom: &UPoly| -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
        let found: Vec<Basic> = distinct_roots(denom, i)?;
        if found.iter().any(|r| is(r, Predicate::integer).is_none()) {
            return Ok(None);
        }
        Ok(Some((
            found.iter().filter(|r| yes(r, Predicate::integer)).cloned().collect(),
            found
                .iter()
                .filter(|r| is(r, Predicate::integer) == Some(false))
                .cloned()
                .collect(),
        )))
    };
    let z: Basic = crate::core::symbol::Dummy::new("z", &[]).0;
    let residues = |numer: &UPoly, denom: &UPoly, alternating: bool, poles: &[Basic]| -> PolyResult<Vec<Basic>> {
        let pz: Basic = m2(&Basic::pi(), &z)?;
        let kernel: Basic = if alternating {
            crate::core::function::rebuild_evaluated(
                &Basic::new(Head::Function(Function::Csc), vec![pz.clone()]),
                vec![pz],
            )?
        } else {
            crate::core::function::rebuild_evaluated(
                &Basic::new(Head::Function(Function::Cot), vec![pz.clone()]),
                vec![pz],
            )?
        };
        let g: Basic = subs(&d2(&numer.as_expr(i)?, &denom.as_expr(i)?)?, i, &z)?;
        let mut out: Vec<Basic> = Vec::new();
        for root in poles {
            if matches!(root.head(), Head::ComplexRootOf(_)) {
                out.push(algebraic_residue(
                    numer,
                    denom,
                    &kernel,
                    &z,
                    root,
                    multiplicity(denom, root)?,
                )?);
            } else {
                out.push(crate::series::residues::residue(&m2(&g, &kernel)?, &z, root)?);
            }
        }
        Ok(out)
    };
    if f.free_symbols().iter().any(|s| s != i) {
        return Ok(None);
    }
    let bound_ok = |e: &Basic| as_int(e).is_some() || is_oo(e) || is_neg_oo(e);
    if !(bound_ok(a) && bound_ok(b)) {
        return Ok(None);
    }
    if !is_neg_oo(a) && !is_oo(b) {
        return Ok(None);
    }
    let mut alternating: bool = false;
    let (mut numer, mut denom) = match match_rational(f)? {
        Some(m) => m,
        None => {
            let Some(m) = match_rational(&d2(f, &pw(&int(-1), i)?)?)? else {
                return Ok(None);
            };
            alternating = true;
            m
        }
    };
    if denom.degree() - numer.degree() < 2 {
        return Ok(None);
    }
    let minus_pi: Basic = neg(&Basic::pi())?;
    if is_neg_oo(a) && is_oo(b) {
        let Some((int_roots, nonint_roots)) = get_poles(&denom)? else {
            return Ok(None);
        };
        if !int_roots.is_empty() {
            return Ok(None);
        }
        return Ok(Some(m2(
            &minus_pi,
            &add_all(&residues(&numer, &denom, alternating, &nonint_roots)?)?,
        )?));
    }
    if !(yes(a, Predicate::finite) && is_oo(b)) {
        return Ok(None);
    }
    if !is_even_function(&numer, &denom) {
        let n: i64 = denom.degree();
        let shift: Basic = d2(&d2(&neg(&denom.nth(n - 1))?, &denom.nth(n))?, &int(n))?;
        if as_int(&shift).is_none() || shift == int(0) {
            return Ok(None);
        }
        numer = numer.shift(&shift)?;
        denom = denom.shift(&shift)?;
        if !is_even_function(&numer, &denom) {
            return Ok(None);
        }
        let g: Basic = if alternating {
            m2(
                &pw(&int(-1), i)?,
                &d2(&m2(&pw(&int(-1), &shift)?, &numer.as_expr(i)?)?, &denom.as_expr(i)?)?,
            )?
        } else {
            d2(&numer.as_expr(i)?, &denom.as_expr(i)?)?
        };
        return eval_sum_residue(&g, &(i.clone(), s2(a, &shift)?, s2(b, &shift)?));
    }
    let Some((int_roots, nonint_roots)) = get_poles(&denom)? else {
        return Ok(None);
    };
    let ints: Vec<i64> = int_roots.iter().filter_map(as_int).collect();
    let a_int: i64 = as_int(a).ok_or_else(|| PolyError::Value("an integer bound".to_string()))?;
    if !ints.is_empty() {
        let (lo, hi) = (*ints.iter().min().expect("ints"), *ints.iter().max().expect("ints"));
        if ints.len() as i64 != hi - lo + 1 || a_int <= hi {
            return Ok(None);
        }
    }
    let mut all_roots: Vec<Basic> = int_roots.clone();
    all_roots.extend(nonint_roots);
    let full_sum: Basic = m2(
        &minus_pi,
        &add_all(&residues(&numer, &denom, alternating, &all_roots)?)?,
    )?;
    if ints.is_empty() {
        let half_sum: Basic = d2(&a2(&full_sum, &subs(f, i, &int(0))?)?, &int(2))?;
        let extraneous_neg: Vec<Basic> = (a_int..0).map(|i0| subs(f, i, &int(i0))).collect::<PolyResult<_>>()?;
        let extraneous_pos: Vec<Basic> = (0..a_int).map(|i0| subs(f, i, &int(i0))).collect::<PolyResult<_>>()?;
        return Ok(Some(s2(
            &a2(&half_sum, &add_all(&extraneous_neg)?)?,
            &add_all(&extraneous_pos)?,
        )?));
    }
    let half_sum: Basic = d2(&full_sum, &int(2))?;
    let hi: i64 = *ints.iter().max().expect("ints");
    let extraneous: Vec<Basic> = (hi + 1..a_int)
        .map(|i0| subs(f, i, &int(i0)))
        .collect::<PolyResult<_>>()?;
    Ok(Some(s2(&half_sum, &add_all(&extraneous)?)?))
}

const INHERITED: [Predicate; 14] = [
    Predicate::extended_nonnegative,
    Predicate::nonnegative,
    Predicate::extended_nonpositive,
    Predicate::nonpositive,
    Predicate::extended_positive,
    Predicate::positive,
    Predicate::extended_negative,
    Predicate::negative,
    Predicate::integer,
    Predicate::rational,
    Predicate::finite,
    Predicate::zero,
    Predicate::real,
    Predicate::extended_real,
];

/// A dummy for the variable with the properties its bounds share
/// (`_dummy_with_inherited_properties`).
pub(crate) fn dummy_with_inherited_properties(limits: &Limit) -> Option<Basic> {
    let (x, a, b) = limits;
    let mut keep: Vec<(Predicate, bool)> = Vec::new();
    let mut added: Vec<(Predicate, bool)> = Vec::new();
    let facts = facts_of(x);
    for p in INHERITED {
        if facts.get(&p) == Some(&true) {
            keep.push((p, true));
        } else if [a, b].iter().all(|e| facts_of(e).get(&p) == Some(&true)) {
            added.push((p, true));
        }
    }
    if added.is_empty() {
        return None;
    }
    keep.extend(added);
    if !crate::core::assumptions::is_consistent(&keep) {
        return None;
    }
    Some(crate::core::symbol::Dummy::new("d", &keep).0)
}

fn eval_zeta_function(s: &Basic, f: &Basic, limits: &Limit) -> OptR {
    let (i, a0, b0) = limits;
    let (mut a, mut b, mut sign): (Basic, Basic, Basic) = (a0.clone(), b0.clone(), int(1));
    if a_gt_b(&a, &b)? {
        // Karr's convention, with the sign (see eval_sum)
        (a, b, sign) = (a2(b0, &int(1))?, s2(a0, &int(1))?, int(-1));
    }
    let (a, b) = (&a, &b);
    if !is_oo(b) || crate::core::expr::is(a, Predicate::finite) == Some(false) {
        // (not SymPy's: a sum from -oo was zeta(z, -oo), sympy/sympy#31288 S8)
        return Ok(None);
    }
    let excl = std::slice::from_ref(i);
    let (w, y, z) = (wild("w", excl), wild("y", excl), wild("z", excl));
    let pattern: Basic = pw(&a2(&m2(&w, i)?, &y)?, &neg(&z)?)?;
    let Some(result) = matched(f, &pattern)? else {
        return Ok(None);
    };
    if result.is_empty() {
        return Ok(None);
    }
    let (Some(rw), Some(ry), Some(rz)) = (get(&result, &w), get(&result, &y), get(&result, &z)) else {
        return Ok(None);
    };
    let q: Basic = a2(&d2(&ry, &rw)?, a)?;
    let Some(coeff) = zeta_factor(&rw, &q, &rz)? else {
        return Ok(None);
    };
    let zeta: Basic = crate::functions::special::zeta_functions::zeta(&rz, Some(&q))?;
    let naturals0: Basic = Basic::atom(Head::Naturals0);
    let condition: Basic = crate::core::logic::and_(&[
        crate::core::logic::not_(&crate::sets::sets::contains(&naturals0, &neg(&q)?)?),
        crate::core::relational::gt(&crate::functions::elementary::complexes::re(&rz)?, &int(1))?,
    ]);
    Ok(Some(piecewise(&[
        (m2(&m2(&sign, &coeff)?, &zeta)?, condition),
        (s.clone(), true_()),
    ])?))
}

/// The factor `c` with `(w*(j + q))**(-z) = c*(j + q)**(-z)` for every `j = 0,
/// 1, ...`: `w**(-z)` when the arguments of `w` and `j + q` add up to one in
/// `(-pi, pi]`, `w**(-z)*exp(2*pi*I*z)` for a negative `w` and `q` in the upper
/// half-plane, where they add up to more; `None` when it is not known. SymPy
/// takes `w**(-z)` always, which has the wrong sign for `(-k - I)**(-3/2)`
/// (sympy/sympy#31288, S7; `_zeta_factor`).
fn zeta_factor(w: &Basic, q: &Basic, z: &Basic) -> OptR {
    let plain = || d2(&int(1), &pw(w, z)?);
    if yes(z, Predicate::integer) || yes(w, Predicate::positive) || yes(q, Predicate::positive) {
        return Ok(Some(plain()?));
    }
    if yes(w, Predicate::negative) {
        let above: Basic = crate::functions::elementary::complexes::im(q)?;
        if yes(&above, Predicate::negative) {
            return Ok(Some(plain()?));
        }
        if yes(&above, Predicate::positive) {
            let turn: Basic = mul_all(&[int(2), Basic::pi(), Basic::imaginary_unit(), z.clone()])?;
            let factor: Basic = crate::functions::elementary::exponential::exp(&turn)?;
            return Ok(Some(d2(&factor, &pw(w, z)?)?));
        }
    }
    Ok(None)
}

/// An integer dummy for each largest `floor` or `ceiling` in the limits of the
/// sum (of an expression free of the indices). The methods treat an integer
/// parameter `n` and check their closed forms at its values; the limit
/// `floor(z)` was a coefficient outside the domains of the polynomials, and the
/// sum of `(z - k)*binomial(3, k)` up to it raised `CoercionFailed`
/// (sympy/sympy#31294 C10; `_rounded_parts`).
fn rounded_parts(lims: &[Limit]) -> Vec<(Basic, Basic)> {
    fn collect(e: &Basic, lims: &[Limit], parts: &mut Vec<(Basic, Basic)>) {
        if matches!(e.head(), Head::Function(Function::Floor | Function::Ceiling)) {
            let free = e.free_symbols();
            if !free.is_empty() && !lims.iter().any(|(i, _, _)| free.contains(i)) {
                if !parts.iter().any(|(part, _)| part == e) {
                    let mut facts: Vec<(Predicate, bool)> = vec![(Predicate::integer, true)];
                    if yes(e, Predicate::nonnegative) {
                        facts.push((Predicate::nonnegative, true));
                    }
                    parts.push((e.clone(), crate::core::symbol::Dummy::new("n", &facts).0));
                }
                return;
            }
        }
        for arg in e.args() {
            collect(arg, lims, parts);
        }
    }
    let mut parts: Vec<(Basic, Basic)> = Vec::new();
    for (_, a, b) in lims {
        collect(a, lims, &mut parts);
        collect(b, lims, &mut parts);
    }
    parts
}

/// The sum evaluated over its limits in turn (`sum_doit`).
pub fn sum_doit(s: &Basic, deep: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    sum_doit_with(s, deep, true)
}

/// The most terms of a sum of sums whose limits depend on its index which
/// [`inner_sums_termwise`] adds one by one (`_TERMWISE_TERMS`).
const TERMWISE_TERMS: i64 = 200;

/// A sum over a range of at most [`TERMWISE_TERMS`] integers whose summand
/// has a sum or a product with limits in its index, as the sum of its terms,
/// each one evaluated at its integer (not SymPy's: the inner sum was
/// evaluated first for a symbolic index and its closed form then taken at
/// each integer, so that `Sum(Sum(j!/(j + 1)!**2, (j, 0, k - 1)), (k, 0,
/// 1))`, which is `1`, was a combination of `E`, `Ei(1)` and `hyper((1, 2),
/// (3, 3), 1)`, the tail of the series at the index). `None` otherwise
/// (`_inner_sums_termwise`).
fn inner_sums_termwise(s: &Basic, lims: &[Limit]) -> OptR {
    let [(i, a, b)] = lims else { return Ok(None) };
    let (a, b) = (crate::core::function::doit(a)?, crate::core::function::doit(b)?);
    let (Some(a), Some(b)) = (as_int(&a), as_int(&b)) else {
        return Ok(None);
    };
    if !(0..TERMWISE_TERMS).contains(&(b - a)) {
        return Ok(None);
    }
    let depends = |node: &Basic| {
        matches!(node.head(), Head::Sum | Head::Product)
            && node.args()[1..]
                .iter()
                .any(|limit| limit.args()[1..].iter().any(|e| e.has(i)))
    };
    if !has_head(&s.args()[0], &depends) {
        return Ok(None);
    }
    let terms: Vec<Basic> = (a..=b)
        .map(|v| crate::core::function::doit(&subs(&s.args()[0], i, &int(v))?))
        .collect::<PolyResult<_>>()?;
    add_all(&terms).map(Some)
}

/// [`sum_doit`], the closed forms with a case for the isolated values of the
/// parameters at which they are undefined when `special_values`.
pub fn sum_doit_with(s: &Basic, deep: bool, special_values: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    use crate::concrete::expr_with_limits::{limits, sum_};
    let lims: Vec<Limit> = limits(s);
    let rounded: Vec<(Basic, Basic)> = rounded_parts(&lims);
    if !rounded.is_empty() {
        let forward: std::collections::HashMap<Basic, Basic> = rounded.iter().cloned().collect();
        let undo: std::collections::HashMap<Basic, Basic> = rounded.into_iter().map(|(part, n)| (n, part)).collect();
        return Ok(sum_doit_with(&s.xreplace(&forward), deep, special_values)?.xreplace(&undo));
    }
    if deep {
        if let Some(termwise) = inner_sums_termwise(s, &lims)? {
            return Ok(termwise);
        }
    }
    if deep && (lims.len() == 2 || matches!(s.args()[0].head(), Head::Sum | Head::Piecewise)) {
        // (not SymPy's: the cases in the index which an inner sum leaves, and a double sum in the exchanged order where
        // its order leaves a sum, concrete.multisums)
        if let Some(multiple) = super::multisums::multiple_sum(s, special_values)? {
            return Ok(multiple);
        }
    }
    let mut f: Basic = if deep {
        crate::core::function::doit(&s.args()[0])?
    } else {
        s.args()[0].clone()
    };
    let mut reps: Vec<(Basic, Basic)> = Vec::new();
    for xab in &lims {
        if let Some(d) = dummy_with_inherited_properties(xab) {
            reps.push((xab.0.clone(), d));
        }
    }
    if !reps.is_empty() {
        let forward: std::collections::HashMap<Basic, Basic> = reps.iter().cloned().collect();
        let undo: std::collections::HashMap<Basic, Basic> = reps.iter().map(|(k, v)| (v.clone(), k.clone())).collect();
        // (the bound variables only, as in product_doit: Sum(k, (k, 1, 3), (j, 1, Abs(k))) was 6*k)
        let renamed: Basic = crate::core::traversal::rename_bound(s, &forward)?;
        return Ok(sum_doit_with(&renamed, deep, special_values)?.xreplace(&undo));
    }
    for (n, (i, a, b)) in lims.iter().enumerate() {
        let given: Basic = f.clone();
        // (the limits evaluated: an unevaluated -1 + 1, from an xreplace of
        // n - 1 at n = 1, was no integer, and the sum stayed unevaluated)
        let (mut a, mut b) = if deep {
            (crate::core::function::doit(a)?, crate::core::function::doit(b)?)
        } else {
            (a.clone(), b.clone())
        };
        let dif: Basic = s2(&b, &a)?;
        if dif == int(-1) {
            return Ok(int(0));
        }
        if yes(&dif, Predicate::integer) && yes(&dif, Predicate::negative) {
            let (na, nb) = (a2(&b, &int(1))?, s2(&a, &int(1))?);
            a = na;
            b = nb;
            f = neg(&f)?;
        }
        let mut found: Option<Basic> = eval_sum(&f, &(i.clone(), a.clone(), b.clone()), special_values)?;
        if found.is_none() && matches!(b.head(), Head::Infinity) {
            // not SymPy's: the Fourier series of the Bernoulli polynomials, sum(sin(k)/k) = (pi - 1)/2
            found = super::fouriersums::fourier_series_sum(&f, i, &a)?;
        }
        let limits: Limit = (i.clone(), a.clone(), b.clone());
        if let Some(newf) = found
            .as_ref()
            .filter(|e| lims.len() == 1 && is_oo(&b) && !is_piecewise(e))
        {
            let infinite: bool = has_head(newf, &|m| matches!(m.head(), Head::Infinity | Head::NegativeInfinity));
            if infinite && newf.free_symbols().iter().any(|s| s != i) {
                // (a divergent sum whose infinity vanishes with its factor: oo*(a + b + 3) for (a + b + 3)/k, nan
                // at a + b = -3, where the sum is 0)
                let left: Basic = sum_(&f, &[tuple(&limits)])?;
                if let Some(converging) = where_converging(&left, &f, &limits, special_values, Some(newf))? {
                    return Ok(converging);
                }
            }
        }
        match found {
            Some(newf) => f = newf,
            None => {
                if f == s.args()[0] {
                    if let Some(z) = eval_zeta_function(s, &f, &(i.clone(), a, b))? {
                        return Ok(z);
                    }
                    if lims.len() == 1 {
                        if let Some(converging) = where_converging(s, &f, &limits, special_values, None)? {
                            return Ok(converging);
                        }
                    }
                    return Ok(s.clone());
                }
                let rest: Vec<Basic> = lims[n..].iter().map(tuple).collect();
                // (the summand before its sign was changed for the reversed limits, which are not swapped here,
                // sympy/sympy#31288 P2)
                let left: Basic = sum_(&given, &rest)?;
                if n + 1 == lims.len() && matches!(left.head(), Head::Sum) {
                    if let Some(converging) = where_converging(&left, &f, &limits, special_values, None)? {
                        return Ok(converging);
                    }
                }
                return Ok(left);
            }
        }
    }
    if deep && !is_piecewise(&f) {
        return crate::core::function::doit(&f);
    }
    Ok(f)
}

/// The sum `s` (unevaluated) of `f`, a rational function of the index, to
/// infinity, which does not converge for the generic values of its parameters,
/// with a case for each set of values of one or two of them at which it does
/// ([`super::common_zeros`]): the sum of `(a*k + b)/(k*(k + 1))` from 1, which
/// was left unevaluated, is `b` at `a = 0`, that of `((a - b)*k + 1)/(k**2 +
/// 1)` is `(pi*coth(pi) - 1)/2` on `a = b`; the last case is `otherwise` (the
/// closed form with an infinity, `oo*(a + b + 3)` for `(a + b + 3)/k`, `nan`
/// where the sum is 0) when it is given, `s` otherwise. `None` when there are
/// none (`_where_converging`).
fn where_converging(s: &Basic, f: &Basic, limits: &Limit, special_values: bool, otherwise: Option<&Basic>) -> OptR {
    let (i, a, b) = limits;
    if !is_oo(b) || infinite_part(a) {
        return Ok(None);
    }
    let of_start = a.free_symbols();
    let mut parameters: Vec<Basic> = f
        .free_symbols()
        .into_iter()
        .filter(|p| p.is_symbol() && p != i && !of_start.contains(p))
        .collect();
    parameters.sort_by_key(super::common_zeros::symbol_name);
    if parameters.is_empty() || parameters.len() > 2 {
        return Ok(None);
    }
    let Some(conditions) = super::common_zeros::sum_convergence_conditions(f, i, &parameters)? else {
        return Ok(None);
    };
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (condition, rule) in super::common_zeros::common_zeros(&conditions, &parameters)? {
        let rule: std::collections::HashMap<Basic, Basic> = rule.into_iter().collect();
        let at: Basic = crate::core::function::xreplace_evaluated(f, &rule)?;
        let value: Basic = summation_with(&at, limits, special_values)?;
        let branches: Vec<(Basic, Basic)> = if is_piecewise(&value) {
            pairs(&value)
                .into_iter()
                .map(|(e, c)| (e, crate::core::logic::and_(&[condition.clone(), c])))
                .collect()
        } else {
            vec![(value, condition)]
        };
        for (e, holds) in branches {
            if !has_head(&e, &|n| matches!(n.head(), Head::Sum | Head::NaN)) && !infinite_part(&e) {
                cases.push((e, holds));
            }
        }
    }
    if cases.is_empty() {
        return Ok(None);
    }
    cases.push((otherwise.unwrap_or(s).clone(), true_()));
    Ok(Some(piecewise(&cases)?))
}

/// `Sum(f, *limits)` evaluated. A range from `a` to `b < a - 1` is minus the sum
/// from `b + 1` to `a - 1` (Karr's convention); limits which differ by no
/// integer are taken in the closed form, in either order (see
/// docs/conventions.md, "Sums over reversed ranges") (`summation`).
pub fn summation(f: &Basic, limit: &Limit) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    summation_with(f, limit, true)
}

/// [`summation`], with a case for the isolated values of the parameters at
/// which the closed form is undefined when `special_values`.
pub fn summation_with(f: &Basic, limit: &Limit, special_values: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let s: Basic = crate::concrete::expr_with_limits::sum_(f, &[tuple(limit)])?;
    if !matches!(s.head(), Head::Sum) {
        return Ok(s);
    }
    sum_doit_with(&s, false, special_values)
}

#[cfg(test)]
mod tests {
    use super::sum_doit;
    use crate::core::assumptions::Predicate;
    use crate::core::basic::{Basic, Head};
    use crate::core::parsing::parse;
    use crate::core::subs::subs_mapping;
    use crate::core::Symbol;

    /// An expression in integers `j`, `k`, `z` and nonnegative integers `m`, `n`.
    fn read(text: &str) -> Basic {
        let whole = (Predicate::integer, true);
        let mut symbols: Vec<(Basic, Basic)> = ["j", "k", "z"]
            .iter()
            .map(|name| (Symbol::new(name, &[]).0, Symbol::new(name, &[whole]).0))
            .collect();
        for name in ["m", "n"] {
            let natural = Symbol::new(name, &[whole, (Predicate::nonnegative, true)]).0;
            symbols.push((Symbol::new(name, &[]).0, natural));
        }
        subs_mapping(&parse(text, true).unwrap(), &symbols).unwrap()
    }

    /// The sum over `k` of an expression of [`read`].
    fn summed(f: &str, low: &str, high: &str) -> String {
        super::summation(&read(f), &(read("k"), read(low), read(high)))
            .unwrap()
            .to_string()
    }

    #[test]
    fn sums_of_the_limits_round() {
        // Python: test_known_bugs_30.py, test_known_bugs_31.py, test_sympy_issue_32058_h.py (the same answers)
        for (f, low, high, expected) in [
            // the series past a zero term
            ("k*2**k", "-oo", "3", "32"),
            ("k/2**k", "-2", "oo", "-8"),
            ("k**2*2**k", "-oo", "1", "8"),
            // creative telescoping
            (
                "RisingFactorial(a, k)*RisingFactorial(b, n - k)*binomial(n, k)",
                "0",
                "n",
                "RisingFactorial(a + b, n)",
            ),
            ("binomial(n - k, k)", "0", "n", "fibonacci(n + 1)"),
            (
                "binomial(z - k, k)",
                "0",
                "z",
                "Piecewise((0, z <= -1), (fibonacci(z + 1), True))",
            ),
            // the removable pole of the certificate
            (
                "binomial(n - k, 2)",
                "0",
                "n",
                "n**3/6 + n**2/4 + n/12 + (1/2 - n)*(n**2/2 + n/2) + (n + 1)*(n**2/2 - n/2)",
            ),
            // limits which differ by no integer
            ("k", "5/2", "1", "-7/8"),
            ("k", "1", "5/2", "35/8"),
            ("k", "5", "1", "-9"),
            // the constant value below the range
            (
                "RisingFactorial(1/2, k)/factorial(k + 1)",
                "0",
                "z",
                "Piecewise((2, z <= -2), (-(2*z*RisingFactorial(1/2, z) + RisingFactorial(1/2, z) - 2*factorial(z + \
                 1))/factorial(z + 1), True))",
            ),
        ] {
            assert_eq!(summed(f, low, high), expected, "{f} from {low} to {high}");
        }
    }

    #[test]
    fn products_of_deltas_over_reversed_ranges() {
        // Python: test_product_of_a_delta_over_reversed_ranges
        for (f, expected) in [
            (
                "KroneckerDelta(k, j)",
                "Piecewise((KroneckerDelta(0, z) + KroneckerDelta(1, j)*KroneckerDelta(1, z), z >= 0), \
                 (1/(KroneckerDelta(-1, z)*KroneckerDelta(0, j) + KroneckerDelta(0, z)), True))",
            ),
            (
                "1 + KroneckerDelta(k, j)",
                "Piecewise((Piecewise((1, (j >= 1) & (j <= z)), (0, True)) + 1, z >= 0), \
                 (1/(Piecewise((1, (j <= 0) & (j >= z + 1)), (0, True)) + 1), True))",
            ),
        ] {
            let found = crate::concrete::products::product(&read(f), &(read("k"), read("1"), read("z"))).unwrap();
            assert_eq!(found.to_string(), expected, "{f}");
        }
    }

    #[test]
    fn numerical_values_of_alternating_series() {
        // Python: test_alternating_series_in_evalf (a divergent sum, a ValueError there, has no value)
        for (f, expected) in [
            ("(-1)**k*(k + 3)/(k + 2)", None),
            ("(-1)**k/(k - 1/2)", Some(-3.5707963267949)),
            ("(-1)**k/(k + 1)", Some(std::f64::consts::LN_2)),
        ] {
            let sum =
                crate::concrete::expr_with_limits::node(Head::Sum, &read(f), &[(read("k"), read("0"), read("oo"))]);
            let found = crate::numeric::reliable_complex(&sum.unwrap(), 15, &[]).map(|(re, _)| re);
            match (found, expected) {
                (Some(value), Some(wanted)) => assert!((value - wanted).abs() < 1e-12, "{f}: {value}"),
                (found, expected) => assert_eq!(found, expected, "{f}"),
            }
        }
    }

    #[test]
    fn hypergeometric_sums_with_factorials_and_binomials() {
        // Python: test_sum_round_SD.py
        for (f, high, expected) in [
            ("binomial(n, k)**2", "n", "binomial(2*n, n)"),
            ("binomial(n, k)*binomial(2*n, n - k)", "n", "binomial(3*n, n)"),
            ("binomial(m, k)*binomial(n, k)", "n", "binomial(m + n, n)"),
            // the sum in the reverse order
            ("binomial(n, k)*binomial(m, n - k)", "n", "binomial(m + n, n)"),
            // the Chu-Vandermonde identity where Gauss's formula is undefined
            ("(-1)**k*binomial(n, k)*binomial(n + k, k)", "n", "(-1)**n"),
            // a series which ends at the upper limit, the terms beyond being 0/0
            ("binomial(n, k)**2/binomial(2*n, 2*k)", "n", "4**n/binomial(2*n, n)"),
            ("binomial(n, k)**3", "n", "hyper((-n, -n, -n), (1, 1), -1)"),
        ] {
            assert_eq!(summed(f, "0", high), expected, "{f}");
        }
        assert_eq!(summed("1/(k**2*binomial(2*k, k))", "1", "oo"), "pi**2/18");
        assert_eq!(summed("4**k/(k**2*binomial(2*k, k))", "1", "oo"), "pi**2/2");
        assert_eq!(summed("(-1)**k/(k**2*binomial(2*k, k))", "1", "oo"), "-2*asinh(1/2)**2");
    }

    #[test]
    fn inner_sums_are_added_term_by_term() {
        // Python: test_numeric_sum_of_inner_sums_is_added_term_by_term
        let integers: Vec<(Basic, Basic)> = ["j", "k"]
            .iter()
            .map(|n| (Symbol::new(n, &[]).0, Symbol::new(n, &[(Predicate::integer, true)]).0))
            .collect();
        let read = |text: &str| subs_mapping(&parse(text, true).unwrap(), &integers).unwrap();
        let node = |head: Head, f: Basic, v: &str, a: &str, b: &str| {
            let limit = Basic::new(Head::Tuple, vec![read(v), read(a), read(b)]);
            Basic::new(head, vec![f, limit])
        };
        let inner = node(Head::Sum, read("factorial(j)/factorial(j + 1)**2"), "j", "0", "k - 1");
        let sum = node(Head::Sum, inner, "k", "0", "1");
        assert_eq!(sum_doit(&sum, true).unwrap().to_string(), "1");
        let product = node(Head::Product, read("j + 1"), "j", "0", "k - 1");
        let sum = node(Head::Sum, product, "k", "0", "4");
        assert_eq!(sum_doit(&sum, true).unwrap().to_string(), "34");
    }
}
