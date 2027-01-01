//! The generalised hypergeometric function and the Meijer G-function,
//! ported from `sympy_extras.functions.special.hyper`: the nodes
//! [`Head::Hyper`] (`hyper(Tuple(ap), Tuple(bq), z)`) and
//! [`Head::MeijerG`] (`meijerg(Tuple(Tuple(an), Tuple(aother)),
//! Tuple(Tuple(bm), Tuple(bother)), z)`), built as SymPy's constructors
//! build them (`hyper` cancels the parameters common to `ap` and `bq` and
//! orders them; `meijerg` orders its four lists and refuses infinite
//! parameters and an `a_i - b_j` that is a positive integer); the
//! derivatives (in the argument, and `meijerg`'s in the parameters when
//! they pair up by integer differences, else `Derivative`), `hyper`'s
//! `radius_of_convergence`, `eta` and `convergence_statement`, `meijerg`'s
//! `nu`, `delta` and `get_period`; Appell's `appellf1` (a function head).
//!
//! Values: `hyper` by its defining series where it converges (`p <= q`
//! for a moderate argument, `p = q + 1` for `|z| < 3/4`, a terminating
//! series), `meijerg` by Slater's theorem (mpmath's `meijerg` and
//! `hypercomb`: the parameters perturbed at poles); mpmath's continuations
//! elsewhere.

// PORTED FROM SYMPY: sympy/functions/special/hyper.py (hyper, meijerg, _prep_tuple,
// TupleParametersBase._eval_derivative, meijerg.nu, delta, get_period, appellf1)
// (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use crate::core::add::{add, sub};
use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, parts, real_int, real_rat, Complex, Real};
use crate::core::expr::is_true;
use crate::core::float::evaluated_floats;
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::sorting::sort_key;
use crate::error::{value_error, PolyError, PolyResult};
use crate::numbers::{denom, lcm, numer, Int, Rat};

fn int(n: i64) -> Basic {
    Basic::integer(n.into())
}

fn tuple(items: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, items)
}

fn ordered(mut p: Vec<Basic>) -> Vec<Basic> {
    p.sort_by_cached_key(sort_key);
    p
}

/// Whether `e` is a `Rational` node (`isinstance(e, Rational)`).
fn rational_of(e: &Basic) -> Option<crate::numbers::Rat> {
    if e.is_number_node() {
        e.as_rational().cloned()
    } else {
        None
    }
}

/// The integer of an `Integer` node.
fn integer_of(e: &Basic) -> Option<Int> {
    rational_of(e).filter(|v| denom(v) == Int::ONE).map(|v| numer(&v))
}

/// `isinstance(e, Integer)`.
fn is_integer_node(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Rational {
            integer_class: true,
            ..
        }
    )
}

fn depends(parameters: &[Basic], s: &Basic) -> bool {
    parameters.iter().any(|a| a.free_symbols().contains(s))
}

// ---------------------------------------------------------------------
// hyper
// ---------------------------------------------------------------------

/// The unevaluated node `Hyper(ap, bq, z)`.
pub fn hyper_node(ap: Vec<Basic>, bq: Vec<Basic>, z: Basic) -> Basic {
    Basic::new(Head::Hyper, vec![tuple(ap), tuple(bq), z])
}

/// `ap` of a `Hyper` node.
pub fn hyper_ap(e: &Basic) -> &[Basic] {
    e.args()[0].args()
}

/// `bq` of a `Hyper` node.
pub fn hyper_bq(e: &Basic) -> &[Basic] {
    e.args()[1].args()
}

/// `hyper(ap, bq, z)` as SymPy builds it: the parameters common to `ap`
/// and `bq` cancelled, both lists ordered. Not a nonpositive integer, which
/// SymPy cancels too: the series ends there, the terms beyond being 0/0, and
/// `hyper((0,), (0,), z)` is 1, not `exp(z)`, the value of the sum of
/// `(-1)**k*binomial(n, k)/RisingFactorial(a, k)` at `a = 0, n = 0`, where it
/// was `e`. Not as SymPy, a series which ends (an upper parameter `-m`, a
/// nonpositive integer, and no lower one from `-m + 1` to 0) with rational
/// parameters and a rational argument is its value, a rational number (up to
/// `m = 1000`): `hyper((-3, -3, -3), (1, 1), -1)` is 56.
pub fn hyper(ap: &[Basic], bq: &[Basic], z: &Basic) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(hyper_node(ordered(ap.to_vec()), ordered(bq.to_vec()), z.clone()));
    }
    let mut top: Vec<Basic> = ap.to_vec();
    let mut bottom: Vec<Basic> = Vec::new();
    for b in bq {
        let common: Option<usize> = top.iter().position(|a| a == b);
        if let Some(k) = common.filter(|_| !nonpositive_integer_node(b)) {
            top.remove(k);
        } else {
            bottom.push(b.clone());
        }
    }
    let (top, bottom) = (ordered(top), ordered(bottom));
    // (not SymPy's: a terminating series with rational parameters and argument is its rational value, the polynomial at
    // the argument: hyper((-n, -n, -n), (1, 1), -1), the sum of binomial(n, k)**3, is 56 at n = 3, as the sum; SymPy
    // keeps hyper((-3, -3, -3), (1, 1), -1) until hyperexpand)
    if let Some(exact) = exact_terminating_value(&top, &bottom, z) {
        return Ok(Basic::from_rational(exact));
    }
    let z: Basic = unpolarified_argument(&top, &bottom, z)?;
    Ok(hyper_node(top, bottom, z))
}

/// The argument without its polar numbers where the series is entire
/// (`p <= q`) or converges on `|z| <= 1` (`p = q + 1`).
fn unpolarified_argument(ap: &[Basic], bq: &[Basic], z: &Basic) -> PolyResult<Basic> {
    use crate::core::relational::le;
    use crate::functions::elementary::complexes::abs_;
    if ap.len() <= bq.len()
        || (ap.len() == bq.len() + 1 && matches!(le(&abs_(z)?, &Basic::one())?.head(), Head::BooleanTrue))
    {
        return crate::core::function::unpolarify(z);
    }
    Ok(z.clone())
}

/// The derivative in the argument: `prod(ap)/prod(bq)*hyper(ap + 1, bq + 1, z)`.
/// Whether the parameters of `e` depend on `x`.
pub(crate) fn parameters_depend(e: &Basic, x: &Basic) -> bool {
    depends(hyper_ap(e), x) || depends(hyper_bq(e), x)
}

/// Whether the parameters are finite at `x = 0` and no lower one is a
/// nonpositive integer there, or may be one (`_continuous_parameters`).
pub(crate) fn continuous_parameters(e: &Basic, x: &Basic) -> PolyResult<bool> {
    use crate::core::expr::is;
    let zero: Basic = Basic::zero();
    let ap0: Vec<Basic> = hyper_ap(e)
        .iter()
        .map(|a| crate::core::subs::subs(a, x, &zero))
        .collect::<PolyResult<_>>()?;
    let bq0: Vec<Basic> = hyper_bq(e)
        .iter()
        .map(|b| crate::core::subs::subs(b, x, &zero))
        .collect::<PolyResult<_>>()?;
    Ok(ap0.iter().chain(&bq0).all(|c| is(c, Predicate::finite) == Some(true))
        && bq0
            .iter()
            .all(|b| is(b, Predicate::integer) == Some(false) || is(b, Predicate::positive) == Some(true)))
}

/// The leading term at `x = 0` when one lower parameter `b(x)` tends to a
/// nonpositive integer `-m` and the function is continuous in the other
/// parameters (`_pole_in_a_lower_parameter`): the terms of the series from
/// `z**(m + 1)` on have the factor `1/(b + m)`, and
///
/// `(b + m)*hyper(ap, [b] + cq, z) -> (-1)**m*prod((a)_(m+1))*z**(m+1)/(m!*(m + 1)!*prod((c)_(m+1)))*hyper(ap + m + 1, cq + m + 1 + [m + 2], z)`.
///
/// (`(b)_(m+1) = (b + m)*(-1)**m*m!*(1 + O(b + m))` and `(b + m + 1)_j ->
/// j!`). With an upper parameter which is a nonpositive integer `-j`, `j <=
/// m`, and does not depend on `x`, the function is a polynomial of degree
/// `j` whose terms have no pole: its value. `None` when the limit is not of
/// these kinds (two lower parameters at nonpositive integers, a series
/// which does not converge).
pub(crate) fn pole_in_a_lower_parameter(
    e: &Basic,
    x: &Basic,
    z0: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::core::expr::is;
    use crate::functions::combinatorial::factorials::{factorial, rf};
    use crate::functions::elementary::complexes::abs_;
    let zero: Basic = Basic::zero();
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    let ap0: Vec<Basic> = ap
        .iter()
        .map(|a| crate::core::subs::subs(a, x, &zero))
        .collect::<PolyResult<_>>()?;
    let bq0: Vec<Basic> = bq
        .iter()
        .map(|b| crate::core::subs::subs(b, x, &zero))
        .collect::<PolyResult<_>>()?;
    if z0.free_symbols().contains(x)
        || !ap0
            .iter()
            .chain(&bq0)
            .chain(std::iter::once(z0))
            .all(|c| is(c, Predicate::finite) == Some(true))
    {
        return Ok(None);
    }
    let unsafe_: Vec<usize> = bq0
        .iter()
        .enumerate()
        .filter(|(_, b)| !(is(b, Predicate::integer) == Some(false) || is(b, Predicate::positive) == Some(true)))
        .map(|(i, _)| i)
        .collect();
    if unsafe_.len() != 1 {
        return Ok(None);
    }
    let index: usize = unsafe_[0];
    let Some(pole) = integer_of(&bq0[index]) else {
        return Ok(None);
    };
    if !bq[index].free_symbols().contains(x) {
        return Ok(None);
    }
    let m: Int = -pole;
    let m_i: i64 = i64::try_from(&m).map_err(|_| value_error("a degree too large".to_string()))?;
    // the upper parameters tending to -j, j <= m, with j
    let ends = |a: &Basic| -> Option<i64> {
        integer_of(a)
            .filter(|p| *p <= Int::ZERO)
            .and_then(|p| i64::try_from(&-p).ok())
            .filter(|j| *j <= m_i)
    };
    // the term k of the series at the limits
    let term = |k: i64| -> PolyResult<Basic> {
        let kk: Basic = int(k);
        let mut num: Vec<Basic> = ap0.iter().map(|a| rf(a, &kk)).collect::<PolyResult<_>>()?;
        num.push(crate::core::power::pow(z0, &kk)?);
        let mut den: Vec<Basic> = bq0.iter().map(|b| rf(b, &kk)).collect::<PolyResult<_>>()?;
        den.push(factorial(&kk)?);
        div(&mul(&num)?, &mul(&den)?)
    };
    let truncating: Vec<(i64, &Basic)> = ap0
        .iter()
        .zip(ap)
        .filter_map(|(a, given)| ends(a).map(|j| (j, given)))
        .collect();
    let fixed: Option<i64> = truncating
        .iter()
        .filter(|(_, given)| !given.free_symbols().contains(x))
        .map(|(j, _)| *j)
        .min();
    if let Some(degree) = fixed {
        // a polynomial whose terms have no pole (the terms beyond the degree are 0 for every x)
        let terms: Vec<Basic> = (0..=degree).map(term).collect::<PolyResult<_>>()?;
        let value: Basic = add(&terms)?;
        return Ok((is(&value, Predicate::zero) != Some(true)).then_some(value));
    }
    if ap0.len() > bq0.len() + 1
        || (ap0.len() == bq0.len() + 1 && is(&sub(&Basic::one(), &abs_(z0)?)?, Predicate::positive) != Some(true))
    {
        return Ok(None);
    }
    let argument: &Basic = &e.args()[2];
    let shift: Basic = int(m_i + 1);
    let others: Vec<Basic> = bq0
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, b)| b.clone())
        .collect();
    // the terms from z**(m + 1) on: (a)_k = (a + j)*(-1)**j*j!*(k - j - 1)!*(1 + O(a + j)) for an upper
    // parameter a(x) which tends to -j, j <= m, so that with the factor (a + j) taken out it counts as
    // (-1)**j*j!*(m - j)! in the coefficient and as m + 1 - j in the shifted function
    let mut coefficient: Vec<Basic> = vec![crate::core::power::pow(&int(-1), &int(m_i))?];
    let mut moving: Vec<Basic> = vec![crate::core::power::pow(argument, &shift)?];
    for (a, given) in ap0.iter().zip(ap) {
        if let Some(j) = ends(a) {
            coefficient.push(mul(&[
                crate::core::power::pow(&int(-1), &int(j))?,
                factorial(&int(j))?,
                factorial(&int(m_i - j))?,
            ])?);
            moving.push(add(&[given.clone(), int(j)])?);
        } else {
            coefficient.push(rf(a, &shift)?);
        }
    }
    let mut denominator: Vec<Basic> = vec![factorial(&int(m_i))?, factorial(&shift)?];
    for c in &others {
        denominator.push(rf(c, &shift)?);
    }
    let upper: Vec<Basic> = ap0
        .iter()
        .map(|a| add(&[a.clone(), shift.clone()]))
        .collect::<PolyResult<_>>()?;
    let mut lower: Vec<Basic> = others
        .iter()
        .map(|c| add(&[c.clone(), shift.clone()]))
        .collect::<PolyResult<_>>()?;
    lower.push(int(m_i + 2));
    // in closed form when it has one: its sign is the sign of an infinite limit
    let expanded: Basic = crate::simplify::hyperexpand::hyperexpand(
        &hyper(&upper, &lower, z0)?,
        false,
        crate::simplify::hyperexpand::Rewrite::Default,
        None,
    )?;
    let residue: Basic = mul(&[div(&mul(&coefficient)?, &mul(&denominator)?)?, expanded])?;
    let vanishing: Basic = add(&[bq[index].clone(), int(m_i)])?;
    let quotient: Basic = div(&mul(&moving)?, &vanishing)?;
    let lead = |v: &Basic| crate::core::series::as_leading_term(v, std::slice::from_ref(x), logx, cdir);
    if truncating.is_empty() && !argument.free_symbols().contains(x) {
        if is(&residue, Predicate::zero) == Some(true) {
            return Ok(None);
        }
        let power: Basic = crate::core::power::pow(z0, &shift)?;
        return mul(&[residue, div(&power, &lead(&vanishing)?)?]).map(Some);
    }
    // the terms up to z**m at the limits (those beyond a degree -a are 0 there), and the limit of the rest
    let head: Basic = add(&(0..=m_i).map(term).collect::<PolyResult<Vec<Basic>>>()?)?;
    let dir: &str = crate::functions::special::hyper_confluence::direction(cdir)?;
    let Some(at) = crate::functions::special::hyper_confluence::limit_at_zero(&quotient, x, dir)? else {
        return Ok(None);
    };
    if is(&at, Predicate::finite) == Some(true) {
        let value: Basic = add(&[head, mul(&[residue, at])?])?;
        return Ok((is(&value, Predicate::zero) != Some(true)).then_some(value));
    }
    if is(&residue, Predicate::zero) == Some(true) {
        return Ok(None);
    }
    mul(&[residue, lead(&quotient)?]).map(Some)
}

/// Whether the function is known to be continuous at `x = 0` in its
/// parameters and its argument (of the value `z0`), see
/// [`value_at_parameters`] (`_analytic_in_parameters`).
pub(crate) fn analytic_in_parameters(e: &Basic, x: &Basic, z0: &Basic) -> PolyResult<bool> {
    use crate::core::expr::is;
    use crate::functions::elementary::complexes::{abs_, re};
    let zero: Basic = Basic::zero();
    let ap0: Vec<Basic> = hyper_ap(e)
        .iter()
        .map(|a| crate::core::subs::subs(a, x, &zero))
        .collect::<PolyResult<_>>()?;
    let bq0: Vec<Basic> = hyper_bq(e)
        .iter()
        .map(|b| crate::core::subs::subs(b, x, &zero))
        .collect::<PolyResult<_>>()?;
    if z0.free_symbols().contains(x)
        || !ap0
            .iter()
            .chain(&bq0)
            .chain(std::iter::once(z0))
            .all(|c| is(c, Predicate::finite) == Some(true))
    {
        return Ok(false);
    }
    if bq0
        .iter()
        .any(|b| !(is(b, Predicate::integer) == Some(false) || is(b, Predicate::positive) == Some(true)))
    {
        return Ok(false);
    }
    if ap0.len() > bq0.len() + 1 {
        return Ok(false);
    }
    if ap0.len() == bq0.len() + 1 {
        let inside: bool = is(&sub(&Basic::one(), &abs_(z0)?)?, Predicate::positive) == Some(true);
        let gauss: bool =
            *z0 == Basic::one() && is(&re(&sub(&add(&bq0)?, &add(&ap0)?)?)?, Predicate::positive) == Some(true);
        // the continuation is analytic in the parameters at a fixed
        // argument which is not 1 (hyper((1, x - 3), (2,), 2) tends to the
        // polynomial of x = 0)
        let fixed: bool = !e.args()[2].has(x) && is(&sub(z0, &Basic::one())?, Predicate::zero) == Some(false);
        if !(inside || gauss || fixed) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `hyper` at `x = 0` when it is continuous there in its parameters and
/// its argument (of the value `z0`; `_value_at_parameters`): finite
/// parameters, no lower one a nonpositive integer, and `p <= q`, or
/// `p = q + 1` with `|z0| < 1` or `z0 = 1` and `re(sum(bq) - sum(ap)) > 0`;
/// `None` otherwise or for the value zero (which is no leading term).
pub(crate) fn value_at_parameters(e: &Basic, x: &Basic, z0: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::is;
    if !analytic_in_parameters(e, x, z0)? {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let at_zero =
        |v: &[Basic]| -> PolyResult<Vec<Basic>> { v.iter().map(|a| crate::core::subs::subs(a, x, &zero)).collect() };
    let (ap0, bq0) = (at_zero(hyper_ap(e))?, at_zero(hyper_bq(e))?);
    if ap0.iter().any(|a| is(a, Predicate::zero) == Some(true)) {
        return Ok(Some(Basic::one()));
    }
    // in closed form when it has one, so that a difference which cancels is
    // seen to (the limit of (hyper((x - 2,), (3,), 1/2) - 11/16)/x)
    let value: Basic = crate::simplify::hyperexpand::hyperexpand(
        &hyper(&ap0, &bq0, z0)?,
        false,
        crate::simplify::hyperexpand::Rewrite::Default,
        None,
    )?;
    Ok(if is(&value, Predicate::zero) == Some(true) {
        None
    } else {
        Some(value)
    })
}

/// Whether `e` has numbers of the Riemann surface of the logarithm
/// (`_has_polar`).
pub fn has_polar(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| n.is_function(Function::ExpPolar) || n.is_function(Function::PolarLift))
}

/// The derivative of `hyper(ap, bq, z)` in `s` at `s = point` when only one
/// upper parameter `a(s)` depends on `s` and it is a nonpositive integer
/// `-m` at the point: the derivatives of `(a)_k` at `a = -m`, a finite sum
/// for `k <= m` and the series `(-1)**m*m!*C_(m+1)*hyper([1, 1] + [a_i + m
/// + 1], [m + 2] + [b + m + 1], z)` beyond, in closed form when it has one
/// (`_parameter_derivative`). `None` otherwise.
fn parameter_derivative(node: &Basic, s: &Basic, point: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::is;
    use crate::functions::combinatorial::factorials::{factorial, rf};
    let (ap, bq, z) = (hyper_ap(node), hyper_bq(node), &node.args()[2]);
    if z.has(s) || bq.iter().any(|b| b.has(s)) {
        return Ok(None);
    }
    let moving: Vec<&Basic> = ap.iter().filter(|a| a.has(s)).collect();
    if moving.len() != 1 {
        return Ok(None);
    }
    let mut others: Vec<Basic> = ap.to_vec();
    let position: usize = others
        .iter()
        .position(|a| a == moving[0])
        .expect("the moving parameter");
    others.remove(position);
    let at: Basic = crate::core::subs::subs(moving[0], s, point)?;
    let slope: Basic = crate::core::subs::subs(&crate::core::function::diff(moving[0], &[(s.clone(), 1)])?, s, point)?;
    let Some(at_value) = integer_of(&at).and_then(|v| i64::try_from(&v).ok()) else {
        return Ok(None);
    };
    if !(-64..=0).contains(&at_value) || is(&slope, Predicate::finite) != Some(true) {
        return Ok(None);
    }
    if bq
        .iter()
        .any(|b| !(is(b, Predicate::integer) == Some(false) || is(b, Predicate::positive) == Some(true)))
    {
        return Ok(None);
    }
    let (p, q) = (ap.len(), bq.len());
    // another upper parameter which is a nonpositive integer: polynomials in z
    let terminating: bool = others.iter().any(|a| integer_of(a).is_some_and(|v| v <= Int::from(0)));
    if !terminating {
        let inside: bool = is(
            &sub(&int(1), &crate::functions::elementary::complexes::abs_(z)?)?,
            Predicate::positive,
        ) == Some(true);
        if p > q + 1 || (p == q + 1 && !inside) {
            return Ok(None);
        }
    }
    let m: i64 = -at_value;
    let term = |k: i64| -> PolyResult<Basic> {
        let kk: Basic = int(k);
        let mut top: Vec<Basic> = others.iter().map(|a| rf(a, &kk)).collect::<PolyResult<Vec<Basic>>>()?;
        top.push(crate::core::power::pow(z, &kk)?);
        let mut bottom: Vec<Basic> = bq.iter().map(|b| rf(b, &kk)).collect::<PolyResult<Vec<Basic>>>()?;
        bottom.push(factorial(&kk)?);
        div(&mul(&top)?, &mul(&bottom)?)
    };
    let bad = |v: &Basic| {
        v.preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity | Head::Infinity))
    };
    let mut total: Vec<Basic> = Vec::new();
    for k in 1..=m {
        let mut harmonic: Vec<Basic> = Vec::new();
        for i in 0..k {
            harmonic.push(Basic::from_rational(crate::numbers::rat(1, i - m)));
        }
        total.push(mul(&[rf(&at, &int(k))?, add(&harmonic)?, term(k)?])?);
    }
    let shift: Basic = int(m + 1);
    if is(&term(m + 1)?, Predicate::zero) == Some(true) {
        // the other parameter ends the series at a degree which is at most m
        let value: Basic = mul(&[slope, add(&total)?])?;
        return Ok(if bad(&value) { None } else { Some(value) });
    }
    let mut upper: Vec<Basic> = vec![int(1), int(1)];
    for a in &others {
        upper.push(add(&[a.clone(), shift.clone()])?);
    }
    let mut lower: Vec<Basic> = vec![int(m + 2)];
    for b in bq {
        lower.push(add(&[b.clone(), shift.clone()])?);
    }
    let mut tail: Basic = hyper(&upper, &lower, z)?;
    let closed: Basic =
        crate::simplify::hyperexpand::hyperexpand(&tail, false, crate::simplify::hyperexpand::Rewrite::Default, None)?;
    if !has_polar(&closed) {
        // (a closed form on another sheet evaluates wrongly: the series is kept)
        tail = closed;
    }
    let sign: Basic = if m % 2 == 0 { int(1) } else { int(-1) };
    total.push(mul(&[sign, factorial(&int(m))?, term(m + 1)?, tail])?);
    let value: Basic = mul(&[slope, add(&total)?])?;
    Ok(if bad(&value) { None } else { Some(value) })
}

/// `e` with the first derivatives of hypergeometric functions in a
/// parameter at a point, `Subs(Derivative(hyper(...), xi), xi, x0)`,
/// evaluated where [`parameter_derivative`] does
/// (`_with_parameter_derivatives`).
#[allow(clippy::mutable_key_type)]
pub fn with_parameter_derivatives(e: &Basic) -> PolyResult<Basic> {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Subs))) {
        let (inner, variables, point) = (&node.args()[0], &node.args()[1], &node.args()[2]);
        if variables.args().len() != 1 || !matches!(inner.head(), Head::Derivative) {
            continue;
        }
        if !matches!(inner.args()[0].head(), Head::Hyper) || inner.args().len() != 2 {
            continue;
        }
        let variable: &Basic = &variables.args()[0];
        let order: &Basic = &inner.args()[1];
        if order.args().len() != 2 || order.args()[0] != *variable || order.args()[1] != int(1) {
            continue;
        }
        if let Some(value) = parameter_derivative(&inner.args()[0], variable, &point.args()[0])? {
            rules.insert(node.clone(), value);
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// The polynomial which the function is when an upper parameter is a
/// nonpositive integer `-j` (the terms beyond `z**j` are 0) and no lower
/// parameter is, or may be, a nonpositive integer; `None` otherwise
/// (`Hyper.terminating_value`).
pub fn terminating_value(e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::combinatorial::factorials::factorial;
    let (ap, bq, z) = (hyper_ap(e), hyper_bq(e), &e.args()[2]);
    let degree: Option<i64> = ap
        .iter()
        .filter_map(|a| integer_of(a).filter(|v| *v <= Int::from(0)))
        .filter_map(|v| i64::try_from(&(-v)).ok())
        .min();
    let Some(degree) = degree.filter(|d| *d <= 64) else {
        return Ok(None);
    };
    if bq.iter().any(|b| {
        !(crate::core::expr::is(b, Predicate::integer) == Some(false)
            || crate::core::expr::is(b, Predicate::positive) == Some(true))
    }) {
        return Ok(None);
    }
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..=degree {
        let mut top: Vec<Basic> = Vec::new();
        for a in ap {
            for i in 0..k {
                top.push(add(&[a.clone(), int(i)])?);
            }
        }
        let mut bottom: Vec<Basic> = Vec::new();
        for b in bq {
            for i in 0..k {
                bottom.push(add(&[b.clone(), int(i)])?);
            }
        }
        terms.push(div(
            &mul(&[mul(&top)?, crate::core::power::pow(z, &int(k))?])?,
            &mul(&[mul(&bottom)?, factorial(&int(k))?])?,
        )?);
    }
    Ok(Some(add(&terms)?))
}

pub fn hyper_derivative_in_argument(e: &Basic) -> PolyResult<Basic> {
    let (ap, bq, z) = (hyper_ap(e), hyper_bq(e), &e.args()[2]);
    let factor: Basic = div(&mul(ap)?, &mul(bq)?)?;
    let raise = |p: &[Basic]| -> PolyResult<Vec<Basic>> { p.iter().map(|a| add(&[a.clone(), Basic::one()])).collect() };
    mul(&[factor, hyper(&raise(ap)?, &raise(bq)?, z)?])
}

/// `sum(ap) - sum(bq)`.
pub fn hyper_eta(e: &Basic) -> PolyResult<Basic> {
    sub(&add(hyper_ap(e))?, &add(hyper_bq(e))?)
}

/// The radius of convergence of the defining series: 0, 1 or oo, with
/// cases for the integer parameters of unknown sign.
pub fn radius_of_convergence(e: &Basic) -> PolyResult<Basic> {
    radius_of(hyper_ap(e), hyper_bq(e))
}

/// The radius of the series of the parameters `ap`, `bq`
/// (`_radius_of_convergence`): a nonpositive integer numerator ends the
/// series, a nonpositive integer denominator divides by zero unless some a >=
/// b ended it before (equal parameters which are nonpositive integers are not
/// cancelled by [`hyper`]: the series ends there; the others do not change
/// the radius).
fn radius_of(ap: &[Basic], bq: &[Basic]) -> PolyResult<Basic> {
    use crate::core::logic::{and_, false_, not_, or_, true_};
    use crate::core::relational::{ge, gt, le};
    let may_be_nonpositive_integer =
        |a: &Basic| is_true(a, Predicate::integer) && crate::core::expr::is(a, Predicate::positive) != Some(true);
    let tops: Vec<Basic> = ap.iter().filter(|a| may_be_nonpositive_integer(a)).cloned().collect();
    let bottoms: Vec<Basic> = bq.iter().filter(|b| may_be_nonpositive_integer(b)).cloned().collect();
    let zero: Basic = Basic::zero();
    let mut defined_parts: Vec<Basic> = Vec::new();
    for b in &bottoms {
        let mut options: Vec<Basic> = vec![gt(b, &zero)?];
        for a in &tops {
            options.push(and_(&[le(a, &zero)?, ge(a, b)?]));
        }
        defined_parts.push(or_(&options));
    }
    let defined: Basic = and_(&defined_parts);
    let ends: Basic = or_(&tops.iter().map(|a| le(a, &zero)).collect::<PolyResult<Vec<_>>>()?);
    let general: Basic = if ap.len() == bq.len() + 1 {
        Basic::one()
    } else if ap.len() <= bq.len() {
        Basic::oo()
    } else {
        zero.clone()
    };
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    if defined == false_() {
        cases.push((zero.clone(), true_()));
    } else {
        if defined != true_() {
            cases.push((zero.clone(), not_(&defined)));
        }
        if ends == true_() {
            cases.push((Basic::oo(), true_()));
        } else if ends == false_() {
            cases.push((general, true_()));
        } else {
            cases.push((Basic::oo(), ends));
            cases.push((general, true_()));
        }
    }
    if cases.len() == 1 {
        return Ok(cases.remove(0).0);
    }
    crate::functions::elementary::piecewise::piecewise(&cases)
}

/// The condition under which the series converges (`false` for a zero
/// radius, `true` for an infinite one), case by case for a radius which
/// depends on the parameters.
pub fn convergence_statement(e: &Basic) -> PolyResult<Basic> {
    use crate::core::logic::{false_, true_};
    let r: Basic = radius_of_convergence(e)?;
    if r == Basic::zero() {
        return Ok(false_());
    }
    if r == Basic::oo() {
        return Ok(true_());
    }
    if matches!(r.head(), Head::Piecewise) {
        let simplified: Basic = crate::logic::boolsimp::simplify_boolean_default(&statement(e, &r)?, 1.7)?;
        return crate::logic::boolsimp::simplify_univariate(&simplified, false);
    }
    statement(e, &r)
}

fn statement(e: &Basic, r: &Basic) -> PolyResult<Basic> {
    use crate::core::logic::{and_, false_, not_, or_, true_};
    use crate::core::relational::{ge, le, lt, ne};
    use crate::functions::elementary::complexes::{abs_, re};
    if matches!(r.head(), Head::Piecewise) {
        // a radius which depends on the parameters: each case with its own statement
        let mut cases: Vec<Basic> = Vec::new();
        let mut before: Basic = true_();
        for pair in r.args() {
            let (value, condition) = (&pair.args()[0], &pair.args()[1]);
            cases.push(and_(&[before.clone(), condition.clone(), statement(e, value)?]));
            before = and_(&[before, not_(condition)]);
        }
        return Ok(or_(&cases));
    }
    if *r == Basic::zero() {
        return Ok(false_());
    }
    if *r == Basic::oo() {
        return Ok(true_());
    }
    let one: Basic = Basic::one();
    let re_eta: Basic = re(&hyper_eta(e)?)?;
    let size: Basic = abs_(&e.args()[2])?;
    let c1: Basic = and_(&[lt(&re_eta, &Basic::zero())?, le(&size, &one)?]);
    let c2: Basic = and_(&[
        ge(&re_eta, &Basic::zero())?,
        lt(&re_eta, &one)?,
        le(&size, &one)?,
        ne(&e.args()[2], &one)?,
    ]);
    let c3: Basic = and_(&[ge(&re_eta, &one)?, lt(&size, &one)?]);
    Ok(or_(&[c1, c2, c3]))
}

// ---------------------------------------------------------------------
// meijerg
// ---------------------------------------------------------------------

/// The four parameter lists of a `MeijerG` node: `an`, `aother`, `bm`,
/// `bother`.
pub fn meijerg_lists(e: &Basic) -> [&[Basic]; 4] {
    let (first, second) = (&e.args()[0], &e.args()[1]);
    [
        first.args()[0].args(),
        first.args()[1].args(),
        second.args()[0].args(),
        second.args()[1].args(),
    ]
}

/// The unevaluated node `MeijerG(an, aother, bm, bother, z)`.
pub fn meijerg_node(lists: [Vec<Basic>; 4], z: Basic) -> Basic {
    let [an, aother, bm, bother] = lists;
    Basic::new(
        Head::MeijerG,
        vec![
            tuple(vec![tuple(an), tuple(aother)]),
            tuple(vec![tuple(bm), tuple(bother)]),
            z,
        ],
    )
}

/// `meijerg(an, aother, bm, bother, z)` as SymPy builds it: each list
/// ordered; infinite parameters and an `a_i - b_j` (over `an` and `bm`)
/// that is a positive integer refused.
pub fn meijerg(an: &[Basic], aother: &[Basic], bm: &[Basic], bother: &[Basic], z: &Basic) -> PolyResult<Basic> {
    let lists: [Vec<Basic>; 4] = [
        ordered(an.to_vec()),
        ordered(aother.to_vec()),
        ordered(bm.to_vec()),
        ordered(bother.to_vec()),
    ];
    if lists.iter().flatten().any(|a| {
        matches!(
            a.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    }) {
        return Err(value_error("G-function parameters must be finite".to_string()));
    }
    for a in &lists[0] {
        for b in &lists[2] {
            if integer_of(&sub(a, b)?).is_some_and(|d| d > Int::ZERO) {
                return Err(value_error(
                    "no parameter a1, ..., an may differ from any b1, ..., bm by a positive integer".to_string(),
                ));
            }
        }
    }
    Ok(meijerg_node(lists, z.clone()))
}

/// `sum(bq) - sum(ap)`.
pub fn meijerg_nu(e: &Basic) -> PolyResult<Basic> {
    let [an, aother, bm, bother] = meijerg_lists(e);
    let mut total: Basic = Basic::zero();
    for b in bm.iter().chain(bother) {
        total = add(&[total, b.clone()])?;
    }
    for a in an.iter().chain(aother) {
        total = sub(&total, a)?;
    }
    Ok(total)
}

/// `m + n - (p + q)/2`.
pub fn meijerg_delta(e: &Basic) -> PolyResult<Basic> {
    let [an, aother, bm, bother] = meijerg_lists(e);
    let (p, q) = (an.len() + aother.len(), bm.len() + bother.len());
    let twice: i64 = 2 * (bm.len() + an.len()) as i64 - p as i64 - q as i64;
    Basic::rational(Int::from(twice), Int::from(2))
}

/// The period of the function in `log(z)`.
pub fn meijerg_get_period(e: &Basic) -> PolyResult<Basic> {
    use crate::core::modulo::modulo;
    // None for SymPy's oo: a parameter not rational, or two differing by an
    // integer (only rational differences reach the test: simplify is not needed)
    let compute = |parameters: &[Basic]| -> PolyResult<Option<Int>> {
        for (i, b) in parameters.iter().enumerate() {
            if rational_of(b).is_none() {
                return Ok(None);
            }
            for other in &parameters[i + 1..] {
                let r: Basic = modulo(&sub(b, other)?, &Basic::one())?;
                if integer_of(&r).is_some_and(|v| v == Int::ZERO) && is_integer_node(&r) {
                    return Ok(None);
                }
            }
        }
        let mut period: Int = Int::ONE;
        for b in parameters {
            if let Some(v) = rational_of(b) {
                period = lcm(&period, &denom(&v));
            }
        }
        Ok(Some(period))
    };
    let [an, aother, bm, bother] = meijerg_lists(e);
    let beta: Option<Int> = compute(bm)?;
    let alpha: Option<Int> = compute(an)?;
    let (p, q) = (an.len() + aother.len(), bm.len() + bother.len());
    let period = |k: Int| -> PolyResult<Basic> { mul(&[int(2), mul(&[Basic::pi(), Basic::integer(k)])?]) };
    if p == q {
        return match (alpha, beta) {
            (Some(a), Some(b)) => period(lcm(&a, &b)),
            _ => Ok(Basic::oo()),
        };
    }
    let chosen: Option<Int> = if p < q { beta } else { alpha };
    match chosen {
        Some(k) => period(k),
        None => Ok(Basic::oo()),
    }
}

/// The derivative of a `MeijerG` node in its argument.
pub fn meijerg_derivative_in_argument(e: &Basic) -> PolyResult<Basic> {
    let [an, aother, bm, bother] = meijerg_lists(e);
    let z: &Basic = &e.args()[2];
    let one: Basic = Basic::one();
    let inverse: Basic = div(&one, z)?;
    if !an.is_empty() {
        let first: Basic = sub(&an[0], &one)?;
        let mut lowered: Vec<Basic> = vec![first.clone()];
        lowered.extend(an[1..].iter().cloned());
        let g: Basic = meijerg(&lowered, aother, bm, bother, z)?;
        return mul(&[inverse, add(&[mul(&[first, e.clone()])?, g])?]);
    }
    if !bm.is_empty() {
        let mut raised: Vec<Basic> = vec![add(&[bm[0].clone(), one])?];
        raised.extend(bm[1..].iter().cloned());
        let g: Basic = meijerg(an, aother, &raised, bother, z)?;
        return mul(&[inverse, sub(&mul(&[bm[0].clone(), e.clone()])?, &g)?]);
    }
    Ok(Basic::zero())
}

fn simplified(e: &Basic) -> PolyResult<Basic> {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}

/// The derivative in the parameter `idx` (over `an`, `aother`, `bm`,
/// `bother`), when the other parameters pair up by integer differences;
/// `NotImplemented` otherwise.
fn diff_wrt_parameter(e: &Basic, idx: usize) -> PolyResult<Basic> {
    use crate::core::modulo::modulo;
    use crate::functions::elementary::exponential::log;
    let lists: [&[Basic]; 4] = meijerg_lists(e);
    let z: &Basic = &e.args()[2];
    let mut work: [Vec<Basic>; 4] = [
        lists[0].to_vec(),
        lists[1].to_vec(),
        lists[2].to_vec(),
        lists[3].to_vec(),
    ];
    let mut k: usize = idx;
    for list in work.iter_mut() {
        if k < list.len() {
            list.remove(k);
            break;
        }
        k -= list.len();
    }
    let [mut an, mut ap, mut bm, mut bq] = work;
    let mut pairs1: Vec<(Basic, Basic)> = Vec::new();
    let mut pairs2: Vec<(Basic, Basic)> = Vec::new();
    for (l1, l2, pairs) in [(&mut an, &mut bq, &mut pairs1), (&mut ap, &mut bm, &mut pairs2)] {
        while let Some(x) = l1.pop() {
            let mut found: Option<usize> = None;
            for (i, y) in l2.iter().enumerate() {
                let r: Basic = modulo(&simplified(&sub(&x, y)?)?, &Basic::one())?;
                if r.is_number_class() && r == Basic::zero() {
                    found = Some(i);
                    break;
                }
            }
            let Some(i) = found else {
                return Err(PolyError::NotImplemented(
                    "Derivative not expressible as G-function?".to_string(),
                ));
            };
            pairs.push((x, l2.remove(i)));
        }
        if !l2.is_empty() {
            // not SymPy's, which leaves the digamma functions of these out: the derivative of
            // meijerg([a], [], [0], [], z) in a was log(z) times the function
            return Err(PolyError::NotImplemented(
                "Derivative not expressible as G-function?".to_string(),
            ));
        }
    }
    let count = |d: &Basic| -> PolyResult<i64> {
        let d: &Basic = &simplified(d)?;
        integer_of(d)
            .filter(|_| is_integer_node(d))
            .and_then(|v| i64::try_from(&v).ok())
            .ok_or_else(|| PolyError::Type(format!("{} cannot be interpreted as an integer", d)))
    };
    let mut res: Basic = mul(&[log(z)?, e.clone()])?;
    for (a, b) in &pairs1 {
        let (mut sign, mut n, mut base) = (1i64, count(&sub(a, b)?)?, b.clone());
        if n < 0 {
            (sign, n, base) = (-1, -n, a.clone());
        }
        for k in 0..n {
            let mut new_an: Vec<Basic> = lists[0].to_vec();
            new_an.push(add(&[add(&[base.clone(), int(k)])?, Basic::one()])?);
            let mut new_bother: Vec<Basic> = lists[3].to_vec();
            new_bother.push(add(&[base.clone(), int(k)])?);
            let g: Basic = meijerg(&new_an, lists[1], lists[2], &new_bother, z)?;
            res = sub(&res, &mul(&[int(sign), g])?)?;
        }
    }
    for (a, b) in &pairs2 {
        let (mut sign, mut n, mut base) = (1i64, count(&sub(b, a)?)?, a.clone());
        if n < 0 {
            (sign, n, base) = (-1, -n, b.clone());
        }
        for k in 0..n {
            let mut new_aother: Vec<Basic> = lists[1].to_vec();
            new_aother.push(add(&[add(&[base.clone(), int(k)])?, Basic::one()])?);
            let mut new_bm: Vec<Basic> = lists[2].to_vec();
            new_bm.push(add(&[base.clone(), int(k)])?);
            let g: Basic = meijerg(lists[0], &new_aother, &new_bm, lists[3], z)?;
            res = sub(&res, &mul(&[int(sign), g])?)?;
        }
    }
    Ok(res)
}

/// The derivative of a `Hyper` or `MeijerG` node in `s`.
pub fn hyper_derivative(e: &Basic, s: &Basic) -> PolyResult<Basic> {
    use crate::core::function::{derivative, derivative_node};
    let z: &Basic = &e.args()[2];
    if matches!(e.head(), Head::Hyper) {
        let parameters: Vec<Basic> = hyper_ap(e).iter().chain(hyper_bq(e)).cloned().collect();
        if depends(&parameters, s) {
            return Ok(derivative_node(e, &[(s.clone(), 1)]));
        }
        return mul(&[hyper_derivative_in_argument(e)?, derivative(z, s)?]);
    }
    let parameters: Vec<Basic> = meijerg_lists(e).iter().flat_map(|l| l.iter().cloned()).collect();
    if !depends(&parameters, s) {
        return mul(&[meijerg_derivative_in_argument(e)?, derivative(z, s)?]);
    }
    let attempt = || -> PolyResult<Basic> {
        let mut res: Basic = Basic::zero();
        for (i, p) in parameters.iter().enumerate() {
            let m: Basic = derivative(p, s)?;
            if !(m.is_number_class() && m == Basic::zero()) {
                res = add(&[res, mul(&[diff_wrt_parameter(e, i)?, m])?])?;
            }
        }
        add(&[res, mul(&[meijerg_derivative_in_argument(e)?, derivative(z, s)?])?])
    };
    match attempt() {
        Err(PolyError::NotImplemented(_)) => Ok(derivative_node(e, &[(s.clone(), 1)])),
        other => other,
    }
}

/// The node rebuilt from new arguments (`_evaluated`).
pub fn rebuild_hyper(head: &Head, args: &[Basic]) -> PolyResult<Basic> {
    let all_tuples = |a: &Basic| matches!(a.head(), Head::Tuple);
    if matches!(head, Head::Hyper) {
        if !(all_tuples(&args[0]) && all_tuples(&args[1])) {
            return Err(PolyError::Type(
                "hyper takes two parameter tuples and an expression".to_string(),
            ));
        }
        return hyper(args[0].args(), args[1].args(), &args[2]);
    }
    let (first, second) = (&args[0], &args[1]);
    if !(all_tuples(first) && all_tuples(second)) {
        return Err(PolyError::Type(
            "meijerg takes two pairs of parameter tuples and an expression".to_string(),
        ));
    }
    let lists: Vec<&Basic> = vec![&first.args()[0], &first.args()[1], &second.args()[0], &second.args()[1]];
    if !lists.iter().all(|t| all_tuples(t)) {
        return Err(PolyError::Type(
            "meijerg takes two pairs of parameter tuples".to_string(),
        ));
    }
    meijerg(
        lists[0].args(),
        lists[1].args(),
        lists[2].args(),
        lists[3].args(),
        &args[2],
    )
}

/// The facts: commutative (not with a noncommutative argument, as
/// `facts_of` of a function).
pub fn hyper_facts(e: &Basic) -> FactList {
    let mut facts: FactList = FactList::new();
    let noncommutative: bool = crate::core::assumptions::facts_of(&e.args()[2])
        .get(&Predicate::commutative)
        .is_some_and(|v| !*v);
    facts.set(Predicate::commutative, !noncommutative);
    facts
}

/// The printed node: `hyper((a, b), (c,), z)`, `meijerg(((an), (aother)),
/// ((bm), (bother)), z)`.
pub fn print_hyper(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let name: &str = if matches!(e.head(), Head::Hyper) {
        "hyper"
    } else {
        "meijerg"
    };
    format!(
        "{}({}, {}, {})",
        name,
        doprint(&e.args()[0]),
        doprint(&e.args()[1]),
        doprint(&e.args()[2])
    )
}

// ---------------------------------------------------------------------
// values
// ---------------------------------------------------------------------

/// `|w|` as a float: `hypot`, which does not overflow where the squares
/// would (the perturbed terms of `hypercomb` pass `2**512`, and a modulus
/// of `inf` stopped the series as if it diverged).
/// Whether either part of `w` is an infinity, on which dashu panics.
fn has_infinity(w: &Complex) -> bool {
    let (wr, wi) = parts(w);
    wr.repr().is_infinite() || wi.repr().is_infinite()
}

pub(crate) fn modulus(w: &Complex) -> f64 {
    let (wr, wi) = parts(w);
    wr.to_f64().value().hypot(wi.to_f64().value())
}

/// The binary logarithm of the size of a term: not of [`modulus`], a float,
/// which is zero below `2**(-1074)`.
pub(crate) fn log2_size(w: &Complex) -> f64 {
    crate::integrals::quadrature::log2_size(&parts(w))
}

pub(crate) fn raise_to(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    complex(re.with_precision(wp).value(), im.with_precision(wp).value())
}

pub(crate) fn c_int(n: i64, wp: usize) -> Complex {
    crate::core::evalf::complex_real(real_int(&Int::from(n), wp), wp)
}

/// The nonpositive integer of a value, if it is one.
pub(crate) fn nonpositive_integer(v: &Complex) -> Option<i64> {
    let (re, im) = parts(v);
    if im == Real::ZERO && re <= Real::ZERO && re.clone() == re.floor() {
        return re.to_f64().value().round().to_string().parse::<i64>().ok();
    }
    None
}

/// The sum of the defining series, at the working precision `wp`;
/// `None` when it does not settle. Returns the sum and the log2 of the
/// largest term (for the cancellation).
fn series(
    ap: &[Complex],
    bq: &[Complex],
    z: &Complex,
    terms: Option<i64>,
    wp: usize,
    maxterms: i64,
) -> Option<(Complex, f64)> {
    let mut term: Complex = c_int(1, wp);
    let mut total: Complex = term.clone();
    let mut largest: f64 = 0.0;
    let size: f64 = modulus(z);
    let scale: f64 = ap.iter().chain(bq).map(modulus).fold(0.0, f64::max);
    let mut k: i64 = 0;
    loop {
        if terms.is_some_and(|n| k >= n) {
            break;
        }
        let kk: Complex = c_int(k, wp);
        let mut num: Complex = z.clone();
        for a in ap {
            num = &num * &(a + &kk);
        }
        let mut den: Complex = c_int(k + 1, wp);
        for b in bq {
            den = &den * &(b + &kk);
        }
        term = &(&term * &num) / &den;
        total = &total + &term;
        k += 1;
        let t: f64 = modulus(&term);
        if !t.is_finite() {
            return None;
        }
        if t > 0.0 {
            largest = largest.max(t.log2());
        }
        if terms.is_none() {
            let small: bool = log2_size(&term) <= log2_size(&total) - (wp + 10) as f64;
            if small && (k as f64) > 2.0 * scale + 2.0 && (k as f64) > 2.0 * size {
                break;
            }
            if k > maxterms {
                return None;
            }
        }
    }
    Some((total, largest))
}

/// The value of `hyper(ap, bq, z)` at the values of its parameters and
/// argument, by the defining series or mpmath's continuations;
/// `None` where it is undefined.
pub fn hyper_value(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    if bq.iter().any(|b| nonpositive_integer(b).is_some()) {
        return None; // poles (or mpmath's cancellations with a terminating ap)
    }
    // mpmath's hyper: the parameters which are above and below cancel (the
    // terms of the transformations of 2F1(2, 3; 3; z) have poles), and
    // _hyp1f0 is (1 - z)**(-a)
    let mut upper: Vec<Complex> = ap.to_vec();
    let mut lower: Vec<Complex> = Vec::new();
    for b in bq {
        match upper.iter().position(|a| a == b) {
            Some(i) => {
                upper.remove(i);
            }
            None => lower.push(b.clone()),
        }
    }
    if let ([a], []) = (upper.as_slice(), lower.as_slice()) {
        if nonpositive_integer(a).is_none() {
            let wp: usize = prec + 20;
            let base: Complex = &c_int(1, wp) - &raise_to(z, wp);
            if base == c_int(0, wp) {
                return None;
            }
            let real: bool = parts(a).1 == Real::ZERO && parts(&base).1 == Real::ZERO && parts(&base).0 > Real::ZERO;
            let power: Complex = if real {
                complex_real((parts(&base).0.ln() * -parts(&raise_to(a, wp)).0).exp(), wp)
            } else {
                match integer_value(a) {
                    Some(n) if n > 0 => &c_int(1, wp) / &base.powi(Int::from(n)),
                    _ => (&base.ln() * &(&c_int(0, wp) - &raise_to(a, wp))).exp(),
                }
            };
            return Some(raise_to(&power, prec));
        }
    }
    if lower.len() < bq.len() {
        return hyper_value(&upper, &lower, z, prec);
    }
    let terms: Option<i64> = ap.iter().filter_map(nonpositive_integer).max().map(|m| -m + 1);
    let size: f64 = modulus(z);
    let one_f_one: bool = ap.len() == 1 && bq.len() == 1;
    if terms.is_none() && one_f_one && size >= 64.0 {
        // mpmath's _hyp1f1: the asymptotic series for mag(z) >= 7, the
        // convergent one when they do not converge (NoConvergence)
        if let Some(v) = hyp1f1_asymptotic(&ap[0], &bq[0], z, prec) {
            return Some(v);
        }
    }
    if terms.is_none() && matches!((ap.len(), bq.len()), (0, 1) | (1, 2) | (2, 2) | (2, 3)) {
        // mpmath's _hyp0f1, _hyp1f2, _hyp2f2, _hyp2f3: the asymptotic
        // expansions for a large argument, the series when they do not
        // apply or converge
        if let Some(v) = small_pq_asymptotic(ap, bq, z, prec) {
            return Some(v);
        }
    }
    let two_f_one: bool = ap.len() == 2 && bq.len() == 1;
    if terms.is_none() && two_f_one && size > 0.8 {
        // mpmath's _hyp2f1: the transformations outside the disc |z| <= 0.8
        return hyp2f1_continued(&ap[0], &ap[1], &bq[0], z, prec);
    }
    if terms.is_none() && ap.len() == bq.len() + 1 && ap.len() >= 3 && size >= 0.75 {
        // mpmath's _hypq1fq: the direct summation inside the unit circle
        // (hypsum's maxterms, wp*100), on NoConvergence or beyond it the
        // alternate summation of 3F2 near 1, the 'r+s' acceleration of
        // the series near the circle and its Euler-Maclaurin summation
        // when that fails, the 1/z transformation outside
        if size < 1.0 {
            if let Some(v) = defining_series_value(ap, bq, z, None, prec, ((prec + 50) * 100) as i64) {
                return Some(v);
            }
        }
        if *z == c_int(1, prec) {
            // the series diverges at 1 unless re(sum b - sum a) > 0 (mpmath:
            // infinity); else the summations below, as mpmath
            let mut excess: Complex = c_int(0, prec + 10);
            for b in bq {
                excess = &excess + b;
            }
            for a in ap {
                excess = &excess - a;
            }
            if parts(&excess).0 <= Real::ZERO {
                return None;
            }
        }
        let near_one: bool = modulus(&(z - &c_int(1, prec + 10))) < 0.05;
        if ap.len() == 3 && near_one {
            if let Some(v) = hyp3f2_near_one(ap, bq, z, prec) {
                return Some(v);
            }
        }
        let re_beyond: bool = parts(z).0 > real_int(&Int::ONE, prec);
        if size < 1.1 && !re_beyond {
            return hypq1fq_accelerated(ap, bq, z, prec);
        }
        return hypq1fq_reciprocal(ap, bq, z, prec);
    }
    if terms.is_none() && ap.len() == 2 && bq.is_empty() {
        return hyp2f0(&ap[0], &ap[1], z, prec);
    }
    if terms.is_none() {
        let fits: bool =
            // (p <= q: the series converges everywhere, and the loss of
            // precision to cancellation is measured below; mpmath's
            // asymptotic expansions for a large argument fall
            // back to it when they do not converge)
            // (about 2*size**(1/(q - p + 1)) terms, as many bits lost)
            (ap.len() <= bq.len()
                && (one_f_one || size.powf(1.0 / (bq.len() + 1 - ap.len()) as f64) <= 1.0e4))
                || (ap.len() == bq.len() + 1 && (size < 0.75 || (two_f_one && size <= 0.8)));
        if !fits {
            return None;
        }
    }
    defining_series_value(ap, bq, z, terms, prec, 200_000)
}

/// The defining series at `prec` bits, the working precision raised by the
/// loss to cancellation; `terms` for a terminating series, `None` after
/// `maxterms` terms.
fn defining_series_value(
    ap: &[Complex],
    bq: &[Complex],
    z: &Complex,
    terms: Option<i64>,
    prec: usize,
    maxterms: i64,
) -> Option<Complex> {
    let real: bool = ap
        .iter()
        .chain(bq)
        .chain(std::iter::once(z))
        .all(|v| parts(v).1 == Real::ZERO);
    let mut wp: usize = prec + 40;
    for _ in 0..4 {
        let lift = |v: &Complex| raise_to(v, wp);
        let (a, b): (Vec<Complex>, Vec<Complex>) = (ap.iter().map(lift).collect(), bq.iter().map(lift).collect());
        let (total, largest) = series(&a, &b, &lift(z), terms, wp, maxterms)?;
        let size: f64 = modulus(&total);
        let lost: f64 = if size > 0.0 {
            largest - size.log2()
        } else {
            f64::INFINITY
        };
        if lost.is_finite() && lost + ((prec + 20) as f64) < wp as f64 {
            let (re, im) = parts(&total);
            let im: Real = if real {
                real_int(&Int::ZERO, prec)
            } else {
                im.with_precision(prec).value()
            };
            return Some(complex(re.with_precision(prec).value(), im));
        }
        if !lost.is_finite() {
            if terms.is_some() && size == 0.0 {
                return Some(c_int(0, prec)); // an exact zero of a polynomial
            }
            wp *= 2;
        } else {
            wp = prec + 40 + lost.ceil() as usize;
        }
    }
    if terms.is_some() {
        // a sum which cancels to the last digit is 0 (`value_or_zero`, mpmath's option zeroprec): chebyshevu(2, 1/2)
        let zero_bits: usize = (8 * prec).max(1000);
        let wp: usize = prec + 40 + zero_bits;
        let lift = |v: &Complex| raise_to(v, wp);
        let (a, b): (Vec<Complex>, Vec<Complex>) = (ap.iter().map(lift).collect(), bq.iter().map(lift).collect());
        let (total, _) = series(&a, &b, &lift(z), terms, wp, maxterms)?;
        let bound: Real = real_int(&Int::ONE, wp) / real_int(&(Int::ONE << zero_bits), wp);
        let (re, im) = parts(&total);
        if re < bound && -&re < bound && im < bound && -&im < bound {
            return Some(c_int(0, prec));
        }
    }
    None
}

/// The integer of a value, if it is one.
pub(crate) fn integer_value(v: &Complex) -> Option<i64> {
    let (re, im) = parts(v);
    if im == Real::ZERO && re.clone() == re.floor() {
        return re.to_f64().value().round().to_string().parse::<i64>().ok();
    }
    None
}

/// `2F0(a, b;; z)`, the confluent function of the second kind: its
/// asymptotic series when the terms get below the precision, else the two
/// Kummer functions of `-1/z`.
// PORTED FROM MPMATH: mpmath/functions/hypergeometric.py:_hyp2f0
fn hyp2f0(a: &Complex, b: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    if is_zero_value(z) {
        return Some(c_int(1, prec));
    }
    let wp: usize = prec + 20;
    let lift = |v: &Complex| raise_to(v, wp);
    if let Some(value) = forced_series(&[lift(a), lift(b)], &[], &lift(z), wp, prec) {
        return Some(raise_to(&value, prec));
    }
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        // (a and the difference 1 + a - b are perturbed independently)
        let (a, d) = (&p[0], &p[1]);
        let wp: usize = parts(a).0.precision().max(prec);
        let one: Complex = c_int(1, wp);
        let b: Complex = &(&one + a) - d;
        let i: Complex = complex(Real::ZERO.with_precision(wp).value(), real_int(&Int::ONE, wp));
        let turn: Complex = &(&i * &pi_c(wp)) * d;
        let w: Complex = &(&turn.exp() - &(-&turn).exp()) / &(&i * &c_int(2, wp)); // sin(pi*d)
        let rz: Complex = -&(&one / &raise_to(z, wp));
        let two_less_d: Complex = &c_int(2, wp) - d;
        vec![
            term(
                vec![pi_c(wp), w.clone(), rz.clone()],
                vec![one.clone(), -&one, a.clone()],
                vec![],
                vec![b.clone(), d.clone()],
                vec![a.clone()],
                vec![d.clone()],
                rz.clone(),
            ),
            term(
                vec![-&pi_c(wp), w, rz.clone()],
                vec![one.clone(), -&one, b.clone()],
                vec![],
                vec![a.clone(), two_less_d.clone()],
                vec![b],
                vec![two_less_d],
                rz,
            ),
        ]
    };
    let difference: Complex = &(&c_int(1, wp) + &lift(a)) - &lift(b);
    let value: Complex = hypercomb(&h, &[lift(a), difference], prec)?;
    let real: bool = [a, b, z].iter().all(|v| parts(v).1 == Real::ZERO) && parts(z).0 < Real::ZERO;
    Some(if real {
        complex(parts(&value).0, real_int(&Int::ZERO, prec))
    } else {
        value
    })
}

/// `2F1(a, b; c; z)` outside the disc `|z| <= 0.8` (mpmath's `_hyp2f1`):
/// Gauss's theorem at `z = 1`, the `1/z` transformation for `|z| >= 1.3`,
/// the `1 - z` transformation for `|1 - z| <= 0.75`, Pfaff's `z/(z - 1)`
/// for `|z/(z - 1)| <= 0.75`, and Gosper's recurrence on the rest of the
/// unit circle; the terms of the transformations through [`hypercomb`].
fn hyp2f1_continued(a: &Complex, b: &Complex, c: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::gamma;
    let wp: usize = prec + 10;
    let one: Complex = c_int(1, wp);
    let (a, b, c, z) = (raise_to(a, wp), raise_to(b, wp), raise_to(c, wp), raise_to(z, wp));
    let is_nonpositive_in = |v: &Complex, low: i64| integer_value(v).is_some_and(|k| low <= k && k <= 0);
    if z == one {
        let convergent: bool = parts(&(&(&c - &a) - &b)).0 > Real::ZERO;
        let finite: bool = is_nonpositive_in(&a, i64::MIN) || is_nonpositive_in(&b, i64::MIN);
        let c_int_value: Option<i64> = integer_value(&c);
        let zerodiv: bool = c_int_value.is_some_and(|k| k <= 0)
            && !(is_nonpositive_in(&a, c_int_value.unwrap_or(0)) || is_nonpositive_in(&b, c_int_value.unwrap_or(0)));
        if !(convergent || finite) || zerodiv {
            return None; // a pole: mpmath's infinity
        }
        // gammaprod([c, c - a - b], [c - a, c - b])
        let mut v: Complex = gamma(&c, wp)?;
        v = &v * &gamma(&(&(&c - &a) - &b), wp)?;
        for d in [&c - &a, &c - &b] {
            match gamma(&d, wp) {
                Some(g) => v = &v / &g,
                None => return Some(c_int(0, prec)),
            }
        }
        return Some(raise_to(&v, prec));
    }
    let absz: f64 = modulus(&z);
    let value: Complex = if absz >= 1.3 {
        let (c, z) = (c.clone(), z.clone());
        let function = move |args: &[Complex]| -> Vec<HyperTerm> {
            let (a, b) = (&args[0], &args[1]);
            let wp: usize = parts(a).0.precision().max(prec);
            let one: Complex = c_int(1, wp);
            let t: Complex = &one - &c;
            let ab: Complex = a - b;
            let minus_z: Complex = &c_int(0, wp) - &z;
            let rz: Complex = &one / &z;
            let neg = |v: &Complex| &c_int(0, wp) - v;
            vec![
                HyperTerm {
                    bases: vec![minus_z.clone()],
                    exponents: vec![neg(a)],
                    gamma_numerator: vec![c.clone(), neg(&ab)],
                    gamma_denominator: vec![b.clone(), &c - a],
                    upper: vec![a.clone(), &t + a],
                    lower: vec![&one + &ab],
                    argument: rz.clone(),
                },
                HyperTerm {
                    bases: vec![minus_z],
                    exponents: vec![neg(b)],
                    gamma_numerator: vec![c.clone(), ab.clone()],
                    gamma_denominator: vec![a.clone(), &c - b],
                    upper: vec![b.clone(), &t + b],
                    lower: vec![&one - &ab],
                    argument: rz,
                },
            ]
        };
        hypercomb(&function, &[a.clone(), b.clone()], wp)?
    } else if modulus(&(&one - &z)) <= 0.75 {
        let (c, z) = (c.clone(), z.clone());
        let function = move |args: &[Complex]| -> Vec<HyperTerm> {
            let (a, b) = (&args[0], &args[1]);
            let wp: usize = parts(a).0.precision().max(prec);
            let one: Complex = c_int(1, wp);
            let t: Complex = &(&c - a) - b;
            let (ca, cb) = (&c - a, &c - b);
            let rz: Complex = &one - &z;
            vec![
                HyperTerm {
                    bases: vec![],
                    exponents: vec![],
                    gamma_numerator: vec![c.clone(), t.clone()],
                    gamma_denominator: vec![ca.clone(), cb.clone()],
                    upper: vec![a.clone(), b.clone()],
                    lower: vec![&one - &t],
                    argument: rz.clone(),
                },
                HyperTerm {
                    bases: vec![rz.clone()],
                    exponents: vec![t.clone()],
                    gamma_numerator: vec![c.clone(), &(a + b) - &c],
                    gamma_denominator: vec![a.clone(), b.clone()],
                    upper: vec![ca, cb],
                    lower: vec![&one + &t],
                    argument: rz,
                },
            ]
        };
        hypercomb(&function, &[a.clone(), b.clone()], wp)?
    } else if modulus(&(&z / &(&z - &one))) <= 0.75 {
        let w: Complex = &z / &(&z - &one);
        let inner: Complex = hyper_value(&[a.clone(), &c - &b], std::slice::from_ref(&c), &w, wp)?;
        &inner / &complex_power(&(&one - &z), &a, wp)?
    } else {
        hyp2f1_gosper(&a, &b, &c, &z, wp)?
    };
    Some(raise_to(&value, prec))
}

/// `(q+1)Fq` on and near the unit circle (`|z| < 1.1`, `re(z) <= 1`) by
/// mpmath's `nsum` of the defining series with the `'r+s'` acceleration
/// (`_hypq1fq`'s `sum_method` without `'e'`), mpmath's Euler-Maclaurin
/// summation where it does not converge.
fn hypq1fq_accelerated(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    // PORTED FROM MPMATH: mpmath/functions/hypergeometric.py:_hypq1fq (the nsum branch)
    let mut cache: Vec<Complex> = Vec::new();
    let mut term = |k: i64, wp: usize| -> Option<(Real, Real)> {
        let k: usize = usize::try_from(k).ok()?;
        while cache.len() <= k {
            let n: usize = cache.len();
            let t: Complex = if n == 0 {
                c_int(1, wp)
            } else {
                let m: Complex = c_int(n as i64 - 1, wp);
                let mut t: Complex = cache[n - 1].clone();
                for a in ap {
                    t = &t * &(&raise_to(a, wp) + &m);
                }
                for b in bq {
                    t = &t / &(&raise_to(b, wp) + &m);
                }
                &(&t * &raise_to(z, wp)) / &c_int(n as i64, wp)
            };
            if has_infinity(&t) {
                return None;
            }
            cache.push(t);
        }
        Some(parts(&cache[k]))
    };
    match crate::integrals::extrapolation::nsum_strict(&mut term, prec) {
        Some((re, im)) => Some(complex(re, im)),
        // mpmath's sum_method 'r+s+e': Euler-Maclaurin after the acceleration
        None => hypq1fq_euler_maclaurin(ap, bq, z, prec),
    }
}

/// `3F2(a1, a2, a3; b1, b2; z)` for `|z - 1| < 0.05` by mpmath's alternate
/// summation (Bühring's expansion at unit argument): `nsum` over
/// `t_k 2F1(a1, a2; b1 + b2 - a3 + k; z)` times
/// `gammaprod([b1, b2], [a1, a2, a3])`; `None` where it does not converge.
fn hyp3f2_near_one(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    // PORTED FROM MPMATH: mpmath/functions/hypergeometric.py:_hypq1fq (the alternate summation of 3F2)
    use crate::functions::combinatorial::factorials::gamma_product;
    let mut cache: Vec<Complex> = Vec::new();
    let mut term = |k: i64, wp: usize| -> Option<(Real, Real)> {
        let k: usize = usize::try_from(k).ok()?;
        let lift = |v: &Complex| raise_to(v, wp);
        let (a1, a2, a3, b1, b2) = (lift(&ap[0]), lift(&ap[1]), lift(&ap[2]), lift(&bq[0]), lift(&bq[1]));
        let one: Complex = c_int(1, wp);
        let u0: Complex = &(&b1 + &b2) - &a3;
        if cache.is_empty() {
            let initial: Complex = gamma_product(
                &[&b2 - &a3, &b1 - &a3, a1.clone(), a2.clone()],
                &[&b2 - &a3, &b1 - &a3, one.clone(), u0.clone()],
                wp,
            )?;
            cache.push(initial);
        }
        while cache.len() <= k {
            let n: usize = cache.len();
            let kk: Complex = c_int(n as i64, wp);
            let u: Complex = &u0 + &kk;
            let mut t: Complex = cache[n - 1].clone();
            t = &(&t * &(&(&(&b1 + &kk) - &a3) - &one)) * &(&(&(&b2 + &kk) - &a3) - &one);
            let den: Complex = &kk * &(&u - &one);
            if is_zero_value(&den) {
                return None;
            }
            t = &t / &den;
            if has_infinity(&t) {
                return None;
            }
            cache.push(t);
        }
        let u: Complex = &u0 + &c_int(k as i64, wp);
        let h: Complex = hyper_value(&[a1, a2], &[u], &lift(z), wp)?;
        Some(parts(&(&cache[k] * &h)))
    };
    let (re, im) = crate::integrals::extrapolation::nsum_strict(&mut term, prec)?;
    let lift = |v: &Complex| raise_to(v, prec + 20);
    let factor: Complex = gamma_product(
        &[lift(&bq[0]), lift(&bq[1])],
        &[lift(&ap[0]), lift(&ap[1]), lift(&ap[2])],
        prec + 20,
    )?;
    let v: Complex = &complex(re, im) * &factor;
    let (re, im) = parts(&v);
    Some(complex(
        re.with_precision(prec).value(),
        im.with_precision(prec).value(),
    ))
}

/// `(q+1)Fq(ap; bq; z)` for `|z| > 1` by the `1/z` transformation (mpmath's
/// `_hypq1fq`, functions.wolfram.com 07.31.06.0004): `q + 1` terms
/// `(-z)**(-a_k)*prod gamma(b)*gamma(a_k)... * (q+1)Fq(1/z)`, through
/// [`hypercomb`], which perturbs the parameters where two upper ones differ
/// by an integer.
fn hypq1fq_reciprocal(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    let (p, q) = (ap.len(), bq.len());
    let z: Complex = z.clone();
    let function = move |args: &[Complex]| -> Vec<HyperTerm> {
        let wp: usize = args
            .iter()
            .map(|v| parts(v).0.precision())
            .max()
            .unwrap_or(prec)
            .max(prec);
        let (a, b) = (&args[..p], &args[p..]);
        let one: Complex = c_int(1, wp);
        let zz: Complex = raise_to(&z, wp);
        let recz: Complex = &one / &zz;
        let negz: Complex = &c_int(0, wp) - &zz;
        let mut terms: Vec<HyperTerm> = Vec::new();
        for k in 0..=q {
            let ak: &Complex = &a[k];
            let mut gn: Vec<Complex> = b.to_vec();
            gn.push(ak.clone());
            gn.extend((0..=q).filter(|&j| j != k).map(|j| &a[j] - ak));
            let mut gd: Vec<Complex> = a.to_vec();
            gd.extend((0..q).map(|j| &b[j] - ak));
            let mut fn_: Vec<Complex> = vec![ak.clone()];
            fn_.extend((0..q).map(|j| &(ak - &b[j]) + &one));
            let fd: Vec<Complex> = (0..=q).filter(|&j| j != k).map(|j| &(&one - &a[j]) + ak).collect();
            terms.push(HyperTerm {
                bases: vec![negz.clone()],
                exponents: vec![&c_int(0, wp) - ak],
                gamma_numerator: gn,
                gamma_denominator: gd,
                upper: fn_,
                lower: fd,
                argument: recz.clone(),
            });
        }
        terms
    };
    let params: Vec<Complex> = ap.iter().chain(bq).cloned().collect();
    hypercomb(&function, &params, prec + 10).map(|v| raise_to(&v, prec))
}

/// `2F1(a, b; c; z)` by Gosper's recurrence (mpmath's `_hyp2f1_gosper`),
/// for the part of the unit circle no transformation reaches; the working
/// precision raised by the cancellation measured.
fn hyp2f1_gosper(a: &Complex, b: &Complex, c: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let maxprec: usize = 100 * prec;
    let mut extra: usize = 10;
    loop {
        let wp: usize = prec + extra;
        let (a, b, c, z) = (raise_to(a, wp), raise_to(b, wp), raise_to(c, wp), raise_to(z, wp));
        let n = |k: i64| c_int(k, wp);
        let half: Complex = &n(1) / &n(2);
        let (mut d, mut e, mut f) = (n(0), n(1), n(0));
        let abz: Complex = &(&a * &b) * &z;
        let ch: Complex = &c * &half;
        let c1h: Complex = &(&c + &n(1)) * &half;
        let nz: Complex = &n(1) - &z;
        let g: Complex = &z / &nz;
        let abg: Complex = &(&a * &b) * &g;
        let cba: Complex = &(&c - &b) - &a;
        let z2: Complex = &z - &n(2);
        let tol: f64 = -(wp as f64) - 10.0;
        let mut maxmag: f64 = f64::NEG_INFINITY;
        let mut k: i64 = 0;
        let f1: Complex = loop {
            let kk: Complex = n(k);
            let kch: Complex = &kk + &ch;
            let kakbz: Complex =
                &(&(&(&kk + &a) * &(&kk + &b)) * &z) / &(&(&(&n(4) * &(&kk + &n(1))) * &kch) * &(&kk + &c1h));
            let d1: Complex = &kakbz * &(&e - &(&(&(&kk + &cba) * &d) * &g));
            let e1: Complex = &kakbz * &(&(&d * &abg) + &(&(&kk + &c) * &e));
            let inner: Complex = &(&kk * &(&(&(&cba * &z) + &(&kk * &z2)) - &c)) - &abz;
            let ft: Complex = &(&d * &inner) / &(&(&n(2) * &kch) * &nz);
            let f1: Complex = &(&f + &e) - &ft;
            maxmag = maxmag.max(complex_magnitude(&f1));
            if complex_magnitude(&(&f1 - &f)) < tol {
                break f1;
            }
            (d, e, f) = (d1, e1, f1);
            k += 1;
            if k > 1_000_000 {
                return None;
            }
        };
        let cancellation: f64 = maxmag - complex_magnitude(&f1);
        if cancellation < extra as f64 {
            return Some(raise_to(&f1, prec));
        }
        extra += cancellation.ceil() as usize;
        if extra > maxprec {
            return None;
        }
    }
}

/// `2F0(a1, a2; ; x)` as the asymptotic series: summed while the terms
/// decrease, `None` when they grow again before they are negligible.
fn hyp2f0_asymptotic(a1: &Complex, a2: &Complex, x: &Complex, wp: usize, tolerance: usize) -> Option<Complex> {
    let mut term: Complex = c_int(1, wp);
    let mut total: Complex = term.clone();
    let mut previous: f64 = f64::INFINITY;
    let terminating: bool = nonpositive_integer(a1).is_some() || nonpositive_integer(a2).is_some();
    for k in 0..100_000i64 {
        let kk: Complex = c_int(k, wp);
        term = &(&(&(&term * &(a1 + &kk)) * &(a2 + &kk)) * x) / &c_int(k + 1, wp);
        let t: f64 = log2_size(&term);
        if t == f64::NEG_INFINITY {
            return Some(total);
        }
        let s: f64 = log2_size(&total);
        if !terminating && t > previous && (k as f64) > modulus(a1) + modulus(a2) + 2.0 {
            return None;
        }
        total = &total + &term;
        if t < s - tolerance as f64 {
            return Some(total);
        }
        previous = t;
    }
    None
}

/// `1F1(a; b; z)` for `|z| >= 64` by the two asymptotic series of
/// mpmath's `_hyp1f1` (DLMF 13.7.2):
/// `e^{i pi a} z^{-a} G(b)/G(b-a) 2F0(a, 1+a-b; -1/z) + e^z z^{a-b} G(b)/G(a)
/// 2F0(b-a, 1-a; 1/z)`, `e^{-i pi a}` below the real axis.
fn hyp1f1_asymptotic(a: &Complex, b: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::gamma;
    let magz: usize = modulus(z).log2().ceil() as usize;
    let wp: usize = prec + 60 + magz;
    let tolerance: usize = prec + magz + 10;
    let (a, b, z) = (raise_to(a, wp), raise_to(b, wp), raise_to(z, wp));
    let one: Complex = c_int(1, wp);
    let pi: Real = Real::pi(wp);
    let below: bool = parts(&z).1 < Real::ZERO;
    let i_pi: Complex = complex(real_int(&Int::ZERO, wp), if below { -pi.clone() } else { pi.clone() });
    let power = |w: &Complex, c: &Complex| -> Complex { (c * &w.ln()).exp() };
    let rz: Complex = &one / &z;
    let gamma_b: Complex = gamma(&b, wp)?;
    let b_minus_a: Complex = &b - &a;
    let first: Complex = if nonpositive_integer(&b_minus_a).is_some() {
        c_int(0, wp)
    } else {
        let e: Complex = (&i_pi * &a).exp();
        let neg_a: Complex = &c_int(0, wp) - &a;
        let series: Complex = hyp2f0_asymptotic(&a, &(&(&one + &a) - &b), &(&c_int(0, wp) - &rz), wp, tolerance)?;
        &(&(&e * &power(&z, &neg_a)) * &(&gamma_b / &gamma(&b_minus_a, wp)?)) * &series
    };
    let series: Complex = hyp2f0_asymptotic(&b_minus_a, &(&one - &a), &rz, wp, tolerance)?;
    let second: Complex = &(&(&z.exp() * &power(&z, &(&a - &b))) * &(&gamma_b / &gamma(&a, wp)?)) * &series;
    let total: Complex = &first + &second;
    let real: bool = [&a, &b, &z].iter().all(|v| parts(v).1 == Real::ZERO);
    let (re, im) = parts(&total);
    let im: Real = if real {
        real_int(&Int::ZERO, prec)
    } else {
        im.with_precision(prec).value()
    };
    Some(complex(re.with_precision(prec).value(), im))
}

/// The degree up to which a terminating series is summed exactly
/// (`_EXACT_DEGREE`).
const EXACT_DEGREE: i64 = 1000;

/// The polynomial `hyper(ap, bq, z)` with rational parameters, an upper one
/// `-m` (the least such `m`, up to a bound), and a rational argument; `None`
/// for others, and when a lower parameter is an integer from `-m + 1` to 0,
/// where a term is `1/0` (for one below, every term up to `z**m` is defined).
///
/// The sum in floating point has no value where the terms cancel: `hyper((-3,
/// -3/2), (-1/2,), -1)` is exactly 0 (`_exact_terminating_value`).
fn exact_terminating_value(ap: &[Basic], bq: &[Basic], z: &Basic) -> Option<Rat> {
    let upper: Vec<Rat> = ap.iter().map(|a| a.as_rational().cloned()).collect::<Option<_>>()?;
    let lower: Vec<Rat> = bq.iter().map(|b| b.as_rational().cloned()).collect::<Option<_>>()?;
    let x: Rat = z.as_rational()?.clone();
    let integer = |q: &Rat| -> Option<Int> {
        if crate::numbers::denom(q) == Int::ONE {
            Some(crate::numbers::numer(q))
        } else {
            None
        }
    };
    let least: Int = upper.iter().filter_map(integer).filter(|a| *a <= Int::ZERO).max()?;
    let degree: i64 = i64::try_from(&-least).ok().filter(|m| *m <= EXACT_DEGREE)?;
    if lower
        .iter()
        .filter_map(integer)
        .any(|b| b > Int::from(-degree) && b <= Int::ZERO)
    {
        return None;
    }
    let (mut numerator, mut denominator): (Int, Int) = (Int::ONE, Int::ONE);
    for k in (0..degree).rev() {
        // 1 + t_0*(1 + t_1*(1 + ...)), t_k the quotient of the terms k + 1 and k
        let k_: Int = Int::from(k);
        let mut p: Int = crate::numbers::numer(&x);
        let mut q: Int = crate::numbers::denom(&x) * Int::from(k + 1);
        for a in &upper {
            let d: Int = crate::numbers::denom(a);
            p *= crate::numbers::numer(a) + &k_ * &d;
            q *= d;
        }
        for b in &lower {
            let d: Int = crate::numbers::denom(b);
            q *= crate::numbers::numer(b) + &k_ * &d;
            p *= d;
        }
        let below: Int = &denominator * &q;
        numerator = &below + p * &numerator;
        denominator = below;
    }
    Some(crate::numbers::rat_from_parts(numerator, denominator))
}

/// The sum of the series `hyper(ap, bq, 1)` for `p = q + 1`, rational
/// parameters (none a nonpositive integer) and a positive excess `sum(bq) -
/// sum(ap)`, with `prec` bits: a sum of quotients of gamma functions,
/// `C*prod(gamma(n + a))/(prod(gamma(n + b))*n!)`, whose first terms are added
/// and whose tail is the asymptotic expansion of the terms in powers of `1/n`
/// summed with Hurwitz zeta functions
/// ([`crate::concrete::evalf::gamma_quotient_sum`]); `None` for other functions
/// or when that sum fails.
///
/// mpmath sums the series at 1 by extrapolation, which takes minutes at 50
/// digits when the excess is small: 164 s for Watson's `hyper((1/2, 3/4, 2/5),
/// (9/8, 4/5), 1)` of the excess `11/40`, 0.3 s this way (noon round, task SF)
/// (`_series_at_one`).
fn series_at_one(ap: &[Basic], bq: &[Basic], prec: usize) -> Option<Complex> {
    use crate::core::evalf::numeric_value;
    use crate::functions::special::gamma_functions::gamma;
    if ap.len() != bq.len() + 1 || ap.iter().chain(bq).any(nonpositive_integer_node) {
        return None;
    }
    if !ap.iter().chain(bq).all(|c| c.as_rational().is_some()) {
        let values = |list: &[Basic]| -> Option<Vec<Complex>> {
            list.iter().map(|c| numeric_value(c, prec + 64)).collect()
        };
        return numeric_series_at_one(&values(ap)?, &values(bq)?, prec);
    }
    if !is_true(&sub(&add(bq).ok()?, &add(ap).ok()?).ok()?, Predicate::positive) {
        return None;
    }
    let n: Basic =
        crate::core::symbol::Dummy::new("n", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    let term = || -> PolyResult<Basic> {
        let gammas = |list: &[Basic], shift: &Basic| -> PolyResult<Vec<Basic>> {
            list.iter().map(|c| gamma(&add(&[shift.clone(), c.clone()])?)).collect()
        };
        let zero: Basic = Basic::zero();
        let constant: Basic = div(&mul(&gammas(bq, &zero)?)?, &mul(&gammas(ap, &zero)?)?)?;
        let mut above: Vec<Basic> = vec![constant];
        above.extend(gammas(ap, &n)?);
        let mut below: Vec<Basic> = vec![gamma(&add(&[n.clone(), Basic::one()])?)?];
        below.extend(gammas(bq, &n)?);
        div(&mul(&above)?, &mul(&below)?)
    };
    let value: Complex = crate::concrete::evalf::gamma_quotient_sum(&term().ok()?, &n, 0, prec)?;
    Some(raise_to(&value, prec))
}

/// [`series_at_one`] for numerical parameters (complex ones): the terms `t_n`
/// before `N` added, and after it `t_n = C*n**(-s - 1)*exp(sum(c_k/n**k))` by
/// Stirling's series of the logarithms of the gamma functions (DLMF 5.11.8,
/// `log(gamma(n + h)) = (n + h - 1/2)*log(n) - n + log(2*pi)/2 + sum((-1)**(k +
/// 1)*B_(k + 1)(h)/(k*(k + 1)*n**k))`), `s` the excess and `C =
/// prod(gamma(b))/prod(gamma(a))`, the powers of `1/n` summed with Hurwitz zeta
/// functions: `sum(d_k*zeta(s + 1 + k, N))`. The series is asymptotic; `N` is
/// taken so that its terms fall below the precision before they grow (`None`
/// when they do not, or when a parameter is a nonpositive integer or the excess
/// has no positive real part).
///
/// mpmath took 235 s at 50 digits for `hyper((1/2 + I, 2/3, 3/4), (1, 17/12),
/// 1)` (noon round, task SF) (`_numeric_series_at_one`).
fn numeric_series_at_one(ap: &[Complex], bq: &[Complex], prec: usize) -> Option<Complex> {
    let order: usize = prec / 3 + 24;
    let largest: f64 = ap.iter().chain(bq).map(modulus).fold(1.0, f64::max);
    if largest >= 1000.0 {
        // (as many terms added one by one: the extrapolation)
        return None;
    }
    let reach: usize = largest as usize + 1;
    // (the Bernoulli polynomials B_(k + 1)(h) grow like h**(k + 1) and cancel in the coefficients: bits for them)
    let reach_bits: usize = (usize::BITS - reach.leading_zeros()) as usize;
    let wp: usize = prec + 60 + order * (reach_bits + 1);
    let lift = |list: &[Complex]| -> Vec<Complex> { list.iter().map(|c| raise_to(c, wp)).collect() };
    let (ap, bq): (Vec<Complex>, Vec<Complex>) = (lift(ap), lift(bq));
    let mut excess: Complex = c_int(0, wp);
    for b in &bq {
        excess = &excess + b;
    }
    for a in &ap {
        excess = &excess - a;
    }
    if parts(&excess).0 <= Real::ZERO || ap.iter().chain(&bq).any(|c| nonpositive_integer(c).is_some()) {
        return None;
    }
    let mut first: i64 = i64::try_from(reach + order + 8).ok()?;
    // sum(B_m(a)) - sum(B_m(b)) - B_m(1) over m!, as the convolution of B_j/j! with the sums of the powers
    // a**i/i!, b**i/i! and 1/i!
    let mut factorial: Int = Int::ONE;
    let mut bernoulli_terms: Vec<Real> = Vec::with_capacity(order + 2);
    let mut power_sums: Vec<Complex> = Vec::with_capacity(order + 2);
    let mut powers: Vec<(Complex, bool)> = ap
        .iter()
        .map(|_| (c_int(1, wp), true))
        .chain(bq.iter().map(|_| (c_int(1, wp), false)))
        .collect();
    for m in 0..=order + 1 {
        crate::timeout::check().ok()?;
        if m > 0 {
            factorial *= Int::from(m);
        }
        let bernoulli: Rat = super::gamma_numeric::bernoulli(m);
        bernoulli_terms.push(real_rat(&(bernoulli / Rat::from(factorial.clone())), wp));
        let mut total: Complex = c_int(-1, wp);
        for (power, above) in &powers {
            total = if *above { &total + power } else { &total - power };
        }
        power_sums.push(&total / &complex_real(real_int(&factorial, wp), wp));
        for ((power, _), base) in powers.iter_mut().zip(ap.iter().chain(&bq)) {
            *power = &*power * base;
        }
    }
    let mut logarithm: Vec<Complex> = vec![c_int(0, wp); order + 1];
    let mut weight: Int = Int::ONE; // (k - 1)! = (k + 1)!/(k*(k + 1))
    for (k, entry) in logarithm.iter_mut().enumerate().skip(1) {
        if k > 1 {
            weight *= Int::from(k - 1);
        }
        let mut total: Complex = c_int(0, wp);
        for (b, p) in bernoulli_terms.iter().zip(power_sums[..=k + 1].iter().rev()) {
            if *b != Real::ZERO {
                total = &total + &(p * &complex_real(b.clone(), wp));
            }
        }
        let signed: Int = if k % 2 == 1 { weight.clone() } else { -weight.clone() };
        *entry = &total * &complex_real(real_int(&signed, wp), wp);
    }
    let mut coefficients: Vec<Complex> = vec![c_int(1, wp)];
    for k in 1..=order {
        crate::timeout::check().ok()?;
        let mut total: Complex = c_int(0, wp);
        for m in 1..=k {
            let scaled: Complex = &logarithm[m] * &c_int(m as i64, wp);
            total = &total + &(&scaled * &coefficients[k - m]);
        }
        coefficients.push(&total / &c_int(k as i64, wp));
    }
    // (the sum itself does not cancel as the coefficients do: the zeta functions at fewer bits)
    let bits: usize = prec + 60;
    for _ in 0..3 {
        // (the terms of the expansion grow like k!/(2*pi*N)**k times exp(2*pi*|im(a)|): N doubled when they grow
        // before they are small)
        let mut tail: Complex = c_int(0, wp);
        let mut smallest: Option<f64> = None;
        for (k, coefficient) in coefficients.iter().enumerate() {
            crate::timeout::check().ok()?;
            let s: Complex = &excess + &c_int(1 + k as i64, wp);
            let zeta: Complex = super::gamma_numeric::hurwitz_zeta(&s, &c_int(first, wp), bits)?;
            let piece: Complex = coefficient * &zeta;
            let size: f64 = if is_zero_value(&piece) {
                f64::NEG_INFINITY
            } else {
                log2_size(&piece)
            };
            if smallest.is_some_and(|smallest| size > smallest + 2.0) {
                // (as in the Python: a coefficient which vanishes, to the rounding, in the middle of the expansion
                // ends it here too, and its value passes the test below)
                break;
            }
            tail = &tail + &piece;
            smallest = Some(smallest.map_or(size, |smallest| smallest.min(size)));
        }
        if smallest.is_some_and(|smallest| smallest <= log2_size(&tail) - (prec + 8) as f64) {
            let constant: Complex = crate::functions::combinatorial::factorials::gamma_product(&bq, &ap, bits)?;
            let (mut head, mut term): (Complex, Complex) = (c_int(0, wp), c_int(1, wp));
            for n in 0..first {
                head = &head + &term;
                let at: Complex = c_int(n, wp);
                let (mut above, mut below): (Complex, Complex) = (c_int(1, wp), c_int(n + 1, wp));
                for a in &ap {
                    above = &above * &(a + &at);
                }
                for b in &bq {
                    below = &below * &(b + &at);
                }
                term = &term * &(&above / &below);
            }
            return Some(raise_to(&(&head + &(&constant * &tail)), prec));
        }
        first *= 2;
    }
    None
}

/// The value of a `Hyper` node; where the series fail (on the circle `|z| =
/// 1`), that of the Mellin-Barnes integral of the function
/// ([`super::meijerg_numeric`]), for `p <= q + 1`. The integral comes first for
/// `p = q + 1 >= 3` near `z = 1` (not at 1), where mpmath's sums take tens of
/// seconds or do not converge (`hyper([1/2, 1/2, 1/2], [1, 1],
/// exp(I*pi/100))`: 45 s, then `NoConvergence`).
///
/// A value far below the first term of the series, 1, is a sum which has
/// cancelled: of the parameters and the argument rounded to the working
/// precision, so that the value, right for them, was the rounding noise around
/// an exact zero (`hyper([4/3], [1/3], -1/3)`, which is 0, was 3.3e-23;
/// sympy/sympy#32168 EC20). It is evaluated again with the parameters and the
/// argument at twice the precision until two values agree; a value which keeps
/// shrinking with the precision down to `2**-1000` is 0, a sum which a
/// precision of its own does not settle either is summed once more as mpmath's
/// `zeroprec` does ([`value_or_zero`]).
pub fn hyper_node_value(e: &Basic, prec: usize) -> Option<Complex> {
    let value: Complex = node_value_at(e, prec, true)?;
    let size: f64 = log2_size(&value);
    if is_zero_value(&value) || size >= -((prec / 2) as f64) {
        return Some(value);
    }
    let agree = |a: &Complex, b: &Complex| -> bool {
        let difference: Complex = &raise_to(a, 2 * prec + 40) - &raise_to(b, 2 * prec + 40);
        log2_size(&difference) <= log2_size(b) - prec as f64
    };
    let (mut work, mut previous): (usize, Complex) = (prec, value);
    while work < ZERO_BITS.max(8 * prec) {
        work *= 2;
        // (not by the Mellin-Barnes integral, a minute at a few hundred bits: a small value which the sums do not
        // confirm has no value)
        let again: Complex = node_value_at(e, work, false)?;
        if is_zero_value(&again) || log2_size(&again) <= log2_size(&previous) - (work / 4) as f64 {
            // (shrinking with the precision)
            previous = again;
            continue;
        }
        if agree(&previous, &again) {
            return Some(raise_to(&again, prec));
        }
        previous = again;
    }
    // a value which never settled: zero when it kept shrinking, else none
    (is_zero_value(&previous) || log2_size(&previous) <= -(ZERO_BITS as f64)).then(|| c_int(0, prec))
}

/// The size, in bits below the first term 1, under which a value of the series
/// which keeps shrinking as the precision grows is zero (`_ZERO_BITS`).
const ZERO_BITS: usize = 1000;

/// The defining series where it has no value to `prec` bits because it cancels
/// to the last digit: zero below `2**(-max(ZERO_BITS, 8*prec))` times its
/// terms, `hyper([-1/2, 3/2], [1/2], 1/2)` and `hyper([3/2], [1/2], -1/2)`
/// (mpmath's option `zeroprec`); `None` where the series does not converge fast.
fn value_or_zero(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    let size: f64 = modulus(z);
    if bq.iter().any(|b| nonpositive_integer(b).is_some())
        || !((ap.len() <= bq.len() && size <= 1.0e3) || (ap.len() == bq.len() + 1 && size <= 0.8))
    {
        return None;
    }
    let zero_bits: usize = ZERO_BITS.max(8 * prec);
    let wp: usize = prec + 40 + zero_bits + (2.0 * size) as usize;
    let lift = |v: &Complex| raise_to(v, wp);
    let (a, b): (Vec<Complex>, Vec<Complex>) = (ap.iter().map(lift).collect(), bq.iter().map(lift).collect());
    let (total, largest) = series(&a, &b, &lift(z), None, wp, 200_000)?;
    if log2_size(&total) <= largest - zero_bits as f64 {
        return Some(c_int(0, prec));
    }
    Some(raise_to(&total, prec))
}

/// The value of [`hyper_node_value`] with the parameters and the argument at
/// `prec` bits (by the sums only when `integral` is false) (`_value_at`).
fn node_value_at(e: &Basic, prec: usize, integral: bool) -> Option<Complex> {
    use crate::core::evalf::numeric_value;
    if let Some(exact) = exact_terminating_value(hyper_ap(e), hyper_bq(e), &e.args()[2]) {
        return Some(complex_real(real_rat(&exact, prec), prec));
    }
    let wp: usize = prec + 40;
    let ap: Vec<Complex> = hyper_ap(e)
        .iter()
        .map(|a| numeric_value(a, wp))
        .collect::<Option<_>>()?;
    let bq: Vec<Complex> = hyper_bq(e)
        .iter()
        .map(|b| numeric_value(b, wp))
        .collect::<Option<_>>()?;
    let z: Complex = numeric_value(&e.args()[2], wp)?;
    if e.args()[2] == Basic::one() {
        // (the series at 1 as a sum of quotients of gamma functions, faster than mpmath's extrapolation)
        if let Some(summed) = series_at_one(hyper_ap(e), hyper_bq(e), prec) {
            return Some(summed);
        }
    }
    let mut integral: bool = integral && bq.iter().all(|b| nonpositive_integer(b).is_none());
    let one: Complex = c_int(1, wp);
    let distance: f64 = modulus(&(&z - &one));
    if integral && ap.len() == bq.len() + 1 && ap.len() >= 3 && z != one && distance < 0.25 {
        integral = false;
        if let Some(value) = super::meijerg_numeric::hyper_by_mellin_barnes(&ap, &bq, &z, prec) {
            return Some(value);
        }
    }
    if let Some(value) = hyper_value(&ap, &bq, &z, prec).or_else(|| value_or_zero(&ap, &bq, &z, prec)) {
        return Some(value);
    }
    if !integral {
        // (a lower parameter 0, -1, ...: not defined, or a polynomial; or tried)
        return None;
    }
    super::meijerg_numeric::hyper_by_mellin_barnes(&ap, &bq, &z, prec)
}

// ---------------------------------------------------------------------
// meijerg values
// ---------------------------------------------------------------------

/// One term of a combination of hypergeometric functions,
/// `prod w_i**c_i * prod gamma(alpha_j) / prod gamma(beta_k) * pFq(upper; lower; argument)`
/// (the terms of mpmath's `hypercomb`).
pub(crate) struct HyperTerm {
    pub(crate) bases: Vec<Complex>,
    pub(crate) exponents: Vec<Complex>,
    pub(crate) gamma_numerator: Vec<Complex>,
    pub(crate) gamma_denominator: Vec<Complex>,
    pub(crate) upper: Vec<Complex>,
    pub(crate) lower: Vec<Complex>,
    pub(crate) argument: Complex,
}

/// `floor(log2|x|) + 1`, `-inf` at zero (mpmath's `mag`).
fn magnitude(x: &Real) -> f64 {
    if *x == Real::ZERO {
        return f64::NEG_INFINITY;
    }
    x.to_f64().value().abs().log2().floor() + 1.0
}

/// The magnitude of a complex number, the larger of its parts'.
fn complex_magnitude(z: &Complex) -> f64 {
    let (re, im) = parts(z);
    magnitude(&re).max(magnitude(&im))
}

pub(crate) fn is_zero_value(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re == Real::ZERO && im == Real::ZERO
}

/// The nearest integer to `x` (halves away from zero) and the magnitude of
/// the distance to it, `-inf` for an integer (mpmath's `nint_distance`).
pub(crate) fn nint_distance(x: &Complex) -> (i64, f64) {
    let (re, im) = parts(x);
    let imaginary: f64 = if im == Real::ZERO {
        f64::NEG_INFINITY
    } else {
        magnitude(&im)
    };
    let half: Real = real_rat(&crate::numbers::rat(1, 2), re.precision().max(64));
    let negative: bool = re < Real::ZERO;
    let size: Real = if negative { -re.clone() } else { re.clone() };
    let nearest: Real = (size + half).floor();
    let nearest: Real = if negative { -nearest } else { nearest };
    let distance: Real = re - nearest.clone();
    let n: i64 = nearest.to_f64().value() as i64;
    (n, magnitude(&distance).max(imaginary))
}

/// `(perturb, recompute, extra precision, discarded terms)`: the poles of
/// the gamma factors and of the lower parameters (a term with more poles in
/// its reciprocal gammas than elsewhere is zero), a zero base to a power of
/// nonpositive real part (mpmath's `_check_need_perturb`). A parameter
/// within `2^-(prec - 8)` of a pole counts as on it: the parameters are
/// rounded rational numbers here (mpmath keeps them exact), so that a pole
/// (`c - a - b = 0` in 2F1) is off by a rounding error, which as a
/// near-pole would decide the value (2F1(1, 7/9; 16/9; 0.84) came out
/// wrong from the 4th digit), while the limit differs from the value there
/// by less than the precision asked for.
fn check_need_perturb(terms: &[HyperTerm], prec: usize) -> (bool, bool, usize, Vec<usize>) {
    let rounding: f64 = -(prec as f64 - 8.0);
    let (mut perturb, mut recompute) = (false, false);
    let mut extra: usize = 0;
    let mut discard: Vec<usize> = Vec::new();
    for (index, term) in terms.iter().enumerate() {
        let mut singular_weight: bool = false;
        for (w, c) in term.bases.iter().zip(&term.exponents) {
            if is_zero_value(w) && parts(c).0 <= Real::ZERO && !is_zero_value(c) {
                perturb = true;
                recompute = true;
                singular_weight = true;
            }
        }
        let mut poles: [usize; 3] = [0, 0, 0];
        for (kind, data) in [&term.gamma_numerator, &term.gamma_denominator, &term.lower]
            .iter()
            .enumerate()
        {
            for x in data.iter() {
                let (n, d) = nint_distance(x);
                if n > 0 {
                    continue;
                }
                if d == f64::NEG_INFINITY || d < rounding {
                    // a pole of a lower parameter is harmless when an upper
                    // one terminates the series before it
                    let polynomial: bool = kind == 2
                        && term
                            .upper
                            .iter()
                            .any(|u| nonpositive_integer(u).is_some_and(|v| v >= n));
                    if !polynomial {
                        poles[kind] += 1;
                    }
                } else if d < -4.0 {
                    extra += (-d) as usize;
                    recompute = true;
                }
            }
        }
        if poles[1] > poles[0] + poles[2] && !singular_weight {
            discard.push(index);
        } else if poles.iter().sum::<usize>() > 0 {
            perturb = true;
            recompute = true;
        }
    }
    (perturb, recompute, extra, discard)
}

/// `w**c` on the principal branch, `0**c = 0` for a positive real part;
/// `None` for zero to a power of nonpositive real part (mpmath raises).
pub(crate) fn complex_power(w: &Complex, c: &Complex, wp: usize) -> Option<Complex> {
    if has_infinity(w) || has_infinity(c) {
        // an overflow saturated to an infinity, on which dashu panics
        return None;
    }
    if is_zero_value(c) {
        return Some(c_int(1, wp));
    }
    if is_zero_value(w) {
        return if parts(c).0 > Real::ZERO {
            Some(c_int(0, wp))
        } else {
            None
        };
    }
    Some((c * &w.ln()).exp())
}

thread_local! {
    /// The `maxterms` of mpmath's `force_series=True` while an asymptotic
    /// branch runs its `hypercomb`: the series of the terms summed as they
    /// are (divergent ones until their terms are below the precision),
    /// without the transformations of `hyper_value`.
    static FORCED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// `f` with the series of `hypercomb`'s terms forced (`force_series=True,
/// maxterms=maxterms`).
fn with_forced_series<T>(maxterms: usize, f: impl FnOnce() -> T) -> T {
    /// Restores the previous setting on drop, a panic unwinding through
    /// `f` included (else the later values of the thread stay forced).
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|c| c.set(self.0));
        }
    }
    let _restore: Restore = Restore(FORCED.with(|c| c.replace(Some(maxterms))));
    f()
}

/// The defining series summed as it is, the convergent and the asymptotic
/// ones alike, until a term is below the working precision; `None` after
/// `maxterms` terms (mpmath's `NoConvergence`).
pub(crate) fn forced_series(
    ap: &[Complex],
    bq: &[Complex],
    z: &Complex,
    wp: usize,
    maxterms: usize,
) -> Option<Complex> {
    let mut term: Complex = c_int(1, wp);
    let mut total: Complex = term.clone();
    for k in 0..maxterms as i64 {
        let kk: Complex = c_int(k, wp);
        let mut num: Complex = z.clone();
        for a in ap {
            num = &num * &(a + &kk);
        }
        let mut den: Complex = c_int(k + 1, wp);
        for b in bq {
            den = &den * &(b + &kk);
        }
        if is_zero_value(&den) {
            return None;
        }
        term = &(&term * &num) / &den;
        total = &total + &term;
        let t: f64 = modulus(&term);
        if !t.is_finite() {
            return None;
        }
        if log2_size(&term) <= log2_size(&total) - wp as f64 {
            return Some(total);
        }
    }
    None
}

/// The value of the hypergeometric function of a term as mpmath's `hyper`: a
/// parameter which is above and below cancels, and a polynomial which ends
/// before the pole of a lower parameter has its value (the bug: `2F1(-1, 0;
/// -1; 1/z)` of `meijerg(((-1, 1), ()), ((), (-1, 0)), z)`, which is 1 for `|z|
/// > 1`, had none, and the G-function neither).
fn combined_hyper_value(ap: &[Complex], bq: &[Complex], z: &Complex, wp: usize) -> Option<Complex> {
    if bq.iter().all(|b| nonpositive_integer(b).is_none()) {
        return hyper_value(ap, bq, z, wp);
    }
    let mut upper: Vec<Complex> = ap.to_vec();
    let mut lower: Vec<Complex> = Vec::new();
    for b in bq {
        match upper.iter().position(|a| a == b) {
            Some(i) => {
                upper.remove(i);
            }
            None => lower.push(b.clone()),
        }
    }
    let Some(pole) = lower.iter().filter_map(nonpositive_integer).max() else {
        return hyper_value(&upper, &lower, z, wp);
    };
    let last: i64 = upper.iter().filter_map(nonpositive_integer).max()?;
    if last <= pole {
        return None;
    }
    defining_series_value(&upper, &lower, z, Some(1 - last), wp, 200_000)
}

/// The value of one term at the working precision; `None` where a
/// factor has no value.
fn term_value(term: &HyperTerm, wp: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::gamma;
    let forced: Option<usize> = FORCED.with(|c| c.get());
    let mut v: Complex = match forced {
        Some(maxterms) => forced_series(&term.upper, &term.lower, &term.argument, wp, maxterms)?,
        None => combined_hyper_value(&term.upper, &term.lower, &term.argument, wp)?,
    };
    for a in &term.gamma_numerator {
        v = &v * &gamma(a, wp)?;
    }
    for b in &term.gamma_denominator {
        match gamma(b, wp) {
            Some(g) => v = &v / &g,
            None => return Some(c_int(0, wp)), // 1/gamma at a pole
        }
    }
    for (w, c) in term.bases.iter().zip(&term.exponents) {
        v = &v * &complex_power(w, c, wp)?;
    }
    Some(v)
}

/// A sum of hypergeometric terms given by `function` of the parameters,
/// to `prec` bits: the working precision raised until the cancellation
/// between the terms is paid for, and the parameters perturbed by tiny
/// independent amounts where gamma factors or lower parameters hit poles
/// (the limit then taken by comparing two perturbations). The method of
/// mpmath's `hypercomb` (F. Johansson, BSD license), whose control flow
/// this follows so that the values agree; `None` beyond its maximum
/// precision, or where a hypergeometric term has no value here.
pub(crate) fn hypercomb(
    function: &dyn Fn(&[Complex]) -> Vec<HyperTerm>,
    params: &[Complex],
    prec: usize,
) -> Option<Complex> {
    hypercomb_with(function, params, prec, None)
}

/// [`hypercomb`], or 0 when the terms cancel to the last digit: the value
/// bounded between 0 and `2**-max(1000, 8*prec)` (`value_or_zero` of
/// `sympy_extras/functions/_numeric_zeros.py`, mpmath's option `zeroprec`).
pub(crate) fn hypercomb_or_zero(
    function: &dyn Fn(&[Complex]) -> Vec<HyperTerm>,
    params: &[Complex],
    prec: usize,
) -> Option<Complex> {
    hypercomb_with(function, params, prec, None)
        .or_else(|| hypercomb_with(function, params, prec, Some((8 * prec).max(1000))))
}

/// Whether the hypergeometric series of a term, inside its disc, is smaller
/// than `2**(-zero_bits)` (mpmath's option `zeroprec` of `hypsum`).
fn vanishing_series(term: &HyperTerm, prec: usize, zero_bits: usize) -> bool {
    if term.upper.len() > term.lower.len() + 1 || modulus(&term.argument) > 0.8 {
        return false;
    }
    let wp: usize = prec + 40 + zero_bits;
    let lift = |v: &Complex| raise_to(v, wp);
    let (a, b): (Vec<Complex>, Vec<Complex>) = (
        term.upper.iter().map(lift).collect(),
        term.lower.iter().map(lift).collect(),
    );
    series(&a, &b, &lift(&term.argument), None, wp, 200_000)
        .is_some_and(|(total, _)| log2_size(&total) < -(zero_bits as f64))
}

fn hypercomb_with(
    function: &dyn Fn(&[Complex]) -> Vec<HyperTerm>,
    params: &[Complex],
    prec: usize,
    zeroprec: Option<usize>,
) -> Option<Complex> {
    let orig: usize = prec;
    let maxprec: usize = (1000.0 * (orig as f64).powf(0.25) + 4.0 * orig as f64) as usize;
    let mut wp: usize = orig;
    let mut hextra: usize = 0;
    let mut reference: Option<Complex> = None;
    loop {
        wp += 10;
        if wp > maxprec {
            return None;
        }
        let orig2: usize = wp;
        let mut values: Vec<Complex> = params.iter().map(|p| raise_to(p, wp)).collect();
        let mut terms: Vec<HyperTerm> = function(&values);
        let (perturb, recompute, extra, discard) = check_need_perturb(&terms, orig);
        wp += extra;
        if perturb {
            let hmag: usize = orig + 10 + hextra;
            wp = orig2 + 10 + hmag + 10;
            let mut h: Complex = &c_int(1, wp) / &complex_real(real_int(&(Int::ONE << hmag), wp), wp);
            for (k, v) in values.iter_mut().enumerate() {
                *v = &raise_to(v, wp) + &h;
                // independent perturbations, so that two do not cancel
                h = &h + &(&h / &c_int(k as i64 + 1, wp));
            }
        }
        if recompute {
            terms = function(&values);
        }
        let terms: Vec<HyperTerm> = terms
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !discard.contains(i))
            .map(|(_, t)| t)
            .collect();
        if terms.is_empty() {
            return Some(c_int(0, prec));
        }
        let mut evaluated: Vec<Complex> = Vec::new();
        for term in &terms {
            evaluated.push(match term_value(term, wp) {
                Some(value) => value,
                None if zeroprec.is_some_and(|zero_bits| vanishing_series(term, wp, zero_bits)) => c_int(0, wp),
                None => return None,
            });
        }
        if evaluated.len() == 1 && !perturb {
            return Some(raise_to(&evaluated[0], prec));
        }
        let mut total: Complex = c_int(0, wp);
        for v in &evaluated {
            total = &total + v;
        }
        let largest: f64 = evaluated
            .iter()
            .map(complex_magnitude)
            .fold(f64::NEG_INFINITY, f64::max);
        let cancellation: f64 = largest - complex_magnitude(&total);
        let zero_ok: bool = zeroprec.is_some_and(|z| largest - (wp as f64) < -(z as f64));
        let precision_ok: bool = cancellation < (wp - orig) as f64;
        if (precision_ok && !perturb) || cancellation.is_nan() {
            return Some(raise_to(&total, prec));
        } else if precision_ok {
            match &reference {
                None => {
                    hextra += 20;
                    reference = Some(total);
                    continue;
                }
                Some(r) => {
                    if complex_magnitude(&(&total - r)) <= complex_magnitude(&total) - orig as f64 {
                        return Some(raise_to(&total, prec));
                    }
                    if zero_ok {
                        return Some(c_int(0, prec));
                    }
                    hextra *= 2;
                    reference = Some(total);
                }
            }
        } else {
            let increment: f64 = cancellation.max((orig / 2) as f64).min(extra.max(orig) as f64);
            wp += increment as usize;
        }
    }
}

/// `G^{m,n}_{p,q}(an, aother; bm, bother | z)` to `prec` bits by Slater's
/// theorem: the sum of `m` hypergeometric `pF(q-1)` of `z` when `p < q`
/// (or `p = q`, `|z| <= 1`), of `n` `qF(p-1)` of `1/z`
/// otherwise, through [`hypercomb`] (mpmath's `meijerg` with `r = 1`).
pub fn meijerg_value(
    an: &[Complex],
    aother: &[Complex],
    bm: &[Complex],
    bother: &[Complex],
    z: &Complex,
    prec: usize,
) -> Option<Complex> {
    meijerg_power_value(an, aother, bm, bother, z, 1, prec)
}

/// `G(an, aother; bm, bother | z**power)`, the powers taken on the Riemann
/// surface of the logarithm from the principal argument of `z` (mpmath's
/// `meijerg` with `r = 1/power`).
fn meijerg_power_value(
    an: &[Complex],
    aother: &[Complex],
    bm: &[Complex],
    bother: &[Complex],
    z: &Complex,
    power: i64,
    prec: usize,
) -> Option<Complex> {
    let (n, m) = (an.len(), bm.len());
    let p: usize = n + aother.len();
    let q: usize = m + bother.len();
    let first_series: bool = match p.cmp(&q) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        // (with p = q and |z| > 1 the sum of the residues at the poles of Gamma(1 - a_j + s), j <= n: the loop around
        // them is the only contour of the definition which converges there (DLMF 16.17), and the vertical line, where
        // it converges, gives the same. Not mpmath's default, which takes it for m + n = p only and otherwise
        // continues the series at 0 on its principal branch: meijerg([], [-4/3, -1/3], [1/2], [2/3], 5/2), which is 0
        // (n = 0: no such poles), was 0.00236, and the values at |arg z| >= delta*pi had no winding (log(1 + z) at
        // 2*exp_polar(2*I*pi) was log(3)), sympy/sympy#32178 HG6)
        std::cmp::Ordering::Equal => modulus(z) <= 1.0,
    };
    let z: Complex = z.clone();
    let function = |args: &[Complex]| -> Vec<HyperTerm> {
        let wp: usize = args
            .iter()
            .map(|v| parts(v).0.precision())
            .max()
            .unwrap_or(prec)
            .max(prec);
        let (a, b) = (&args[..p], &args[p..]);
        let one: Complex = c_int(1, wp);
        let zz: Complex = raise_to(&z, wp);
        let whole_power: Complex = (1..power).fold(zz.clone(), |v, _| &v * &zz);
        let exponent = |e: &Complex| -> Complex {
            if power == 1 {
                e.clone()
            } else {
                e * &c_int(power, wp)
            }
        };
        let mut terms: Vec<HyperTerm> = Vec::new();
        if first_series {
            let sign: Complex = c_int(
                if (p as i64 - m as i64 - n as i64).rem_euclid(2) == 0 {
                    1
                } else {
                    -1
                },
                wp,
            );
            for k in 0..m {
                let mut gn: Vec<Complex> = (0..m).filter(|&j| j != k).map(|j| &b[j] - &b[k]).collect();
                gn.extend((0..n).map(|j| &(&one - &a[j]) + &b[k]));
                let mut gd: Vec<Complex> = (n..p).map(|j| &a[j] - &b[k]).collect();
                gd.extend((m..q).map(|j| &(&one - &b[j]) + &b[k]));
                terms.push(HyperTerm {
                    bases: vec![zz.clone()],
                    exponents: vec![exponent(&b[k])],
                    gamma_numerator: gn,
                    gamma_denominator: gd,
                    upper: (0..p).map(|j| &(&one - &a[j]) + &b[k]).collect(),
                    lower: (0..q).filter(|&j| j != k).map(|j| &(&one - &b[j]) + &b[k]).collect(),
                    argument: &sign * &whole_power,
                });
            }
        } else {
            let sign: Complex = c_int(
                if (q as i64 - m as i64 - n as i64).rem_euclid(2) == 0 {
                    1
                } else {
                    -1
                },
                wp,
            );
            for k in 0..n {
                let mut gn: Vec<Complex> = (0..n).filter(|&j| j != k).map(|j| &a[k] - &a[j]).collect();
                gn.extend((0..m).map(|j| &(&one - &a[k]) + &b[j]));
                let mut gd: Vec<Complex> = (m..q).map(|j| &a[k] - &b[j]).collect();
                gd.extend((n..p).map(|j| &(&one - &a[k]) + &a[j]));
                terms.push(HyperTerm {
                    bases: vec![zz.clone()],
                    exponents: vec![exponent(&(&a[k] - &one))],
                    gamma_numerator: gn,
                    gamma_denominator: gd,
                    upper: (0..q).map(|j| &(&one - &a[k]) + &b[j]).collect(),
                    lower: (0..p).filter(|&j| j != k).map(|j| &(&one + &a[j]) - &a[k]).collect(),
                    argument: &sign / &whole_power,
                });
            }
        }
        terms
    };
    let params: Vec<Complex> = an.iter().chain(aother).chain(bm).chain(bother).cloned().collect();
    let value: Complex = hypercomb(&function, &params, prec)?;
    // real parameters and a positive argument: mpmath works with reals
    let real: bool = params
        .iter()
        .chain(std::iter::once(&z))
        .all(|v| parts(v).1 == Real::ZERO)
        && parts(&z).0 > Real::ZERO;
    if real {
        return Some(complex(parts(&value).0, real_int(&Int::ZERO, prec)));
    }
    Some(value)
}

/// The value of a `MeijerG` node, as the Python's `_numeric_node`: its
/// parameters and argument at the precision, then [`meijerg_value`]; at a
/// polar argument `w*exp_polar(2*pi*I*k)` the value on the sheet of the
/// Riemann surface of the logarithm it is written on (the G-function is not
/// single-valued): with an argument `theta` beyond `(-pi, pi]`, that of
/// `G(z'**n)` with `z' = |z|**(1/n)*exp(I*theta/n)`.
///
/// Not the series alone: on the circle `|z| = 1` of a function with `p = q` they
/// diverge or do not converge in time (the G-functions of SymPy's variance of
/// an arcsine distribution, at 1); there first, and where they do not give a
/// value, the Mellin-Barnes integral ([`super::meijerg_numeric`]).
pub fn meijerg_node_value(e: &Basic, prec: usize) -> Option<Complex> {
    use super::meijerg_numeric::{integral_first, mellin_barnes_value};
    use crate::core::evalf::numeric_value;
    let numbers = |l: &Vec<Basic>| -> Option<Vec<Complex>> { l.iter().map(|v| numeric_value(v, prec)).collect() };
    let [an, aother, bm, bother] = cancelled_g_parameters(meijerg_lists(e));
    let (an, aother, bm, bother) = (numbers(&an)?, numbers(&aother)?, numbers(&bm)?, numbers(&bother)?);
    let sheet: Option<(Complex, i64)> = crate::functions::elementary::polar::polar_sheet(&e.args()[2], prec);
    let (z, k): (Complex, i64) = match sheet {
        Some(found) => found,
        None => (numeric_value(&e.args()[2], prec)?, 0),
    };
    let wp: usize = prec + 20;
    let integral = |modulus: &Real, angle: &Real| -> Option<Complex> {
        mellin_barnes_value([&an, &aother, &bm, &bother], modulus, angle, prec)
    };
    let mut place: Option<(Real, Real)> = None;
    let mut tried: bool = false;
    if !is_zero_value(&z) {
        let (size, principal) = parts(&raise_to(&z, wp).ln());
        let angle: Real = principal + Real::pi(wp) * real_int(&Int::from(2 * k), wp);
        let modulus: Real = size.exp();
        if integral_first(
            an.len() + aother.len(),
            bm.len() + bother.len(),
            bm.len() + an.len(),
            &modulus,
            &angle,
        ) {
            tried = true;
            if let Some(value) = integral(&modulus, &angle) {
                return Some(value);
            }
        }
        place = Some((modulus, angle));
    }
    let value: Option<Complex> = series_g_value([&an, &aother, &bm, &bother], &z, k, prec);
    if tried || value.is_some() {
        return value;
    }
    let (modulus, angle): (Real, Real) = place?;
    integral(&modulus, &angle)
}

/// The value at `w*exp_polar(2*pi*I*k)` by the series (Slater's theorem), `None`
/// where they fail (`MeijerG._mpmath_value`).
fn series_g_value(lists: [&[Complex]; 4], w: &Complex, k: i64, prec: usize) -> Option<Complex> {
    let [an, aother, bm, bother] = lists;
    if k == 0 {
        return meijerg_value(an, aother, bm, bother, w, prec);
    }
    let wp: usize = prec + 20;
    let (size, principal) = parts(&raise_to(w, wp).ln());
    let pi: Real = Real::pi(wp);
    let theta: Real = principal + &pi * real_int(&Int::from(2 * k), wp);
    let turns: f64 = (&theta / &pi).to_f64().value().abs();
    let n: i64 = turns.ceil() as i64 + 1;
    let count: Real = real_int(&Int::from(n), wp);
    let root: Complex = complex(size / &count, theta / &count).exp();
    meijerg_power_value(an, aother, bm, bother, &raise_to(&root, prec), n, prec)
}

/// The parameter lists without the pairs which cancel in the integrand of the
/// Mellin-Barnes integral: an `a` of `aother` equal to a `b` of `bm` (`gamma(b -
/// s)/gamma(a - s) = 1`), an `a` of `an` equal to a `b` of `bother` (`gamma(1 - a +
/// s)/gamma(1 - b + s) = 1`); the function of the lists left is the same (the
/// reductions of the order: Y. L. Luke, The Special Functions and Their
/// Approximations, vol. 1, 5.4; Prudnikov, Brychkov, Marichev, Integrals and
/// Series, vol. 3, 8.2.2) (`_cancelled_g_parameters`).
///
/// The bug: `meijerg` perturbs the parameters which differ by integers, and the
/// perturbation breaks such a pair: `mpmath.meijerg([[], [1]], [[1/2, 1, -1/2,
/// 0], [1]], 1.7**4/256)` is -2.599, the function -2.0547.
fn cancelled_g_parameters(lists: [&[Basic]; 4]) -> [Vec<Basic>; 4] {
    let [mut an, mut aother, mut bm, mut bother] = lists.map(<[Basic]>::to_vec);
    let cancel = |upper: &mut Vec<Basic>, lower: &mut Vec<Basic>| {
        upper.retain(|a| match lower.iter().position(|b| b == a) {
            Some(i) => {
                lower.remove(i);
                false
            }
            None => true,
        });
    };
    cancel(&mut aother, &mut bm);
    cancel(&mut an, &mut bother);
    [an, aother, bm, bother]
}

// ---------------------------------------------------------------------
// appellf1
// ---------------------------------------------------------------------

/// `appellf1(a, b1, b2, c, x, y)`, evaluated: the symmetry `(b1, x) <->
/// (b2, y)` put in canonical order, `1` at `x = y = 0`.
pub fn appellf1(args: &[Basic]) -> PolyResult<Basic> {
    let node = |args: Vec<Basic>| Basic::new(Head::Function(Function::AppellF1), args);
    if !evaluate() {
        return Ok(node(args.to_vec()));
    }
    let (a, b1, b2, c, x, y) = (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5]);
    if sort_key(b1) > sort_key(b2) {
        return appellf1(&[a.clone(), b2.clone(), b1.clone(), c.clone(), y.clone(), x.clone()]);
    }
    if b1 == b2 && sort_key(x) > sort_key(y) {
        return appellf1(&[a.clone(), b1.clone(), b2.clone(), c.clone(), y.clone(), x.clone()]);
    }
    if *x == Basic::zero() && *y == Basic::zero() {
        return Ok(Basic::one());
    }
    evaluated_floats(node(args.to_vec()))
}

/// The derivative of `appellf1` in the argument `argindex` (from 1).
pub fn appellf1_fdiff(e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    let (a, b1, b2, c, x, y) = (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5]);
    let one: Basic = Basic::one();
    let up = |v: &Basic| add(&[v.clone(), one.clone()]);
    if argindex == 5 {
        let factor: Basic = div(&mul(&[a.clone(), b1.clone()])?, c)?;
        let g: Basic = appellf1(&[up(a)?, up(b1)?, b2.clone(), up(c)?, x.clone(), y.clone()])?;
        return mul(&[factor, g]);
    }
    if argindex == 6 {
        let factor: Basic = div(&mul(&[a.clone(), b2.clone()])?, c)?;
        let g: Basic = appellf1(&[up(a)?, b1.clone(), up(b2)?, up(c)?, x.clone(), y.clone()])?;
        return mul(&[factor, g]);
    }
    let parameter: &Basic = &args[argindex - 1];
    if parameter.is_symbol() {
        return Ok(crate::core::function::derivative_node(e, &[(parameter.clone(), 1)]));
    }
    default_fdiff(e, argindex)
}

/// `DefinedFunction.fdiff`: `Derivative(f(x), x)` when the argument is a
/// symbol found in no other argument, else `Subs(Derivative(f(xi), xi),
/// xi, a)` (`f(xi)` the unevaluated node).
pub fn default_fdiff(e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::core::function::{derivative_node, subs_node};
    let index: usize = argindex - 1;
    let a: &Basic = &e.args()[index];
    let elsewhere: bool = e
        .args()
        .iter()
        .enumerate()
        .any(|(i, v)| i != index && v.free_symbols().contains(a));
    if a.is_symbol() && !elsewhere {
        return Ok(derivative_node(e, &[(a.clone(), 1)]));
    }
    let xi: Basic = crate::core::Dummy::new(&format!("xi_{}", argindex), &[]).0;
    let mut args: Vec<Basic> = e.args().to_vec();
    args[index] = xi.clone();
    let rebuilt: Basic = e.rebuild(args);
    Ok(subs_node(
        &derivative_node(&rebuilt, &[(xi.clone(), 1)]),
        vec![xi],
        vec![a.clone()],
    ))
}

/// The facts of `appellf1`.
pub fn appellf1_facts() -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    facts
}

/// The numerical value of `appellf1(a, b1, b2, c, x, y)`, mpmath's
/// `appellf1`: the smaller of `x`, `y` in the outer loop of the double
/// series, which `hyper2d` sums as `sum_m (a)_m (b1)_m/((c)_m m!) x**m
/// 2F1(b2, a + m; c + m; y)`; for `|x| >= 0.99` the transformation to
/// `(x - y)/(x - 1)` (`None` when it does not bring the argument inside,
/// mpmath's "Analytic continuation not implemented").
pub fn appellf1_value(v: &[Complex], prec: usize) -> Option<Complex> {
    // PORTED FROM MPMATH: mpmath/functions/hypergeometric.py:appellf1, hyper2d
    let (a, mut b1, mut b2, c, mut x, mut y) = (
        v[0].clone(),
        v[1].clone(),
        v[2].clone(),
        v[3].clone(),
        v[4].clone(),
        v[5].clone(),
    );
    // the smaller in the outer loop
    if modulus(&x) > modulus(&y) {
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut b1, &mut b2);
    }
    let ok = |z: &Complex| modulus(z) < 0.99;
    // the finite cases
    if nonpositive_integer(&a).is_some() || nonpositive_integer(&b1).is_some() {
    } else if nonpositive_integer(&b2).is_some() {
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut b1, &mut b2);
    } else if !ok(&x) {
        // 2F1 has the analytic continuation, |y| > 1 is fine
        let one: Complex = c_int(1, prec);
        let u1: Complex = &(&x - &y) / &(&x - &one);
        if !ok(&u1) {
            return None;
        }
        let (one_x, one_y) = (&one - &x, &one - &y);
        if modulus(&one_x) == 0.0 || modulus(&one_y) == 0.0 {
            return None;
        }
        let power = |z: &Complex, w: &Complex| -> Complex { (w * &z.ln()).exp() };
        let front: Complex = &power(&one_x, &(&c_int(0, prec) - &b1)) * &power(&one_y, &(&(&c - &a) - &b2));
        let inner: Complex = appellf1_value(
            &[&c - &a, b1.clone(), &(&c - &b1) - &b2, c.clone(), u1, y.clone()],
            prec,
        )?;
        return Some(&front * &inner);
    }
    let wp: usize = prec + 10;
    let tol: f64 = 2f64.powi(1 - wp as i32);
    let maxterms: usize = 20 * prec;
    let (a, b1, b2, c, x, y) = (
        raise_to(&a, wp),
        raise_to(&b1, wp),
        raise_to(&b2, wp),
        raise_to(&c, wp),
        raise_to(&x, wp),
        raise_to(&y, wp),
    );
    let mut s: Complex = c_int(0, wp);
    let mut outer: Complex = c_int(1, wp);
    let mut ok_count: usize = 0;
    let mut m: usize = 0;
    loop {
        let shift: Complex = c_int(m as i64, wp);
        let (am, b1m, cm) = (&a + &shift, &b1 + &shift, &c + &shift);
        let inner: Complex = hyper_value(&[b2.clone(), am.clone()], std::slice::from_ref(&cm), &y, wp)?;
        let term: Complex = &outer * &inner;
        if modulus(&term) < tol {
            ok_count += 1;
        } else {
            ok_count = 0;
        }
        if ok_count >= 3 || modulus(&outer) == 0.0 {
            break;
        }
        s = &s + &term;
        if modulus(&cm) == 0.0 {
            return None;
        }
        outer = &(&(&outer * &b1m) * &am) / &cm;
        m += 1;
        outer = &(&outer * &x) / &c_int(m as i64, wp);
        if m > maxterms {
            return None;
        }
    }
    Some(s)
}

// -- mpmath's asymptotic expansions of 0F1, 1F2, 2F2 and 2F3 for a large
//    argument (functions.wolfram.com), through hypercomb with the series
//    of its terms forced

pub(crate) fn c_rat(p: i64, q: i64, wp: usize) -> Complex {
    complex_real(real_rat(&crate::numbers::rat(p, q), wp), wp)
}

/// mpmath's `mag` of a complex number: `floor(log2|z|) + 1`.
fn mag(z: &Complex) -> f64 {
    let m: f64 = modulus(z);
    if m == 0.0 {
        return f64::NEG_INFINITY;
    }
    m.log2().floor() + 1.0
}

fn all_real(values: &[&Complex]) -> bool {
    values.iter().all(|v| parts(v).1 == Real::ZERO)
}

fn real_part(v: &Complex, wp: usize) -> Complex {
    complex_real(parts(v).0, wp)
}

/// `exp(i x)`.
pub(crate) fn expj(x: &Complex, wp: usize) -> Complex {
    (&complex(Real::ZERO.with_precision(wp).value(), real_int(&Int::ONE, wp)) * x).exp()
}

pub(crate) fn pi_c(wp: usize) -> Complex {
    complex_real(Real::pi(wp), wp)
}

pub(crate) fn term(
    bases: Vec<Complex>,
    exponents: Vec<Complex>,
    gamma_numerator: Vec<Complex>,
    gamma_denominator: Vec<Complex>,
    upper: Vec<Complex>,
    lower: Vec<Complex>,
    argument: Complex,
) -> HyperTerm {
    HyperTerm {
        bases,
        exponents,
        gamma_numerator,
        gamma_denominator,
        upper,
        lower,
        argument,
    }
}

/// `0F1(; b; z)` for `mag(z) >= 8` (mpmath's `_hyp0f1`, Hypergeometric0F1/06/02/03/0004).
fn hyp0f1_asymptotic(b: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::gamma;
    let magz: f64 = mag(z);
    if magz.is_nan() || magz < 8.0 {
        return None;
    }
    let wp: usize = prec + 12 + (magz as usize) / 2;
    let (b, z) = (raise_to(b, wp), raise_to(z, wp));
    let function = |_: &[Complex]| -> Vec<HyperTerm> {
        let w: Complex = crate::core::evalf::complex_sqrt(&(&c_int(0, wp) - &z), wp);
        let jw: Complex = &complex(Real::ZERO.with_precision(wp).value(), real_int(&Int::ONE, wp)) * &w;
        let u: Complex = &c_int(1, wp) / &(&c_int(4, wp) * &jw);
        let c: Complex = &c_rat(1, 2, wp) - &b;
        let e: Complex = (&c_int(2, wp) * &jw).exp();
        let upper: Vec<Complex> = vec![&b - &c_rat(1, 2, wp), &c_rat(3, 2, wp) - &b];
        vec![
            term(
                vec![&c_int(0, wp) - &jw, e.clone()],
                vec![c.clone(), c_int(-1, wp)],
                vec![],
                vec![],
                upper.clone(),
                vec![],
                &c_int(0, wp) - &u,
            ),
            term(
                vec![jw.clone(), e],
                vec![c, c_int(1, wp)],
                vec![],
                vec![],
                upper,
                vec![],
                u.clone(),
            ),
        ]
    };
    let v: Complex = with_forced_series(4 * wp, || hypercomb(&function, &[], wp))?;
    let front: Complex = &gamma(&b, wp)? / &(&c_int(2, wp) * &crate::core::evalf::complex_sqrt(&pi_c(wp), wp));
    let mut v: Complex = &front * &v;
    if all_real(&[&b, &z]) {
        v = real_part(&v, wp);
    }
    Some(raise_to(&v, prec))
}

/// The two exponential sums `s1`, `s2` of the leading series of 1F2 and
/// 2F3, from the coefficients `c(k)`; `None` when the series does not
/// converge quickly enough (mpmath's `NoConvergence`).
fn exponential_sums(c: &dyn Fn(usize) -> Option<Complex>, z: &Complex, wp: usize) -> Option<(Complex, Complex)> {
    let minus_z: Complex = &c_int(0, wp) - z;
    let eps: f64 = 2f64.powi(1 - wp as i32);
    let (mut s1, mut s2) = (c_int(0, wp), c_int(0, wp));
    let i: Complex = complex(Real::ZERO.with_precision(wp).value(), real_int(&Int::ONE, wp));
    let minus_i: Complex = &c_int(0, wp) - &i;
    let (mut p1, mut p2) = (c_int(1, wp), c_int(1, wp));
    let mut tprev: f64 = 0.0;
    let mut negligible: bool = false;
    let half: Complex = c_rat(1, 2, wp);
    let mut k: usize = 0;
    loop {
        let exponent: Complex = &c_rat(-(k as i64), 2, wp) * &c_int(1, wp);
        let ck: Complex = c(k)?;
        let power: Complex = complex_power(&minus_z, &exponent, wp)?;
        if has_infinity(&ck) || has_infinity(&power) {
            return None;
        }
        let w: Complex = &ck * &power;
        if has_infinity(&w) {
            return None;
        }
        let t1: Complex = &p1 * &w;
        let t2: Complex = &p2 * &w;
        let size: f64 = modulus(&t1);
        if !size.is_finite() {
            return None;
        }
        // two terms in a row below the precision: mpmath stops at the first,
        // which ends the sum too early where a coefficient vanishes exactly
        // (c1 of 1F2(1/3; 1/2, 2; z))
        if size < 0.1 * eps {
            if negligible {
                break;
            }
            negligible = true;
        } else {
            negligible = false;
            if k > 5 && tprev / size < 1.5 {
                return None;
            }
        }
        s1 = &s1 + &t1;
        s2 = &s2 + &t2;
        if !negligible {
            tprev = size;
        }
        k += 1;
        p1 = &(&p1 * &minus_i) * &half;
        p2 = &(&p2 * &i) * &half;
        if k > 4 * wp {
            return None;
        }
    }
    Some((s1, s2))
}

/// `1F2(a1; b1, b2; z)` for a large argument (mpmath's `_hyp1f2`,
/// Hypergeometric1F2/06/02/03).
fn hyp1f2_asymptotic(a1: &Complex, b1: &Complex, b2: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let absz: f64 = modulus(z);
    if !(absz.log2().floor() + 1.0 > 19.0 && absz.sqrt() > 1.5 * prec as f64) {
        return None;
    }
    let wp: usize = prec + (mag(z) as usize) / 2;
    let (a1, b1, b2, z) = (raise_to(a1, wp), raise_to(b1, wp), raise_to(b2, wp), raise_to(z, wp));
    let function = |p: &[Complex]| -> Vec<HyperTerm> {
        let (a1, b1, b2) = (&p[0], &p[1], &p[2]);
        let r = |n: i64, d: i64| c_rat(n, d, wp);
        let x: Complex = &r(1, 2) * &(&(&(a1 - b1) - b2) + &r(1, 2));
        let d: Complex = &(a1 - b1) - b2;
        let three_a: Complex = &(&(&(&c_int(3, wp) * a1) + b1) + b2) - &c_int(2, wp);
        let bb: Complex = b1 * b2;
        let c1: Complex = &c_int(2, wp) * &(&(&(&r(1, 4) * &(&three_a * &d)) + &bb) - &r(3, 16));
        let inner: Complex = &(&bb + &(&r(1, 4) * &(&d * &three_a))) - &r(3, 16);
        let cubic: Complex = &(&(&(&c_int(-8, wp) * &(a1 * a1)) + &(&c_int(11, wp) * a1)) + &(b1 + b2)) - &c_int(2, wp);
        // c2 = 2*inner**2 + (-16*(2*a1 - 3)*b1*b2 + 4*(a1 - b1 - b2)*cubic - 3)/16
        let first: Complex = &(&c_int(-16, wp) * &(&(&c_int(2, wp) * a1) - &c_int(3, wp))) * &bb;
        let second: Complex = &(&c_int(4, wp) * &d) * &cubic;
        let bracket: Complex = &(&first + &second) - &c_int(3, wp);
        let c2: Complex = &(&c_int(2, wp) * &(&inner * &inner)) + &(&r(1, 16) * &bracket);
        let coefficients = std::cell::RefCell::new(vec![c_int(1, wp), c1, c2]);
        let c = |k: usize| -> Option<Complex> {
            let mut cs = coefficients.borrow_mut();
            while cs.len() <= k {
                let k_: Complex = c_int(cs.len() as i64, wp);
                let n: usize = cs.len();
                // uu1 = 3k**2 + (-6a1 + 2b1 + 2b2 - 4)k + 3a1**2 - (b1 - b2)**2
                //       - 2a1(b1 + b2 - 2) + 1/4
                let linear: Complex =
                    &(&(&(&c_int(-6, wp) * a1) + &(&c_int(2, wp) * b1)) + &(&c_int(2, wp) * b2)) - &c_int(4, wp);
                let diff: Complex = b1 - b2;
                let mut uu1: Complex = &(&c_int(3, wp) * &(&k_ * &k_)) + &(&linear * &k_);
                uu1 = &uu1 + &(&c_int(3, wp) * &(a1 * a1));
                uu1 = &uu1 - &(&diff * &diff);
                uu1 = &uu1 - &(&(&c_int(2, wp) * a1) * &(&(b1 + b2) - &c_int(2, wp)));
                uu1 = &uu1 + &r(1, 4);
                let uu2: Complex = &(&(&(&(&(&k_ - a1) + b1) - b2) - &r(1, 2))
                    * &(&(&(&(&k_ - a1) - b1) + b2) - &r(1, 2)))
                    * &(&(&(&(&k_ - a1) + b1) + b2) - &r(5, 2));
                let next: Complex = &(&(&uu1 * &cs[n - 1]) - &(&uu2 * &cs[n - 2])) / &(&c_int(2, wp) * &k_);
                if has_infinity(&next) {
                    return None;
                }
                cs.push(next);
            }
            Some(cs[k].clone())
        };
        let Some((s1, s2)) = exponential_sums(&c, &z, wp) else {
            return Vec::new();
        };
        let minus_z: Complex = &c_int(0, wp) - &z;
        let phase: Complex = &(&pi_c(wp) * &x) + &(&c_int(2, wp) * &crate::core::evalf::complex_sqrt(&minus_z, wp));
        let s: Complex = &(&expj(&phase, wp) * &s1) + &(&expj(&(&c_int(0, wp) - &phase), wp) * &s2);
        vec![
            term(
                vec![&r(1, 2) * &s, pi_c(wp), minus_z.clone()],
                vec![c_int(1, wp), r(-1, 2), x.clone()],
                vec![b1.clone(), b2.clone()],
                vec![a1.clone()],
                vec![],
                vec![],
                c_int(0, wp),
            ),
            term(
                vec![minus_z.clone()],
                vec![&c_int(0, wp) - a1],
                vec![b1.clone(), b2.clone()],
                vec![b1 - a1, b2 - a1],
                vec![a1.clone(), &(a1 - b1) + &c_int(1, wp), &(a1 - b2) + &c_int(1, wp)],
                vec![],
                &c_int(1, wp) / &z,
            ),
        ]
    };
    asymptotic_combination(
        &function,
        &[a1.clone(), b1.clone(), b2.clone()],
        &[&a1, &b1, &b2, &z],
        prec,
        wp,
    )
}

/// `hypercomb` of an asymptotic branch with its series forced, the real
/// part for real data, `None` when the leading series does not converge
/// (an empty list of terms) or hypercomb gives up.
fn asymptotic_combination(
    function: &dyn Fn(&[Complex]) -> Vec<HyperTerm>,
    params: &[Complex],
    data: &[&Complex],
    prec: usize,
    wp: usize,
) -> Option<Complex> {
    // the leading series of the branch did not converge (mpmath's
    // NoConvergence): an empty list of terms, which hypercomb would sum to 0
    let failed: std::cell::Cell<bool> = std::cell::Cell::new(false);
    let checked = |p: &[Complex]| -> Vec<HyperTerm> {
        let terms: Vec<HyperTerm> = function(p);
        if terms.is_empty() {
            failed.set(true);
        }
        terms
    };
    let found: Option<Complex> = with_forced_series(4 * wp, || hypercomb(&checked, params, wp));
    if failed.get() {
        return None;
    }
    let mut v: Complex = found?;
    if all_real(data) {
        v = real_part(&v, wp);
    }
    Some(raise_to(&v, prec))
}

/// `2F2(a1, a2; b1, b2; z)` for `mag(|z|) > 3` (mpmath's `_hyp2f2`,
/// Hypergeometric2F2/06/02/02/0002).
fn hyp2f2_asymptotic(
    a1: &Complex,
    a2: &Complex,
    b1: &Complex,
    b2: &Complex,
    z: &Complex,
    prec: usize,
) -> Option<Complex> {
    if mag(z).is_nan() || mag(z) <= 3.0 {
        return None;
    }
    let wp: usize = prec + mag(z) as usize;
    let (a1, a2, b1, b2, z) = (
        raise_to(a1, wp),
        raise_to(a2, wp),
        raise_to(b1, wp),
        raise_to(b2, wp),
        raise_to(z, wp),
    );
    let function = |p: &[Complex]| -> Vec<HyperTerm> {
        let (a1, a2, b1, b2) = (&p[0], &p[1], &p[2], &p[3]);
        let x: Complex = &(&(a1 + a2) - b1) - b2;
        let a_2: Complex = a1 + a2;
        let b_2: Complex = b1 + b2;
        let c1: Complex = &(&(&(&a_2 - &c_int(1, wp)) * &x) + &(b1 * b2)) - &(a1 * a2);
        let coefficients = std::cell::RefCell::new(vec![c_int(1, wp), c1]);
        let eps: f64 = 2f64.powi(1 - wp as i32);
        let mut s1: Complex = c_int(0, wp);
        let mut tprev: f64 = 0.0;
        let mut negligible: bool = false;
        let mut zk: Complex = c_int(1, wp);
        let inverse: Complex = &c_int(1, wp) / &z;
        let mut k: usize = 0;
        loop {
            {
                let mut cs = coefficients.borrow_mut();
                while cs.len() <= k {
                    let n: usize = cs.len();
                    let k_: Complex = c_int(n as i64, wp);
                    let uu1: Complex = &(&(&(&(&(&(&(&(&(&c_int(1, wp) - &b_2) + &(&c_int(2, wp) * a1))
                        + &(a1 * a1))
                        + &(&c_int(2, wp) * a2))
                        + &(a2 * a2))
                        - &(&a_2 * &b_2))
                        + &(a1 * a2))
                        + &(b1 * b2))
                        + &(&(&(&c_int(2, wp) * &b_2) - &(&c_int(3, wp) * &(&a_2 + &c_int(1, wp)))) * &k_))
                        + &(&c_int(2, wp) * &(&k_ * &k_));
                    let uu2: Complex = &(&(&(&(&k_ - &a_2) + b1) - &c_int(1, wp))
                        * &(&(&(&k_ - &a_2) + b2) - &c_int(1, wp)))
                        * &(&(&k_ - &x) - &c_int(2, wp));
                    let next: Complex = &(&(&uu1 * &cs[n - 1]) - &(&uu2 * &cs[n - 2])) / &k_;
                    if has_infinity(&next) {
                        return Vec::new();
                    }
                    cs.push(next);
                }
            }
            let t1: Complex = &coefficients.borrow()[k] * &zk;
            let size: f64 = modulus(&t1);
            if !size.is_finite() {
                return Vec::new();
            }
            // two terms in a row below the precision: mpmath stops at the first,
            // which ends the sum too early where a coefficient vanishes exactly
            // (c1 of 1F2(1/3; 1/2, 2; z))
            if size < 0.1 * eps {
                if negligible {
                    break;
                }
                negligible = true;
            } else {
                negligible = false;
                if k > 5 && tprev / size < 1.5 {
                    return Vec::new();
                }
            }
            s1 = &s1 + &t1;
            if !negligible {
                tprev = size;
            }
            k += 1;
            zk = &zk * &inverse;
            if k > 4 * wp {
                return Vec::new();
            }
        }
        let s: Complex = &z.exp() * &s1;
        let minus_z: Complex = &c_int(0, wp) - &z;
        let minus_inverse: Complex = &c_int(0, wp) - &inverse;
        let one: Complex = c_int(1, wp);
        vec![
            term(
                vec![z.clone(), s],
                vec![x.clone(), one.clone()],
                vec![b1.clone(), b2.clone()],
                vec![a1.clone(), a2.clone()],
                vec![],
                vec![],
                c_int(0, wp),
            ),
            term(
                vec![minus_z.clone()],
                vec![&c_int(0, wp) - a1],
                vec![b1.clone(), b2.clone(), a2 - a1],
                vec![a2.clone(), b1 - a1, b2 - a1],
                vec![a1.clone(), &(a1 - b1) + &one, &(a1 - b2) + &one],
                vec![&(a1 - a2) + &one],
                minus_inverse.clone(),
            ),
            term(
                vec![minus_z],
                vec![&c_int(0, wp) - a2],
                vec![b1.clone(), b2.clone(), a1 - a2],
                vec![a1.clone(), b1 - a2, b2 - a2],
                vec![a2.clone(), &(a2 - b1) + &one, &(a2 - b2) + &one],
                vec![&(a2 - a1) + &one],
                minus_inverse,
            ),
        ]
    };
    asymptotic_combination(
        &function,
        &[a1.clone(), a2.clone(), b1.clone(), b2.clone()],
        &[&a1, &a2, &b1, &b2, &z],
        prec,
        wp,
    )
}

/// `2F3(a1, a2; b1, b2, b3; z)` for a large argument (mpmath's `_hyp2f3`,
/// Hypergeometric2F3/06/02/03/01/0002).
fn hyp2f3_asymptotic(a: &[Complex], b: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    let absz: f64 = modulus(z);
    if !(absz.log2().floor() + 1.0 > 19.0 && absz.sqrt() > 1.5 * prec as f64) {
        return None;
    }
    let wp: usize = prec + (mag(z) as usize) / 2;
    let params: Vec<Complex> = a.iter().chain(b).map(|v| raise_to(v, wp)).collect();
    let z: Complex = raise_to(z, wp);
    let function = |p: &[Complex]| -> Vec<HyperTerm> {
        let (a1, a2, b1, b2, b3) = (&p[0], &p[1], &p[2], &p[3], &p[4]);
        let r = |n: i64, d: i64| c_rat(n, d, wp);
        let ci = |n: i64| c_int(n, wp);
        let x: Complex = &r(1, 2) * &(&(&(&(&(a1 + a2) - b1) - b2) - b3) + &r(1, 2));
        let a_2: Complex = a1 + a2;
        let b_3: Complex = &(b1 + b2) + b3;
        let aa: Complex = a1 * a2;
        let bb: Complex = &(&(b1 * b2) + &(b3 * b2)) + &(b1 * b3);
        let rr: Complex = &(b1 * b2) * b3;
        let c1: Complex = &ci(2)
            * &(&(&(&bb - &aa) + &(&(&r(1, 4) * &(&(&(&ci(3) * &a_2) + &b_3) - &ci(2))) * &(&a_2 - &b_3))) - &r(3, 16));
        let quad: Complex = &(&(&(&(&ci(-8) * &(&a_2 * &a_2)) + &(&ci(11) * &a_2)) + &(&ci(8) * &aa)) + &b_3) - &ci(2);
        let c2: Complex = &(&r(1, 2) * &(&c1 * &c1))
            + &(&r(1, 16)
                * &(&(&(&(&ci(-16) * &(&(&ci(2) * &a_2) - &ci(3))) * &(&bb - &aa)) + &(&ci(32) * &rr))
                    + &(&(&(&ci(4) * &quad) * &(&a_2 - &b_3)) - &ci(3))));
        let coefficients = std::cell::RefCell::new(vec![ci(1), c1.clone(), c2]);
        let c = |k: usize| -> Option<Complex> {
            let mut cs = coefficients.borrow_mut();
            while cs.len() <= k {
                let n: usize = cs.len();
                let k_: Complex = ci(n as i64);
                let km: Complex = &k_ - &ci(1);
                let two_x: Complex = &ci(2) * &x;
                let uu1: Complex = &(&(&(&(&k_ - &two_x) - &ci(3)) * &(&(&(&k_ - &two_x) - &(&ci(2) * b1)) - &ci(1)))
                    * &(&(&(&k_ - &two_x) - &(&ci(2) * b2)) - &ci(1)))
                    * &(&(&(&k_ - &two_x) - &(&ci(2) * b3)) - &ci(1));
                let km2: Complex = &km * &km;
                let km3: Complex = &km2 * &km;
                let x2: Complex = &x * &x;
                let x3: Complex = &x2 * &x;
                let uu2: Complex = &(&(&(&(&(&(&(&(&ci(4) * &km3)
                    - &(&(&ci(6) * &(&(&ci(4) * &x) + &b_3)) * &km2))
                    + &(&(&ci(2)
                        * &(&(&(&(&(&ci(24) * &x2) + &(&(&ci(12) * &b_3) * &x)) + &(&ci(4) * &bb)) + &b_3)
                            - &ci(1)))
                        * &km))
                    - &(&ci(32) * &x3))
                    - &(&(&ci(24) * &b_3) * &x2))
                    - &(&ci(4) * &bb))
                    - &(&ci(8) * &rr))
                    - &(&(&ci(4) * &(&(&(&ci(4) * &bb) + &b_3) - &ci(1))) * &x))
                    + &(&(&ci(2) * &b_3) - &ci(1));
                let uu3: Complex = &(&(&ci(5) * &km2)
                    + &(&(&ci(2) * &(&(&(&(&ci(-10) * &x) + &a_2) - &(&ci(3) * &b_3)) + &ci(3))) * &km))
                    + &(&ci(2) * &c1);
                let next: Complex =
                    &(&(&(&uu1 * &cs[n - 3]) - &(&uu2 * &cs[n - 2])) + &(&uu3 * &cs[n - 1])) / &(&ci(2) * &k_);
                if has_infinity(&next) {
                    return None;
                }
                cs.push(next);
            }
            Some(cs[k].clone())
        };
        let Some((s1, s2)) = exponential_sums(&c, &z, wp) else {
            return Vec::new();
        };
        let minus_z: Complex = &ci(0) - &z;
        let phase: Complex = &(&pi_c(wp) * &x) + &(&ci(2) * &crate::core::evalf::complex_sqrt(&minus_z, wp));
        let s: Complex = &(&expj(&phase, wp) * &s1) + &(&expj(&(&ci(0) - &phase), wp) * &s2);
        let one: Complex = ci(1);
        let inverse: Complex = &one / &z;
        vec![
            term(
                vec![&r(1, 2) * &s, pi_c(wp), minus_z.clone()],
                vec![one.clone(), r(-1, 2), x.clone()],
                vec![b1.clone(), b2.clone(), b3.clone()],
                vec![a1.clone(), a2.clone()],
                vec![],
                vec![],
                ci(0),
            ),
            term(
                vec![minus_z.clone()],
                vec![&ci(0) - a1],
                vec![b1.clone(), b2.clone(), b3.clone(), a2 - a1],
                vec![a2.clone(), b1 - a1, b2 - a1, b3 - a1],
                vec![a1.clone(), &(a1 - b1) + &one, &(a1 - b2) + &one, &(a1 - b3) + &one],
                vec![&(a1 - a2) + &one],
                inverse.clone(),
            ),
            term(
                vec![minus_z],
                vec![&ci(0) - a2],
                vec![b1.clone(), b2.clone(), b3.clone(), a1 - a2],
                vec![a1.clone(), b1 - a2, b2 - a2, b3 - a2],
                vec![a2.clone(), &(a2 - b1) + &one, &(a2 - b2) + &one, &(a2 - b3) + &one],
                vec![&(a2 - a1) + &one],
                inverse,
            ),
        ]
    };
    let data: Vec<&Complex> = params.iter().chain(std::iter::once(&z)).collect();
    asymptotic_combination(&function, &params, &data, prec, wp)
}

/// The asymptotic branch of mpmath's `hyper` for `0F1`, `1F2`, `2F2` and
/// `2F3` at a large argument, `None` elsewhere (the defining series then).
fn small_pq_asymptotic(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    if has_infinity(z) || ap.iter().chain(bq).any(has_infinity) {
        return None;
    }
    match (ap.len(), bq.len()) {
        (0, 1) => hyp0f1_asymptotic(&bq[0], z, prec),
        (1, 2) => hyp1f2_asymptotic(&ap[0], &bq[0], &bq[1], z, prec),
        (2, 2) => hyp2f2_asymptotic(&ap[0], &ap[1], &bq[0], &bq[1], z, prec),
        (2, 3) => hyp2f3_asymptotic(ap, bq, z, prec),
        _ => None,
    }
}

// -- mpmath's Euler-Maclaurin summation of (q+1)Fq near the unit circle
//    (_hypq1fq after the acceleration fails; sumem, diffs_exp, dpoly)

/// mpmath's `dpoly(n)` for `n = 0, 1, ...`: the `n`-th derivative of
/// `exp(f)` is `exp(f)` times the sum of `count * prod f^(k+1)**p` over
/// the `(powers, count)` of row `n` (Faà di Bruno).
struct ExpDerivativePolynomials {
    rows: Vec<std::collections::BTreeMap<Vec<u32>, Int>>,
}

impl ExpDerivativePolynomials {
    fn new() -> Self {
        let mut first: std::collections::BTreeMap<Vec<u32>, Int> = std::collections::BTreeMap::new();
        first.insert(vec![0], Int::ONE);
        ExpDerivativePolynomials { rows: vec![first] }
    }

    fn row(&mut self, n: usize) -> &std::collections::BTreeMap<Vec<u32>, Int> {
        while self.rows.len() <= n {
            let previous = &self.rows[self.rows.len() - 1];
            let mut next: std::collections::BTreeMap<Vec<u32>, Int> = std::collections::BTreeMap::new();
            for (powers, count) in previous {
                let mut powers: Vec<u32> = powers.clone();
                powers.push(0);
                let mut powers1: Vec<u32> = powers.clone();
                powers1[0] += 1;
                *next.entry(powers1).or_insert(Int::ZERO) += count.clone();
                for k in 0..powers.len() {
                    let p: u32 = powers[k];
                    if p == 0 {
                        continue;
                    }
                    let mut powers2: Vec<u32> = powers.clone();
                    powers2[k] -= 1;
                    powers2[k + 1] += 1;
                    *next.entry(powers2).or_insert(Int::ZERO) += Int::from(p) * count.clone();
                }
            }
            self.rows.push(next);
        }
        &self.rows[n]
    }
}

/// The `n`-th derivative of `exp(f)` from the derivatives `f^(k)`,
/// `k = 0..=n` (mpmath's `diffs_exp`).
fn exp_derivative(
    polynomials: &mut ExpDerivativePolynomials,
    f: &dyn Fn(usize) -> Option<Complex>,
    n: usize,
    wp: usize,
) -> Option<Complex> {
    let f0: Complex = f(0)?.exp();
    if n == 0 {
        return Some(f0);
    }
    let mut s: Complex = c_int(0, wp);
    for (powers, count) in polynomials.row(n).clone() {
        let mut product: Complex = complex_real(real_int(&count, wp), wp);
        for (k, p) in powers.iter().enumerate() {
            if *p == 0 {
                continue;
            }
            let fk: Complex = f(k + 1)?;
            for _ in 0..*p {
                product = &product * &fk;
            }
        }
        s = &s + &product;
    }
    Some(&s * &f0)
}

/// `(q+1)Fq(ap; bq; z)` by mpmath's Euler-Maclaurin summation: the terms
/// up to `trunc = 50*dps` summed, the tail by `sumem` (the derivatives at
/// `trunc` of the term through those of its logarithm, `loggamma` and
/// `psi`, the integral by tanh-sinh), `trunc` doubled and the precision
/// raised by half up to five times; `None` where it does not converge.
fn hypq1fq_euler_maclaurin(ap: &[Complex], bq: &[Complex], z: &Complex, prec: usize) -> Option<Complex> {
    // PORTED FROM MPMATH: mpmath/functions/hypergeometric.py:_hypq1fq (the Euler-Maclaurin branch),
    // mpmath/calculus/extrapolation.py:sumem, mpmath/calculus/differentiation.py:diffs_exp, dpoly
    use crate::functions::combinatorial::factorials::gamma_product;
    use crate::functions::special::gamma_numeric::{bernoulli, loggamma, polygamma};
    use crate::integrals::quadrature::{quad, Point, Value};
    let tol: f64 = 2f64.powi(1 - prec as i32) / 1024.0;
    let dps: usize = ((prec as f64 / std::f64::consts::LOG2_10).round() as usize)
        .saturating_sub(1)
        .max(1);
    let mut trunc: usize = 50 * dps;
    let mut wp: usize = prec + 20;
    let mut polynomials: ExpDerivativePolynomials = ExpDerivativePolynomials::new();
    for attempt in 0..5 {
        let lift = |v: &Complex| raise_to(v, wp + 10);
        let (a_s, b_s, zw): (Vec<Complex>, Vec<Complex>, Complex) =
            (ap.iter().map(lift).collect(), bq.iter().map(lift).collect(), lift(z));
        let w: usize = wp + 10;
        // the head: the terms below trunc by their recurrence
        let mut t: Complex = c_int(1, w);
        let mut head: Complex = t.clone();
        for k in 1..trunc {
            let m: Complex = c_int(k as i64 - 1, w);
            for a in &a_s {
                t = &t * &(a + &m);
            }
            for b in &b_s {
                t = &t / &(b + &m);
            }
            t = &(&t * &zw) / &c_int(k as i64, w);
            head = &head + &t;
        }
        if has_infinity(&head) {
            return None;
        }
        // the term at a real k: z**k/k! prod rf(a, k)/prod rf(b, k), by
        // loggamma (exp of a difference of logs, the branches cancel); the
        // constant gammaprod(b, a) included, unlike in the derivatives
        let log_z: Complex = zw.ln();
        let mut b1: Vec<Complex> = b_s.clone();
        b1.push(c_int(1, w));
        let mut constant: Complex = c_int(0, w);
        for a in &a_s {
            constant = &constant - &loggamma(a, w)?;
        }
        for b in &b1 {
            constant = &constant + &loggamma(b, w)?;
        }
        let term_at = |x: &Real| -> Option<Value> {
            // the loggammas are of size k log k and cancel to the log of
            // the term: as many more bits (mpmath's gamma raises its
            // precision alike)
            let log2_x: f64 = if *x > real_int(&Int::from(2), 64) {
                x.clone().with_precision(64).value().ln().to_f64().value() / std::f64::consts::LN_2
            } else {
                1.0
            };
            let extra: usize = (log2_x + log2_x.max(1.0).log2()).ceil().max(0.0) as usize + 10;
            let wx: usize = w + extra;
            let up = |v: &Complex| raise_to(v, wx);
            let kk: Complex = complex_real(x.clone().with_precision(wx).value(), wx);
            let mut log_t: Complex = &(&kk * &up(&log_z)) + &up(&constant);
            for a in &a_s {
                log_t = &log_t + &loggamma(&(&up(a) + &kk), wx)?;
            }
            for b in &b1 {
                log_t = &log_t - &loggamma(&(&up(b) + &kk), wx)?;
            }
            let v: Complex = raise_to(&log_t.exp(), w);
            if has_infinity(&v) {
                return None;
            }
            Some(parts(&v))
        };
        // the derivatives of the term's logarithm at trunc (mpmath's
        // log_diffs, without the constant gammaprod)
        let k0: Complex = c_int(trunc as i64, w);
        let log_derivative = |i: usize| -> Option<Complex> {
            if i == 0 {
                let mut v: Complex = &k0 * &log_z;
                for a in &a_s {
                    v = &v + &loggamma(&(a + &k0), w)?;
                }
                for b in &b1 {
                    v = &v - &loggamma(&(b + &k0), w)?;
                }
                return Some(v);
            }
            let order: u64 = (i - 1) as u64;
            let mut v: Complex = c_int(0, w);
            for a in &a_s {
                v = &v + &polygamma(order, &(a + &k0), w)?;
            }
            for b in &b1 {
                v = &v - &polygamma(order, &(b + &k0), w)?;
            }
            if i == 1 {
                v = &v + &log_z;
            }
            Some(v)
        };
        let c: Complex = gamma_product(&b_s, &a_s, w)?;
        // sumem over [trunc, inf] with _fast_abort: the correction terms
        // -f^(k)(trunc) B_(k+1)/(k+1)! for odd k
        let mut s: Complex = c_int(0, w);
        let mut err: f64 = 0.0;
        let mut previous: f64 = 0.0;
        let mut aborted: bool = false;
        let mut converged: bool = false;
        let mut factorial: Int = Int::ONE;
        for k in 0..2000usize {
            factorial *= Int::from(k + 1);
            if k & 1 == 0 {
                continue;
            }
            let da: Complex = &c * &exp_derivative(&mut polynomials, &log_derivative, k, w)?;
            let coefficient: Complex = complex_real(
                real_rat(&(bernoulli(k + 1) / crate::numbers::Rat::from(factorial.clone())), w),
                w,
            );
            let term: Complex = &(&c_int(0, w) - &da) * &coefficient;
            let size: f64 = modulus(&term);
            if !size.is_finite() {
                return None;
            }
            if k > 4 && size < tol {
                s = &s + &term;
                converged = true;
                break;
            } else if k > 4 && previous / size < 10.0 {
                err += size;
                aborted = true;
                break;
            }
            s = &s + &term;
            previous = size;
        }
        if !aborted && !converged {
            return None;
        }
        if !aborted {
            // the endpoint and the integral of the tail
            let trunc_real: Real = real_int(&Int::from(trunc as i64), w);
            let (fa_re, fa_im) = term_at(&trunc_real)?;
            let half: Complex = c_rat(1, 2, w);
            s = &s + &(&complex(fa_re, fa_im) * &half);
            let mut integrand = |x: &Real| -> Option<Value> { term_at(x) };
            let ((ire, iim), ierr) = quad(&mut integrand, &[Point::Finite(trunc_real), Point::PosInf], w)?;
            s = &s + &complex(ire, iim);
            err += ierr.to_f64().value();
        }
        if err < tol {
            let v: Complex = &head + &s;
            let (re, im) = parts(&v);
            return Some(complex(
                re.with_precision(prec).value(),
                im.with_precision(prec).value(),
            ));
        }
        if attempt == 4 {
            return None;
        }
        trunc *= 2;
        wp += wp / 2;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    #[test]
    fn hyp2f1_with_c_minus_a_minus_b_zero_near_one() {
        // 2F1(1, 7/9; 16/9; z) at z = 0.842273333 (c - a - b = 0, the
        // 1 - z transformation perturbed by hypercomb) was 1.99978011...,
        // wrong from the 4th digit, and called reliable; mpmath:
        // 1.99996856801288738762677452567
        let q = |p: i64, d: i64| Basic::from_rational(rat(p, d));
        let z = q(842273333, 1000000000);
        let e = hyper(&[Basic::one(), q(7, 9)], &[q(16, 9)], &z).unwrap();
        let (re, im) = crate::numeric::reliable_complex(&e, 15, &[]).expect("a value");
        assert!((re - 1.999968568012887).abs() < 1e-12, "{re}");
        assert!(im.abs() < 1e-12);
    }
}

// -- the behaviour at the singular point 1 and at infinity

fn yes(e: &Basic, p: Predicate) -> bool {
    crate::core::expr::is(e, p) == Some(true)
}

/// `d.is_integer is False or d.is_positive is True`: no nonpositive integer.
fn no_nonpositive_integer(d: &Basic) -> bool {
    crate::core::expr::is(d, Predicate::integer) == Some(false) || yes(d, Predicate::positive)
}

/// Whether the parameters are real numbers, none of them a nonpositive
/// integer (`_constant_parameters`).
fn constant_parameters(e: &Basic) -> bool {
    hyper_ap(e).iter().chain(hyper_bq(e)).all(|c| {
        c.free_symbols().is_empty() && yes(c, Predicate::real) && yes(c, Predicate::finite) && no_nonpositive_integer(c)
    })
}

/// Whether the function is a 2F1 with symbolic parameters whose excess `c - a -
/// b` is an integer, none of them a number which is a nonpositive integer nor a
/// symbolic integer (the expansion at 1 is then the generic one of DLMF
/// 15.8.10, as Slater's theorem would take it: `hyper((a, b), (a + b,), z)` for
/// `a` a nonpositive integer is a polynomial, its value at 1 finite)
/// (`_generic_gauss`).
fn generic_gauss(e: &Basic) -> PolyResult<bool> {
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    if ap.len() != 2 || bq.len() != 1 {
        return Ok(false);
    }
    if integer_of(&sub(&bq[0], &add(ap)?)?).is_none() {
        return Ok(false);
    }
    for c in ap.iter().chain(bq) {
        if yes(c, Predicate::integer) || crate::core::expr::is(c, Predicate::finite) == Some(false) {
            return Ok(false);
        }
        if c.free_symbols().is_empty()
            && (!yes(c, Predicate::real) || crate::core::expr::is(c, Predicate::integer) != Some(false))
        {
            return Ok(false);
        }
    }
    Ok(ap.iter().chain(bq).any(|c| !c.free_symbols().is_empty()))
}

/// `prod(gamma(b))/prod(gamma(a))` (`_gamma_quotient`).
fn gamma_quotient(e: &Basic) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::gamma;
    let top: Vec<Basic> = hyper_bq(e).iter().map(gamma).collect::<PolyResult<_>>()?;
    let bottom: Vec<Basic> = hyper_ap(e).iter().map(gamma).collect::<PolyResult<_>>()?;
    div(&mul(&top)?, &mul(&bottom)?)
}

fn excess(e: &Basic) -> PolyResult<Basic> {
    sub(&add(hyper_bq(e))?, &add(hyper_ap(e))?)
}

/// Whether the argument `x0` is the singular point 1 of a function with
/// `p = q + 1` which is no polynomial (`_singular_at`).
pub(crate) fn singular_at(e: &Basic, x0: &Basic) -> PolyResult<bool> {
    Ok(hyper_ap(e).len() == hyper_bq(e).len() + 1
        && yes(&sub(x0, &Basic::one())?, Predicate::zero)
        && terminating_value(e)?.is_none())
}

fn has_undefined(e: &Basic, infinities: bool) -> bool {
    e.preorder().iter().any(|n| {
        matches!(n.head(), Head::NaN | Head::ComplexInfinity)
            || (infinities && matches!(n.head(), Head::Infinity | Head::NegativeInfinity))
    })
}

fn has_hypergeometric(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Hyper | Head::MeijerG))
}

/// A function `g(w)` with `hyper(ap, bq, 1 - w)/g(w) -> 1` as `w` tends to
/// 0 from the right, for `p = q + 1` and constant parameters: with
/// `s = sum(bq) - sum(ap)` and `C = prod(gamma(b))/prod(gamma(a))`, the
/// value at 1 for `s > 0` (Gauss for a 2F1), `-C*log(w)` for `s = 0`,
/// `C*gamma(-s)*w**s` for `s < 0` (DLMF 15.4.20-15.4.23, 16.8(ii));
/// `None` when this does not apply or the value is zero
/// (`Hyper.behaviour_at_one`).
pub fn behaviour_at_one(e: &Basic, w: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma;
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    if ap.len() != bq.len() + 1 || !constant_parameters(e) {
        return Ok(None);
    }
    let s: Basic = excess(e)?;
    if yes(&s, Predicate::positive) {
        let value: Basic = if ap.len() == 2 {
            let (a, b, c) = (&ap[0], &ap[1], &bq[0]);
            let (ca, cb) = (sub(c, a)?, sub(c, b)?);
            if !no_nonpositive_integer(&ca) || !no_nonpositive_integer(&cb) {
                return Ok(None);
            }
            div(&mul(&[gamma(c)?, gamma(&s)?])?, &mul(&[gamma(&ca)?, gamma(&cb)?])?)?
        } else {
            let node: Basic = hyper_node(ap.to_vec(), bq.to_vec(), Basic::one());
            let closed: Basic = crate::simplify::hyperexpand::hyperexpand(
                &node,
                false,
                crate::simplify::hyperexpand::Rewrite::Default,
                None,
            )?;
            if has_hypergeometric(&closed) || has_undefined(&closed, true) || has_polar(&closed) {
                node
            } else {
                closed
            }
        };
        if ap.iter().chain(bq).all(|c| yes(c, Predicate::positive)) {
            // a sum of positive terms, the first of them 1
            return Ok(Some(value));
        }
        // within a time: mpmath sums the series at 1 by extrapolation
        let number: Option<(f64, f64)> =
            crate::timeout::attempt_within(Some(3.0), || Ok(crate::numeric::reliable_complex(&value, 20, &[])))?
                .flatten();
        return Ok(match number {
            Some((re, im)) if re.hypot(im) >= 1e-12 => Some(value),
            _ => None,
        });
    }
    if yes(&s, Predicate::zero) {
        let log_w: Basic = crate::functions::elementary::exponential::log(w)?;
        return Ok(Some(mul(&[Basic::negative_one(), gamma_quotient(e)?, log_w])?));
    }
    if yes(&s, Predicate::negative) {
        let minus: Basic = crate::core::mul::neg(&s)?;
        return Ok(Some(mul(&[
            gamma_quotient(e)?,
            gamma(&minus)?,
            crate::core::power::pow(w, &s)?,
        ])?));
    }
    Ok(None)
}

/// A function `g(t)` with `hyper(ap, bq, -t)/g(t) -> 1` as `t` tends to
/// `+oo`, for constant parameters and `p >= q - 1`: the residue of the
/// Barnes integral at its first pole (DLMF 15.8.2, 16.11(ii));
/// `None` when this does not apply (`Hyper.behaviour_at_minus_infinity`).
pub fn behaviour_at_minus_infinity(e: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    let (p, q) = (ap.len(), bq.len());
    if p + 1 == q && p > 0 && constant_parameters(e) {
        let nu: Basic = div(
            &add(&[
                sub(&add(ap)?, &add(bq)?)?,
                Basic::from_rational(crate::numbers::rat(1, 2)),
            ])?,
            &int(2),
        )?;
        for a in ap {
            if !yes(&add(&[nu.clone(), a.clone()])?, Predicate::negative) {
                return Ok(None);
            }
        }
    }
    algebraic_at_minus_infinity(e, t)
}

/// The leading term of the algebraic part of the expansion at `-oo`
/// ([`behaviour_at_minus_infinity`], which gives it where it leads)
/// (`Hyper._algebraic_at_minus_infinity`).
fn algebraic_at_minus_infinity(e: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::combinatorial::factorials::factorial;
    use crate::functions::special::gamma_functions::gamma;
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    let (p, q) = (ap.len(), bq.len());
    if p == 0 || p + 1 < q || !constant_parameters(e) {
        return Ok(None);
    }
    let mut least: Basic = ap[0].clone();
    for a in &ap[1..] {
        match crate::core::expr::is(&sub(&least, a)?, Predicate::positive) {
            None => return Ok(None),
            Some(true) => least = a.clone(),
            Some(false) => {}
        }
    }
    let mut m: i64 = 0;
    let mut others: Vec<Basic> = Vec::new();
    for a in ap {
        match crate::core::expr::is(&sub(a, &least)?, Predicate::zero) {
            None => return Ok(None),
            Some(true) => m += 1,
            Some(false) => others.push(a.clone()),
        }
    }
    let gaps: Vec<Basic> = bq.iter().map(|b| sub(b, &least)).collect::<PolyResult<_>>()?;
    if !gaps.iter().all(no_nonpositive_integer) {
        return Ok(None);
    }
    let mut top: Vec<Basic> = vec![gamma_quotient(e)?, gamma(&least)?];
    for a in &others {
        top.push(gamma(&sub(a, &least)?)?);
    }
    let bottom: Vec<Basic> = gaps.iter().map(gamma).collect::<PolyResult<_>>()?;
    let coefficient: Basic = div(&mul(&top)?, &mul(&bottom)?)?;
    let log_t: Basic = crate::functions::elementary::exponential::log(t)?;
    Ok(Some(mul(&[
        coefficient,
        crate::core::power::pow(t, &crate::core::mul::neg(&least)?)?,
        crate::core::power::pow(&log_t, &int(m - 1))?,
        div(&Basic::one(), &factorial(&int(m - 1))?)?,
    ])?))
}

/// A function `g(z)` with `hyper(ap, bq, z)/g(z) -> 1` as `z` tends to
/// `+oo`, for constant parameters and `p <= q` (DLMF 16.11.5, 16.11.9);
/// `None` when this does not apply (`Hyper.behaviour_at_plus_infinity`).
pub fn behaviour_at_plus_infinity(e: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::power::pow;
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    let (p, q) = (ap.len(), bq.len());
    if p > q || !constant_parameters(e) {
        return Ok(None);
    }
    let kappa: Basic = int((q - p + 1) as i64);
    let kappa_less: Basic = sub(&kappa, &Basic::one())?;
    let nu: Basic = add(&[sub(&add(ap)?, &add(bq)?)?, div(&kappa_less, &int(2))?])?;
    let two_pi: Basic = mul(&[int(2), Basic::pi()])?;
    let exponent: Basic = mul(&[kappa.clone(), pow(z, &div(&Basic::one(), &kappa)?)?])?;
    Ok(Some(mul(&[
        gamma_quotient(e)?,
        pow(&two_pi, &div(&crate::core::mul::neg(&kappa_less)?, &int(2))?)?,
        pow(&kappa, &Basic::from_rational(crate::numbers::rat(-1, 2)))?,
        crate::functions::elementary::exponential::exp(&exponent)?,
        pow(z, &div(&nu, &kappa)?)?,
    ])?))
}

/// The leading term of the exponential part of the expansion of
/// `hyper(ap, bq, -t)` as `t` tends to `+oo`, for constant parameters and
/// `p <= q - 1`: with `kappa = q - p + 1`,
/// `nu = sum(ap) - sum(bq) + (kappa - 1)/2` and `theta = pi/kappa`, the sum of the two conjugate
/// exponential expansions (DLMF 16.11.8, 16.11.9, with 16.11.3),
///
/// `2*C*(2*pi)**((1 - kappa)/2)*kappa**(-1/2)*t**(nu/kappa)*exp(kappa*t**(1/kappa)*cos(theta))*cos(kappa*t**(1/kappa)*sin(theta) + nu*theta)`
///
/// (`C*t**(nu/2)*cos(2*sqrt(t) + pi*nu/2)/sqrt(pi)` for `p = q - 1`, a
/// wave: `gamma(b)*t**((1 - b)/2)*besselj(b - 1, 2*sqrt(t))` for a 0F1).
/// The function is this plus its algebraic part
/// ([`behaviour_at_minus_infinity`], of the order `t**(-a)` with `a` the
/// least upper parameter) plus terms of a lower order than the envelope
/// `t**(nu/kappa)*exp(...)` of the wave
/// (`Hyper.oscillation_at_minus_infinity`).
pub fn oscillation_at_minus_infinity(e: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::power::pow;
    use crate::functions::elementary::trigonometric::{cos, sin};
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    let (p, q) = (ap.len(), bq.len());
    if p + 1 > q || !constant_parameters(e) {
        return Ok(None);
    }
    let kappa: Basic = int((q - p + 1) as i64);
    let half_less: Basic = div(&sub(&kappa, &int(1))?, &int(2))?;
    let nu: Basic = add(&[sub(&add(ap)?, &add(bq)?)?, half_less])?;
    let theta: Basic = div(&Basic::pi(), &kappa)?;
    let root: Basic = pow(t, &div(&int(1), &kappa)?)?;
    let kappa_root: Basic = mul(&[kappa.clone(), root])?;
    let two_pi: Basic = mul(&[int(2), Basic::pi()])?;
    Ok(Some(mul(&[
        int(2),
        gamma_quotient(e)?,
        pow(&two_pi, &div(&sub(&int(1), &kappa)?, &int(2))?)?,
        pow(&kappa, &Basic::from_rational(crate::numbers::rat(-1, 2)))?,
        pow(t, &div(&nu, &kappa)?)?,
        crate::functions::elementary::exponential::exp(&mul(&[kappa_root.clone(), cos(&theta)?])?)?,
        cos(&add(&[mul(&[kappa_root, sin(&theta)?])?, mul(&[nu, theta])?])?)?,
    ])?))
}

/// A function `g(t)` with `hyper(ap, bq, -t) = g(t) + o(E(t))` as `t`
/// tends to `+oo`, `E` the envelope of the exponential part
/// ([`oscillation_at_minus_infinity`]), where that part is not of a lower
/// order than the algebraic one: the exponential part for `p <= q - 2` (it
/// grows) and for `p = q - 1` when `nu/2 > -a`, `a` the least upper
/// parameter (or there is none); the sum of both for `nu/2 = -a` and a
/// simple `a`. `None` otherwise (the algebraic part leads, see
/// [`behaviour_at_minus_infinity`]) (`Hyper.wave_at_minus_infinity`).
pub fn wave_at_minus_infinity(e: &Basic, t: &Basic) -> PolyResult<Option<Basic>> {
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    let (p, q) = (ap.len(), bq.len());
    let Some(wave) = oscillation_at_minus_infinity(e, t)? else {
        return Ok(None);
    };
    if p + 1 < q || p == 0 {
        return Ok(Some(wave));
    }
    let nu: Basic = add(&[sub(&add(ap)?, &add(bq)?)?, Basic::half()])?;
    let mut least: Basic = ap[0].clone();
    for a in &ap[1..] {
        match crate::core::expr::is(&sub(&least, a)?, Predicate::positive) {
            None => return Ok(None),
            Some(true) => least = a.clone(),
            Some(false) => {}
        }
    }
    let above: Basic = add(&[div(&nu, &int(2))?, least.clone()])?;
    if yes(&above, Predicate::positive) {
        return Ok(Some(wave));
    }
    if yes(&above, Predicate::zero) {
        let mut simple: usize = 0;
        for a in ap {
            if crate::core::expr::is(&sub(a, &least)?, Predicate::zero) != Some(false) {
                simple += 1;
            }
        }
        if simple == 1 {
            return Ok(match algebraic_at_minus_infinity(e, t)? {
                None => None,
                Some(algebraic) => Some(add(&[algebraic, wave])?),
            });
        }
    }
    Ok(None)
}

// -- the expansion at the singular point 1

/// Whether `e` is an `Integer` node which is not positive
/// (`_nonpositive_integer`).
fn nonpositive_integer_node(e: &Basic) -> bool {
    integer_of(e).is_some_and(|v| v <= Int::ZERO)
}

/// `1/gamma(e)`, which is 0 at the poles of the gamma function
/// (`_reciprocal_gamma`).
fn reciprocal_gamma(e: &Basic) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::gamma;
    if nonpositive_integer_node(e) {
        return Ok(int(0));
    }
    div(&Basic::one(), &gamma(e)?)
}

/// The parameters without those common to the two lists (but for the
/// nonpositive integers, at which the series ends, as in [`hyper`])
/// (`_cancelled`).
fn cancelled(ap: &[Basic], bq: &[Basic]) -> (Vec<Basic>, Vec<Basic>) {
    let mut upper: Vec<Basic> = ap.to_vec();
    let mut lower: Vec<Basic> = Vec::new();
    for b in bq {
        let common: Option<usize> = upper.iter().position(|a| a == b);
        if let Some(k) = common.filter(|_| !nonpositive_integer_node(b)) {
            upper.remove(k);
        } else {
            lower.push(b.clone());
        }
    }
    (upper, lower)
}

/// The parameters of a value at 1 which was asked (`_UNIT_VALUES`'s keys).
#[derive(Clone, PartialEq, Eq, Hash)]
struct UnitKey {
    ap: Vec<Basic>,
    bq: Vec<Basic>,
}

thread_local! {
    /// The values at 1 which were asked (the closed forms are searched
    /// within a time, once) (`_UNIT_VALUES`).
    static UNIT_VALUES: std::cell::RefCell<std::collections::HashMap<UnitKey, Basic>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// `hyper(ap, bq, 1)` for `p = q + 1` and a positive excess: by Gauss's
/// theorem for a 2F1, in the closed form of `hyperexpand` when it has one
/// with the value of the series, else the node at 1 (`_unit_value`).
pub(crate) fn unit_value(ap: &[Basic], bq: &[Basic]) -> PolyResult<Basic> {
    let key: UnitKey = UnitKey {
        ap: ap.to_vec(),
        bq: bq.to_vec(),
    };
    if let Some(known) = UNIT_VALUES.with(|u| u.borrow().get(&key).cloned()) {
        return Ok(known);
    }
    let known: Basic = unit_value_uncached(ap, bq)?;
    UNIT_VALUES.with(|u| {
        let mut u = u.borrow_mut();
        if u.len() > 1024 {
            u.clear();
        }
        u.insert(key, known.clone());
    });
    Ok(known)
}

fn unit_value_uncached(ap: &[Basic], bq: &[Basic]) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::gamma;
    if ap.iter().any(|a| yes(a, Predicate::zero)) {
        return Ok(Basic::one());
    }
    let (ap, bq) = cancelled(ap, bq);
    if ap.len() == 1 {
        // (1 - z)**(-a) with a < 0
        return Ok(int(0));
    }
    if ap.len() == 2 && bq.len() == 1 {
        let (a, b, c) = (&ap[0], &ap[1], &bq[0]);
        let gauss: Basic = mul(&[
            gamma(c)?,
            gamma(&sub(c, &add(&[a.clone(), b.clone()])?)?)?,
            reciprocal_gamma(&sub(c, a)?)?,
            reciprocal_gamma(&sub(c, b)?)?,
        ])?;
        // (a quotient of gamma functions which is a rational number as this number: gamma(2/3)/gamma(5/3))
        let simpler: Basic = crate::simplify::gammasimp::gammasimp(&gauss)?;
        return Ok(if rational_of(&simpler).is_some() {
            simpler
        } else {
            gauss
        });
    }
    let node: Basic = hyper_node(ap, bq, Basic::one());
    if let Some(polynomial) = terminating_value(&node)? {
        return Ok(polynomial);
    }
    // (within a time: the plans of hyperexpand between parameters far apart take 4 s each, and find nothing)
    let value: Option<Basic> = crate::timeout::attempt_within(Some(1.5), || {
        crate::simplify::hyperexpand::hyperexpand(&node, false, crate::simplify::hyperexpand::Rewrite::Default, None)
    })?;
    let Some(value) = value else {
        return Ok(node);
    };
    if value == node || has_hypergeometric(&value) || has_undefined(&value, true) || has_polar(&value) {
        return Ok(node);
    }
    // (within a time: mpmath sums the series at 1 by extrapolation)
    let number: Option<(f64, f64)> =
        crate::timeout::attempt_within(Some(3.0), || Ok(crate::numeric::reliable_complex(&node, 20, &[])))?.flatten();
    let other: Option<(f64, f64)> =
        crate::timeout::attempt_within(Some(3.0), || Ok(crate::numeric::reliable_complex(&value, 20, &[])))?.flatten();
    match (number, other) {
        (Some(number), Some(other)) => {
            let difference: f64 = (number.0 - other.0).hypot(number.1 - other.1);
            if difference > 1e-12 * (1.0 + number.0.hypot(number.1)) {
                Ok(node)
            } else {
                Ok(value)
            }
        }
        _ => Ok(node),
    }
}

/// `ceiling(n)` (`_ceiling`).
fn ceiling(n: &crate::numbers::Rat) -> i64 {
    let floor: Int = crate::numbers::div_floor(&(-numer(n)), &denom(n));
    i64::try_from(&(-floor)).expect("a small integer")
}

use crate::functions::special::hyper_at_one::Expansion;

/// The terms of the exponents below `n` of the expansion of `hyper((a,
/// b), (c,), 1 - w)` at `w = 0` ([`expansion_at_one`]), `a` and `b` no
/// nonpositive integers (`_gauss_at_one`).
fn gauss_at_one(a: &Basic, b: &Basic, c: &Basic, w: &Basic, n: &crate::numbers::Rat) -> PolyResult<Option<Expansion>> {
    use crate::core::power::pow;
    use crate::functions::combinatorial::factorials::{factorial, rf};
    use crate::functions::elementary::exponential::log;
    use crate::functions::special::gamma_functions::{digamma, gamma};
    let one: Basic = Basic::one();
    let s: Basic = sub(c, &add(&[a.clone(), b.clone()])?)?;
    let top: i64 = ceiling(n);
    let n_basic: Basic = Basic::from_rational(n.clone());
    let mut terms: Vec<Basic> = Vec::new();
    if crate::core::expr::is(&s, Predicate::integer) == Some(false) {
        // DLMF 15.8.4 (the connection formula between the solutions at 0 and at 1)
        let regular: Basic = if yes(&s, Predicate::positive) {
            unit_value(&[a.clone(), b.clone()], std::slice::from_ref(c))?
        } else {
            mul(&[
                gamma(c)?,
                gamma(&s)?,
                reciprocal_gamma(&sub(c, a)?)?,
                reciprocal_gamma(&sub(c, b)?)?,
            ])?
        };
        let singular: Basic = div(
            &mul(&[gamma(c)?, gamma(&crate::core::mul::neg(&s)?)?])?,
            &mul(&[gamma(a)?, gamma(b)?])?,
        )?;
        for k in 0..top.max(0) {
            let index: Basic = int(k);
            terms.push(mul(&[
                regular.clone(),
                rf(a, &index)?,
                rf(b, &index)?,
                pow(w, &index)?,
                div(&one, &mul(&[rf(&sub(&one, &s)?, &index)?, factorial(&index)?])?)?,
            ])?);
        }
        for k in 0..65 {
            let index: Basic = int(k);
            let fits: Option<bool> =
                crate::core::expr::is(&sub(&n_basic, &add(&[s.clone(), index.clone()])?)?, Predicate::positive);
            match fits {
                None => return Ok(None),
                Some(false) => {
                    return Ok(Some(Expansion {
                        terms: add(&terms)?,
                        logarithmic: false,
                    }))
                }
                Some(true) => {}
            }
            terms.push(mul(&[
                singular.clone(),
                rf(&sub(c, a)?, &index)?,
                rf(&sub(c, b)?, &index)?,
                pow(w, &add(&[s.clone(), index.clone()])?)?,
                div(
                    &one,
                    &mul(&[rf(&add(&[one.clone(), s.clone()])?, &index)?, factorial(&index)?])?,
                )?,
            ])?);
        }
        return Ok(None);
    }
    if !is_integer_node(&s) {
        return Ok(None);
    }
    let m: i64 = match integer_of(&s).and_then(|v| i64::try_from(&v).ok()) {
        Some(m) => m,
        None => return Ok(None),
    };
    if m < 0 {
        // Euler's transformation: (1 - z)**s*hyper((c - a, c - b), (c,), z), of the excess -s
        let (first, second) = (sub(c, a)?, sub(c, b)?);
        if nonpositive_integer_node(&first) || nonpositive_integer_node(&second) {
            let node: Basic = hyper_node(vec![first, second], vec![c.clone()], sub(&one, w)?);
            return Ok(match terminating_value(&node)? {
                None => None,
                Some(polynomial) => Some(Expansion {
                    terms: crate::core::function::expand_method(&mul(&[pow(w, &int(m))?, polynomial])?)?,
                    logarithmic: false,
                }),
            });
        }
        let shifted: crate::numbers::Rat = n.clone() - crate::numbers::rat(m, 1);
        return Ok(match gauss_at_one(&first, &second, c, w, &shifted)? {
            None => None,
            Some(inner) => Some(Expansion {
                terms: crate::core::function::expand_method(&mul(&[pow(w, &int(m))?, inner.terms])?)?,
                logarithmic: inner.logarithmic,
            }),
        });
    }
    // DLMF 15.8.10: the excess is the integer m >= 0
    let start: Basic = div(
        &gamma(c)?,
        &mul(&[
            gamma(&add(&[a.clone(), s.clone()])?)?,
            gamma(&add(&[b.clone(), s.clone()])?)?,
        ])?,
    )?;
    for k in 0..m.min(top).max(0) {
        let index: Basic = int(k);
        terms.push(mul(&[
            start.clone(),
            rf(a, &index)?,
            rf(b, &index)?,
            factorial(&int(m - k - 1))?,
            pow(&crate::core::mul::neg(w)?, &index)?,
            div(&one, &factorial(&index)?)?,
        ])?);
    }
    let coefficient: Basic = div(&gamma(c)?, &mul(&[gamma(a)?, gamma(b)?])?)?;
    for k in 0..(top - m).max(0) {
        let index: Basic = int(k);
        let bracket: Basic = add(&[
            log(w)?,
            crate::core::mul::neg(&digamma(&int(k + 1))?)?,
            crate::core::mul::neg(&digamma(&int(k + m + 1))?)?,
            digamma(&add(&[a.clone(), int(k + m)])?)?,
            digamma(&add(&[b.clone(), int(k + m)])?)?,
        ])?;
        terms.push(mul(&[
            int(if m % 2 == 0 { -1 } else { 1 }),
            coefficient.clone(),
            rf(&add(&[a.clone(), s.clone()])?, &index)?,
            rf(&add(&[b.clone(), s.clone()])?, &index)?,
            pow(w, &int(m + k))?,
            bracket,
            div(&one, &mul(&[factorial(&index)?, factorial(&int(k + m))?])?)?,
        ])?);
    }
    Ok(Some(Expansion {
        terms: add(&terms)?,
        logarithmic: true,
    }))
}

/// The value of the function when its argument is 1, `p = q + 1`, the
/// parameters are constant and the excess `sum(bq) - sum(ap)` is positive
/// (the series converges): Gauss's sum for a 2F1, the closed form of
/// `hyperexpand` when it has one, else the node itself; `None` otherwise.
/// The constant term of [`expansion_at_one`] in the same form
/// (`Hyper.value_at_one`).
pub fn value_at_one(e: &Basic) -> PolyResult<Option<Basic>> {
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    if e.args()[2] != Basic::one() || ap.len() != bq.len() + 1 || !constant_parameters(e) {
        return Ok(None);
    }
    if !yes(&excess(e)?, Predicate::positive) {
        return Ok(None);
    }
    Ok(Some(unit_value(ap, bq)?))
}

/// The terms `c*w**e*log(w)**j` with `e < n` of the expansion of
/// `hyper(ap, bq, 1 - w)` at `w = 0`, for `p = q + 1` and constant
/// parameters (the rest is of the order `w**n*log(w)`, of the order `w**n`
/// when the excess is no integer); `None` when they are not all known
/// (`Hyper.expansion_at_one`; see the Python docstring for the formulas:
/// DLMF 15.8.4 and 15.8.10 for a 2F1, the derivatives at 1 and Bühring's
/// constant for `p > 2`, and for rational parameters every term from the
/// differential equation in `hyper_at_one`, with the constant `1 +
/// C*Sum(g(n) - 1/n, (n, 1, oo))` of the function of the excess 0 for `p >
/// 3` and an integer excess, `g` the quotient of gamma functions of its
/// coefficients). With a negative `w` (the argument on the
/// cut beyond 1) the powers and logarithms of `w` have their principal
/// values: the function there is the limit from below the cut.
pub fn expansion_at_one(e: &Basic, w: &Basic, n: &crate::numbers::Rat) -> PolyResult<Option<Basic>> {
    Ok(expansion_at_one_of(e, w, n)?.map(|expansion| expansion.terms))
}

/// [`expansion_at_one`] with the kind of the rest. At `n = s` for an
/// integer excess `s >= 0` and `p > 2` the term of `w**s*log(w)` is given
/// too, the rest being of the order `w**s` (`Hyper._expansion_at_one`).
fn expansion_at_one_of(e: &Basic, w: &Basic, n: &crate::numbers::Rat) -> PolyResult<Option<Expansion>> {
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    if ap.len() != bq.len() + 1 {
        return Ok(None);
    }
    if !constant_parameters(e) {
        if generic_gauss(e)? {
            // (series round, task AS2) symbolic parameters, generic: DLMF 15.8.10 for an integer excess
            return gauss_at_one(&ap[0], &ap[1], &bq[0], w, n);
        }
        return Ok(None);
    }
    let (upper, lower) = cancelled(ap, bq);
    if upper.len() < ap.len() {
        if upper.len() == 1 {
            // (1 - z)**(-a)
            let minus: Basic = crate::core::mul::neg(&upper[0])?;
            let fits: bool = yes(&sub(&Basic::from_rational(n.clone()), &minus)?, Predicate::positive);
            let terms: Basic = if fits {
                crate::core::power::pow(w, &minus)?
            } else {
                int(0)
            };
            return Ok(Some(Expansion {
                terms,
                logarithmic: false,
            }));
        }
        return expansion_at_one_of(&hyper_node(upper, lower, e.args()[2].clone()), w, n);
    }
    let mut expansion: Option<Expansion> = first_terms_at_one(e, w, n)?;
    if expansion.is_none() && ap.len() > 2 {
        let rational_upper: Vec<Basic> = ap.iter().filter(|a| rational_of(a).is_some()).cloned().collect();
        let rational_lower: Vec<Basic> = bq.iter().filter(|b| rational_of(b).is_some()).cloned().collect();
        if rational_upper.len() == ap.len() && rational_lower.len() == bq.len() {
            // every term, from the differential equation
            expansion =
                crate::functions::special::hyper_at_one::frobenius_at_one(&rational_upper, &rational_lower, w, n)?;
        }
    }
    Ok(expansion)
}

/// The terms of [`expansion_at_one_of`] which have a formula of their own
/// (`Hyper._first_terms_at_one`).
fn first_terms_at_one(e: &Basic, w: &Basic, n: &crate::numbers::Rat) -> PolyResult<Option<Expansion>> {
    use crate::core::power::pow;
    use crate::functions::combinatorial::factorials::{factorial, rf};
    use crate::functions::elementary::exponential::log;
    use crate::functions::special::gamma_functions::{digamma, gamma};
    let (ap, bq) = (hyper_ap(e), hyper_bq(e));
    if ap.len() != bq.len() + 1 || !constant_parameters(e) {
        return Ok(None);
    }
    if ap.len() == 2 {
        return gauss_at_one(&ap[0], &ap[1], &bq[0], w, n);
    }
    let one: Basic = Basic::one();
    let n_basic: Basic = Basic::from_rational(n.clone());
    let s: Basic = excess(e)?;
    let top: i64 = ceiling(n);
    let quotient: Basic = gamma_quotient(e)?;
    let mut terms: Vec<Basic> = Vec::new();
    let mut taylor: bool = false;
    let mut logarithmic: bool = false;
    if crate::core::expr::is(&s, Predicate::integer) == Some(false) {
        let fits: Option<bool> = crate::core::expr::is(&sub(&n_basic, &s)?, Predicate::positive);
        let positive: Option<bool> = crate::core::expr::is(&s, Predicate::positive);
        let (Some(positive), Some(fits)) = (positive, fits) else {
            return Ok(None);
        };
        if positive {
            // the first term which is not known is the one of w**(floor(s) + 1) of R
            if !yes(&sub(&add(&[s.clone(), one.clone()])?, &int(top))?, Predicate::positive) {
                return Ok(None);
            }
            taylor = true;
        } else if !(numer(n) <= Int::ZERO
            && yes(
                &sub(&add(&[s.clone(), one.clone()])?, &n_basic)?,
                Predicate::nonnegative,
            ))
        {
            // w**(s + 1) of S, or the constant of R
            return Ok(None);
        }
        if fits {
            terms.push(mul(&[
                quotient.clone(),
                gamma(&crate::core::mul::neg(&s)?)?,
                pow(w, &s)?,
            ])?);
        }
    } else if is_integer_node(&s) {
        let Some(m) = integer_of(&s).and_then(|v| i64::try_from(&v).ok()) else {
            return Ok(None);
        };
        if m >= 0 && n_basic == s {
            terms.push(mul(&[
                int(if m % 2 == 0 { -1 } else { 1 }),
                quotient.clone(),
                pow(w, &int(m))?,
                log(w)?,
                div(&one, &factorial(&s)?)?,
            ])?);
            taylor = true;
        } else if m > 0 {
            if top > m {
                return Ok(None);
            }
            taylor = true;
            logarithmic = true;
        } else if m == 0 {
            if top > 1 {
                return Ok(None);
            }
            logarithmic = true;
            if top == 1 {
                if ap.len() != 3 {
                    return Ok(None);
                }
                let mut last: Basic = ap[0].clone();
                for a in &ap[1..] {
                    if yes(&sub(a, &last)?, Predicate::positive) {
                        last = a.clone();
                    }
                }
                if !yes(&last, Predicate::positive) {
                    return Ok(None);
                }
                let mut others: Vec<Basic> = ap.to_vec();
                let position: usize = others.iter().position(|a| *a == last).expect("an element");
                others.remove(position);
                let (u, v) = (sub(&bq[0], &last)?, sub(&bq[1], &last)?);
                let mut series: Basic = int(0);
                if !yes(&u, Predicate::zero) && !yes(&v, Predicate::zero) {
                    let value: Basic = unit_value(
                        &[
                            add(&[u.clone(), one.clone()])?,
                            add(&[v.clone(), one.clone()])?,
                            one.clone(),
                            one.clone(),
                        ],
                        &[
                            add(&[others[0].clone(), one.clone()])?,
                            add(&[others[1].clone(), one.clone()])?,
                            int(2),
                        ],
                    )?;
                    series = mul(&[u, v, value, div(&one, &mul(&[others[0].clone(), others[1].clone()])?)?])?;
                }
                let constant: Basic = add(&[
                    mul(&[int(2), digamma(&one)?])?,
                    crate::core::mul::neg(&digamma(&others[0])?)?,
                    crate::core::mul::neg(&digamma(&others[1])?)?,
                    series,
                ])?;
                terms.push(mul(&[
                    quotient.clone(),
                    add(&[crate::core::mul::neg(&log(w)?)?, constant])?,
                ])?);
            }
        } else {
            if top > m + 1 {
                return Ok(None);
            }
            logarithmic = true;
            if top == m + 1 {
                terms.push(mul(&[
                    quotient.clone(),
                    gamma(&crate::core::mul::neg(&s)?)?,
                    pow(w, &s)?,
                ])?);
            }
        }
    } else {
        return Ok(None);
    }
    if taylor {
        for k in 0..top.max(0) {
            let index: Basic = int(k);
            let upper: Vec<Basic> = ap
                .iter()
                .map(|a| add(&[a.clone(), index.clone()]))
                .collect::<PolyResult<_>>()?;
            let lower: Vec<Basic> = bq
                .iter()
                .map(|b| add(&[b.clone(), index.clone()]))
                .collect::<PolyResult<_>>()?;
            let value: Basic = unit_value(&upper, &lower)?;
            let mut factors: Vec<Basic> = vec![value, pow(&crate::core::mul::neg(w)?, &index)?];
            for a in ap {
                factors.push(rf(a, &index)?);
            }
            let mut bottom: Vec<Basic> = vec![factorial(&index)?];
            for b in bq {
                bottom.push(rf(b, &index)?);
            }
            factors.push(div(&one, &mul(&bottom)?)?);
            terms.push(mul(&factors)?);
        }
    }
    Ok(Some(Expansion {
        terms: add(&terms)?,
        logarithmic,
    }))
}

/// The series in `x` where the argument tends to the singular point 1,
/// from the expansion in `w = 1 - argument` ([`expansion_at_one`]) to the
/// order asked, `O(x**n)` or `O(x**n*log(x))` (never less: a caller which
/// asks for more terms until they do not cancel gets them or the refusal);
/// `None` when the terms are not known that far (`Hyper._nseries_at_one`).
pub(crate) fn nseries_at_one(
    e: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::core::power::pow;
    let w: Basic = sub(&Basic::one(), &e.args()[2])?;
    let exponent: Basic = match crate::core::series::leadterm(&w, x, logx, cdir) {
        Ok((_, exponent)) => exponent,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(exponent) = rational_of(&exponent) else {
        return Ok(None);
    };
    if numer(&exponent) <= Int::ZERO {
        return Ok(None);
    }
    let bound: crate::numbers::Rat = crate::numbers::rat_from_parts(Int::from(n) * denom(&exponent), numer(&exponent));
    let v: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
    let Some(expansion) = expansion_at_one_of(e, &v, &bound)? else {
        return Ok(None);
    };
    let power: Basic = pow(x, &int(n))?;
    let rest: Basic = if expansion.logarithmic && logx.is_none() {
        let log_x: Basic = crate::functions::elementary::exponential::log(x)?;
        crate::core::order::order(&mul(&[power, log_x])?, &[(x.clone(), int(0))])?
    } else {
        crate::core::order::order(&power, &[(x.clone(), int(0))])?
    };
    let terms: Basic = crate::core::subs::subs(&expansion.terms, &v, &w)?;
    if !terms.free_symbols().contains(x) {
        return Ok(Some(add(&[terms, rest])?));
    }
    let series: Basic = crate::core::series::eval_nseries(&terms, x, n, logx, cdir)?;
    Ok(Some(add(&[series, rest])?))
}

/// The leading term in `x` where the argument tends to 1, from the first
/// terms of [`expansion_at_one`] (the logarithm and the constant for the
/// excess 0; on the cut beyond 1 too); `None` when they are not known or
/// vanish (`Hyper._leading_term_at_one`).
pub(crate) fn leading_term_at_one(
    e: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    let s: Basic = excess(e)?;
    let bound: Basic = if yes(&s, Predicate::nonnegative) {
        Basic::one()
    } else if yes(&s, Predicate::negative) {
        let next: Basic = add(&[s.clone(), Basic::one()])?;
        if yes(&next, Predicate::positive) {
            int(0)
        } else {
            next
        }
    } else {
        return Ok(None);
    };
    let Some(bound) = rational_of(&bound) else {
        return Ok(None);
    };
    let v: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
    let Some(expansion) = expansion_at_one(e, &v, &bound)? else {
        return Ok(None);
    };
    if yes(&expansion, Predicate::zero) {
        return Ok(None);
    }
    let terms: Basic = crate::core::subs::subs(&expansion, &v, &sub(&Basic::one(), &e.args()[2])?)?;
    if !terms.free_symbols().contains(x) {
        return Ok(if crate::core::expr::is(&terms, Predicate::zero) != Some(false) {
            None
        } else {
            Some(terms)
        });
    }
    Ok(Some(crate::core::series::as_leading_term(
        &terms,
        std::slice::from_ref(x),
        logx,
        cdir,
    )?))
}
