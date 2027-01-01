//! Expansions of the incomplete gamma functions as both arguments go to
//! `+oo` together (`uppergamma(x + 1, x)`, `lowergamma(x, 2*x)` at
//! `x = oo`), for the series and the leading terms of `uppergamma` and
//! `lowergamma`. Port of
//! `sympy_extras/functions/special/_incomplete_gamma_uniform.py`.
//!
//! The regime is read from `tau`, the limit of `(z - a)/sqrt(2*a)`:
//!
//! - `tau = +oo` or `-oo` (the argument `z` leaves the parameter `a`
//!   by more than `sqrt(a)`, in particular `z/a` tends to a number other
//!   than 1): the expansions in powers of `a/(z - a)**2` (DLMF 8.11.6,
//!   8.11.7):
//!
//!   ```text
//!   uppergamma(a, z) = z**a*exp(-z)/(z - a)*sum((-a)**k*b_k(lambda)/(z - a)**(2*k))    (z > a)
//!   lowergamma(a, z) = -z**a*exp(-z)/(z - a)*sum(...)                                 (z < a)
//!   ```
//!
//!   whose terms decrease as the powers of `(a + z)/(z - a)**2` (as those of
//!   `a/(z - a)**2` for a bounded `lambda`, of `1/z` as `lambda`
//!   grows: `b_k` is `k!*lambda**k` plus lower powers)
//!
//!   with `lambda = z/a`, `b_0 = 1`, `b_k = lambda*(1 - lambda)*b_(k-1)' +
//!   (2*k - 1)*lambda*b_(k-1)` (8.11.9); the other function is `gamma(a)`
//!   (Stirling's series) minus it (8.2.3). The derivation (Watson's lemma on
//!   `int_0^oo exp(-(z - a)*u - a*(u**2/2 - u**3/3 + ...))`) holds as long
//!   as `a/(z - a)**2` tends to 0, which is what `tau = +-oo` says.
//! - `tau` finite (the transition region): Temme's normal variable
//!   `eta`, `eta**2/2 = lambda - 1 - log(lambda)` with the sign of
//!   `lambda - 1` (DLMF 8.12.1), turns the integral into `a**a*exp(-a)*
//!   int_eta^oo exp(-a*u**2/2)*f(u) du` with `f(u) = u/s(u)`, `s` the
//!   inverse of `u**2/2 = s - log(1 + s)` (Temme's representation behind
//!   8.12.3-8.12.8). Integrating the power series of `f` term by term
//!   gives, with `w = eta*sqrt(a/2)` (tending to `tau`):
//!
//!   ```text
//!   uppergamma(a, z) = a**(a - 1/2)*exp(-a)*sum(f_j*a**(-j/2)*I_j(sqrt(2)*w))
//!   lowergamma(a, z) = a**(a - 1/2)*exp(-a)*sum(f_j*a**(-j/2)*(-1)**j*I_j(-sqrt(2)*w))
//!   ```
//!
//!   where `I_j(t) = int_t^oo exp(-v**2/2)*v**j dv`: `I_0(t) =
//!   sqrt(pi/2)*erfc(t/sqrt(2))`, `I_1(t) = exp(-t**2/2)`, `I_j(t) =
//!   t**(j - 1)*exp(-t**2/2) + (j - 1)*I_(j-2)(t)`. `f = 1 - u/3 + u**2/12 -
//!   2*u**3/135 + ...`, and the first terms at `w = 0` are those of
//!   `uppergamma(a, a) = a**(a - 1)*exp(-a)*(sqrt(pi/2)*sqrt(a) - 1/3 +
//!   sqrt(2*pi)/(24*sqrt(a)) + ...)` (8.11.12). The expansion is uniform in
//!   `w` on bounded sets; both functions are written as their own sums,
//!   so that neither is a difference of two large numbers.
//!
//! The coefficients `f_j` and those of `eta` as a series in `lambda -
//! 1` are computed exactly (reversion of power series over the rationals).
//! `None` is returned (the caller refuses) when an argument is not real for
//! a real variable, does not tend to `+oo`, or when `tau` or the leading
//! powers are not found.
//!
//! References
//! ==========
//!
//! .. [DLMF] F. W. J. Olver et al. (eds.), *NIST Digital Library of
//!    Mathematical Functions*, https://dlmf.nist.gov, 8.11, 8.12.
//! .. [Temme] N. M. Temme, The asymptotic expansion of the incomplete gamma
//!    functions, SIAM J. Math. Anal. 10 (1979), 757-766.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::{is, is_expr, is_true, terms_of};
use crate::core::limits::limit;
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::core::series::{caught, eval_nseries};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::combinatorial::factorials::factorial;
use crate::functions::elementary::exponential::exp;
use crate::functions::special::error_functions::erfc;
use crate::numbers::{rat, rat_ceil, rat_floor, Int, Rat};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn minus(e: &Basic) -> R {
    mul(&[Basic::negative_one(), e.clone()])
}

fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::half())
}

fn number(c: &Rat) -> Basic {
    Basic::from_rational(c.clone())
}

fn size_of(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::NotImplemented(format!("an expansion to {} terms", n)))
}

fn order(e: &Basic, x: &Basic) -> R {
    crate::core::order::order(e, &[(x.clone(), Basic::zero())])
}

/// The product of two power series, `count` coefficients (`_product`).
fn product(p: &[Rat], q: &[Rat], count: usize) -> Vec<Rat> {
    let mut result: Vec<Rat> = vec![Rat::ZERO; count];
    for (i, c) in p.iter().take(count).enumerate() {
        if c.is_zero() {
            continue;
        }
        for (k, d) in q.iter().take(count - i).enumerate() {
            result[i + k] = &result[i + k] + c * d;
        }
    }
    result
}

/// The coefficients of `eta` and of `f`.
type NormalForm = (Vec<Rat>, Vec<Rat>);

thread_local! {
    /// The values of [`normal_form_coefficients`] and of [`tail_polynomials`] found (Python's `lru_cache`).
    static NORMAL_FORMS: RefCell<HashMap<usize, Rc<NormalForm>>> = RefCell::new(HashMap::new());
    static TAIL_POLYNOMIALS: RefCell<HashMap<usize, Rc<Vec<Vec<Rat>>>>> = RefCell::new(HashMap::new());
}

/// The coefficients of `eta = sum(e_i*mu**i)` (`mu = lambda - 1`, `eta**2/2 =
/// mu - log(1 + mu)`) and of `f(u) = u/s(u) = sum(f_j*u**j)`, `count` of each
/// (`normal_form_coefficients`): `0, 1, -1/3, 7/36, -73/540` and `1, -1/3, 1/12,
/// -2/135, 1/864` for 5.
pub fn normal_form_coefficients(count: usize) -> Rc<NormalForm> {
    if let Some(known) = NORMAL_FORMS.with(|m| m.borrow().get(&count).cloned()) {
        return known;
    }
    let size: usize = count + 2;
    // 2*(mu - log(1 + mu))/mu**2 = sum(2*(-1)**k*mu**(k - 2)/k, k >= 2), and eta = mu*sqrt(that)
    let inner: Vec<Rat> = (2..size as i64 + 2)
        .map(|k| rat(if k % 2 == 0 { 2 } else { -2 }, k))
        .collect();
    let mut root: Vec<Rat> = vec![Rat::ZERO; size];
    root[0] = Rat::ONE;
    for k in 1..size {
        let mut total: Rat = Rat::ZERO;
        for i in 1..k {
            total += &root[i] * &root[k - i];
        }
        root[k] = (&inner[k] - total) / rat(2, 1);
    }
    let mut eta: Vec<Rat> = vec![Rat::ZERO];
    eta.extend(root[..size - 1].iter().cloned());
    // s(u), the inverse series of eta(mu): the coefficient of u**k fixed so that eta(s(u)) = u
    let mut s: Vec<Rat> = vec![Rat::ZERO; size];
    s[1] = Rat::ONE;
    for k in 2..size {
        crate::timeout::check_infallible();
        let mut composed: Vec<Rat> = vec![Rat::ZERO; size];
        let mut power: Vec<Rat> = vec![Rat::ZERO; size];
        power[0] = Rat::ONE;
        for e in &eta[1..=k] {
            power = product(&power, &s, size);
            if !e.is_zero() {
                for (c, p) in composed.iter_mut().zip(&power) {
                    *c += e * p;
                }
            }
        }
        s[k] = -composed[k].clone();
    }
    // f(u) = u/s(u) = 1/(s(u)/u)
    let mut quotient: Vec<Rat> = s[1..].to_vec();
    quotient.push(Rat::ZERO);
    let mut f: Vec<Rat> = vec![Rat::ZERO; size];
    f[0] = Rat::ONE;
    for k in 1..size {
        let mut total: Rat = Rat::ZERO;
        for i in 1..=k {
            total += &quotient[i] * &f[k - i];
        }
        f[k] = -total;
    }
    eta.truncate(count);
    f.truncate(count);
    let found: Rc<NormalForm> = Rc::new((eta, f));
    NORMAL_FORMS.with(|m| m.borrow_mut().insert(count, found.clone()));
    found
}

/// The coefficients of `b_0(lambda), ..., b_(count - 1)(lambda)` (DLMF 8.11.9:
/// `b_0 = 1`, `b_k = lambda*(1 - lambda)*b_(k-1)' + (2*k - 1)*lambda*b_(k-1)`),
/// lowest degree first (`tail_polynomials`): `1`, `0, 1`, `0, 1, 2`, `0, 1, 8,
/// 6`.
pub fn tail_polynomials(count: usize) -> Rc<Vec<Vec<Rat>>> {
    if let Some(known) = TAIL_POLYNOMIALS.with(|m| m.borrow().get(&count).cloned()) {
        return known;
    }
    let mut polynomials: Vec<Vec<Rat>> = vec![vec![Rat::ONE]];
    for k in 1..count {
        crate::timeout::check_infallible();
        let previous: &Vec<Rat> = &polynomials[k - 1];
        let mut new: Vec<Rat> = vec![Rat::ZERO; previous.len() + 2];
        for (i, c) in previous.iter().enumerate().skip(1) {
            // the coefficient i*c of lambda**(i - 1) in the derivative
            let d: Rat = rat(i as i64, 1) * c;
            new[i] += &d;
            new[i + 1] -= &d;
        }
        for (i, c) in previous.iter().enumerate() {
            new[i + 1] += rat(2 * k as i64 - 1, 1) * c;
        }
        while new.len() > 1 && new.last().is_some_and(|c| c.is_zero()) {
            new.pop();
        }
        polynomials.push(new);
    }
    polynomials.truncate(count);
    let found: Rc<Vec<Vec<Rat>>> = Rc::new(polynomials);
    TAIL_POLYNOMIALS.with(|m| m.borrow_mut().insert(count, found.clone()));
    found
}

fn polynomial(coefficients: &[Rat], t: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().enumerate() {
        if !c.is_zero() {
            terms.push(mul(&[number(c), pow(t, &int(i as i64))?])?);
        }
    }
    add(&terms)
}

fn real_for_real_x(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let moved: Basic = crate::core::subs::subs(e, x, &t)?;
    Ok(is_expr(&moved) && is_true(&moved, Predicate::extended_real))
}

/// The exponent of the leading term `c*x**e` of `e`, a rational number, with a
/// coefficient free of `x`; `None` otherwise (`_exponent`).
fn exponent(e: &Basic, x: &Basic, logx: Option<&Basic>) -> PolyResult<Option<Rat>> {
    let (c, ex) = match crate::core::series::leadterm(e, x, logx, &Basic::zero()) {
        Ok(found) => found,
        Err(err) if caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if c.has(x) || !ex.is_rational_class() {
        return Ok(None);
    }
    Ok(ex.as_rational().cloned())
}

fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

/// `tau`, the limit of `(z - a)/sqrt(2*a)` as `x` goes to `0+`, when `a` and
/// `z` are real there and tend to `+oo`: `oo`, `-oo` or a real number; `None`
/// otherwise (`_regime`).
fn regime(a: &Basic, z: &Basic, x: &Basic) -> OptR {
    if !a.has(x) || !z.has(x) || !real_for_real_x(a, x)? || !real_for_real_x(z, x)? {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let found: OptR = (|| {
        if !is_infinity(&limit(a, x, &zero, "+")?) || !is_infinity(&limit(z, x, &zero, "+")?) {
            return Ok(None);
        }
        let scaled: Basic = div(&sub(z, a)?, &sqrt(&mul(&[int(2), a.clone()])?)?)?;
        limit(&scaled, x, &zero, "+").map(Some)
    })();
    let tau: Basic = match found {
        Ok(Some(tau)) => tau,
        Ok(None) => return Ok(None),
        Err(err) if caught(&err, true, true, true, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if matches!(tau.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(tau));
    }
    if matches!(tau.head(), Head::Limit)
        || tau.has(x)
        || !is_true(&tau, Predicate::extended_real)
        || !is_true(&tau, Predicate::finite)
    {
        return Ok(None);
    }
    Ok(Some(tau))
}

/// `body + O(big**(-count))` with `body` expanded in `x` so far (`big` going to
/// infinity as a power of `x`); `None` when the expansion does not reach that
/// order. The order of the series is read from the expansion itself: the
/// series of `exp` of an argument in half-integer powers stops before the order
/// asked (`sqrt(x)*exp(-w**2)` to `O(x**2)` came back as `O(x)`), and a bound
/// added after `removeO` would have claimed terms which were not there
/// (`_expanded`).
fn expanded(body: &Basic, big: &Basic, count: i64, x: &Basic, logx: Option<&Basic>) -> OptR {
    let Some(e) = exponent(big, x, logx)?.filter(|e| *e < Rat::ZERO) else {
        return Ok(None);
    };
    let target: Rat = rat(count, 1) * (-e);
    let bound: Basic = order(&pow(big, &int(-count))?, x)?;
    let first: i64 = size_of(&rat_ceil(&target))?.max(1);
    for attempt in 1..5 {
        let found: Basic = eval_nseries(body, x, first * attempt + attempt - 1, logx, &Basic::zero())?;
        let Some(got) = crate::core::order::getn(&found)? else {
            return add(&[found, bound]).map(Some);
        };
        if got.is_rational_class() && got.as_rational().is_some_and(|q| *q >= target) {
            return add(&[crate::core::order::remove_o(&found)?, bound]).map(Some);
        }
    }
    Ok(None)
}

fn stirling_leading(a: &Basic) -> R {
    mul(&[
        sqrt(&mul(&[int(2), Basic::pi()])?)?,
        pow(a, &sub(a, &Basic::half())?)?,
        exp(&minus(a)?)?,
    ])
}

/// `sum((-a)**k*b_k(z/a)/(z - a)**(2*k)) + O(...)` to the relative order
/// `x**n`: `uppergamma(a, z)` (`z` above `a`) or `-lowergamma(a, z)` (`z`
/// below) divided by `z**a*exp(-z)/(z - a)` (DLMF 8.11.6, 8.11.7); `None` when
/// the powers are not found (`tail_body`).
pub fn tail_body(a: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> OptR {
    let d: Basic = sub(z, a)?;
    // (the terms decrease as powers of (a + z)/(z - a)**2: as a/(z - a)**2 for a bounded z/a, as 1/z where z/a
    // grows, b_k(lambda) being k!*lambda**k + ...)
    let ratio: Basic = div(&pow(&d, &int(2))?, &add(&[a.clone(), z.clone()])?)?;
    let Some(e) = exponent(&ratio, x, None)?.filter(|e| *e < Rat::ZERO) else {
        return Ok(None);
    };
    let count: i64 = size_of(&rat_ceil(&(rat(n, 1) / (-e))))?.max(1); // ceil(n/(-e))
    let lam: Basic = div(z, a)?;
    let mut terms: Vec<Basic> = Vec::new();
    for (k, b) in tail_polynomials(count as usize).iter().enumerate() {
        let k: i64 = k as i64;
        let top: Basic = mul(&[pow(&minus(a)?, &int(k))?, polynomial(b, &lam)?])?;
        terms.push(div(&top, &pow(&d, &int(2 * k))?)?);
    }
    expanded(&add(&terms)?, &ratio, count, x, logx)
}

/// A truncated power series in `x`: the coefficients of the powers, fractions
/// below the order (`Terms`).
type Terms = BTreeMap<Rat, Basic>;

/// The series of `e` in `x` below `x**target` as a map of the powers, with
/// coefficients free of `x`; `None` when it does not reach that order or has
/// other terms (logarithms) (`_terms_of`).
fn series_terms(e: &Basic, x: &Basic, target: &Rat, logx: Option<&Basic>) -> PolyResult<Option<Terms>> {
    let found: Basic = eval_nseries(e, x, size_of(&rat_ceil(target))? + 1, logx, &Basic::zero())?;
    if let Some(got) = crate::core::order::getn(&found)? {
        if !got.is_rational_class() || got.as_rational().map_or(true, |q| q < target) {
            return Ok(None);
        }
    }
    let mut result: Terms = Terms::new();
    for term in terms_of(&crate::core::order::remove_o(&found)?) {
        let (c, p) = crate::solvers::solvers::as_coeff_exponent(&term, x)?;
        if c.has(x) || !p.is_rational_class() {
            return Ok(None);
        }
        let Some(power) = p.as_rational() else { return Ok(None) };
        if power < target {
            accumulate(&mut result, power.clone(), c)?;
        }
    }
    Ok(Some(result))
}

/// `result[power] += c`.
fn accumulate(result: &mut Terms, power: Rat, c: Basic) -> PolyResult<()> {
    let before: Basic = result.get(&power).cloned().unwrap_or_else(Basic::zero);
    result.insert(power, add(&[before, c])?);
    Ok(())
}

fn times(f: &Terms, g: &Terms, target: &Rat) -> PolyResult<Terms> {
    let mut result: Terms = Terms::new();
    for (p, c) in f {
        for (q, d) in g {
            let power: Rat = p + q;
            if power < *target {
                accumulate(&mut result, power, mul(&[c.clone(), d.clone()])?)?;
            }
        }
    }
    Ok(result)
}

fn plus(f: &Terms, g: &Terms, factor: &Basic) -> PolyResult<Terms> {
    let mut result: Terms = f.clone();
    for (p, c) in g {
        accumulate(&mut result, p.clone(), mul(&[factor.clone(), c.clone()])?)?;
    }
    Ok(result)
}

fn scaled(f: &Terms, factor: &Basic) -> PolyResult<Terms> {
    f.iter()
        .map(|(p, c)| Ok((p.clone(), mul(&[factor.clone(), c.clone()])?)))
        .collect()
}

/// The series of the constant `c`.
fn constant(c: Basic) -> Terms {
    Terms::from([(Rat::ZERO, c)])
}

/// `sum(coefficients[k]*small**k)` truncated, `small` of positive powers only
/// (`_taylor`).
fn taylor(coefficients: &[Basic], small: &Terms, target: &Rat) -> PolyResult<Terms> {
    let mut result: Terms = constant(coefficients[0].clone());
    let mut power: Terms = constant(Basic::one());
    for c in &coefficients[1..] {
        power = times(&power, small, target)?;
        if power.is_empty() {
            break;
        }
        result = plus(&result, &power, c)?;
    }
    Ok(result)
}

/// `f_j`, times `(-1)**j` for `lowergamma`.
fn signed_coefficient(lower: bool, f: &[Rat], j: usize) -> Basic {
    number(&if lower && j % 2 == 1 { -f[j].clone() } else { f[j].clone() })
}

/// `scale*sum(f_j*a**(-j/2)*I_j(+-sqrt(2)*w)) + O(x**target)` by truncated
/// power series: `w = w0 + d` with `d` small, `erfc(w0 + d)` by its Taylor
/// series (the derivatives `-2/sqrt(pi)*(-1)**(k - 1)*H_(k-1)(w0)*exp(-w0**2)`,
/// Hermite polynomials), `exp(-w**2) = exp(-w0**2)*exp(-2*w0*d - d**2)`: the
/// expansion of `erfc` and `exp` of the whole series by the core took minutes
/// (the powers of a sum expanded in full before the truncation). `None` when a
/// series has other terms than powers of `x` (`_bracket_terms`).
#[allow(clippy::too_many_arguments)]
fn bracket_terms(
    lower: bool,
    a: &Basic,
    w: &Basic,
    scale: &Basic,
    count: usize,
    f_c: &[Rat],
    x: &Basic,
    target: &Rat,
    logx: Option<&Basic>,
) -> OptR {
    let one: Basic = Basic::one();
    let pi: Basic = Basic::pi();
    let series_w: Option<Terms> = series_terms(w, x, target, logx)?;
    let root: Option<Terms> = series_terms(&pow(a, &number(&rat(-1, 2)))?, x, target, logx)?;
    let factor: Option<Terms> = if *scale == one {
        Some(constant(one.clone()))
    } else {
        series_terms(scale, x, target, logx)?
    };
    let (Some(mut series_w), Some(root), Some(factor)) = (series_w, root, factor) else {
        return Ok(None);
    };
    if [&series_w, &root, &factor]
        .iter()
        .any(|s| s.keys().any(|p| *p < Rat::ZERO))
    {
        return Ok(None);
    }
    if lower {
        series_w = scaled(&series_w, &Basic::negative_one())?;
    }
    let w0: Basic = series_w.get(&Rat::ZERO).cloned().unwrap_or_else(Basic::zero);
    let small: Terms = series_w
        .iter()
        .filter(|(p, _)| !p.is_zero())
        .map(|(p, c)| (p.clone(), c.clone()))
        .collect();
    // the number of powers of d which reach below x**target
    let smallest: Rat = small.keys().next().cloned().unwrap_or_else(|| target.clone());
    let degree: i64 = if smallest > Rat::ZERO {
        size_of(&rat_floor(&(target / &smallest)))? + 1
    } else {
        0
    };
    // exp(-w**2) = exp(-w0**2)*exp(-(2*w0*d + d**2))
    let exponent: Terms = plus(
        &scaled(&small, &mul(&[int(-2), w0.clone()])?)?,
        &times(&small, &small, target)?,
        &Basic::negative_one(),
    )?;
    let mut inverse_factorials: Vec<Basic> = Vec::new();
    for k in 0..=degree {
        inverse_factorials.push(div(&one, &factorial(&int(k))?)?);
    }
    let gaussian: Basic = exp(&minus(&pow(&w0, &int(2))?)?)?;
    let decay: Terms = scaled(&taylor(&inverse_factorials, &exponent, target)?, &gaussian)?;
    // erfc(w0 + d): the Hermite polynomials at w0
    let mut hermite: Vec<Basic> = vec![one.clone(), mul(&[int(2), w0.clone()])?];
    while (hermite.len() as i64) < degree + 1 {
        let k: usize = hermite.len() - 1;
        hermite.push(sub(
            &mul(&[int(2), w0.clone(), hermite[k].clone()])?,
            &mul(&[int(2 * k as i64), hermite[k - 1].clone()])?,
        )?);
    }
    let front: Basic = mul(&[int(-2), pow(&sqrt(&pi)?, &Basic::negative_one())?, gaussian])?;
    let mut derivatives: Vec<Basic> = vec![erfc(&w0)?];
    for k in 1..=degree {
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        derivatives.push(div(
            &mul(&[front.clone(), int(sign), hermite[k as usize - 1].clone()])?,
            &factorial(&int(k))?,
        )?);
    }
    let mut integrals: Vec<Terms> = vec![
        scaled(&taylor(&derivatives, &small, target)?, &sqrt(&div(&pi, &int(2))?)?)?,
        decay.clone(),
    ];
    let t: Terms = scaled(&series_w, &sqrt(&int(2))?)?;
    let mut power_t: Terms = constant(one.clone());
    for j in 2..count {
        power_t = times(&power_t, &t, target)?;
        let next: Terms = plus(
            &times(&power_t, &decay, target)?,
            &integrals[j - 2],
            &int(j as i64 - 1),
        )?;
        integrals.push(next);
    }
    let mut bracket: Terms = Terms::new();
    let mut power_root: Terms = constant(one);
    for (j, integral) in integrals.iter().enumerate().take(count) {
        if j > 0 {
            power_root = times(&power_root, &root, target)?;
        }
        if !f_c[j].is_zero() {
            bracket = plus(
                &bracket,
                &times(&power_root, integral, target)?,
                &signed_coefficient(lower, f_c, j),
            )?;
        }
    }
    bracket = times(&factor, &bracket, target)?;
    let mut all: Vec<Basic> = Vec::new();
    for (p, c) in &bracket {
        all.push(mul(&[c.clone(), pow(x, &number(p))?])?);
    }
    all.push(order(&pow(x, &number(target))?, x)?);
    add(&all).map(Some)
}

/// `scale*sum(f_j*a**(-j/2)*I_j(+-sqrt(2)*w)) + O(...)` (module documentation)
/// to the relative order `x**n`: `scale` times `uppergamma(a, z)`
/// (`lowergamma` with `lower`) divided by `a**(a - 1/2)*exp(-a)`, for `z`
/// within `O(sqrt(a))` of `a` and a `scale` tending to a constant other than
/// zero; `None` when the powers are not found (`transition_body`).
pub fn transition_body(
    lower: bool,
    a: &Basic,
    z: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    scale: &Basic,
) -> OptR {
    let Some(e_a) = exponent(a, x, None)?.filter(|e| *e < Rat::ZERO) else {
        return Ok(None);
    };
    let mu: Basic = div(&sub(z, a)?, a)?;
    let mut terms_eta: i64 = 0;
    if is(&mu, Predicate::zero) != Some(true) {
        let Some(e_mu) = exponent(&mu, x, None)?.filter(|e| *e > Rat::ZERO) else {
            return Ok(None);
        };
        // sqrt(a)*mu**(P + 1) is at most x**n: (P + 1)*e_mu + e_a/2 >= n
        let needed: Rat = (rat(n, 1) - &e_a / rat(2, 1)) / e_mu;
        terms_eta = size_of(&rat_ceil(&needed))?.max(1);
    }
    // a**(-M/2) at most x**n: M >= 2*n/(-e_a)
    let count: i64 = size_of(&rat_ceil(&(rat(2 * n, 1) / (-e_a.clone()))))?.max(1);
    let normal: Rc<NormalForm> = normal_form_coefficients(count.max(terms_eta + 1) as usize + 1);
    let (eta_c, f_c): (&[Rat], &[Rat]) = (&normal.0, &normal.1);
    let mut eta: Vec<Basic> = Vec::new();
    for i in 1..=terms_eta {
        eta.push(mul(&[number(&eta_c[i as usize]), pow(&mu, &int(i))?])?);
    }
    let mut w: Basic = mul(&[sqrt(&div(a, &int(2))?)?, add(&eta)?])?;
    // (the terms of w beyond the order of the body do not reach it: the functions of w have bounded derivatives
    // where w tends to tau/sqrt(2))
    let target: Rat = rat(count, 1) * (-e_a) / rat(2, 1);
    let terms: usize = count as usize;
    if let Some(fast) = bracket_terms(lower, a, &w, scale, terms, f_c, x, &target, logx)? {
        return Ok(Some(fast));
    }
    if lower {
        w = minus(&w)?;
    }
    let t: Basic = mul(&[sqrt(&int(2))?, w.clone()])?;
    let decay: Basic = exp(&minus(&pow(&w, &int(2))?)?)?;
    let mut integrals: Vec<Basic> = vec![
        mul(&[sqrt(&div(&Basic::pi(), &int(2))?)?, erfc(&w)?])?,
        decay.clone(),
    ];
    for j in 2..terms {
        let next: Basic = add(&[
            mul(&[pow(&t, &int(j as i64 - 1))?, decay.clone()])?,
            mul(&[int(j as i64 - 1), integrals[j - 2].clone()])?,
        ])?;
        integrals.push(next);
    }
    let mut bracket: Vec<Basic> = Vec::new();
    for (j, integral) in integrals.iter().enumerate().take(terms) {
        if !f_c[j].is_zero() {
            bracket.push(mul(&[
                signed_coefficient(lower, f_c, j),
                pow(a, &number(&rat(-(j as i64), 2)))?,
                integral.clone(),
            ])?);
        }
    }
    expanded(
        &mul(&[scale.clone(), add(&bracket)?])?,
        &sqrt(a)?,
        count,
        x,
        logx,
    )
}

/// The expansion of `lowergamma(a, z)` (`lower`) or `uppergamma(a, z)` as `x`
/// goes to `0+` and `a`, `z` go to `+oo` (module documentation), each sum to
/// the relative order `x**n`; `None` where it does not apply
/// (`both_at_infinity`). For `uppergamma(1/x, 1/x)` to one term it is
/// `x**(1/2 - 1/x)*(sqrt(2)*sqrt(pi)/2 - sqrt(x)/3 + O(x))*exp(-1/x)`, for
/// `uppergamma(1/x, 2/x)` to two `x*(2/x)**(1/x)*(1 - 2*x + O(x**2))*exp(-2/x)`.
pub fn both_at_infinity(lower: bool, a: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> OptR {
    let Some(tau) = regime(a, z, x)? else {
        return Ok(None);
    };
    if !matches!(tau.head(), Head::Infinity | Head::NegativeInfinity) {
        let Some(body) = transition_body(lower, a, z, x, n, logx, &Basic::one())? else {
            return Ok(None);
        };
        return mul(&[pow(a, &sub(a, &Basic::half())?)?, exp(&minus(a)?)?, body]).map(Some);
    }
    let Some(body) = tail_body(a, z, x, n, logx)? else {
        return Ok(None);
    };
    let tail: Basic = mul(&[
        pow(z, a)?,
        exp(&minus(z)?)?,
        pow(&sub(z, a)?, &Basic::negative_one())?,
        body,
    ])?;
    let above: bool = is_infinity(&tau);
    if lower != above {
        // uppergamma with z above a, lowergamma with z below: the tail itself (8.11.7, 8.11.6)
        return Ok(Some(if lower { minus(&tail)? } else { tail }));
    }
    let Some(complete) = crate::functions::asymptotic_rules::gamma_at_infinity(a, &Basic::oo(), n, x, logx)? else {
        return Ok(None);
    };
    // gamma(a) - lowergamma(a, z) for z below a, gamma(a) - uppergamma(a, z) for z above (8.2.3)
    if lower {
        sub(&complete, &tail).map(Some)
    } else {
        add(&[complete, tail]).map(Some)
    }
}

/// The leading term of [`both_at_infinity`]: `z**a*exp(-z)/(z - a)` for
/// `uppergamma` with `tau = oo` (and `-` that for `lowergamma` with `tau =
/// -oo`), Stirling's `sqrt(2*pi)*a**(a - 1/2)*exp(-a)` for the other function,
/// `sqrt(pi/2)*erfc(+-tau)*a**(a - 1/2)*exp(-a)` for a finite `tau`; `None`
/// where it does not apply (`both_at_infinity_leading`).
pub fn both_at_infinity_leading(lower: bool, a: &Basic, z: &Basic, x: &Basic) -> OptR {
    let Some(tau) = regime(a, z, x)? else {
        return Ok(None);
    };
    if !matches!(tau.head(), Head::Infinity | Head::NegativeInfinity) {
        let share: Basic = erfc(&if lower { minus(&tau)? } else { tau })?;
        return mul(&[
            sqrt(&div(&Basic::pi(), &int(2))?)?,
            share,
            pow(a, &sub(a, &Basic::half())?)?,
            exp(&minus(a)?)?,
        ])
        .map(Some);
    }
    let above: bool = is_infinity(&tau);
    if lower == above {
        return stirling_leading(a).map(Some);
    }
    let distance: Basic = if lower { sub(a, z)? } else { sub(z, a)? };
    div(&mul(&[pow(z, a)?, exp(&minus(z)?)?])?, &distance).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(c: &[Rat]) -> Vec<String> {
        c.iter().map(|q| q.to_string()).collect()
    }

    #[test]
    fn coefficients_of_the_normal_form() {
        let found: Rc<NormalForm> = normal_form_coefficients(5);
        assert_eq!(texts(&found.0), ["0", "1", "-1/3", "7/36", "-73/540"]);
        assert_eq!(texts(&found.1), ["1", "-1/3", "1/12", "-2/135", "1/864"]);
    }

    #[test]
    fn polynomials_of_the_tail() {
        let found: Vec<Vec<String>> = tail_polynomials(4).iter().map(|p| texts(p)).collect();
        assert_eq!(found[0], ["1"]);
        assert_eq!(found[1], ["0", "1"]);
        assert_eq!(found[2], ["0", "1", "2"]);
        assert_eq!(found[3], ["0", "1", "8", "6"]);
    }
}
