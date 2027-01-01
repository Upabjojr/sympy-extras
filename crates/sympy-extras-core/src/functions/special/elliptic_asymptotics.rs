//! Port of `sympy_extras/functions/special/_elliptic_asymptotics.py`.
//!
//! Series of the complete elliptic integral of the third kind
//! `elliptic_pi(n, m)` at its singular parameters.
//!
//! * `m -> 1` (`n` fixed off `[1, oo)`): with `u = 1 - m`,
//!   `elliptic_pi(n, m) = sum(u**k*(A_k + B_k*log(u)))`. The derivative in
//!   `m` ([DLMF] 19.4.4 with `m = k**2`),
//!   `d/dm elliptic_pi(n, m) = (elliptic_e(m)/(m - 1) + elliptic_pi(n, m))/(2*(n - m))`,
//!   is in `u` the equation `2*(n - 1 + u)*P' + P = E/u`, `E = elliptic_e(1 -
//!   u) = sum(u**k*(c_k + d_k*log(u)))` (the series of the second kind,
//!   [DLMF] 19.12.2), whose powers give `B_0 = 1/(2*(n - 1))`,
//!   `B_j = (d_j - (2*j - 1)*B_(j - 1))/(2*(n - 1)*j)`,
//!   `A_j = (c_j - 2*(n - 1)*B_j - (2*j - 1)*A_(j - 1) - 2*B_(j - 1))/(2*(n - 1)*j)`.
//!   The homogeneous solution `(n - 1 + u)**(-1/2)` is regular at `u = 0`,
//!   so the constant `A_0` is the one condition: from `1/(1 - n*s**2) =
//!   1/(1 - n) - n*(1 - s**2)/((1 - n)*(1 - n*s**2))`, `elliptic_pi(n, m) =
//!   elliptic_k(m)/(1 - n) - n/(1 - n)*J(m)` with `J(1) =
//!   atanh(sqrt(n))/sqrt(n)` and `elliptic_k(m) = 2*log(2) - log(u)/2 +
//!   o(1)` ([DLMF] 19.12.1), `A_0 = (2*log(2) - sqrt(n)*atanh(sqrt(n)))/(1 - n)`
//!   (cf. [DLMF] 19.12.4).
//! * `n -> -oo` (`m` fixed): `elliptic_pi(n, m) = elliptic_k(m) -
//!   elliptic_pi(m/n, m) + pi/2*sqrt(n/((1 - n)*(n - m)))` ([DLMF] 19.7.9 for
//!   `n < 0`), whose second term is the convergent series
//!   `sum((m/n)**j*I_j)` of the moments `I_j = Integral(sin(t)**(2*j)/sqrt(1 -
//!   m*sin(t)**2), (t, 0, pi/2))` (by parts: `(2*j + 1)*m*I_(j + 1) =
//!   2*j*(1 + m)*I_j - (2*j - 1)*I_(j - 1)`).
//!
//! Both were checked against mpmath (`n = 1/3, -2, 1/2 + 7*I/10`; `n = -5,
//! -50, -1/2`).
//!
//! References
//! ==========
//!
//! .. [DLMF] NIST Digital Library of Mathematical Functions, 19.4, 19.7, 19.12.

use std::collections::HashMap;

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::Basic;
use crate::core::evalf::{numeric_value, parts, Real};
use crate::core::function::expand_method;
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::core::series::{caught, leadterm, nseries};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::asymptotic_rules::{a2, int, m2, minus, number, order_in, pi, pwi, refuted, remove_o, sqrt, yes};
use crate::functions::elementary::exponential::log;
use crate::functions::special::elliptic_integrals::{elliptic_e1, elliptic_k};
use crate::numbers::{rat, rat_ceil, Rat};

type R = PolyResult<Basic>;
type O = PolyResult<Option<Basic>>;

/// The most terms of an expansion in `1 - m`.
const MOST_TERMS: i64 = 24;

/// Whether the number `e` is not real.
fn not_real_number(e: &Basic) -> bool {
    e.free_symbols().is_empty() && numeric_value(e, 53).is_some_and(|value| parts(&value).1 != Real::ZERO)
}

/// Whether `n` is known not to be in `[1, oo)` (`_off_cut`).
fn off_cut(n: &Basic) -> PolyResult<bool> {
    if yes(n, Predicate::extended_real) {
        return Ok(yes(&sub(&int(1), n)?, Predicate::extended_positive));
    }
    Ok(not_real_number(n))
}

/// `e.leadterm(x, logx, cdir)` with a rational exponent and a coefficient free
/// of `x`, `None` for the others and for the errors of the leading term.
fn rational_leadterm(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<(Basic, Rat)>> {
    let (c, exponent): (Basic, Basic) = match leadterm(e, x, logx, cdir) {
        Ok(found) => found,
        Err(PolyError::ZeroDivision(_)) => return Ok(None),
        Err(error) if caught(&error, true, true, true, false) => return Ok(None),
        Err(error) => return Err(error),
    };
    if c.has(x) {
        return Ok(None);
    }
    Ok(exponent.as_rational().cloned().map(|r| (c, r)))
}

/// The terms of the sum `e` by the exponent of the symbol `t` they have as a
/// factor (`Expr.coeff` for an expanded sum of the terms `c*t**k`).
fn coefficient(e: &Basic, t: &Basic, k: i64) -> R {
    let terms: Vec<Basic> = if e.is_add() { e.args().to_vec() } else { vec![e.clone()] };
    let power: Basic = pwi(t, k)?;
    let mut found: Vec<Basic> = Vec::new();
    for term in &terms {
        let rest: Basic = div(term, &power)?;
        if !rest.has(t) {
            found.push(rest);
        }
    }
    add(&found)
}

/// `ceil(order/e)`.
fn steps(order: i64, e: &Rat) -> i64 {
    i64::try_from(&rat_ceil(&(rat(order, 1) / e.clone()))).unwrap_or(MOST_TERMS)
}

/// The series of `elliptic_pi(n, m)` as `m -> 1` from below (see the module);
/// `None` where it is not known (`_near_one`).
fn near_one(n: &Basic, m: &Basic, x: &Basic, order: i64, logx: Option<&Basic>, cdir: &Basic) -> O {
    if !off_cut(n)? {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let u: Basic = sub(&one, m)?;
    let Some((c, e)) = rational_leadterm(&u, x, logx, cdir)?.filter(|(_, e)| *e > Rat::ZERO) else {
        return Ok(None);
    };
    // (u on the negative axis is m on the cut beyond 1)
    if !yes(&c, Predicate::extended_positive) && !not_real_number(&c) {
        return Ok(None);
    }
    let count: i64 = steps(order, &e).clamp(1, MOST_TERMS);
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let big_l: Basic = Dummy::new("L", &[]).0;
    let second: Basic = crate::core::series::series(
        &elliptic_e1(&sub(&one, &t)?)?,
        Some(&t),
        &Basic::zero(),
        count + 1,
        "+",
        None,
        &Basic::zero(),
    )?;
    let second: Basic = expand_method(&remove_o(&second)?)?;
    let second: Basic =
        crate::core::function::xreplace_evaluated(&second, &HashMap::from([(log(&t)?, big_l.clone())]))?;
    let lower: Basic = sub(n, &one)?;
    let root: Basic = sqrt(n)?;
    let inverse: Basic = crate::functions::elementary::inverse::atanh(&root)?;
    let mut a_last: Basic = div(
        &sub(&m2(&int(2), &log(&int(2))?)?, &m2(&root, &inverse)?)?,
        &sub(&one, n)?,
    )?;
    let mut b_last: Basic = div(&one, &m2(&int(2), &lower)?)?;
    let log_u: Basic = log(&u)?;
    let term = |k: i64, a: &Basic, b: &Basic| -> R { m2(&pwi(&u, k)?, &a2(a, &m2(b, &log_u)?)?) };
    let mut terms: Vec<Basic> = vec![term(0, &a_last, &b_last)?];
    for j in 1..count {
        let part: Basic = coefficient(&second, &t, j)?;
        let (c_j, d_j) = (coefficient(&part, &big_l, 0)?, coefficient(&part, &big_l, 1)?);
        let divisor: Basic = m2(&int(2 * j), &lower)?;
        let b_j: Basic = div(&sub(&d_j, &m2(&int(2 * j - 1), &b_last)?)?, &divisor)?;
        let a_j: Basic = div(
            &add(&[
                c_j,
                mul(&[int(-2), lower.clone(), b_j.clone()])?,
                m2(&int(1 - 2 * j), &a_last)?,
                m2(&int(-2), &b_last)?,
            ])?,
            &divisor,
        )?;
        a_last = expand_method(&a_j)?;
        b_last = expand_method(&b_j)?;
        terms.push(term(j, &a_last, &b_last)?);
    }
    let series: Basic = nseries(&add(&terms)?, x, order, logx, cdir)?;
    let log_x: Basic = match logx {
        Some(l) => l.clone(),
        None => log(x)?,
    };
    let power: Basic = pow(x, &number(&(e * rat(count, 1))))?;
    a2(&series, &order_in(&m2(&power, &log_x)?, x)?).map(Some)
}

/// The series of `elliptic_pi(n, m)` as `n -> -oo` (see the module); `None`
/// where it is not known (`_at_minus_infinity`).
fn at_minus_infinity(n: &Basic, m: &Basic, x: &Basic, order: i64, logx: Option<&Basic>, cdir: &Basic) -> O {
    if !off_cut(m)? {
        return Ok(None);
    }
    let Some((c, e)) = rational_leadterm(n, x, logx, cdir)?.filter(|(_, e)| *e < Rat::ZERO) else {
        return Ok(None);
    };
    if !yes(&c, Predicate::extended_negative) || !refuted(m, Predicate::zero) {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let e: Rat = -e;
    // the moments I_j = Integral(sin(t)**(2*j)/sqrt(1 - m*sin(t)**2), (t, 0, pi/2)): I_0 = elliptic_k(m),
    // I_1 = (elliptic_k(m) - elliptic_e(m))/m, (2*j + 1)*m*I_(j + 1) = 2*j*(1 + m)*I_j - (2*j - 1)*I_(j - 1)
    let count: i64 = steps(order, &e).saturating_add(1).clamp(2, MOST_TERMS);
    let k: Basic = elliptic_k(m)?;
    let mut moments: Vec<Basic> = vec![k.clone(), div(&sub(&k, &elliptic_e1(m)?)?, m)?];
    for j in 1..count - 1 {
        let (own, previous) = (&moments[j as usize], &moments[j as usize - 1]);
        let top: Basic = sub(
            &mul(&[int(2 * j), a2(&one, m)?, own.clone()])?,
            &m2(&int(2 * j - 1), previous)?,
        )?;
        let next: Basic = expand_method(&div(&top, &m2(&int(2 * j + 1), m)?)?)?;
        moments.push(next);
    }
    let ratio: Basic = div(m, n)?;
    let mut taylor: Vec<Basic> = Vec::new();
    for (j, moment) in moments.iter().enumerate().take(count as usize).skip(1) {
        taylor.push(m2(&pwi(&ratio, j as i64)?, moment)?);
    }
    let radicand: Basic = div(n, &m2(&sub(&one, n)?, &sub(n, m)?)?)?;
    let closed: Basic = a2(&minus(&add(&taylor)?)?, &m2(&div(&pi(), &int(2))?, &sqrt(&radicand)?)?)?;
    let series: Basic = nseries(&closed, x, order, logx, cdir)?;
    let power: Basic = pow(x, &number(&(e * rat(count, 1))))?;
    a2(&series, &order_in(&power, x)?).map(Some)
}

/// The series to `O(x**order)` of the complete `elliptic_pi(n, m)` where `m`
/// tends to 1 (`n` fixed off `[1, oo)`) or `n` to `-oo` (`m` fixed off `[1,
/// oo)`); `None` elsewhere.
pub fn elliptic_pi_series(n: &Basic, m: &Basic, x: &Basic, order: i64, logx: Option<&Basic>, cdir: &Basic) -> O {
    match (n.has(x), m.has(x)) {
        (false, true) => {
            if crate::core::limits::limit(m, x, &Basic::zero(), "+")? != Basic::one() {
                return Ok(None);
            }
            near_one(n, m, x, order, logx, cdir)
        }
        (true, false) => at_minus_infinity(n, m, x, order, logx, cdir),
        _ => Ok(None),
    }
}
