//! Port of `sympy_extras/functions/special/_confluent_asymptotics.py`.
//!
//! Asymptotic expansions at infinity of the Whittaker and parabolic cylinder
//! functions along a ray `z ~ c*x**(-rho)` (`x -> 0+`), with the Stokes
//! phenomenon (the rays are those of `bessel_asymptotics`).
//!
//! * `whitw(k, m, z) ~ exp(-z/2)*z**k*sum((1/2 + m - k)_j*(1/2 - m - k)_j*
//!   (-z)**(-j)/j!)` for `|theta| < 3*pi/2` ([DLMF] 13.19.3), every ray
//!   with the principal powers;
//! * `whitm(k, m, z) ~ gamma(1 + 2*m)/gamma(1/2 + m - k)*exp(z/2)*z**(-k)*
//!   sum((1/2 + m + k)_j*(1/2 - m + k)_j*z**(-j)/j!) + gamma(1 + 2*m)*
//!   exp(s*(1/2 + m - k)*pi*I)/gamma(1/2 + m + k)*W` with `W` the form
//!   above and `s = sign(theta)` ([DLMF] 13.14.33, 13.19.2): the first part
//!   alone for `|theta| < pi/2`, the second for `|theta| > pi/2`, both on
//!   the imaginary axis, and both where the leading coefficient is not known
//!   to be nonzero (`1/gamma(1/2 + m - k)` vanishes at the nonpositive
//!   integers); on the negative axis (the cut of `z**(1/2 + m)`) only where
//!   the side of `z` is known;
//! * `pcfd(nu, z) ~ exp(-z**2/4)*z**nu*sum((-1)**j*(-nu)_(2j)/(j!*(2*z**2)**j))`
//!   for `|theta| < 3*pi/4` ([DLMF] 12.9.1 with `U(a, z) = D_(-a - 1/2)(z)`)
//!   and, for `pi/4 < s*theta < 5*pi/4`, `- sqrt(2*pi)/gamma(-nu)*
//!   exp(s*I*pi*nu)*exp(z**2/4)*z**(-nu - 1)*sum((nu + 1)_(2j)/(j!*(2*z**2)**j))`
//!   added ([DLMF] 12.9.3), which leads for `|theta| > 3*pi/4`; `pcfd` is
//!   entire, the sign `s` on the negative axis is that of the side of `z`
//!   (`1` on the axis);
//! * `pcfv(a, z) ~ sqrt(2/pi)*exp(z**2/4)*z**(a - 1/2)*sum((1/2 - a)_(2j)/
//!   (j!*(2*z**2)**j))` for `|theta| < pi/4` ([DLMF] 12.9.2).
//!
//! Every formula was checked against mpmath at large arguments on both sides
//! of each line where it changes.
//!
//! References
//! ==========
//!
//! .. [DLMF] NIST Digital Library of Mathematical Functions, 12.9, 13.14, 13.19.

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::Basic;
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::error::PolyResult;
use crate::functions::asymptotic_rules::{a2, alternating, i, int, m2, minus, order_in, pi, pwi, refuted, sqrt, yes};
use crate::functions::combinatorial::factorials::{factorial, rf};
use crate::functions::elementary::exponential::exp;
use crate::functions::special::bessel_asymptotics::ray;
use crate::functions::special::gamma_functions::gamma;

type R = PolyResult<Basic>;
type O = PolyResult<Option<Basic>>;

/// `sign**j/j!`.
fn weight(sign: i64, j: i64) -> R {
    div(&int(if sign < 0 { alternating(j) } else { 1 }), &factorial(&int(j))?)
}

/// `sum(coefficient(j)*sign**j/(j!*w**j), j < count)` with its order term, or
/// the finite sum when a coefficient vanishes first.
fn ended_sum(w: &Basic, count: i64, x: &Basic, sign: i64, coefficient: &dyn Fn(i64) -> R) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for j in 0..count {
        let c: Basic = coefficient(j)?;
        if yes(&c, Predicate::zero) {
            return add(&terms);
        }
        terms.push(mul(&[c, weight(sign, j)?, pwi(w, -j)?])?);
    }
    terms.push(order_in(&pwi(w, -count)?, x)?);
    add(&terms)
}

/// `sum((first)_j*(second)_j*(sign/w)**j/j!, j < count)` with its order term,
/// or the finite sum when a Pochhammer symbol vanishes first
/// (`_hypergeometric_sum`).
fn hypergeometric_sum(first: &Basic, second: &Basic, w: &Basic, count: i64, x: &Basic, sign: i64) -> R {
    ended_sum(w, count, x, sign, &|j| m2(&rf(first, &int(j))?, &rf(second, &int(j))?))
}

/// `sum(sign**j*(a)_(2j)/(j!*w**j), j < count)` with its order term, the finite
/// sum when `(a)_(2j)` vanishes (`_pochhammer_pairs`).
fn pochhammer_pairs(a: &Basic, w: &Basic, count: i64, x: &Basic, sign: i64) -> R {
    ended_sum(w, count, x, sign, &|j| rf(a, &int(2 * j)))
}

/// The expansion of `whitw` (`_w_form`).
fn w_form(k: &Basic, m: &Basic, z: &Basic, count: i64, x: &Basic) -> R {
    let half: Basic = Basic::half();
    let first: Basic = add(&[half.clone(), m.clone(), minus(k)?])?;
    let second: Basic = sub(&sub(&half, m)?, k)?;
    mul(&[
        exp(&m2(&minus(&half)?, z)?)?,
        pow(z, k)?,
        hypergeometric_sum(&first, &second, z, count, x, -1)?,
    ])
}

/// The expansion of `whitm` (`first`) or `whitw` at an argument going to
/// infinity along a ray, to the relative order `x**n`; `None` where it is not
/// known.
pub fn whittaker_at_infinity(
    first: bool,
    k: &Basic,
    m: &Basic,
    z: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
) -> O {
    if k.has(x) || m.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)? else { return Ok(None) };
    if way.doubtful(&[(0, 1), (1, 2), (-1, 2), (1, 1)]) {
        return Ok(None);
    }
    let count: i64 = way.terms(n, (1, 1));
    if !first {
        return w_form(k, m, z, count, x).map(Some);
    }
    let side: Option<i64> = if way.on((1, 1)) {
        way.side
    } else {
        Some(if way.above() { 1 } else { -1 })
    };
    let Some(side) = side else { return Ok(None) };
    let half: Basic = Basic::half();
    let twice: Basic = gamma(&a2(&Basic::one(), &m2(&int(2), m)?)?)?;
    let below: Basic = sub(&a2(&half, m)?, k)?;
    let above: Basic = add(&[half.clone(), m.clone(), k.clone()])?;
    let lead: Basic = div(&twice, &gamma(&below)?)?;
    let growing: Basic = mul(&[
        lead.clone(),
        exp(&m2(&half, z)?)?,
        pow(z, &minus(k)?)?,
        hypergeometric_sum(&above, &a2(&sub(&half, m)?, k)?, z, count, x, 1)?,
    ])?;
    let phase: Basic = exp(&mul(&[int(side), below, pi(), i()])?)?;
    let other: Basic = div(&m2(&twice, &phase)?, &gamma(&above)?)?;
    let decaying: Basic = m2(&other, &w_form(k, m, z, count, x)?)?;
    if way.on((1, 2)) || way.on((-1, 2)) {
        return a2(&growing, &decaying).map(Some);
    }
    if way.inside((-1, 2), (1, 2)) {
        if refuted(&lead, Predicate::zero) {
            return Ok(Some(growing));
        }
        return a2(&growing, &decaying).map(Some);
    }
    if refuted(&other, Predicate::zero) {
        return Ok(Some(decaying));
    }
    a2(&growing, &decaying).map(Some)
}

/// `(first, coefficient, second)`: `pcfd ~ first + second` in the sector of the
/// side, `coefficient` the factor of the second part (`_d_parts`).
fn d_parts(nu: &Basic, z: &Basic, count: i64, x: &Basic, side: i64) -> PolyResult<(Basic, Basic, Basic)> {
    let square: Basic = pwi(z, 2)?;
    let w: Basic = m2(&int(2), &square)?;
    let quarter: Basic = div(&square, &int(4))?;
    let minus_nu: Basic = minus(nu)?;
    let first: Basic = mul(&[
        exp(&minus(&quarter)?)?,
        pow(z, nu)?,
        pochhammer_pairs(&minus_nu, &w, count, x, -1)?,
    ])?;
    let coefficient: Basic = mul(&[
        Basic::negative_one(),
        sqrt(&m2(&int(2), &pi())?)?,
        div(&Basic::one(), &gamma(&minus_nu)?)?,
        exp(&mul(&[int(side), i(), pi(), nu.clone()])?)?,
    ])?;
    let second: Basic = mul(&[
        coefficient.clone(),
        exp(&quarter)?,
        pow(z, &sub(&minus_nu, &Basic::one())?)?,
        pochhammer_pairs(&a2(nu, &Basic::one())?, &w, count, x, 1)?,
    ])?;
    Ok((first, coefficient, second))
}

/// The expansion of `pcfd` (`first`, order `nu`) or `pcfv` (parameter `nu =
/// a`) at an argument going to infinity along a ray, to the relative order
/// `x**n`; `None` where it is not known.
pub fn parabolic_at_infinity(first: bool, nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> O {
    if nu.has(x) {
        return Ok(None);
    }
    let Some(way) = ray(z, x, logx)? else { return Ok(None) };
    if way.doubtful(&[(1, 4), (-1, 4), (3, 4), (-3, 4), (1, 1), (0, 1)]) {
        return Ok(None);
    }
    let count: i64 = way.terms(n, (2, 1));
    if !first {
        if !way.inside((-1, 4), (1, 4)) {
            return Ok(None);
        }
        let square: Basic = pwi(z, 2)?;
        let w: Basic = m2(&int(2), &square)?;
        return mul(&[
            sqrt(&div(&int(2), &pi())?)?,
            exp(&div(&square, &int(4))?)?,
            pow(z, &sub(nu, &Basic::half())?)?,
            pochhammer_pairs(&sub(&Basic::half(), nu)?, &w, count, x, 1)?,
        ])
        .map(Some);
    }
    let side: Option<i64> = if way.on((1, 1)) {
        way.side
    } else {
        Some(if way.above() { 1 } else { -1 })
    };
    let Some(side) = side else { return Ok(None) };
    let (small, coefficient, large) = d_parts(nu, z, count, x, side)?;
    if way.inside((-3, 4), (3, 4)) {
        return Ok(Some(small));
    }
    if way.on((3, 4)) || way.on((-3, 4)) || !refuted(&coefficient, Predicate::zero) {
        return a2(&small, &large).map(Some);
    }
    Ok(Some(large))
}
