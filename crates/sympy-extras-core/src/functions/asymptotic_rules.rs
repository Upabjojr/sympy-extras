//! Port of `sympy_extras/functions/_asymptotic_rules.py`.
//!
//! Asymptotic expansions at infinity of the gamma, error,
//! exponential-integral and zeta families, in the sectors where they hold.
//!
//! Each function takes the arguments of a function, the point `c*oo` to
//! which the variable argument tends as `x` goes to 0 (the caller's
//! `args0`), the number of terms `n` and `x`, and gives the expansion
//! with its order term, or `None` where the direction `c` is outside the
//! sector of the expansion or is not decided (the caller then refuses, as
//! before). The expansions are written `prefactor*(sum + O(...))`, so that
//! the order term keeps the scale of the prefactor.
//!
//! The constants which are exponentially small next to the other terms in a
//! sector, and so arbitrary to Poincaré's definition, are those of the
//! exponentially improved expansions (Berry's smoothing of the Stokes
//! phenomenon, which gives half the jump on a Stokes line itself): they are
//! exact on the axes where a function is real or imaginary. `erfi(x)` has
//! no constant term for a real `x` (SymPy's `-I` is the one of the
//! sector above the real axis), `erfc(I*x)` has 1, its real part.
//!
//! The formulas, from the *NIST Digital Library of Mathematical Functions*:
//!
//! - Stirling's series `gamma(z) = sqrt(2*pi)*z**(z - 1/2)*exp(-z)*
//!   sum(g_k/z**k)` for `|arg(z)| < pi` (DLMF 5.11.3, the coefficients of
//!   5.11.4 as those of the exponential of the series 5.11.1), on the
//!   negative axis through the reflection formula 5.5.3 and the series of
//!   `1/gamma`, whose coefficients are `(-1)**k*g_k`;
//! - `polygamma(m, z)` on the negative axis by the reflection formula
//!   5.15.6, `(-1)**m*polygamma(m, 1 - z) - pi*d**m/dz**m cot(pi*z)`;
//! - `uppergamma(a, z) = z**(a - 1)*exp(-z)*sum(u_k/z**k)`, `u_k = (a -
//!   1)*(a - 2)*...*(a - k)`, for `|arg(z)| < 3*pi/2` (8.11.2), and
//!   `lowergamma(a, z) = gamma(a) - uppergamma(a, z)` (8.2.3);
//! - `erfc(z) = exp(-z**2)/(sqrt(pi)*z)*sum((-1)**k*(2k - 1)!!/(2*z**2)**k)`
//!   for `|arg(z)| < 3*pi/4` (7.12.1), with `erfc(z) = 2 - erfc(-z)`
//!   (7.4.2) beyond, `erf = 1 - erfc`, `erfi(z) = -I*erf(I*z)`;
//! - `expint(nu, z) = exp(-z)/z*sum((-1)**k*rf(nu, k)/z**k)` for
//!   `|arg(z)| < 3*pi/2` (8.20.2); `Ei(z) = -E1(-z) + I*pi*sign(im(z))`
//!   off the real axis (6.2.6 with the principal logarithms of the series
//!   6.6.1), `Ei(x)` real on the real axis (6.12.2);
//! - `Shi(z) = (Ei(z) + E1(z))/2`, `Chi(z) = (Ei(z) - E1(z))/2` for
//!   `z > 0` (DLMF section 6.2 with the power series of section 6.6),
//!   `Ci(I*y) = Chi(y) + I*pi/2` for `y > 0` (the same power series:
//!   `log(I*y) = log(y) + I*pi/2`);
//! - `li(z) = Ei(log(z))` (6.2.8): `z/log(z)*sum(k!/log(z)**k)`;
//! - the Hurwitz zeta `zeta(s, a) = a**(1 - s)*(1/(s - 1) + 1/(2*a) +
//!   sum(B_2k*rf(s, 2k - 1)/((2k)!*a**(2k))))` for `|arg(a)| < pi` and
//!   `s != 1` (25.11.43);
//! - `polylog(m, z)` for a positive integer `m` by the inversion formula
//!   `polylog(m, z) + (-1)**m*polylog(m, 1/z) = -(2*pi*I)**m/m!*
//!   bernoulli(m, 1/2 + log(-z)/(2*pi*I))` for `z` off `[0, 1]` (Lewin,
//!   *Polylogarithms and Associated Functions*, 1981, (7.20); 25.12.4 for
//!   `m = 2`), with the principal logarithm, which gives the value from
//!   below on the cut `z > 1`, the one of `polylog` there;
//! - `lerchphi(z, s, a) = a**(-s)*sum(rf(s, m)/m!*(-1)**m*T_m(z)/a**m)`,
//!   `T_m(z) = sum(k**m*z**k, k >= 0) = (z*d/dz)**m 1/(1 - z)`, as `a`
//!   goes to `oo` with `|z| <= 1`, `z != 1` fixed (the binomial series
//!   of `(1 + k/a)**(-s)` summed termwise; Ferreira and López, Asymptotic
//!   expansions of the Hurwitz-Lerch zeta function, J. Math. Anal. Appl. 298
//!   (2004), 210-224).
//!
//! References
//! ==========
//!
//! .. [1] F. W. J. Olver et al. (eds.), *NIST Digital Library of
//!        Mathematical Functions*, https://dlmf.nist.gov, chapters 5-8, 25.
//! .. [2] M. V. Berry, Uniform asymptotic smoothing of Stokes's
//!        discontinuities, Proc. R. Soc. Lond. A 422 (1989), 7-21.

use std::sync::Mutex;

use crate::core::add::{add, sub};
use crate::core::assumptions::is_number;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{numeric_value, parts};
use crate::core::expr::{is, is_true};
use crate::core::function::expand_method;
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::core::series::{caught, eval_nseries, leadterm};
use crate::core::subs::subs;
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::combinatorial::factorials::{binomial, factorial, factorial2, rf};
use crate::functions::elementary::complexes::im;
use crate::functions::elementary::exponential::{exp, log};
use crate::functions::elementary::integers::ceiling;
use crate::functions::special::gamma_functions::{gamma, infinite_direction, loggamma};
use crate::functions::special::zeta_functions::{bernoulli_number, bernoulli_polynomial};
use crate::numbers::{numer, rat, Int, Rat};

type R = PolyResult<Basic>;
type O = PolyResult<Option<Basic>>;

// --- the short names of the operations, used also by the expansions of the other families ---------------------

pub(crate) fn int(n: i64) -> Basic {
    Basic::int(n)
}
pub(crate) fn number(r: &Rat) -> Basic {
    Basic::from_rational(r.clone())
}
pub(crate) fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(rat(p, q))
}
pub(crate) fn m2(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
pub(crate) fn a2(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), b.clone()])
}
pub(crate) fn pwi(a: &Basic, n: i64) -> R {
    pow(a, &int(n))
}
pub(crate) fn sqrt(a: &Basic) -> R {
    pow(a, &Basic::half())
}
/// `mul(MINUS_ONE, a)`.
pub(crate) fn minus(a: &Basic) -> R {
    mul(&[Basic::negative_one(), a.clone()])
}
pub(crate) fn yes(e: &Basic, p: Predicate) -> bool {
    is_true(e, p)
}
pub(crate) fn i() -> Basic {
    Basic::imaginary_unit()
}
pub(crate) fn pi() -> Basic {
    Basic::pi()
}
/// `order(e, x)`.
pub(crate) fn order_in(e: &Basic, x: &Basic) -> R {
    crate::core::order::order(e, &[(x.clone(), Basic::zero())])
}
pub(crate) fn remove_o(e: &Basic) -> R {
    crate::core::order::remove_o(e)
}
/// `(-1)**k`.
pub(crate) fn alternating(k: i64) -> i64 {
    if k % 2 == 0 {
        1
    } else {
        -1
    }
}
/// The value of an integer node which fits.
pub(crate) fn integer_of(e: &Basic) -> Option<i64> {
    e.as_rational()
        .filter(|v| v.is_int())
        .and_then(|v| i64::try_from(&numer(v)).ok())
}
/// Whether `x` is free in `e`.
pub(crate) fn depends(e: &Basic, x: &Basic) -> bool {
    e.free_symbols().contains(x)
}
pub(crate) fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
pub(crate) fn is_minus_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}

/// The closeness to a bound below which a numerical angle decides nothing.
const CLOSE: f64 = 1e-12;

/// The direction `c` of a point `c*oo` and its angle `arg(c)/pi` in `(-1, 1]`:
/// exact (`turn`) when `arg(c)/pi` is a rational number, else numerical only
/// (`value`).
#[derive(Debug, Clone)]
pub struct Ray {
    pub c: Basic,
    pub turn: Option<Rat>,
    pub value: f64,
}

fn sign_of(r: &Rat) -> i64 {
    match r.cmp(&Rat::ZERO) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

impl Ray {
    /// The sign of `|arg(c)|/pi - bound`; `None` when a numerical angle is too
    /// close to the bound to decide.
    pub fn compare(&self, bound: (i64, i64)) -> Option<i64> {
        if let Some(turn) = &self.turn {
            let size: Rat = if *turn < Rat::ZERO { -turn.clone() } else { turn.clone() };
            return Some(sign_of(&(size - rat(bound.0, bound.1))));
        }
        let numeric: f64 = self.value.abs() - bound.0 as f64 / bound.1 as f64;
        if numeric.abs() < CLOSE {
            return None;
        }
        Some(if numeric > 0.0 { 1 } else { -1 })
    }

    /// The sign of `arg(c)`: 1 above the real axis, -1 below, 0 on it.
    pub fn upper(&self) -> Option<i64> {
        if let Some(turn) = &self.turn {
            return Some(if *turn == Rat::ONE { 0 } else { sign_of(turn) });
        }
        if self.value.abs() < CLOSE || (self.value.abs() - 1.0).abs() < CLOSE {
            return None;
        }
        Some(if self.value > 0.0 { 1 } else { -1 })
    }

    /// Whether the direction is exactly the negative axis.
    fn negative(&self) -> bool {
        self.turn.as_ref() == Some(&Rat::ONE)
    }
}

/// The [`Ray`] of a point `c*oo`; `None` for another point or a direction
/// whose angle is not found.
pub fn ray(point: &Basic) -> PolyResult<Option<Ray>> {
    const PREC: usize = 80;
    if is_oo(point) {
        return Ok(Some(Ray {
            c: Basic::one(),
            turn: Some(Rat::ZERO),
            value: 0.0,
        }));
    }
    if is_minus_oo(point) {
        return Ok(Some(Ray {
            c: Basic::negative_one(),
            turn: Some(Rat::ONE),
            value: 1.0,
        }));
    }
    let Some(c) = infinite_direction(point)? else {
        return Ok(None);
    };
    let turn: Basic = div(&crate::functions::elementary::argument::arg(&c)?, &pi())?;
    let Some(value) = numeric_value(&c, PREC) else {
        return Ok(None);
    };
    // (no argument at zero)
    let Some(angle) =
        crate::functions::elementary::argument::argument_value(Function::Arg, std::slice::from_ref(&value), PREC)
    else {
        return Ok(None);
    };
    let value: f64 = parts(&angle).0.to_f64().value() / std::f64::consts::PI;
    let turn: Option<Rat> = turn.as_rational().cloned();
    Ok(Some(Ray { c, turn, value }))
}

fn infinite(point: &Basic) -> PolyResult<bool> {
    Ok(ray(point)?.is_some())
}

/// Whether `z` is real for a positive `x` (the variable of the expansion goes
/// to 0 from the right) (`_real_for_real_x`).
fn real_for_real_x(z: &Basic, x: &Basic) -> PolyResult<bool> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    Ok(yes(&subs(z, x, &t)?, Predicate::extended_real))
}

/// The coefficients `g_0, ..., g_(count - 1)` of Stirling's series (DLMF
/// 5.11.4: 1, 1/12, 1/288, -139/51840, ...): those of `exp(S(t))`, `S(t) =
/// sum(B_2j/(2j(2j - 1))*t**(2j - 1))` (5.11.1), by `E' = S'*E`.
pub fn stirling_coefficients(count: usize) -> PolyResult<Vec<Rat>> {
    static KNOWN: Mutex<Vec<Rat>> = Mutex::new(Vec::new());
    if let Ok(known) = KNOWN.lock() {
        if known.len() >= count {
            return Ok(known[..count].to_vec());
        }
    }
    let mut s: Vec<Rat> = vec![Rat::ZERO; count + 1];
    for j in 1..count / 2 + 2 {
        if 2 * j - 1 <= count {
            s[2 * j - 1] = bernoulli_number(2 * j as u64)? / rat((2 * j * (2 * j - 1)) as i64, 1);
        }
    }
    let mut e: Vec<Rat> = vec![Rat::ONE];
    for m in 1..count {
        let mut total: Rat = Rat::ZERO;
        for k in 1..=m {
            total += rat(k as i64, 1) * s[k].clone() * e[m - k].clone();
        }
        e.push(total / rat(m as i64, 1));
    }
    e.truncate(count);
    if let Ok(mut known) = KNOWN.lock() {
        if known.len() < e.len() {
            known.clone_from(&e);
        }
    }
    Ok(e)
}

/// `sum(terms) + O(1/z**n)`, the sum expanded in `x` up to the order term when
/// `z` goes to infinity like a power `x**e` (as far as `x**(-n*e)`), kept
/// whole otherwise (`_series_in`).
pub(crate) fn series_in(terms: &[Basic], z: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> R {
    let mut body: Basic = add(terms)?;
    if body.has(x) {
        let e: Basic = match leadterm(z, x, logx, &Basic::zero()) {
            Ok((_, e)) => e,
            Err(error) if caught(&error, true, true, false, true) => Basic::zero(),
            Err(error) => return Err(error),
        };
        if e.as_rational().is_some_and(|r| *r < Rat::ZERO) {
            if let Some(m) = integer_of(&ceiling(&m2(&int(-n), &e)?)?) {
                body = remove_o(&eval_nseries(&body, x, m, logx, &Basic::zero())?)?;
            }
        }
    }
    a2(&body, &order_in(&pwi(z, -n)?, x)?)
}

/// `gamma(z)` as `z` goes to `point`: Stirling's series for `|arg(c)| < pi`;
/// on the negative axis `gamma(z) = -pi/(z*sin(pi*z)*gamma(-z))` with the
/// series of `1/gamma(-z)`, the poles in the exact factor `1/sin(pi*z)`.
pub fn gamma_at_infinity(z: &Basic, point: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    let Some(r) = ray(point)? else { return Ok(None) };
    let count: i64 = n.max(1);
    let g: Vec<Rat> = stirling_coefficients(count as usize)?;
    let position: Option<i64> = r.compare((1, 1));
    let two_pi: Basic = m2(&int(2), &pi())?;
    if position.is_some_and(|p| p < 0) {
        let mut terms: Vec<Basic> = Vec::new();
        for (k, c) in g.iter().enumerate() {
            terms.push(m2(&number(c), &pwi(z, -(k as i64))?)?);
        }
        return mul(&[
            sqrt(&two_pi)?,
            pow(z, &sub(z, &Basic::half())?)?,
            exp(&minus(z)?)?,
            series_in(&terms, z, count, x, logx)?,
        ])
        .map(Some);
    }
    if position == Some(0) && r.negative() {
        let w: Basic = minus(z)?;
        let mut terms: Vec<Basic> = Vec::new();
        for (k, c) in g.iter().enumerate() {
            let signed: Rat = c.clone() * rat(alternating(k as i64), 1);
            terms.push(m2(&number(&signed), &pwi(&w, -(k as i64))?)?);
        }
        let sine: Basic = crate::functions::elementary::trigonometric::sin(&m2(&pi(), z)?)?;
        let factor: Basic = div(&minus(&pi())?, &mul(&[z.clone(), sine, sqrt(&two_pi)?])?)?;
        return mul(&[
            factor,
            pow(&w, &a2(z, &Basic::half())?)?,
            exp(&minus(z)?)?,
            series_in(&terms, &w, count, x, logx)?,
        ])
        .map(Some);
    }
    Ok(None)
}

/// `polygamma(m, z)` as `z` goes to `-oo`: `(-1)**m*polygamma(m, 1 - z) -
/// pi*d**m/dz**m cot(pi*z)` (DLMF 5.15.6), the first by its asymptotic series
/// at `oo`, the second exact (it has the poles).
pub fn polygamma_on_negative_axis(m: i64, z: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> R {
    let w: Basic = sub(&Basic::one(), z)?;
    // (`PolyGamma(m, w)` is the node, whatever its value)
    let node: Basic = Basic::new(Head::Function(Function::PolyGamma), vec![int(m), w]);
    let series: Basic = match crate::functions::aseries::aseries_rule(&node, n, &[int(m), Basic::oo()], x, logx)? {
        Some(series) => series,
        None => {
            return Err(crate::error::pole_error(
                "Asymptotic expansion of polygamma is not implemented.",
            ))
        }
    };
    let u: Basic = Dummy::new("u", &[]).0;
    let cot: Basic = crate::functions::elementary::trigonometric::cot(&m2(&pi(), &u)?)?;
    let derivative: Basic = if m > 0 {
        crate::core::function::diff(&cot, &[(u.clone(), m as u64)])?
    } else {
        cot
    };
    let reflected: Basic = subs(&derivative, &u, z)?;
    sub(&m2(&int(alternating(m)), &series)?, &m2(&pi(), &reflected)?)
}

/// `loggamma(z)` as `z` goes to `-oo` from above (below) the axis: Stirling's
/// series and `-log(1 - exp(2*pi*I*z))` (`-log(1 - exp(-2*pi*I*z))`), a bounded
/// oscillating term, which with the series of `loggamma(1 - z)` is the
/// reflection formula (DLMF 5.5.3, 5.11.1); the branch is the principal one,
/// continuous above (below) the cut. `None` on the axis, where the poles leave
/// no expansion.
pub fn loggamma_on_negative_axis(z: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    let side: i64 = match crate::core::series_inverse::approach_side(z, x, &Basic::one(), im)? {
        Some(side) if side == 1 || side == -1 => side,
        _ => return Ok(None),
    };
    let count: i64 = n.max(1);
    let mut terms: Vec<Basic> = vec![
        sub(&m2(&sub(z, &Basic::half())?, &log(z)?)?, z)?,
        div(&log(&m2(&int(2), &pi())?)?, &int(2))?,
    ];
    for k in 1..count {
        terms.push(div(
            &number(&bernoulli_number(2 * k as u64)?),
            &m2(&int(2 * k * (2 * k - 1)), &pwi(z, 2 * k - 1)?)?,
        )?);
    }
    let stirling: Basic = remove_o(&eval_nseries(&add(&terms)?, x, count, logx, &Basic::zero())?)?;
    let wave: Basic = exp(&mul(&[int(2 * side), pi(), i(), z.clone()])?)?;
    let oscillating: Basic = log(&sub(&Basic::one(), &wave)?)?;
    add(&[stirling, minus(&oscillating)?, order_in(&pwi(z, -count)?, x)?]).map(Some)
}

/// `uppergamma(a, z)` as `z` goes to `point` with `a` fixed: `z**(a -
/// 1)*exp(-z)*sum(u_k/z**k)` (DLMF 8.11.2, every direction of the principal
/// sheet).
pub fn uppergamma_at_infinity(a: &Basic, z: &Basic, point: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    if depends(a, x) || !infinite(point)? {
        return Ok(None);
    }
    let count: i64 = n.max(1);
    let mut terms: Vec<Basic> = Vec::new();
    let mut u: Basic = Basic::one();
    for k in 0..count {
        terms.push(m2(&u, &pwi(z, -k)?)?);
        u = m2(&u, &sub(a, &int(k + 1))?)?;
        if yes(&u, Predicate::zero) {
            break;
        }
    }
    mul(&[
        pow(z, &sub(a, &Basic::one())?)?,
        exp(&minus(z)?)?,
        series_in(&terms, z, count, x, logx)?,
    ])
    .map(Some)
}

fn incomplete_pole(a: &Basic) -> bool {
    yes(a, Predicate::integer) && yes(a, Predicate::nonpositive)
}

/// `lowergamma(a, z) = gamma(a) - uppergamma(a, z)` as `z` goes to `point`
/// (DLMF 8.2.3); `None` at a pole `a = 0, -1, ...`.
pub fn lowergamma_at_infinity(a: &Basic, z: &Basic, point: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    if incomplete_pole(a) {
        return Ok(None);
    }
    match uppergamma_at_infinity(a, z, point, n, x, logx)? {
        Some(upper) => sub(&gamma(a)?, &upper).map(Some),
        None => Ok(None),
    }
}

/// The constant of `erfc` at `c*oo`: 0 for `|arg(c)| < pi/2`, 1 on the Stokes
/// lines `|arg(c)| = pi/2` (half the jump: `erfc(I*y) = 1 - I*erfi(y)`), 2
/// beyond (DLMF 7.4.2).
pub fn erfc_constant(point: &Basic) -> O {
    Ok(ray(point)?
        .and_then(|r| r.compare((1, 2)))
        .map(|position| int(position + 1)))
}

/// `erfc(z)` as `z` goes to `point`: the constant of [`erfc_constant`] plus
/// `exp(-z**2)/(sqrt(pi)*z)*sum(...)` (DLMF 7.12.1); `None` when the leading
/// power of `z` is not found.
pub fn erfc_at_infinity(z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    let Some(constant) = erfc_constant(point)? else {
        return Ok(None);
    };
    let e: Basic = match leadterm(z, x, None, &Basic::zero()) {
        Ok((_, e)) => minus(&e)?,
        Err(error) if caught(&error, true, true, false, false) => return Ok(None),
        Err(error) => return Err(error),
    };
    if !yes(&e, Predicate::positive) {
        return Ok(None);
    }
    let Some(count) = integer_of(&ceiling(&div(&int(n), &e)?)?) else {
        return Ok(None);
    };
    let count: i64 = count.max(1);
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        terms.push(div(
            &m2(&int(alternating(k)), &factorial2(&int(2 * k - 1))?)?,
            &m2(&pwi(z, 2 * k + 1)?, &pwi(&int(2), k)?)?,
        )?);
    }
    terms.push(order_in(&pwi(z, -count)?, x)?);
    let scale: Basic = div(&exp(&minus(&pwi(z, 2)?)?)?, &sqrt(&pi())?)?;
    a2(&constant, &m2(&scale, &add(&terms)?)?).map(Some)
}

/// `expint(nu, z)` as `z` goes to `point` with `nu` fixed:
/// `exp(-z)/z*sum((-1)**k*rf(nu, k)/z**k)` (DLMF 8.20.2, every direction of the
/// principal sheet).
pub fn expint_at_infinity(nu: &Basic, z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    if depends(nu, x) || !infinite(point)? {
        return Ok(None);
    }
    let count: i64 = n.max(1);
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        terms.push(div(&m2(&int(alternating(k)), &rf(nu, &int(k))?)?, &pwi(z, k)?)?);
    }
    terms.push(order_in(&pwi(z, -count)?, x)?);
    m2(&div(&exp(&minus(z)?)?, z)?, &add(&terms)?).map(Some)
}

/// `expint(nu, z)` as the order `nu` goes to `+oo` with `z` fixed, `re(z) >
/// 0`: `exp(-z)*sum(T_k(-z)/(nu - 1)**(k + 1))`, with the Touchard polynomials
/// `T_k` (`exp(y*(exp(u) - 1)) = sum(T_k(y)*u**k/k!)`). Watson's lemma on
/// `expint(nu, z) = integral(exp(-z*exp(u) - (nu - 1)*u), (u, 0, oo))` (DLMF
/// 8.19.3 with `t = exp(u)`); `None` for another `z`.
pub fn expint_large_order(nu: &Basic, z: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    if depends(z, x) || !is_number(z) {
        return Ok(None);
    }
    if !numeric_value(z, 60).is_some_and(|value| parts(&value).0 > crate::core::evalf::Real::ZERO) {
        return Ok(None);
    }
    let count: i64 = n.max(1);
    let mut touchard: Vec<Basic> = vec![Basic::one()];
    for k in 0..count - 1 {
        let mut step: Vec<Basic> = Vec::new();
        for j in 0..=k {
            step.push(m2(&binomial(&int(k), &int(j))?, &touchard[j as usize])?);
        }
        touchard.push(expand_method(&mul(&[Basic::negative_one(), z.clone(), add(&step)?])?)?);
    }
    let q: Basic = sub(nu, &Basic::one())?;
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in touchard.iter().enumerate() {
        terms.push(div(c, &pwi(&q, k as i64 + 1)?)?);
    }
    m2(&exp(&minus(z)?)?, &series_in(&terms, &q, count + 1, x, logx)?).map(Some)
}

/// `sum(k!/z**k, k < n) + O(1/z**n)`.
fn factorial_series(z: &Basic, n: i64, x: &Basic) -> R {
    let count: i64 = n.max(1);
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        terms.push(div(&factorial(&int(k))?, &pwi(z, k)?)?);
    }
    terms.push(order_in(&pwi(z, -count)?, x)?);
    add(&terms)
}

/// `Ei(z)` as `z` goes to `point`: `exp(z)/z*sum(k!/z**k)` plus
/// `I*pi*sign(im(z))` (DLMF 6.12.2, and `Ei(z) = -E1(-z) +- I*pi` off the real
/// axis, from the principal logarithms of the series 6.6.1 and 6.6.2): the
/// constant leads in the left half-plane, `Ei(I*y)` tends to `I*pi`. On the
/// negative axis the side of the cut is that of `z` (`Ei(-y + I)` tends to
/// `I*pi`, `Ei(-y) = -E1(y)` is real); on the positive one the constant,
/// smaller than every term, is 0.
pub fn ei_at_infinity(z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    let Some(r) = ray(point)? else { return Ok(None) };
    let mut side: Option<i64> = r.upper();
    if side == Some(0) && r.negative() {
        side = crate::core::series_inverse::approach_side(z, x, &Basic::one(), im)?;
    }
    let Some(side) = side else { return Ok(None) };
    let body: Basic = m2(&div(&exp(z)?, z)?, &factorial_series(z, n, x)?)?;
    a2(&mul(&[int(side), i(), pi()])?, &body).map(Some)
}

/// `Shi(z)` (`sine`) or `Chi(z)` as `z` goes to `oo` or `-oo` along the real
/// axis: `(Ei(z) + E1(z))/2`, `(Ei(z) - E1(z))/2` (DLMF 6.2.15, 6.2.16 and
/// 6.6.1), both exponentials kept; `Shi` is odd, `Chi(-y) = Chi(y) + I*pi`.
/// `None` elsewhere.
pub fn hyperbolic_integral_at_infinity(sine: bool, z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    let positive: bool = is_oo(point);
    if !(positive || is_minus_oo(point)) || !real_for_real_x(z, x)? {
        return Ok(None);
    }
    let w: Basic = if positive { z.clone() } else { minus(z)? };
    let ei: Option<Basic> = ei_at_infinity(&w, &Basic::oo(), n, x)?;
    let e1: Option<Basic> = expint_at_infinity(&Basic::one(), &w, &Basic::oo(), n, x)?;
    let (Some(ei), Some(e1)) = (ei, e1) else {
        return Ok(None);
    };
    let both: Basic = if sine { a2(&ei, &e1)? } else { sub(&ei, &e1)? };
    let value: Basic = m2(&Basic::half(), &both)?;
    if positive {
        return Ok(Some(value));
    }
    if sine {
        minus(&value).map(Some)
    } else {
        a2(&value, &m2(&i(), &pi())?).map(Some)
    }
}

/// `Ci(z)` as `z` goes to `+-I*oo`: `Chi(-+I*z) +- I*pi/2`, from the series of
/// `Ci` and `Chi` (DLMF section 6.6); `None` elsewhere.
pub fn ci_on_imaginary_axis(z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    let sign: i64 = match ray(point)?.and_then(|r| r.turn) {
        Some(turn) if turn == rat(1, 2) => 1,
        Some(turn) if turn == rat(-1, 2) => -1,
        _ => return Ok(None),
    };
    let w: Basic = mul(&[int(-sign), i(), z.clone()])?;
    if !real_for_real_x(&w, x)? {
        return Ok(None);
    }
    match hyperbolic_integral_at_infinity(false, &w, &Basic::oo(), n, x)? {
        Some(chi) => a2(&chi, &mul(&[int(sign), i(), pi(), Basic::half()])?).map(Some),
        None => Ok(None),
    }
}

/// `li(z) = Ei(log(z))` as `z` goes to `point`: `z/log(z)*sum(k!/log(z)**k)`
/// with the order term on the scale of `log(z)` (DLMF 6.2.8, 6.12.2; the
/// constant of `Ei` is smaller than `z/log(z)**k` for every `k`).
pub fn li_at_infinity(z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    if !infinite(point)? {
        return Ok(None);
    }
    let lz: Basic = log(z)?;
    m2(&div(z, &lz)?, &factorial_series(&lz, n, x)?).map(Some)
}

/// `zeta(s, a)` as `a` goes to `point` with `s` fixed, for `|arg(c)| < pi`:
/// `a**(1 - s)*(1/(s - 1) + 1/(2*a) + sum(B_2k*rf(s, 2k -
/// 1)/((2k)!*a**(2k))))` (DLMF 25.11.43); `None` at `s = 1`, where the function
/// is infinite, and on the negative axis.
pub fn hurwitz_at_infinity(s: &Basic, a: &Basic, point: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    let Some(r) = ray(point)? else { return Ok(None) };
    let above: Basic = sub(s, &Basic::one())?;
    if depends(s, x) || yes(&above, Predicate::zero) {
        return Ok(None);
    }
    if !r.compare((1, 1)).is_some_and(|position| position < 0) {
        return Ok(None);
    }
    let count: i64 = n.max(2);
    let mut terms: Vec<Basic> = vec![div(&Basic::one(), &above)?, div(&Basic::half(), a)?];
    for k in 1..=count / 2 {
        let coefficient: Basic = div(
            &m2(&number(&bernoulli_number(2 * k as u64)?), &rf(s, &int(2 * k - 1))?)?,
            &factorial(&int(2 * k))?,
        )?;
        terms.push(m2(&coefficient, &pwi(a, -2 * k)?)?);
    }
    m2(
        &pow(a, &sub(&Basic::one(), s)?)?,
        &series_in(&terms, a, 2 * (count / 2) + 1, x, logx)?,
    )
    .map(Some)
}

/// `zeta(s)` as `s` goes to `+oo` (real): the Dirichlet series `1 + 2**(-s) +
/// ... + n**(-s)`, whose terms after the first are exponentially small, and
/// `O(s**(-n))` (DLMF 25.2.1); `None` in another direction, where the series
/// does not converge.
pub fn riemann_at_infinity(s: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    if !is_oo(point) {
        return Ok(None);
    }
    let count: i64 = n.max(1);
    let mut terms: Vec<Basic> = Vec::new();
    for k in 1..=count {
        terms.push(pow(&int(k), &minus(s)?)?);
    }
    terms.push(order_in(&pwi(s, -count)?, x)?);
    add(&terms).map(Some)
}

/// `polylog(m, z)` as `z` goes to `point` for a positive integer order `m`:
/// the polynomial in `log(-z)` of the inversion formula and
/// `-(-1)**m*sum(z**(-k)/k**m)`; the principal `log(-z)`, which gives the value
/// from below on the cut `z > 1` (that of the function there). `None` for
/// another order.
pub fn polylog_at_infinity(s: &Basic, z: &Basic, point: &Basic, n: i64, x: &Basic) -> O {
    let Some(m) = integer_of(s).filter(|m| *m >= 1) else {
        return Ok(None);
    };
    if !infinite(point)? {
        return Ok(None);
    }
    let u: Basic = Dummy::new("u", &[]).0;
    let shifted: Basic = bernoulli_polynomial(m, &u)?;
    let turn: Basic = mul(&[int(2), pi(), i()])?;
    let inner: Basic = a2(&Basic::half(), &div(&log(&minus(z)?)?, &turn)?)?;
    let polynomial: Basic = m2(
        &div(&minus(&pow(&turn, s)?)?, &factorial(&int(m))?)?,
        &subs(&shifted, &u, &inner)?,
    )?;
    let count: i64 = n.max(1);
    let mut terms: Vec<Basic> = vec![expand_method(&polynomial)?];
    for k in 1..count {
        let weight: Basic = Basic::integer(Int::from(k).pow(m as usize));
        terms.push(div(&int(-alternating(m)), &m2(&pwi(z, k)?, &weight)?)?);
    }
    terms.push(order_in(&pwi(z, -count)?, x)?);
    add(&terms).map(Some)
}

/// `T_m(z) = (z*d/dz)**m 1/(1 - z)` for `m < count` (`_lerch_numerators`).
fn lerch_numerators(z: &Basic, count: i64) -> PolyResult<Vec<Basic>> {
    use crate::polys::polytools::cancel;
    let w: Basic = Dummy::new("w", &[]).0;
    let mut t: Basic = div(&Basic::one(), &sub(&Basic::one(), &w)?)?;
    let mut found: Vec<Basic> = Vec::new();
    for _ in 0..count {
        found.push(cancel(&subs(&t, &w, z)?, &[])?);
        let slope: Basic = crate::core::function::diff(&t, &[(w.clone(), 1)])?;
        t = cancel(&m2(&w, &slope)?, &[])?;
    }
    Ok(found)
}

/// `lerchphi(z, s, a)` as `a` goes to `oo` with a number `z`, `|z| <= 1`, `z !=
/// 1`, and `s` fixed: `a**(-s)*sum((-1)**m*rf(s, m)/m!*T_m(z)/a**m)`. `None`
/// otherwise.
pub fn lerch_at_infinity(z: &Basic, s: &Basic, a: &Basic, point: &Basic, n: i64, x: &Basic, logx: Option<&Basic>) -> O {
    if !is_oo(point) || depends(z, x) || depends(s, x) || !is_number(z) {
        return Ok(None);
    }
    let Some(value) = numeric_value(z, 80) else {
        return Ok(None);
    };
    // |z| < 1 - 10**-20 (the squares, at the 80 bits of the value)
    let (re, im) = parts(&value);
    let tiny: crate::core::evalf::Real =
        crate::core::evalf::real_rat(&crate::numbers::rat_from_parts(Int::ONE, Int::from(10).pow(20)), 80);
    let edge: crate::core::evalf::Real = crate::core::evalf::real_int(&Int::ONE, 80) - tiny;
    if !(&re * &re + &im * &im < &edge * &edge || *z == Basic::negative_one()) {
        return Ok(None);
    }
    let count: i64 = n.max(1);
    let numerators: Vec<Basic> = lerch_numerators(z, count)?;
    let mut terms: Vec<Basic> = Vec::new();
    for (m, numerator) in numerators.iter().enumerate() {
        let m: i64 = m as i64;
        terms.push(div(
            &mul(&[int(alternating(m)), rf(s, &int(m))?, numerator.clone()])?,
            &m2(&factorial(&int(m))?, &pwi(a, m)?)?,
        )?);
    }
    m2(&pow(a, &minus(s)?)?, &series_in(&terms, a, count, x, logx)?).map(Some)
}

/// The leading term of `lowergamma(a, z)` (`lower`) or `uppergamma(a, z)` where
/// `z` goes to `point` with `a` fixed: `z**(a - 1)*exp(-z)` for `uppergamma`
/// (DLMF 8.11.2); for `lowergamma` `gamma(a)` where the exponential decays
/// (`|arg(c)| < pi/2`), `-z**(a - 1)*exp(-z)` where it grows; `None` elsewhere.
pub fn incomplete_gamma_leading(lower: bool, a: &Basic, z: &Basic, point: &Basic, x: &Basic) -> O {
    let Some(r) = ray(point)? else { return Ok(None) };
    if depends(a, x) {
        return Ok(None);
    }
    let upper: Basic = m2(&pow(z, &sub(a, &Basic::one())?)?, &exp(&minus(z)?)?)?;
    if !lower {
        return Ok(Some(upper));
    }
    if incomplete_pole(a) {
        return Ok(None);
    }
    match r.compare((1, 2)) {
        None | Some(0) => Ok(None),
        Some(position) if position < 0 => gamma(a).map(Some),
        Some(_) => minus(&upper).map(Some),
    }
}

/// `beta(a, b)` as one argument goes to an infinity off the negative axis with
/// the other fixed: `gamma(b)*exp(loggamma(a) - loggamma(a + b))` expanded
/// (Stirling's series of both, DLMF 5.11.1; `exp` of any branch of `loggamma`
/// is `gamma`); `None` otherwise.
pub fn beta_at_infinity(
    a: &Basic,
    b: &Basic,
    point_a: &Basic,
    point_b: &Basic,
    n: i64,
    x: &Basic,
    logx: Option<&Basic>,
) -> O {
    let (a, b, point_a) = if depends(b, x) && !depends(a, x) {
        (b, a, point_b)
    } else {
        (a, b, point_a)
    };
    if depends(b, x) || !depends(a, x) {
        return Ok(None);
    }
    let Some(r) = ray(point_a)? else { return Ok(None) };
    if !r.compare((1, 1)).is_some_and(|position| position < 0) {
        return Ok(None);
    }
    let exponent: Basic = sub(&loggamma(a)?, &loggamma(&a2(a, b)?)?)?;
    eval_nseries(&m2(&gamma(b)?, &exp(&exponent)?)?, x, n, logx, &Basic::zero()).map(Some)
}

/// Whether the sign `p` of `e` is refuted.
pub(crate) fn refuted(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_coefficients_of_stirling() {
        let found: Vec<String> = stirling_coefficients(5)
            .unwrap()
            .iter()
            .map(|g| g.to_string())
            .collect();
        assert_eq!(found, ["1", "1/12", "1/288", "-139/51840", "-571/2488320"]);
    }

    #[test]
    fn the_large_order_of_expint() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let nu: Basic = div(&Basic::one(), &x).unwrap();
        let found: Option<Basic> = expint_large_order(&nu, &int(3), 3, &x, None).unwrap();
        assert_eq!(found.unwrap().to_string(), "(x - 2*x**2 + x**3 + O(x**4))*exp(-3)");
    }
}
