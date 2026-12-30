//! Port of `sympy_extras/solvers/hypergeometric_pullbacks.py`: second order
//! linear equations solved by Gauss's hypergeometric function of a rational
//! function, `y = W(x) 2F1(a, b; c; f(x))` with `f` a rational function of
//! degree up to six (or `max_degree`), `W` a product of powers of polynomials
//! and an exponential.
//!
//! The normal form `z'' = r z` of such an equation is that of the pullback of
//! Gauss's equation by `f`: with `e_0, e_1, e_oo` its exponent differences at
//! `0, 1, oo`,
//!
//! ```text
//! r = f'^2 R(f) - {f, x}/2,
//! R(t) = (e_0^2 - 1)/(4 t^2) + (e_1^2 - 1)/(4 (t - 1)^2)
//!        + (1 + e_oo^2 - e_0^2 - e_1^2)/(4 t (t - 1)).
//! ```
//!
//! 1. The places of `r` (its irreducible denominators over `QQ` and infinity)
//!    are found with their exponent differences and, at the integer ones,
//!    whether a logarithm occurs (Frobenius' recurrence);
//! 2. for each degree the places are distributed over the three fibres and
//!    the outside (the apparent ones only), with ramification indices, so that
//!    the exponent differences agree and the Riemann-Hurwitz formula holds;
//!    Gauss equations with reducible monodromy are left to Kovacic's
//!    algorithm;
//! 3. `f` is `c V_0/V_oo` when two fibres have no invisible point, with the
//!    constant `c` a common root of quadratics; otherwise it is found by the
//!    quotient of formal solutions (Imamoglu and van Hoeij) at a rational place
//!    of the fibre of `0`: `f = Phi^-1(C s(x))` for one unknown constant `C`, a
//!    common root of the maximal minors of a linear system;
//! 4. every candidate `f` is checked by the identity above, exactly, in
//!    rational functions over `QQ`.
//!
//! The choices (rational coefficients of `f`, projective equivalence only, the
//! form of the answer) and the references are those of the docstring of the
//! Python module. `None` means that no pullback of degree up to `max_degree`
//! was found (or the time was up), not that there is none.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::assumptions::is_number;
use crate::core::basic::{Basic, Head};
use crate::core::mul::{div, neg};
use crate::error::{zero_division, PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::{denom, gcd, int as integer_value, isqrt, lcm, numer, rat, rat_from_parts, Int, Rat};
use crate::polys::densearith::{
    dup_add, dup_div, dup_exquo, dup_mul, dup_mul_ground, dup_neg, dup_pow, dup_rem, dup_sub,
};
use crate::polys::densebasic::dup_strip;
use crate::polys::densetools::{dup_diff, dup_eval, dup_integrate, dup_monic, dup_shift};
use crate::polys::domains::QQ;
use crate::polys::euclidtools::{dup_gcdex, dup_invert, dup_qq_gcd};
use crate::polys::factortools::dup_qq_factor;
use crate::solvers::kovacic::failure;
use crate::timeout::{check, clock};

type R = PolyResult<Basic>;

/// Dense polynomials over `QQ`, the leading coefficient first (`QPoly`).
type QPoly = Vec<Rat>;

/// The squares of the exponent differences at `0, 1, oo`.
type Squares = (Rat, Rat, Rat);

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn half_of(e: &Basic) -> R {
    div(e, &int(2))
}
fn length(e: &Basic) -> usize {
    e.to_string().chars().count()
}
/// The errors Python's `except (ValueError, TypeError, NotImplementedError)`
/// takes.
fn refused(e: &PolyError) -> bool {
    match e {
        PolyError::Value(_) | PolyError::Type(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(NOT_PORTED_PREFIX),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// dense polynomials over QQ

fn padd(f: &[Rat], g: &[Rat]) -> QPoly {
    dup_add(f, g, &QQ)
}
fn psub(f: &[Rat], g: &[Rat]) -> QPoly {
    dup_sub(f, g, &QQ)
}
fn pmul(f: &[Rat], g: &[Rat]) -> QPoly {
    dup_mul(f, g, &QQ)
}
fn pscale(f: &[Rat], c: &Rat) -> QPoly {
    dup_mul_ground(f, c, &QQ)
}
fn ppow(f: &[Rat], n: usize) -> QPoly {
    dup_pow(f, n, &QQ)
}
fn pdiff(f: &[Rat]) -> QPoly {
    dup_diff(f, 1, &QQ)
}
fn prem(f: &[Rat], g: &[Rat]) -> PolyResult<QPoly> {
    dup_rem(f, g, &QQ)
}
fn pquo(f: &[Rat], g: &[Rat]) -> PolyResult<QPoly> {
    dup_exquo(f, g, &QQ)
}
fn monic(f: &[Rat]) -> PolyResult<QPoly> {
    dup_monic(f, &QQ)
}
/// (`_pgcd`).
fn pgcd(f: &[Rat], g: &[Rat]) -> PolyResult<QPoly> {
    if f.is_empty() {
        return monic(g);
    }
    if g.is_empty() {
        return monic(f);
    }
    monic(&dup_qq_gcd(f, g))
}
/// (`_deg`).
fn deg(f: &[Rat]) -> i64 {
    f.len() as i64 - 1
}
/// (`_const`).
fn constant_poly(c: Rat) -> QPoly {
    if c.is_zero() {
        Vec::new()
    } else {
        vec![c]
    }
}
/// (`_x`).
fn variable() -> QPoly {
    vec![Rat::ONE, Rat::ZERO]
}
/// `c x**i`, the constant nonzero.
fn monomial(c: Rat, i: usize) -> QPoly {
    let mut found: QPoly = vec![Rat::ZERO; i + 1];
    found[0] = c;
    found
}
/// The coefficient of `x**i` (`_coefficient`).
fn coefficient(f: &[Rat], i: usize) -> Rat {
    if i < f.len() {
        f[f.len() - 1 - i].clone()
    } else {
        Rat::ZERO
    }
}
/// The coefficients from the constant term up, `count` of them.
fn low_coefficients(f: &[Rat], count: usize) -> Series {
    (0..count).map(|i| coefficient(f, i)).collect()
}
/// The polynomial of the coefficients given from the constant term up
/// (`_from_low`).
fn from_low(coefficients: &[Rat]) -> QPoly {
    let high: QPoly = coefficients.iter().rev().cloned().collect();
    dup_strip(&high, &QQ)
}
/// `x**n f(1/x)` (`n >= deg f`) (`_reversed`).
fn reversed(f: &[Rat], n: i64) -> QPoly {
    dup_strip(&low_coefficients(f, (n + 1).max(0) as usize), &QQ)
}

// ---------------------------------------------------------------------------
// rational functions over QQ

/// A rational function `num/den` over `QQ`, reduced, with a monic denominator
/// (`_RF`).
#[derive(Clone, Debug, PartialEq)]
struct Rf {
    num: QPoly,
    den: QPoly,
}

impl Rf {
    fn new(num: QPoly, den: QPoly) -> PolyResult<Rf> {
        let (mut num, mut den) = (dup_strip(&num, &QQ), dup_strip(&den, &QQ));
        if den.is_empty() {
            return Err(zero_division("zero denominator"));
        }
        if num.is_empty() {
            den = vec![Rat::ONE];
        } else {
            let g: QPoly = pgcd(&num, &den)?;
            if deg(&g) > 0 {
                num = pquo(&num, &g)?;
                den = pquo(&den, &g)?;
            }
            let inverse: Rat = Rat::ONE / &den[0];
            num = pscale(&num, &inverse);
            den = pscale(&den, &inverse);
        }
        Ok(Rf { num, den })
    }

    fn constant(c: Rat) -> Rf {
        Rf {
            num: constant_poly(c),
            den: vec![Rat::ONE],
        }
    }

    fn is_zero(&self) -> bool {
        self.num.is_empty()
    }

    fn plus(&self, other: &Rf) -> PolyResult<Rf> {
        Rf::new(
            padd(&pmul(&self.num, &other.den), &pmul(&other.num, &self.den)),
            pmul(&self.den, &other.den),
        )
    }

    fn minus(&self, other: &Rf) -> PolyResult<Rf> {
        Rf::new(
            psub(&pmul(&self.num, &other.den), &pmul(&other.num, &self.den)),
            pmul(&self.den, &other.den),
        )
    }

    fn times(&self, other: &Rf) -> PolyResult<Rf> {
        Rf::new(pmul(&self.num, &other.num), pmul(&self.den, &other.den))
    }

    fn over(&self, other: &Rf) -> PolyResult<Rf> {
        if other.is_zero() {
            return Err(zero_division("division by zero"));
        }
        Rf::new(pmul(&self.num, &other.den), pmul(&self.den, &other.num))
    }

    fn scaled(&self, c: &Rat) -> PolyResult<Rf> {
        Rf::new(pscale(&self.num, c), self.den.clone())
    }

    fn diff(&self) -> PolyResult<Rf> {
        Rf::new(
            psub(&pmul(&pdiff(&self.num), &self.den), &pmul(&self.num, &pdiff(&self.den))),
            pmul(&self.den, &self.den),
        )
    }

    /// The degree as a rational function (the largest of the degrees of the
    /// numerator and the denominator).
    fn degree(&self) -> i64 {
        deg(&self.num).max(deg(&self.den))
    }

    /// `self(f)`.
    fn composed(&self, f: &Rf) -> PolyResult<Rf> {
        let top: usize = self.degree().max(0) as usize;
        let homogenised = |p: &[Rat]| -> QPoly {
            // sum p_i A**i B**(top - i)
            let mut total: QPoly = Vec::new();
            for i in 0..p.len() {
                let c: Rat = coefficient(p, i);
                if !c.is_zero() {
                    let term: QPoly = pmul(&ppow(&f.num, i), &ppow(&f.den, top - i));
                    total = padd(&total, &pscale(&term, &c));
                }
            }
            total
        };
        Rf::new(homogenised(&self.num), homogenised(&self.den))
    }
}

/// `{f, x} = f'''/f' - 3/2 (f''/f')**2` (`_schwarzian`).
fn schwarzian(f: &Rf) -> PolyResult<Rf> {
    let d1: Rf = f.diff()?;
    let d2: Rf = d1.diff()?;
    let d3: Rf = d2.diff()?;
    let ratio: Rf = d2.over(&d1)?;
    d3.over(&d1)?.minus(&ratio.times(&ratio)?.scaled(&rat(3, 2))?)
}

/// `R(t)` of `z'' = R z`, Riemann's equation with the exponent differences of
/// squares `e2` at `0, 1, oo` (`_riemann_invariant`).
fn riemann_invariant(e2: &Squares) -> PolyResult<Rf> {
    let (e0, e1, ei) = e2;
    let (t, t1): (QPoly, QPoly) = (variable(), vec![Rat::ONE, Rat::from(-1)]);
    let (tt, t1t1): (QPoly, QPoly) = (pmul(&t, &t), pmul(&t1, &t1));
    let num: QPoly = padd(
        &padd(&pscale(&t1t1, &(e0 - Rat::ONE)), &pscale(&tt, &(e1 - Rat::ONE))),
        &pscale(&pmul(&t, &t1), &(Rat::ONE + ei - e0 - e1)),
    );
    Rf::new(num, pscale(&pmul(&tt, &t1t1), &Rat::from(4)))
}

/// The invariant `f'**2 R(f) - {f, x}/2` of the pullback by `f`
/// (`_pullback`).
fn pullback(f: &Rf, e2: &Squares) -> PolyResult<Rf> {
    let d1: Rf = f.diff()?;
    let composed: Rf = riemann_invariant(e2)?.composed(f)?;
    d1.times(&d1)?
        .times(&composed)?
        .minus(&schwarzian(f)?.scaled(&rat(1, 2))?)
}

// ---------------------------------------------------------------------------
// conversions to and from expressions

/// (`_dup_of`).
fn dup_of(e: &Basic, x: &Basic) -> PolyResult<Option<QPoly>> {
    let p = match crate::polys::polytools::Poly::new(e, std::slice::from_ref(x)) {
        Ok(p) => p,
        Err(err) if refused(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let coefficients: Option<QPoly> = p.all_coeffs()?.iter().map(|c| c.as_rational().cloned()).collect();
    Ok(coefficients.map(|c| dup_strip(&c, &QQ)))
}

/// (`_rf_of`).
fn rf_of(e: &Basic, x: &Basic) -> PolyResult<Option<Rf>> {
    let parts = crate::polys::polytools::cancel(e, &[]).and_then(|c| crate::core::expr::as_numer_denom(&c));
    let (num, den) = match parts {
        Ok(parts) => parts,
        Err(err) if failure(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    match (dup_of(&num, x)?, dup_of(&den, x)?) {
        (Some(n), Some(d)) if !d.is_empty() => Ok(Some(Rf::new(n, d)?)),
        _ => Ok(None),
    }
}

/// (`_number`).
fn number(q: &Rat) -> Basic {
    Basic::from_rational(q.clone())
}

/// (`_expr_of`).
fn expr_of(f: &[Rat], x: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in f.iter().enumerate() {
        if !c.is_zero() {
            terms.push(mul(&number(c), &pow(x, &int((f.len() - 1 - i) as i64))?)?);
        }
    }
    add(&terms)
}

/// (`_rf_expr`).
fn rf_expr(f: &Rf, x: &Basic) -> R {
    div(&expr_of(&f.num, x)?, &expr_of(&f.den, x)?)
}

// ---------------------------------------------------------------------------
// arithmetic in Q[x]/(P), for the expansions at the irrational places

/// The field `QQ[x]/(P)` of a monic irreducible `P`: elements are the
/// remainders modulo `P` (`_Residues`).
struct Residues<'a> {
    modulus: &'a [Rat],
}

impl Residues<'_> {
    fn mul(&self, f: &[Rat], g: &[Rat]) -> PolyResult<QPoly> {
        prem(&pmul(f, g), self.modulus)
    }

    /// The coefficients of `f(theta + t)` (`P(theta) = 0`) of `t**0` to
    /// `t**(count - 1)`.
    fn taylor(&self, f: &[Rat], count: usize) -> PolyResult<Vec<QPoly>> {
        let mut result: Vec<QPoly> = Vec::new();
        let mut g: QPoly = f.to_vec();
        let mut factorial: Rat = Rat::ONE;
        for i in 0..count {
            if i > 0 {
                g = pdiff(&g);
                factorial *= Rat::from(i as i64);
            }
            result.push(if g.is_empty() {
                Vec::new()
            } else {
                prem(&pscale(&g, &(Rat::ONE / &factorial)), self.modulus)?
            });
        }
        Ok(result)
    }

    /// The coefficients of the power series `num/den` (`den[0]` invertible).
    fn series_quotient(&self, num: &[QPoly], den: &[QPoly], count: usize) -> PolyResult<Vec<QPoly>> {
        let inverse: QPoly = dup_invert(&den[0], self.modulus, &QQ)?;
        let mut result: Vec<QPoly> = Vec::new();
        for n in 0..count {
            check()?;
            let mut value: QPoly = num.get(n).cloned().unwrap_or_default();
            for j in 1..=n {
                if j < den.len() && !den[j].is_empty() && !result[n - j].is_empty() {
                    value = psub(&value, &self.mul(&den[j], &result[n - j])?);
                }
            }
            result.push(self.mul(&value, &inverse)?);
        }
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// the places of the normal form

/// A place of `z'' = r z`: an irreducible polynomial (`None` for infinity), the
/// square of its exponent difference, the exponent difference when it is
/// rational, and whether a logarithm occurs (`_Place`).
#[derive(Clone, Debug)]
struct Place {
    poly: Option<QPoly>,
    degree: usize,
    delta2: Rat,
    delta: Option<Rat>,
    log: bool,
}

impl Place {
    fn new(poly: Option<QPoly>, delta2: Rat, log: bool) -> Place {
        Place {
            degree: poly.as_ref().map_or(1, |p| p.len() - 1),
            poly,
            delta: rational_sqrt(&delta2),
            delta2,
            log,
        }
    }

    /// Whether the exponent difference is a (known) integer.
    fn integral(&self) -> bool {
        self.delta.as_ref().is_some_and(Rat::is_int)
    }

    fn apparent(&self) -> bool {
        self.integral() && !self.log
    }
}

/// (`_rational_sqrt`).
fn rational_sqrt(q: &Rat) -> Option<Rat> {
    if *q < Rat::ZERO {
        return None;
    }
    let (n, d): (Int, Int) = (numer(q), denom(q));
    let (rn, rd): (Int, Int) = (isqrt(&n), isqrt(&d));
    if &rn * &rn == n && &rd * &rd == d {
        return Some(rat_from_parts(rn, rd));
    }
    None
}

/// `r(1/x)/x**4`: the invariant in the coordinate `1/x` (`_at_infinity`).
fn at_infinity(r: &Rf) -> PolyResult<Rf> {
    let top: i64 = r.degree();
    // the powers of x left by the reversal of the shorter of the two
    Rf::new(
        reversed(&r.num, top),
        pmul(&reversed(&r.den, top), &monomial(Rat::ONE, 4)),
    )
}

/// A nonnegative integer exponent difference as a machine integer.
fn small(delta: &Rat) -> PolyResult<usize> {
    usize::try_from(&numer(delta))
        .map_err(|_| crate::error::overflow(format!("the exponent difference {} is too large", delta)))
}

/// Whether the formal solutions of `z'' = r z` at the roots of `P` (a double
/// factor of the denominator) with the integer exponent difference `delta >=
/// 1` have a logarithm: the recurrence of the smaller exponent fails at `n =
/// delta` (`_logarithmic`).
fn logarithmic(r: &Rf, p: &[Rat], delta: usize) -> PolyResult<bool> {
    let k = Residues { modulus: p };
    let count: usize = delta + 1;
    let num: Vec<QPoly> = k.taylor(&r.num, count)?;
    let den: Vec<QPoly> = k.taylor(&r.den, count + 2)?;
    // den(theta + t) = t**2 (...): its coefficients 0 and 1 vanish
    let rho: Vec<QPoly> = k.series_quotient(&num, &den[2..], count)?;
    let mut c: Vec<QPoly> = vec![vec![Rat::ONE]];
    for n in 1..=delta {
        check()?;
        let mut value: QPoly = Vec::new();
        for j in 0..n {
            if !rho[n - j].is_empty() && !c[j].is_empty() {
                value = padd(&value, &k.mul(&rho[n - j], &c[j])?);
            }
        }
        if n == delta {
            return Ok(!value.is_empty());
        }
        let (n, delta) = (integer_value(n as i64), integer_value(delta as i64));
        let indicial: Int = &n * (&n - &delta);
        c.push(pscale(&value, &rat_from_parts(Int::ONE, indicial)));
    }
    Ok(true)
}

/// Whether a logarithm occurs at the place `p` with the exponent difference
/// `delta` (`None` when it is irrational).
fn has_logarithm(r: &Rf, p: &[Rat], delta: Option<&Rat>) -> PolyResult<bool> {
    match delta {
        Some(delta) if delta.is_int() => Ok(delta.is_zero() || logarithmic(r, p, small(delta)?)?),
        _ => Ok(false),
    }
}

/// The places of a Fuchsian `z'' = r z` (poles of order two at most, `r =
/// O(1/x**2)` at infinity), ordinary points left out; `None` when `r` is not
/// Fuchsian or an exponent difference is not the same at the conjugate points
/// (`_places`).
fn places_of(r: &Rf) -> PolyResult<Option<Vec<Place>>> {
    if r.is_zero() {
        return Ok(None);
    }
    let order: i64 = deg(&r.den) - deg(&r.num);
    if order < 2 {
        return Ok(None);
    }
    let four: Rat = Rat::from(4);
    let (_, factors) = dup_qq_factor(&r.den, &QQ)?;
    let mut places: Vec<Place> = Vec::new();
    for (p, m) in factors {
        let p: QPoly = monic(&p)?;
        if m > 2 {
            return Ok(None);
        }
        if m == 1 {
            places.push(Place::new(Some(p), Rat::ONE, true));
            continue;
        }
        // A = r (x - theta)**2 at theta: num/(den/P**2 * P'**2) modulo P
        let rest: QPoly = pquo(&r.den, &pmul(&p, &p))?;
        let dp: QPoly = pdiff(&p);
        let scale: QPoly = prem(&pmul(&rest, &pmul(&dp, &dp)), &p)?;
        let a: QPoly = prem(&pmul(&r.num, &dup_invert(&scale, &p, &QQ)?), &p)?;
        if deg(&a) > 0 {
            return Ok(None);
        }
        let delta2: Rat = Rat::ONE + &four * a.first().unwrap_or(&Rat::ZERO);
        let log: bool = has_logarithm(r, &p, rational_sqrt(&delta2).as_ref())?;
        places.push(Place::new(Some(p), delta2, log));
    }
    if order == 3 {
        places.push(Place::new(None, Rat::ONE, true));
    } else if order == 2 {
        let delta2: Rat = Rat::ONE + &four * (&r.num[0] / &r.den[0]);
        if delta2 != Rat::ONE {
            let log: bool = has_logarithm(&at_infinity(r)?, &variable(), rational_sqrt(&delta2).as_ref())?;
            places.push(Place::new(None, delta2, log));
        }
    }
    Ok(Some(places))
}

// ---------------------------------------------------------------------------
// truncated power series over QQ (coefficients from the constant term up)

/// (`Series`).
type Series = Vec<Rat>;

/// `1 + O(x**n)`.
fn unit_series(n: usize) -> Series {
    let mut one: Series = vec![Rat::ZERO; n];
    if let Some(first) = one.first_mut() {
        *first = Rat::ONE;
    }
    one
}

/// (`_smul`).
fn smul(a: &[Rat], b: &[Rat], n: usize) -> Series {
    let mut result: Series = vec![Rat::ZERO; n];
    for (i, ai) in a.iter().take(n).enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, bj) in b.iter().take(n - i).enumerate() {
            if !bj.is_zero() {
                result[i + j] += ai * bj;
            }
        }
    }
    result
}

/// (`_sinv`).
fn sinv(a: &[Rat], n: usize) -> Series {
    let mut result: Series = Vec::new();
    let inverse: Rat = Rat::ONE / &a[0];
    for k in 0..n {
        let mut value: Rat = if k == 0 { Rat::ONE } else { Rat::ZERO };
        for j in 1..=k.min(a.len() - 1) {
            value -= &a[j] * &result[k - j];
        }
        result.push(value * &inverse);
    }
    result
}

/// `a**alpha` for `a[0] = 1` (`_spow`).
fn spow(a: &[Rat], alpha: &Rat, n: usize) -> Series {
    let mut g: Series = vec![Rat::ONE];
    for k in 1..n {
        let mut value: Rat = Rat::ZERO;
        for j in 1..=k.min(a.len() - 1) {
            if !a[j].is_zero() {
                let factor: Rat = alpha * Rat::from(j as i64) - Rat::from((k - j) as i64);
                value += factor * &a[j] * &g[k - j];
            }
        }
        g.push(value / Rat::from(k as i64));
    }
    g
}

/// `exp(h)` for `h[0] = 0` (`_sexp`).
fn sexp(h: &[Rat], n: usize) -> Series {
    let mut e: Series = vec![Rat::ONE];
    for k in 1..n {
        let mut value: Rat = Rat::ZERO;
        for j in 1..=k.min(h.len() - 1) {
            if !h[j].is_zero() {
                value += Rat::from(j as i64) * &h[j] * &e[k - j];
            }
        }
        e.push(value / Rat::from(k as i64));
    }
    e
}

/// The compositional inverse of `t*phi(t)` (`phi[0] = 1`), as the coefficients
/// of `w**1 .. w**(n - 1)` (index `i` for `w**i`, index 0 zero), by Lagrange's
/// inversion `[w**i] = [t**(i - 1)] (1/phi)**i / i` (`_sreverse`).
fn sreverse(phi: &[Rat], n: usize) -> Series {
    let g: Series = sinv(phi, n);
    let mut result: Series = vec![Rat::ZERO; n];
    let mut power: Series = unit_series(n);
    for i in 1..n {
        power = smul(&power, &g, n);
        result[i] = &power[i - 1] / Rat::from(i as i64);
    }
    result
}

/// The coefficients of `x**2 r` at `0` (a double pole there)
/// (`_laurent_at_zero`).
fn laurent_at_zero(r: &Rf, n: usize) -> Series {
    // den = x**2 * rest
    let rest: Series = r.den[..r.den.len() - 2].iter().rev().cloned().collect();
    let num: Series = r.num.iter().rev().cloned().collect();
    smul(&num, &sinv(&rest, n), n)
}

/// At the double pole `0` of `r` with the exponent difference `delta`: `U` with
/// `z_+/z_- = x**delta U(x)` (`U(0) = 1`) when `delta` is not an integer, `h`
/// with `z_2/z_1 = log(x) + h(x)` (`h(0) = 0`) when `delta = 0`
/// (`_local_quotient`).
fn local_quotient(r: &Rf, delta: &Rat, n: usize) -> Series {
    let rho: Series = laurent_at_zero(r, n);
    let convolved = |c: &[Rat], k: usize| -> Rat {
        let mut total: Rat = Rat::ZERO;
        for j in 0..k {
            total += &rho[k - j] * &c[j];
        }
        total
    };
    if delta.is_zero() {
        let mut c: Series = vec![Rat::ONE];
        let mut d: Series = vec![Rat::ZERO];
        for k in 1..n {
            let step: Rat = Rat::from(k as i64);
            let square: Rat = &step * &step;
            let next: Rat = convolved(&c, k) / &square;
            let value: Rat = convolved(&d, k) - Rat::from(2) * &step * &next;
            c.push(next);
            d.push(value / &square);
        }
        return smul(&d, &sinv(&c, n), n);
    }
    let mut plus: Series = vec![Rat::ONE];
    let mut minus: Series = vec![Rat::ONE];
    for k in 1..n {
        let step: Rat = Rat::from(k as i64);
        let next: Rat = convolved(&plus, k) / (&step * (&step + delta));
        plus.push(next);
        let next: Rat = convolved(&minus, k) / (&step * (&step - delta));
        minus.push(next);
    }
    smul(&plus, &sinv(&minus, n), n)
}

/// `sigma` with `s(x) = x**k sigma(x)`: `U**(1/e0)` (`delta = k e0`), or `exp(k
/// h)` (logarithmic) (`_normalised_quotient`).
fn normalised_quotient(r: &Rf, delta: &Rat, e0: &Rat, k: usize, n: usize) -> Series {
    let q: Series = local_quotient(r, delta, n);
    if delta.is_zero() {
        let k: Rat = Rat::from(k as i64);
        let scaled: Series = q.iter().map(|c| &k * c).collect();
        return sexp(&scaled, n);
    }
    spow(&q, &(Rat::ONE / e0), n)
}

// ---------------------------------------------------------------------------
// polynomials in the unknown constant C: dense, the leading coefficient first

/// The determinant of a square matrix of polynomials over `QQ` (Bareiss's
/// fraction-free elimination) (`_cpoly_det`).
fn cpoly_det(matrix: &[Vec<QPoly>]) -> PolyResult<QPoly> {
    let n: usize = matrix.len();
    let mut m: Vec<Vec<QPoly>> = matrix.to_vec();
    let mut negated: bool = false;
    let mut previous: QPoly = vec![Rat::ONE];
    for k in 0..n - 1 {
        if m[k][k].is_empty() {
            let Some(i) = (k + 1..n).find(|i| !m[*i][k].is_empty()) else {
                return Ok(Vec::new());
            };
            m.swap(k, i);
            negated = !negated;
        }
        for i in k + 1..n {
            check()?;
            for j in k + 1..n {
                let cross: QPoly = psub(&pmul(&m[i][j], &m[k][k]), &pmul(&m[i][k], &m[k][j]));
                m[i][j] = pquo(&cross, &previous)?;
            }
        }
        previous = m[k][k].clone();
    }
    let det: &QPoly = &m[n - 1][n - 1];
    Ok(if negated { dup_neg(det, &QQ) } else { det.clone() })
}

/// A basis of the solutions of `rows * v = 0` over `QQ` (`_nullspace`).
fn nullspace(rows: &[Vec<Rat>], columns: usize) -> PolyResult<Vec<Vec<Rat>>> {
    let mut m: Vec<Vec<Rat>> = rows
        .iter()
        .filter(|row| row.iter().any(|v| !v.is_zero()))
        .cloned()
        .collect();
    let mut pivots: Vec<usize> = Vec::new();
    let mut rank: usize = 0;
    for col in 0..columns {
        check()?;
        let Some(found) = (rank..m.len()).find(|i| !m[*i][col].is_zero()) else {
            continue;
        };
        m.swap(rank, found);
        let inverse: Rat = Rat::ONE / &m[rank][col];
        let pivot: Vec<Rat> = m[rank].iter().map(|v| v * &inverse).collect();
        for (i, row) in m.iter_mut().enumerate() {
            if i != rank && !row[col].is_zero() {
                let factor: Rat = row[col].clone();
                for (a, b) in row.iter_mut().zip(&pivot) {
                    *a -= &factor * b;
                }
            }
        }
        m[rank] = pivot;
        pivots.push(col);
        rank += 1;
        if rank == m.len() {
            break;
        }
    }
    let mut basis: Vec<Vec<Rat>> = Vec::new();
    for free in (0..columns).filter(|c| !pivots.contains(c)) {
        let mut v: Vec<Rat> = vec![Rat::ZERO; columns];
        v[free] = Rat::ONE;
        for (row, col) in m.iter().zip(&pivots) {
            v[*col] = Rat::ZERO - &row[free];
        }
        basis.push(v);
    }
    Ok(basis)
}

/// The nonzero rational roots of `p` (`_rational_roots`).
fn rational_roots(p: &[Rat]) -> PolyResult<Vec<Rat>> {
    let mut p: QPoly = dup_strip(p, &QQ);
    while p.last().is_some_and(Rat::is_zero) {
        p.pop();
    }
    if deg(&p) < 1 {
        return Ok(Vec::new());
    }
    let (_, factors) = dup_qq_factor(&p, &QQ)?;
    Ok(factors
        .iter()
        .filter(|(g, _)| deg(g) == 1)
        .map(|(g, _)| Rat::ZERO - &g[1] / &g[0])
        .collect())
}

// ---------------------------------------------------------------------------
// fibres: the distributions of the places over 0, 1 and infinity

/// The index of a place and its ramification index.
type Member = (usize, usize);

/// What tells two fibres apart (`_Fibre.key`).
type FibreKey = (Vec<Member>, Rat, usize);

/// The places over one of `0, 1, oo`: `members` (index of the place,
/// ramification index), the square of the exponent difference of Gauss's
/// equation there, and the number of invisible points (each of index
/// `hidden_index`, `hidden_index * e = 1`) (`_Fibre`; its `log`, which nothing
/// reads, is left out).
#[derive(Clone, Debug)]
struct Fibre {
    members: Vec<Member>,
    e2: Rat,
    hidden: usize,
    hidden_index: usize,
}

impl Fibre {
    fn key(&self) -> FibreKey {
        let mut members: Vec<Member> = self.members.clone();
        members.sort_unstable();
        (members, self.e2.clone(), self.hidden)
    }
}

/// A distribution of the places of degree `degree` (`_Leaf`).
#[derive(Clone, Debug)]
struct Leaf {
    degree: usize,
    fibres: [Fibre; 3],
}

/// A fibre being filled (`_Open`).
#[derive(Clone, Debug, Default)]
struct Open {
    members: Vec<Member>,
    weight: usize,
    e2: Option<Rat>,
    log: Option<bool>,
}

/// An integer exponent difference without a logarithm (an apparent or ordinary
/// point of Gauss's equation) (`_degenerate`).
fn degenerate(e: Option<&Rat>, log: bool) -> bool {
    e.is_some_and(Rat::is_int) && !log
}

/// Whether Gauss's equation of these exponent differences has reducible
/// monodromy: `e0 +- e1 +- einf` an odd integer (one of `a, b, c - a, c - b` an
/// integer); decided numerically (with a margin) when one of them is
/// irrational, which only errs towards `true` (`_reducible`).
fn reducible(e2: [&Rat; 3]) -> bool {
    let roots: Vec<Rat> = e2.iter().filter_map(|e| rational_sqrt(e)).collect();
    if let [e0, e1, ei] = roots.as_slice() {
        for s1 in [1, -1] {
            for s2 in [1, -1] {
                let total: Rat = e0 + Rat::from(s1) * e1 + Rat::from(s2) * ei;
                if total.is_int() && numer(&total) % integer_value(2) != Int::ZERO {
                    return true;
                }
            }
        }
        return false;
    }
    // a negative square is an imaginary exponent difference
    let parts: Vec<(f64, f64)> = e2
        .iter()
        .map(|e| {
            let value: f64 = e.to_f64().value();
            if value < 0.0 {
                (0.0, (-value).sqrt())
            } else {
                (value.sqrt(), 0.0)
            }
        })
        .collect();
    for t1 in [1.0, -1.0] {
        for t2 in [1.0, -1.0] {
            let re: f64 = parts[0].0 + t1 * parts[1].0 + t2 * parts[2].0;
            let im: f64 = parts[0].1 + t1 * parts[1].1 + t2 * parts[2].1;
            let nearest: f64 = re.round();
            if (re - nearest).hypot(im) < 1e-9 && nearest % 2.0 != 0.0 {
                return true;
            }
        }
    }
    false
}

/// The search of [`leaves_of`]: what its local functions share.
struct Distribution<'a> {
    places: &'a [Place],
    order: Vec<usize>,
    degree: usize,
    target: usize,
    fibres: [Open; 3],
    found: Vec<Leaf>,
    keys: BTreeSet<(FibreKey, FibreKey, FibreKey)>,
}

impl Distribution<'_> {
    /// (`options`).
    fn options(&self, place: &Place, fibre: &Open) -> Vec<(usize, Rat)> {
        let mut result: Vec<(usize, Rat)> = Vec::new();
        for k in 1..=(self.degree - fibre.weight) / place.degree {
            let e2: Rat = &place.delta2 / Rat::from((k * k) as i64);
            if fibre.e2.as_ref().is_some_and(|present| *present != e2) {
                continue;
            }
            let e: Option<Rat> = rational_sqrt(&e2);
            if place.log {
                if !e.as_ref().is_some_and(Rat::is_int) || fibre.log == Some(false) {
                    continue;
                }
            } else if fibre.log == Some(true) || degenerate(e.as_ref(), false) {
                continue;
            }
            result.push((k, e2));
        }
        result
    }

    /// (`close`).
    fn close(&mut self, ramification: usize) {
        let degree: usize = self.degree;
        let mut choices: Vec<Vec<Fibre>> = Vec::new();
        for fibre in &self.fibres {
            let closed = |e2: Rat, hidden: usize, hidden_index: usize| Fibre {
                members: fibre.members.clone(),
                e2,
                hidden,
                hidden_index,
            };
            let mut these: Vec<Fibre> = Vec::new();
            let e2: Rat = fibre.e2.clone().unwrap_or(Rat::ZERO);
            if fibre.members.is_empty() {
                for k in (2..=degree).filter(|k| degree % k == 0) {
                    these.push(closed(rat(1, (k * k) as i64), degree / k, k));
                }
            } else if fibre.log == Some(true) {
                if fibre.weight == degree {
                    these.push(closed(e2, 0, 1));
                }
            } else {
                let e: Option<Rat> = rational_sqrt(&e2);
                match e.filter(|e| numer(e) == Int::ONE && !e.is_int()) {
                    Some(e) => {
                        // (an index beyond the degree divides 0 only)
                        let k: usize = usize::try_from(&denom(&e)).unwrap_or(usize::MAX);
                        let left: usize = degree - fibre.weight;
                        if left % k == 0 {
                            these.push(closed(e2, left / k, k));
                        }
                    }
                    None if fibre.weight == degree => these.push(closed(e2, 0, 1)),
                    None => {}
                }
            }
            if these.is_empty() {
                return;
            }
            choices.push(these);
        }
        for f0 in &choices[0] {
            for f1 in &choices[1] {
                for f2 in &choices[2] {
                    let invisible = |f: &Fibre| f.hidden * (f.hidden_index - 1);
                    if ramification + invisible(f0) + invisible(f1) + invisible(f2) != self.target {
                        continue;
                    }
                    if reducible([&f0.e2, &f1.e2, &f2.e2]) {
                        continue;
                    }
                    // (the fibres of 1 and oo are not told apart)
                    let (k1, k2) = (f1.key(), f2.key());
                    let (k1, k2) = if k1 <= k2 { (k1, k2) } else { (k2, k1) };
                    if self.keys.insert((f0.key(), k1, k2)) {
                        self.found.push(Leaf {
                            degree,
                            fibres: [f0.clone(), f1.clone(), f2.clone()],
                        });
                    }
                }
            }
        }
    }

    /// (`assign`).
    fn assign(&mut self, position: usize, ramification: usize) -> PolyResult<()> {
        check()?;
        if ramification > self.target {
            return Ok(());
        }
        if position == self.order.len() {
            self.close(ramification);
            return Ok(());
        }
        let index: usize = self.order[position];
        let places: &[Place] = self.places;
        let place: &Place = &places[index];
        let targets: usize = if position == 0 { 1 } else { 3 };
        for j in 0..targets {
            for (k, e2) in self.options(place, &self.fibres[j]) {
                let saved: Open = self.fibres[j].clone();
                let fibre: &mut Open = &mut self.fibres[j];
                fibre.members.push((index, k));
                fibre.weight += place.degree * k;
                fibre.e2 = Some(e2);
                fibre.log = Some(place.log);
                self.assign(position + 1, ramification + place.degree * (k - 1))?;
                self.fibres[j] = saved;
            }
        }
        if place.apparent() && position > 0 {
            if let Some(delta) = &place.delta {
                // a critical point of f outside the three fibres
                let index: usize = usize::try_from(&numer(delta)).unwrap_or(usize::MAX);
                let more: usize = index.saturating_sub(1).saturating_mul(place.degree);
                self.assign(position + 1, ramification.saturating_add(more))?;
            }
        }
        Ok(())
    }
}

/// The distributions of the places for a pullback of degree `degree`, the
/// place `first` over `0` (`_leaves`).
fn leaves_of(places: &[Place], first: usize, degree: usize) -> PolyResult<Vec<Leaf>> {
    let mut order: Vec<usize> = vec![first];
    order.extend((0..places.len()).filter(|i| *i != first));
    let mut search = Distribution {
        places,
        order,
        degree,
        target: 2 * degree - 2,
        fibres: Default::default(),
        found: Vec::new(),
        keys: BTreeSet::new(),
    };
    search.assign(0, 0)?;
    Ok(search.found)
}

// ---------------------------------------------------------------------------
// the pullback for a distribution

/// (`_LABELS`).
const LABELS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

/// The product of the finite places of `members` to their indices
/// (`_product`).
fn product_of(places: &[Place], members: &[Member]) -> QPoly {
    let mut result: QPoly = vec![Rat::ONE];
    for (index, k) in members {
        if let Some(p) = &places[*index].poly {
            result = pmul(&result, &ppow(p, *k));
        }
    }
    result
}

/// (`_at_infinity_index`).
fn at_infinity_index(places: &[Place], members: &[Member]) -> usize {
    members
        .iter()
        .find(|(index, _)| places[*index].poly.is_none())
        .map_or(0, |(_, k)| *k)
}

/// A pullback with the squares of its exponent differences (`_Found`, and the
/// candidates of the two methods).
#[derive(Clone, Debug)]
struct Found {
    f: Rf,
    e2: Squares,
}

/// The candidates `f = c V0/Voo` of a distribution with two fibres without
/// invisible points (in either labelling), with their exponent differences in
/// the order `0, 1, oo` (`_visible`).
fn visible(r: &Rf, places: &[Place], leaf: &Leaf) -> PolyResult<Vec<Found>> {
    let mut found: Vec<Found> = Vec::new();
    for labels in LABELS {
        let [zero, one, infinity] = labels.map(|i| &leaf.fibres[i]);
        if zero.hidden != 0 || infinity.hidden != 0 {
            continue;
        }
        let (v0, voo) = (product_of(places, &zero.members), product_of(places, &infinity.members));
        let k0: i64 = at_infinity_index(places, &zero.members) as i64;
        let koo: i64 = at_infinity_index(places, &infinity.members) as i64;
        // the order of f at infinity: deg Voo - deg V0
        if deg(&voo) - deg(&v0) != k0 - koo {
            continue;
        }
        let e2: Squares = (zero.e2.clone(), one.e2.clone(), infinity.e2.clone());
        let g: Rf = Rf::new(v0, voo)?;
        for c in constants(r, &g, &e2)? {
            found.push(Found {
                f: g.scaled(&c)?,
                e2: e2.clone(),
            });
        }
        break;
    }
    Ok(found)
}

/// The points at which identities in `x` are tested (`_POINTS`).
const POINTS: [(i64, i64); 12] = [
    (2, 1),
    (3, 1),
    (-2, 1),
    (5, 1),
    (1, 3),
    (-3, 1),
    (7, 1),
    (-1, 3),
    (11, 1),
    (2, 5),
    (-7, 2),
    (13, 3),
];

/// The Taylor coefficients of `f` at `x0` of `t**0 .. t**(n - 1)`, `None` at a
/// pole (`_jet`).
fn jet(f: &Rf, x0: &Rat, n: usize) -> Option<Series> {
    let den: QPoly = dup_shift(&f.den, x0, &QQ);
    if den.last().map_or(true, Rat::is_zero) {
        return None;
    }
    let num: QPoly = dup_shift(&f.num, x0, &QQ);
    Some(smul(
        &low_coefficients(&num, n),
        &sinv(&low_coefficients(&den, n), n),
        n,
    ))
}

/// (`_value`).
fn value_at(f: &Rf, x0: &Rat) -> Option<Rat> {
    let den: Rat = dup_eval(&f.den, x0, &QQ);
    if den.is_zero() {
        return None;
    }
    Some(dup_eval(&f.num, x0, &QQ) / den)
}

/// `{g, x}` at a point from the Taylor coefficients `g0 .. g3`
/// (`_schwarzian_at`).
fn schwarzian_at(jet: &[Rat]) -> Option<Rat> {
    let d1: &Rat = &jet[1];
    if d1.is_zero() {
        return None;
    }
    let ratio: Rat = Rat::from(2) * &jet[2] / d1;
    Some(Rat::from(6) * &jet[3] / d1 - rat(3, 2) * &ratio * &ratio)
}

/// (`_riemann_at`).
fn riemann_at(t: &Rat, e2: &Squares) -> Option<Rat> {
    let (e0, e1, ei) = e2;
    if t.is_zero() || *t == Rat::ONE {
        return None;
    }
    let one: Rat = Rat::ONE;
    let t1: Rat = t - &one;
    let (tt, t1t1): (Rat, Rat) = (t * t, &t1 * &t1);
    let num: Rat = (e0 - &one) * &t1t1 + (e1 - &one) * &tt + (&one + ei - e0 - e1) * t * &t1;
    Some(num / (Rat::from(4) * tt * t1t1))
}

/// Whether `r = f'**2 R(f) - {f, x}/2` at `count` rational points (a necessary
/// condition, checked before the identity itself) (`_agrees_at_points`).
fn agrees_at_points(r: &Rf, f: &Rf, e2: &Squares, count: usize) -> bool {
    let mut agreed: usize = 0;
    for (n, d) in POINTS {
        let x0: Rat = rat(n, d);
        let (Some(value), Some(jet)) = (value_at(r, &x0), jet(f, &x0, 4)) else {
            continue;
        };
        let (Some(schwarzian), Some(invariant)) = (schwarzian_at(&jet), riemann_at(&jet[0], e2)) else {
            continue;
        };
        if &jet[1] * &jet[1] * invariant - schwarzian / Rat::from(2) != value {
            return false;
        }
        agreed += 1;
        if agreed == count {
            return true;
        }
    }
    true
}

/// The constants `c` with `r = (c g)'**2 R(c g) - {g, x}/2`: the rational roots
/// common to the quadratics in `c` of `4 K g**2 (c g - 1)**2 = g'**2 Rn(c g)` at
/// rational points, `K = r + {g, x}/2` and `Rn(t) = 4 t**2 (t - 1)**2 R(t)`
/// (`_constants`).
fn constants(r: &Rf, g: &Rf, e2: &Squares) -> PolyResult<Vec<Rat>> {
    let (e0, e1, ei) = e2;
    let one: Rat = Rat::ONE;
    let mut common: Option<QPoly> = None;
    let mut used: usize = 0;
    for (n, d) in POINTS {
        let x0: Rat = rat(n, d);
        let (Some(value), Some(jet)) = (value_at(r, &x0), jet(g, &x0, 4)) else {
            continue;
        };
        if jet[0].is_zero() {
            continue;
        }
        let Some(schwarzian) = schwarzian_at(&jet) else {
            continue;
        };
        let k: Rat = value + schwarzian / Rat::from(2);
        let g0: &Rat = &jet[0];
        let g2: Rat = g0 * g0;
        let slope: Rat = &jet[1] * &jet[1];
        let k4: Rat = Rat::from(4) * k;
        let quadratic: QPoly = vec![
            &k4 * &g2 * &g2 - &slope * &g2 * (ei - &one),
            Rat::from(-2) * &k4 * &g2 * g0 - &slope * g0 * (&one - e0 + e1 - ei),
            &k4 * &g2 - &slope * (e0 - &one),
        ];
        let q: QPoly = dup_strip(&quadratic, &QQ);
        if q.is_empty() {
            continue;
        }
        let next: QPoly = match &common {
            None => q,
            Some(present) => pgcd(present, &q)?,
        };
        if deg(&next) < 1 {
            return Ok(Vec::new());
        }
        common = Some(next);
        used += 1;
        if used == 4 {
            break;
        }
    }
    match common {
        Some(common) if used >= 2 => rational_roots(&common),
        _ => Ok(Vec::new()),
    }
}

/// The ramification index, the exponent differences and the length of a
/// series.
type SeriesKey = (usize, Rat, Squares, usize);

/// The series `f(C) = Psi(C s(x))` of the quotient method at the base place `0`
/// of `r` (exponent difference `delta`), by ramification index, exponent
/// differences and length (`_SeriesCache`).
struct SeriesCache<'a> {
    r: &'a Rf,
    delta: Rat,
    found: BTreeMap<SeriesKey, Vec<QPoly>>,
}

impl SeriesCache<'_> {
    /// The coefficients `f_n(C)` of `x**n`, `n < length`, polynomials in `C`: `f
    /// = sum_i psi_i C**i s(x)**i`.
    fn series(&mut self, k: usize, e0: &Rat, e2: &Squares, length: usize) -> PolyResult<Vec<QPoly>> {
        let key: SeriesKey = (k, e0.clone(), e2.clone(), length);
        if let Some(known) = self.found.get(&key) {
            return Ok(known.clone());
        }
        let sigma: Series = normalised_quotient(self.r, &self.delta, e0, k, length);
        let gauss: Series = local_quotient(&riemann_invariant(e2)?, e0, length);
        let phi: Series = if e0.is_zero() {
            sexp(&gauss, length)
        } else {
            spow(&gauss, &(Rat::ONE / e0), length)
        };
        let psi: Series = sreverse(&phi, length);
        let mut result: Vec<QPoly> = vec![Vec::new(); length];
        let mut power: Series = unit_series(length);
        let mut i: usize = 1;
        while i * k < length {
            check()?;
            power = smul(&power, &sigma, length);
            if !psi[i].is_zero() {
                for n in i * k..length {
                    let c: Rat = &psi[i] * &power[n - i * k];
                    if !c.is_zero() {
                        result[n] = padd(&result[n], &monomial(c, i));
                    }
                }
            }
            i += 1;
        }
        self.found.insert(key, result.clone());
        Ok(result)
    }
}

/// The candidates of the quotient method at the place `base` (at `0`, in the
/// fibre of `0`) (`_quotient`).
fn quotient(
    places: &[Place],
    leaf: &Leaf,
    base: usize,
    cache: &mut SeriesCache<'_>,
    deadline: f64,
) -> PolyResult<Vec<Found>> {
    let nothing: Vec<Found> = Vec::new();
    let [zero, mut one, mut infinity] = [&leaf.fibres[0], &leaf.fibres[1], &leaf.fibres[2]];
    let weight = |fibre: &Fibre| -> usize { fibre.members.iter().map(|(i, k)| places[*i].degree * k).sum() };
    // the fibre with more visible points over infinity: fewer unknowns
    if weight(one) > weight(infinity) {
        std::mem::swap(&mut one, &mut infinity);
    }
    let e2: Squares = (zero.e2.clone(), one.e2.clone(), infinity.e2.clone());
    let Some((_, k)) = zero.members.iter().find(|(i, _)| *i == base) else {
        return Ok(nothing);
    };
    let k: usize = *k;
    if places[base].delta.is_none() {
        return Ok(nothing);
    }
    let Some(e0) = rational_sqrt(&zero.e2) else {
        return Ok(nothing);
    };
    let d: usize = leaf.degree;
    let (v0, voo) = (product_of(places, &zero.members), product_of(places, &infinity.members));
    let (s0, soo) = (weight(zero), weight(infinity));
    if s0 > d || soo > d {
        return Ok(nothing);
    }
    let (da, db): (usize, usize) = (d - s0, d - soo);
    let columns: usize = da + 1 + db + 1;
    // the rows which do not involve C: B - A divisible by the places over 1
    let multiples =
        |v: &[Rat], bound: usize| -> Vec<QPoly> { (0..=bound).map(|i| pmul(v, &monomial(Rat::ONE, i))).collect() };
    let (multiples_a, multiples_b) = (multiples(&v0, da), multiples(&voo, db));
    let row_at = |a: &[QPoly], b: &[QPoly], power: usize| -> Vec<Rat> {
        a.iter()
            .map(|p| Rat::ZERO - coefficient(p, power))
            .chain(b.iter().map(|p| coefficient(p, power)))
            .collect()
    };
    let mut free_rows: Vec<Vec<Rat>> = Vec::new();
    for (index, kk) in &one.members {
        let Some(p) = &places[*index].poly else {
            // deg(B - A) <= d - kk
            for power in d - kk + 1..=d {
                free_rows.push(row_at(&multiples_a, &multiples_b, power));
            }
            continue;
        };
        let pk: QPoly = ppow(p, *kk);
        let remainders = |v: &[QPoly]| -> PolyResult<Vec<QPoly>> { v.iter().map(|m| prem(m, &pk)).collect() };
        let (remainders_a, remainders_b) = (remainders(&multiples_a)?, remainders(&multiples_b)?);
        for power in 0..pk.len() - 1 {
            free_rows.push(row_at(&remainders_a, &remainders_b, power));
        }
    }
    // (without rows: the unit vectors)
    let basis: Vec<Vec<Rat>> = nullspace(&free_rows, columns)?;
    let width: usize = basis.len();
    if width == 0 {
        return Ok(nothing);
    }
    // the series of f(C) = Psi(C s(x))
    let length: usize = 3 * d + 8;
    let series: Vec<QPoly> = cache.series(k, &e0, &e2, length)?;
    if clock() > deadline {
        return Ok(nothing);
    }
    // the rows: [f Voo beta - V0 alpha]_n = 0
    let voo_low: Series = low_coefficients(&voo, voo.len());
    let v0_low: Series = low_coefficients(&v0, v0.len());
    let mut ftilde: Vec<QPoly> = Vec::new();
    for n in 0..length {
        let mut value: QPoly = Vec::new();
        for m in (n + 1).saturating_sub(voo_low.len())..=n {
            if !series[m].is_empty() && !voo_low[n - m].is_zero() {
                value = padd(&value, &pscale(&series[m], &voo_low[n - m]));
            }
        }
        ftilde.push(value);
    }
    // the coefficient of alpha_i in the row n
    let alpha_at = |n: usize, i: usize| -> Rat {
        match n.checked_sub(i).and_then(|m| v0_low.get(m)) {
            Some(c) => Rat::ZERO - c,
            None => Rat::ZERO,
        }
    };
    let mut rows: Vec<Vec<QPoly>> = Vec::new();
    for n in k..length {
        let mut full: Vec<QPoly> = (0..=da).map(|i| constant_poly(alpha_at(n, i))).collect();
        full.extend((0..=db).map(|i| n.checked_sub(i).map_or_else(Vec::new, |m| ftilde[m].clone())));
        let mut reduced: Vec<QPoly> = Vec::new();
        for v in &basis {
            let mut total: QPoly = Vec::new();
            for (c, p) in v.iter().zip(&full) {
                if !c.is_zero() && !p.is_empty() {
                    total = padd(&total, &pscale(p, c));
                }
            }
            reduced.push(total);
        }
        if reduced.iter().any(|p| !p.is_empty()) {
            rows.push(reduced);
        }
    }
    if rows.len() < width + 1 {
        return Ok(nothing);
    }
    let mut common: Option<QPoly> = None;
    let mut start: usize = 0;
    let mut tried: usize = 0;
    while start + width <= rows.len() && tried < 6 {
        if clock() > deadline {
            return Ok(nothing);
        }
        let det: QPoly = cpoly_det(&rows[start..start + width])?;
        start += 1;
        if det.is_empty() {
            continue;
        }
        tried += 1;
        let next: QPoly = match &common {
            None => det,
            Some(present) => pgcd(present, &det)?,
        };
        let settled: bool = deg(&next) < 1 || tried >= 3;
        common = Some(next);
        if settled {
            break;
        }
    }
    let Some(common) = common else {
        return Ok(nothing);
    };
    let mut found: Vec<Found> = Vec::new();
    for c in rational_roots(&common)? {
        let values: Series = ftilde.iter().map(|p| dup_eval(p, &c, &QQ)).collect();
        let mut numeric_rows: Vec<Vec<Rat>> = free_rows.clone();
        for n in k..length {
            let mut row: Vec<Rat> = (0..=da).map(|i| alpha_at(n, i)).collect();
            row.extend((0..=db).map(|i| n.checked_sub(i).map_or(Rat::ZERO, |m| values[m].clone())));
            numeric_rows.push(row);
        }
        for v in nullspace(&numeric_rows, columns)?.iter().take(2) {
            let a: QPoly = pmul(&v0, &from_low(&v[..da + 1]));
            let b: QPoly = pmul(&voo, &from_low(&v[da + 1..]));
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let f: Rf = Rf::new(a, b)?;
            if f.degree() >= 1 {
                found.push(Found { f, e2: e2.clone() });
            }
        }
    }
    Ok(found)
}

/// `z'' = r z` is the pullback of Riemann's equation with the exponent
/// differences `exponents = (e0, e1, einf)` at `0, 1, oo` by the rational
/// function `f`: `r = f'**2 R(f) - {f, x}/2` (`HypergeometricPullback`).
#[derive(Clone, Debug, PartialEq)]
pub struct HypergeometricPullback {
    pub f: Basic,
    pub exponents: (Basic, Basic, Basic),
}

/// The pullbacks `f` of the smallest degree `<= max_degree` with `r` their
/// invariant (those found by the cheapest distributions which give one), each
/// checked exactly; empty when none is found (`_search`).
fn search(r: &Rf, max_degree: usize, seconds: Option<f64>) -> PolyResult<Vec<Found>> {
    let seconds: f64 = seconds.unwrap_or_else(|| {
        let settings = crate::settings::settings();
        settings.timeout.unwrap_or(30.0) * settings.time_scale
    });
    let deadline: f64 = clock() + seconds;
    let nothing: Vec<Found> = Vec::new();
    let Some(places) = places_of(r)? else {
        return Ok(nothing);
    };
    if places.iter().map(|p| p.degree).sum::<usize>() < 3 {
        return Ok(nothing);
    }
    // the base: a rational place with a non-integer rational exponent
    // difference, or a logarithmic one with difference 0 (moved to x = 0)
    let vanishing = |p: &Place| p.delta.as_ref().is_some_and(Rat::is_zero);
    let mut base: Option<usize> = None;
    for (i, place) in places.iter().enumerate() {
        if place.degree != 1 || place.delta.is_none() {
            continue;
        }
        if (!place.integral() || vanishing(place)) && base.map_or(true, |b| vanishing(&places[b]) && !vanishing(place))
        {
            base = Some(i);
        }
    }
    let mut moved: Rf = r.clone();
    let mut shift: Option<Rat> = None;
    let mut inverted: bool = false;
    let mut moved_places: Vec<Place> = places.clone();
    if let Some(b) = base {
        match &places[b].poly {
            None => {
                inverted = true;
                moved = at_infinity(r)?;
            }
            Some(p) => {
                let s: Rat = Rat::ZERO - &p[1];
                moved = Rf::new(dup_shift(&r.num, &s, &QQ), dup_shift(&r.den, &s, &QQ))?;
                shift = Some(s);
            }
        }
        let Some(found_places) = places_of(&moved)? else {
            return Ok(nothing);
        };
        moved_places = found_places;
        let origin: QPoly = variable();
        base = moved_places.iter().position(|p| p.poly.as_ref() == Some(&origin));
        if base.is_none() {
            return Ok(nothing);
        }
    }
    let first: usize = base.unwrap_or_else(|| moved_places.iter().position(|p| !p.apparent()).unwrap_or(0));
    let mut found: Vec<Found> = Vec::new();
    let mut cache = SeriesCache {
        r: &moved,
        delta: base.and_then(|b| moved_places[b].delta.clone()).unwrap_or(Rat::ZERO),
        found: BTreeMap::new(),
    };
    for degree in 1..=max_degree {
        let mut leaves: Vec<Leaf> = leaves_of(&moved_places, first, degree)?;
        leaves.sort_by_key(cost);
        let mut success: Option<usize> = None;
        for leaf in &leaves {
            check()?;
            if clock() > deadline || success.is_some_and(|s| cost(leaf) > s) {
                break;
            }
            let mut candidates: Vec<Found> = visible(&moved, &moved_places, leaf)?;
            if let Some(b) = base.filter(|_| candidates.is_empty()) {
                candidates = quotient(&moved_places, leaf, b, &mut cache, deadline)?;
            }
            for Found { f, e2 } in candidates {
                if !agrees_at_points(&moved, &f, &e2, 3) || pullback(&f, &e2)? != moved {
                    continue;
                }
                let g: Rf = moved_back(&f, shift.as_ref(), inverted)?;
                if !found.iter().any(|h| h.f == g && h.e2 == e2) {
                    found.push(Found { f: g, e2 });
                    success = Some(cost(leaf));
                }
            }
        }
        if !found.is_empty() || clock() > deadline {
            break;
        }
    }
    Ok(found)
}

/// The order in which the distributions are tried: those with two fibres
/// without invisible points first (`f = c V0/Voo`), then by the number of
/// invisible points (the unknowns of the quotient method) (`_cost`).
fn cost(leaf: &Leaf) -> usize {
    let mut hidden: Vec<usize> = leaf.fibres.iter().map(|f| f.hidden).collect();
    hidden.sort_unstable();
    if hidden[1] == 0 {
        0
    } else {
        1 + hidden[0] + hidden[1]
    }
}

/// `f` of the coordinate before the base was moved to `0` (`_moved_back`).
fn moved_back(f: &Rf, shift: Option<&Rat>, inverted: bool) -> PolyResult<Rf> {
    if inverted {
        let top: i64 = f.degree();
        return Rf::new(reversed(&f.num, top), reversed(&f.den, top));
    }
    match shift {
        Some(shift) => {
            let back: Rat = Rat::ZERO - shift;
            Rf::new(dup_shift(&f.num, &back, &QQ), dup_shift(&f.den, &back, &QQ))
        }
        None => Ok(f.clone()),
    }
}

/// The invariant `f'**2 R(f) - {f, x}/2` of the pullback by the rational
/// function `f` of Riemann's equation with the exponent differences `exponents
/// = (e0, e1, einf)` at `0, 1, oo` (in the normal form `z'' = r z`), or `None`
/// when `f` or the squares of the exponent differences are not rational over
/// `QQ` (`pullback_invariant`).
pub fn pullback_invariant(f: &Basic, exponents: &(Basic, Basic, Basic), x: &Basic) -> PolyResult<Option<Basic>> {
    let g: Option<Rf> = rf_of(f, x)?;
    let square = |e: &Basic| -> PolyResult<Option<Rat>> { Ok(mul(e, e)?.as_rational().cloned()) };
    let squares = (square(&exponents.0)?, square(&exponents.1)?, square(&exponents.2)?);
    let (Some(g), (Some(e0), Some(e1), Some(ei))) = (g, squares) else {
        return Ok(None);
    };
    Ok(Some(rf_expr(&pullback(&g, &(e0, e1, ei))?, x)?))
}

/// A rational function `f` of degree `<= max_degree` and exponent differences
/// `e0, e1, einf` with `r = f'**2 R(f) - {f, x}/2`, the invariant of the
/// pullback of Riemann's equation (`z'' = r z` the normal form), or `None`
/// (none found within `seconds`, by default the time limit of the settings)
/// (`hypergeometric_pullback`).
pub fn hypergeometric_pullback(
    r: &Basic,
    x: &Basic,
    max_degree: usize,
    seconds: Option<f64>,
) -> PolyResult<Option<HypergeometricPullback>> {
    let Some(big_r) = rf_of(r, x)? else {
        return Ok(None);
    };
    let presented: Vec<Found> = search(&big_r, max_degree, seconds)?
        .iter()
        .map(presentation)
        .collect::<PolyResult<_>>()?;
    let Some(best) = presented.iter().min_by_key(|h| presentation_score(h)) else {
        return Ok(None);
    };
    Ok(Some(HypergeometricPullback {
        f: argument(&best.f, x)?,
        exponents: exponents_of(&best.e2)?,
    }))
}

/// The nonnegative exponent difference of square `e2` (`_exponent`).
fn exponent(e2: &Rat) -> R {
    match rational_sqrt(e2) {
        Some(root) => Ok(number(&root)),
        None => pow(&number(e2), &Basic::half()),
    }
}

fn exponents_of(e2: &Squares) -> PolyResult<(Basic, Basic, Basic)> {
    Ok((exponent(&e2.0)?, exponent(&e2.1)?, exponent(&e2.2)?))
}

// ---------------------------------------------------------------------------
// the solutions: W(x) 2F1(A, B; C; f) with W a product of powers of polynomials

/// Hermite's reduction of the proper fraction `num/den` (`den` monic): `(g, a,
/// b)` with `num/den = g' + a/b`, `b` squarefree (Bronstein, *Symbolic
/// Integration I*, 2.2, HermiteReduce) (`_hermite`).
fn hermite(num: &[Rat], den: &[Rat]) -> PolyResult<(Rf, QPoly, QPoly)> {
    let mut g: Rf = Rf::constant(Rat::ZERO);
    let mut d_minus: QPoly = pgcd(den, &pdiff(den))?;
    let d_star: QPoly = pquo(den, &d_minus)?;
    let mut big_a: QPoly = num.to_vec();
    while deg(&d_minus) > 0 {
        let d_minus2: QPoly = pgcd(&d_minus, &pdiff(&d_minus))?;
        let d_minus_star: QPoly = pquo(&d_minus, &d_minus2)?;
        let a: QPoly = dup_neg(&pquo(&pmul(&d_star, &pdiff(&d_minus)), &d_minus)?, &QQ);
        let (s, _, h) = dup_gcdex(&a, &d_minus_star, &QQ)?;
        // B a + C D_minus_star = A with deg B < deg D_minus_star
        let b: QPoly = prem(&pmul(&pscale(&s, &(Rat::ONE / &h[0])), &big_a), &d_minus_star)?;
        let c: QPoly = pquo(&psub(&big_a, &pmul(&b, &a)), &d_minus_star)?;
        big_a = psub(&c, &pquo(&pmul(&pdiff(&b), &d_star), &d_minus_star)?);
        g = g.plus(&Rf::new(b, d_minus)?)?;
        d_minus = d_minus2;
    }
    Ok((g, big_a, d_star))
}

/// The coefficients of a monic irreducible polynomial made coprime integers,
/// positive at `0` (or of positive leading coefficient when it vanishes there)
/// (the coefficients of `_display`).
fn display_coefficients(p: &[Rat]) -> QPoly {
    let denominator: Int = p.iter().fold(Int::ONE, |l, c| lcm(&l, &denom(c)));
    let cleared: Vec<Int> = p.iter().map(|c| numer(&(c * Rat::from(denominator.clone())))).collect();
    let mut content: Int = cleared.iter().fold(Int::ZERO, |g, c| gcd(&g, c));
    if cleared.last().is_some_and(|c| *c < Int::ZERO) {
        content = -content;
    }
    cleared
        .into_iter()
        .map(|c| rat_from_parts(c, content.clone()))
        .collect()
}

/// `prod P**e` over monic irreducible polynomials `P` with expression
/// exponents, and an exponential (`_Product`).
#[derive(Clone, Debug)]
struct Product {
    powers: Vec<(QPoly, Basic)>,
    exponent: Basic,
}

impl Product {
    fn new() -> Product {
        Product {
            powers: Vec::new(),
            exponent: Basic::zero(),
        }
    }

    /// Multiply by `p**e` (up to a constant) (`add`).
    fn multiply(&mut self, p: &[Rat], e: &Basic) -> PolyResult<()> {
        if deg(p) < 1 {
            return Ok(());
        }
        let (_, factors) = dup_qq_factor(p, &QQ)?;
        for (g, m) in factors {
            let key: QPoly = monic(&g)?;
            let term: Basic = mul(&int(m as i64), e)?;
            match self.powers.iter_mut().find(|(k, _)| *k == key) {
                Some((_, present)) => *present = add(&[present.clone(), term])?,
                None => self.powers.push((key, term)),
            }
        }
        Ok(())
    }

    /// The number of the factors which are not `1`.
    fn factors(&self) -> usize {
        let zero: Basic = Basic::zero();
        self.powers.iter().filter(|(_, e)| *e != zero).count() + usize::from(self.exponent != zero)
    }

    fn expression(&self, x: &Basic) -> R {
        let mut sorted: Vec<&(QPoly, Basic)> = self.powers.iter().collect();
        sorted.sort_by_cached_key(|(k, _)| {
            let magnitudes: QPoly = k
                .iter()
                .map(|c| if *c < Rat::ZERO { Rat::ZERO - c } else { c.clone() })
                .collect();
            (k.len(), magnitudes, k.clone())
        });
        let mut factors: Vec<Basic> = Vec::new();
        for (key, e) in sorted {
            if *e != Basic::zero() {
                factors.push(pow(&expr_of(&display_coefficients(key), x)?, e)?);
            }
        }
        if self.exponent != Basic::zero() {
            factors.push(crate::functions::elementary::exponential::exp(&self.exponent)?);
        }
        crate::core::mul::mul(&factors)
    }
}

/// `exp(-Integral(p)/2)` as powers of irreducible polynomials (the logarithmic
/// part of constant residues) and an exponential (`_exponential_factor`).
fn exponential_factor(p: &Rf, x: &Basic) -> PolyResult<Option<Product>> {
    let mut product: Product = Product::new();
    if p.is_zero() {
        return Ok(Some(product));
    }
    let (quotient, remainder) = dup_div(&p.num, &p.den, &QQ)?;
    let mut exponent: Basic = Basic::zero();
    if !quotient.is_empty() {
        let integrated: QPoly = dup_integrate(&quotient, 1, &QQ)?;
        exponent = sub(&exponent, &half_of(&expr_of(&integrated, x)?)?)?;
    }
    if !remainder.is_empty() {
        let (g, a, b) = hermite(&remainder, &p.den)?;
        if !g.is_zero() {
            exponent = sub(&exponent, &half_of(&rf_expr(&g, x)?)?)?;
        }
        let mut rest: Rf = Rf::new(a.clone(), b.clone())?;
        if !a.is_empty() {
            let (_, factors) = dup_qq_factor(&b, &QQ)?;
            for (q, _) in factors {
                let q: QPoly = monic(&q)?;
                let slope: QPoly = prem(&pdiff(&b), &q)?;
                let residue: QPoly = prem(&pmul(&a, &dup_invert(&slope, &q, &QQ)?), &q)?;
                if let [c] = residue.as_slice() {
                    product.multiply(&q, &number(&(c / Rat::from(-2))))?;
                    rest = rest.minus(&Rf::new(pscale(&pdiff(&q), c), q)?)?;
                }
            }
        }
        if !rest.is_zero() {
            let integrand: Basic = rf_expr(&rest, x)?;
            let integral = crate::integrals::indefinite::closed_antiderivative(&integrand, x, false, false, None)?;
            let Some(integral) = integral else {
                return Ok(None);
            };
            exponent = sub(&exponent, &half_of(&integral)?)?;
        }
    }
    product.exponent = exponent;
    Ok(Some(product))
}

/// `mu(f)` for the Möbius transformation sending the points `labels` (`0, 1, 2`
/// for `0, 1, oo`) to `0, 1, oo` (`_composed_moebius`).
fn composed_moebius(f: &Rf, labels: [usize; 3]) -> PolyResult<Rf> {
    let one: Rf = Rf::constant(Rat::ONE);
    match labels {
        [0, 1, 2] => Ok(f.clone()),
        [0, 2, 1] => f.over(&f.minus(&one)?),
        [1, 0, 2] => one.minus(f),
        [1, 2, 0] => f.minus(&one)?.over(f),
        [2, 0, 1] => one.over(&one.minus(f)?),
        _ => one.over(f),
    }
}

/// (`_integer`).
fn is_integral(e2: &Rat) -> bool {
    rational_sqrt(e2).is_some_and(|root| root.is_int())
}

/// The six forms of a pullback: `mu(f)` with the exponent differences permuted,
/// `mu` the Möbius transformations permuting `0, 1, oo` (`_relabelled`).
fn relabelled(found: &Found) -> PolyResult<Vec<Found>> {
    let e2: [&Rat; 3] = [&found.e2.0, &found.e2.1, &found.e2.2];
    LABELS
        .iter()
        .map(|labels| {
            Ok(Found {
                f: composed_moebius(&found.f, *labels)?,
                e2: (e2[labels[0]].clone(), e2[labels[1]].clone(), e2[labels[2]].clone()),
            })
        })
        .collect()
}

/// The characters of `str(Fraction)`.
fn fraction_length(c: &Rat) -> usize {
    let digits: usize = numer(c).to_string().len();
    if c.is_int() {
        digits
    } else {
        digits + 1 + denom(c).to_string().len()
    }
}

/// The number of terms and of the characters of the coefficients
/// (`_rf_size`).
fn rf_size(f: &Rf) -> usize {
    f.num
        .iter()
        .chain(&f.den)
        .filter(|c| !c.is_zero())
        .map(|c| 1 + fraction_length(c))
        .sum()
}

/// The score of a form, the smallest the best.
type PresentationScore = (usize, usize, i64, usize);

/// `f` a polynomial first, then a non-integer exponent difference at `0` if
/// there is one, then the smallest `f` (`_presentation_score`).
fn presentation_score(found: &Found) -> PresentationScore {
    let f: &Rf = &found.f;
    let (e0, e1, ei) = &found.e2;
    let all_integral: bool = is_integral(e0) && is_integral(e1) && is_integral(ei);
    (
        usize::from(deg(&f.den) != 0),
        usize::from(!all_integral && is_integral(e0)),
        deg(&f.num) + deg(&f.den),
        rf_size(f),
    )
}

/// The form of [`presentation_score`] among the six (`_presentation`).
fn presentation(found: &Found) -> PolyResult<Found> {
    let forms: Vec<Found> = relabelled(found)?;
    Ok(forms
        .into_iter()
        .min_by_key(presentation_score)
        .expect("there are six forms"))
}

/// `p` as `kappa * prod display(P)**m` (`kappa` returned apart)
/// (`_factored`).
fn factored(p: &[Rat], x: &Basic) -> PolyResult<(Rat, Basic)> {
    let (_, factors) = dup_qq_factor(p, &QQ)?;
    let mut parts: Vec<Basic> = Vec::new();
    let mut kappa: Rat = p[0].clone();
    for (g, m) in factors {
        let shown: QPoly = display_coefficients(&monic(&g)?);
        for _ in 0..m {
            kappa /= &shown[0];
        }
        parts.push(pow(&expr_of(&shown, x)?, &int(m as i64))?);
    }
    Ok((kappa, crate::core::mul::mul(&parts)?))
}

/// The rational function `f` as a product of factors (`_argument`).
fn argument(f: &Rf, x: &Basic) -> R {
    let (k1, top) = factored(&f.num, x)?;
    if deg(&f.den) == 0 {
        return mul(&number(&(k1 / &f.den[0])), &top);
    }
    let (k2, bottom) = factored(&f.den, x)?;
    // the constant last: `(x + 1)/(2*x)`, not `(x/2 + 1/2)/x`
    mul(&div(&top, &bottom)?, &number(&(k1 / k2)))
}

/// (`_sorted_parameters`).
fn sorted_parameters(a: Basic, b: Basic) -> PolyResult<Vec<Basic>> {
    if is_number(&a) && is_number(&b) {
        let greater: Option<bool> = match crate::core::relational::gt(&a, &b) {
            Ok(relation) => crate::core::logic::truth(&relation),
            Err(PolyError::Type(_)) => None,
            Err(e) => return Err(e),
        };
        match greater {
            Some(true) => return Ok(vec![b, a]),
            Some(false) => return Ok(vec![a, b]),
            None => {}
        }
    }
    let mut both: Vec<Basic> = vec![a, b];
    both.sort_by_cached_key(crate::core::sorting::sort_key);
    Ok(both)
}

/// A solution `W 2F1(A, B; C; argument)`, not yet an expression (`_Form`).
#[derive(Clone, Debug)]
struct Form {
    product: Product,
    parameters: Vec<Basic>,
    lower: Basic,
    argument: Rf,
}

impl Form {
    /// The number of factors of `W`, then the size of the argument and of the
    /// parameters.
    fn score(&self) -> (usize, usize) {
        // (`str(list)`: the brackets and the commas)
        let parameters: usize = self.parameters.iter().map(length).sum::<usize>() + 2 * self.parameters.len();
        (
            self.product.factors(),
            rf_size(&self.argument) + parameters + length(&self.lower),
        )
    }

    fn expression(&self, x: &Basic) -> R {
        let function: Basic = crate::functions::special::hyper::hyper(
            &self.parameters,
            std::slice::from_ref(&self.lower),
            &argument(&self.argument, x)?,
        )?;
        mul(&self.product.expression(x)?, &function)
    }
}

/// `W u(f)` for the solution `t**((1 + s0)/2) (1 - t)**((1 + s1)/2) 2F1((1 + s0
/// + s1 + einf)/2, (1 + s0 + s1 - einf)/2; 1 + s0; t)` of Riemann's normal form
/// (`1 + s1` and `1 - t` at `1`), `W = exp(-Integral(b/a)/2) f'**(-1/2)` times
/// the powers of `f` and `1 - f` (`_solution`).
fn solution(f: &Rf, ei: &Basic, s0: &Basic, s1: &Basic, at_one: bool, outer: &Product) -> PolyResult<Form> {
    let one: Basic = int(1);
    let (at_zero, beside): (Basic, Basic) = (add(&[one.clone(), s0.clone()])?, add(&[one.clone(), s1.clone()])?);
    let total: Basic = add(&[one.clone(), s0.clone(), s1.clone()])?;
    let a: Basic = half_of(&add(&[total.clone(), ei.clone()])?)?;
    let b: Basic = half_of(&sub(&total, ei)?)?;
    let mut product: Product = outer.clone();
    let (num, den): (&QPoly, &QPoly) = (&f.num, &f.den);
    let derivative: QPoly = psub(&pmul(&pdiff(num), den), &pmul(num, &pdiff(den)));
    let complement: QPoly = psub(den, num);
    let (e_f, e_1f): (Basic, Basic) = (half_of(&at_zero)?, half_of(&beside)?);
    product.multiply(&derivative, &neg(&Basic::half())?)?;
    product.multiply(num, &e_f)?;
    product.multiply(&complement, &e_1f)?;
    product.multiply(den, &sub(&sub(&one, &e_f)?, &e_1f)?)?;
    let parameters: Vec<Basic> = sorted_parameters(a, b)?;
    let (lower, argument): (Basic, Rf) = if at_one {
        (beside, Rf::new(complement, den.clone())?)
    } else {
        (at_zero, f.clone())
    };
    Ok(Form {
        product,
        parameters,
        lower,
        argument,
    })
}

/// The candidate with the fewest factors, then the shortest (`_simplest`).
fn simplest(first: Form, second: Form) -> Form {
    if second.score() < first.score() {
        second
    } else {
        first
    }
}

/// `e` with its `2F1` named (complete elliptic integrals) when that is shorter:
/// only tried for half-integer parameters, the only ones which `hyperexpand`
/// writes with `K` and `E` (`_named_solution`).
fn named_solution(e: Basic, x: &Basic) -> R {
    use crate::functions::special::hyper::{hyper_ap, hyper_bq};
    let half_integer = |p: &Basic| p.as_rational().is_some_and(|p| denom(p) <= integer_value(2));
    for node in e.preorder() {
        if matches!(node.head(), Head::Hyper) && !hyper_ap(&node).iter().chain(hyper_bq(&node)).all(half_integer) {
            return Ok(e);
        }
    }
    let named: Basic = crate::solvers::special::named(&e, x)?;
    Ok(if length(&named) < length(&e) { named } else { e })
}

/// Two independent solutions of `a y'' + b y' + c y = 0` (rational coefficients
/// over `QQ`) of the form `W(x) 2F1(A, B; C; f(x))`, `f` a rational function of
/// degree at most `max_degree` (Python's default: 6) and `W` a product of powers
/// of polynomials and an exponential, or `None` when no such pullback was found
/// (within `seconds`, the time limit of the settings by default). See the
/// module documentation for the method and the form of the answer
/// (`hypergeometric_pullback_solutions`).
pub fn hypergeometric_pullback_solutions(
    a: &Basic,
    b: &Basic,
    c: &Basic,
    x: &Basic,
    max_degree: usize,
    seconds: Option<f64>,
) -> PolyResult<Option<Vec<Basic>>> {
    let converted = |e: &Basic| -> PolyResult<Option<Rf>> {
        match crate::core::function::expand_default(e).and_then(|e| rf_of(&e, x)) {
            Err(err) if refused(&err) => Ok(None),
            other => other,
        }
    };
    let (Some(a), Some(b), Some(c)) = (converted(a)?, converted(b)?, converted(c)?) else {
        return Ok(None);
    };
    if a.is_zero() {
        return Ok(None);
    }
    let p: Rf = b.over(&a)?;
    let q: Rf = c.over(&a)?;
    let r: Rf = p
        .times(&p.scaled(&rat(1, 4))?)?
        .plus(&p.diff()?.scaled(&rat(1, 2))?)?
        .minus(&q)?;
    let found: Vec<Found> = search(&r, max_degree, seconds)?;
    if found.is_empty() {
        return Ok(None);
    }
    let Some(outer) = exponential_factor(&p, x)? else {
        return Ok(None);
    };
    let mut best: Option<((usize, PresentationScore, usize), [Form; 2])> = None;
    for g in &found {
        for h in relabelled(g)? {
            let pair: [Form; 2] = pair_of(&h, &outer)?;
            let (first, second) = (pair[0].score(), pair[1].score());
            let score = (first.0 + second.0, presentation_score(&h), first.1 + second.1);
            if best.as_ref().map_or(true, |(least, _)| score < *least) {
                best = Some((score, pair));
            }
        }
    }
    let Some((_, forms)) = best else {
        return Ok(None);
    };
    let solutions: Vec<Basic> = forms
        .iter()
        .map(|form| named_solution(form.expression(x)?, x))
        .collect::<PolyResult<_>>()?;
    Ok(Some(solutions))
}

/// Two independent solutions for the pullback `found` (its labels as they are),
/// the simpler first: Kummer's two solutions at `0` when the exponent difference
/// there is not an integer, the solution of exponent 0 at `0` and that at `1`
/// otherwise; of the two forms of each (Euler's transformation), the simpler
/// (`_pair`).
fn pair_of(found: &Found, outer: &Product) -> PolyResult<[Form; 2]> {
    let (e0, e1, ei) = exponents_of(&found.e2)?;
    let (minus_e0, minus_e1): (Basic, Basic) = (neg(&e0)?, neg(&e1)?);
    let form = |s0: &Basic, s1: &Basic, at_one: bool| solution(&found.f, &ei, s0, s1, at_one, outer);
    let first: Form = simplest(form(&e0, &e1, false)?, form(&e0, &minus_e1, false)?);
    let second: Form = if is_integral(&found.e2.0) {
        simplest(form(&e0, &e1, true)?, form(&minus_e0, &e1, true)?)
    } else {
        simplest(form(&minus_e0, &e1, false)?, form(&minus_e0, &minus_e1, false)?)
    };
    Ok(if second.score() < first.score() {
        [second, first]
    } else {
        [first, second]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn high(values: &[i64]) -> QPoly {
        values.iter().map(|v| Rat::from(*v)).collect()
    }

    #[test]
    fn series_of_rationals() {
        // (1 + x)**(1/2), exp(x), and the inverse of t*(1 + t) of Catalan's numbers
        let one_plus: Series = vec![Rat::ONE, Rat::ONE];
        assert_eq!(
            spow(&one_plus, &rat(1, 2), 4),
            vec![Rat::ONE, rat(1, 2), rat(-1, 8), rat(1, 16)]
        );
        assert_eq!(
            sexp(&[Rat::ZERO, Rat::ONE], 4),
            vec![Rat::ONE, Rat::ONE, rat(1, 2), rat(1, 6)]
        );
        assert_eq!(sreverse(&one_plus, 5), high(&[0, 1, -1, 2, -5]));
    }

    #[test]
    fn determinants_of_polynomials() {
        // |C 1; 1 C| = C**2 - 1, and with a zero pivot
        let c: QPoly = variable();
        let one: QPoly = high(&[1]);
        let matrix = vec![vec![c.clone(), one.clone()], vec![one.clone(), c.clone()]];
        assert_eq!(cpoly_det(&matrix).unwrap(), high(&[1, 0, -1]));
        let swapped = vec![vec![Vec::new(), one.clone()], vec![c, one]];
        assert_eq!(cpoly_det(&swapped).unwrap(), high(&[-1, 0]));
    }

    /// The invariants of pullbacks and the forms given back, those of the
    /// Python: the squares of the exponent differences may be irrational.
    #[test]
    fn pullbacks_of_invariants() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let parsed = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let cases: [(&str, [&str; 3], &str, &str); 5] = [
            ("x**2*(3 - 2*x)", ["0", "0", "1/3"], "(-3*x**4/4 + 3*x**3/2 - 3*x**2/4 - 9/64)/(x**8 - 4*x**7 + 9*x**6/2 + x**5/2 - 47*x**4/16 + 3*x**3/8 + 9*x**2/16)", "x**2*(3 - 2*x); 0; 0; 1/3"),
            ("(x**2 + 1)/x", ["1/5", "1/4", "1/7"], "(-12*x**12/49 + 19641*x**11/78400 + 3981*x**10/1225 - 529323*x**9/78400 + 19851*x**8/1225 - 685959*x**7/39200 + 26436*x**6/1225 - 685959*x**5/39200 + 19851*x**4/1225 - 529323*x**3/78400 + 3981*x**2/1225 + 19641*x/78400 - 12/49)/(x**14 - 2*x**13 + 3*x**12 - 2*x**11 - x**10 + 4*x**9 - 6*x**8 + 4*x**7 - x**6 - 2*x**5 + 3*x**4 - 2*x**3 + x**2)", "x/(x**2 + 1); 1/7; 1/4; 1/5"),
            ("x**4/(4*x - 3)", ["1/7", "1/2", "1/3"], "(3*x**4/8 - 3231*x**3/784 - 6453*x**2/3136 + 891*x/1568 - 2673/3136)/(x**8 + 5*x**7/2 + 73*x**6/16 - 3*x**5/4 - 27*x**4/8 - 27*x**3/4 + 81*x**2/16)", "-(3 - 4*x)/x**4; 1/3; 1/2; 1/7"),
            ("x**3", ["1/3", "1/5", "1/3"], "-54*x/(25*(x**6 - 2*x**3 + 1))", "4*(x**2 + x + 1)/(1 - x)**2; 1/5; 1/2; 1/10"),
            ("x**2", ["1/2", "sqrt(3)", "1/3"], "(77/36 - 5*x**2/36)/(x**4 - 2*x**2 + 1)", "x/2 + 1/2; sqrt(3); sqrt(3); 2/3"),
        ];
        for (f, [e0, e1, ei], invariant, shown) in cases {
            let exponents = (parsed(e0), parsed(e1), parsed(ei));
            let r: Basic = pullback_invariant(&parsed(f), &exponents, &x).unwrap().unwrap();
            assert_eq!(r.to_string(), invariant);
            let found = hypergeometric_pullback(&r, &x, 6, Some(60.0)).unwrap().unwrap();
            let (e0, e1, ei) = &found.exponents;
            assert_eq!(format!("{}; {}; {}; {}", found.f, e0, e1, ei), shown);
        }
    }

    /// The doctests of the Python module.
    #[test]
    fn solutions_of_the_reference() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let poly = |values: &[i64]| expr_of(&high(values), &x).unwrap();
        let cases: [([&[i64]; 3], &str); 3] = [
            (
                [&[-1, 0, 0, 1], &[-3, 0, 0], &[-1, 0]],
                "hyper((1/3, 1/3), (2/3,), x**3); x*hyper((2/3, 2/3), (4/3,), x**3)",
            ),
            (
                [&[2, -3, 1, 0], &[6, -6, 1], &[2, -1]],
                "elliptic_k(4*x*(1 - x)); elliptic_k((1 - 2*x)**2)",
            ),
            (
                [&[-8, -7, 1, 0], &[-24, -14, 1], &[-8, -2]],
                "hyper((1/3, 2/3), (1,), 27*x/(4*x + 1)**3)/(4*x + 1); \
                 hyper((1/3, 2/3), (1,), (1 - 8*x)**2*(x + 1)/(4*x + 1)**3)/(4*x + 1)",
            ),
        ];
        for ([a, b, c], expected) in cases {
            let found = hypergeometric_pullback_solutions(&poly(a), &poly(b), &poly(c), &x, 6, Some(60.0))
                .unwrap()
                .unwrap();
            let texts: Vec<String> = found.iter().map(|s| s.to_string()).collect();
            assert_eq!(texts.join("; "), expected);
        }
    }
}
