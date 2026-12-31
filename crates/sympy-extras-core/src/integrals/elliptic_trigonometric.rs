//! Port of `sympy_extras/integrals/elliptic_trigonometric.py`.
//!
//! Indefinite elliptic integrals of trigonometric and hyperbolic functions.
//!
//! `R(sin(u), cos(u), sqrt(g))` with a rational function `R`, a linear
//! `u = a*x + b` and one square root of a radicand `g` of one of the forms
//!
//! * `p + q*sin(u)**2` (also written with `cos(u)**2`, `sin(u)*cos(u)`,
//!   `cos(2*u)`, `sin(2*u)`: the radicand is brought to `A + B*sin(t)**2`
//!   by `t = u` or `t = u - pi/4`),
//! * `p + q*cos(u)` and `p + q*sin(u)` (the half angle, `t = u/2` or
//!   `t = u/2 - pi/4`: `cos(u) = 1 - 2*sin(t)**2`),
//! * `p + q*sinh(u)**2`, `p + q*cosh(u)**2` and `p + q*cosh(u)` (the
//!   Gudermannian `t = atan(sinh(u))`, after the half angle for
//!   `cosh(u)`: `sinh(u) = tan(t)`, `cosh(u) = 1/cos(t)`,
//!   `du = dt/cos(t)`, so that `p + q*sinh(u)**2 = (p + (q - p)*sin(t)**2)/cos(t)**2`),
//!
//! is integrated in terms of Legendre's incomplete integrals `elliptic_f(phi,
//! m)`, `elliptic_e(phi, m)`, `elliptic_pi(n, phi, m)` (SymPy's parameter
//! `m = k**2`) and elementary functions
//! ([`trigonometric_elliptic_antiderivative`]).
//!
//! The algorithm
//! =============
//!
//! With `s = sin(t)`, `c = cos(t)` and `D = sqrt(A + B*s**2)` the
//! integrand becomes `R0(s, c) + T(s, c)/D`, `R0` and `T` rational, and
//! `T = T_e(s**2) + s*T_o(s**2) + c*T_1(s)` modulo `c**2 = 1 - s**2`:
//!
//! * `R0` is a rational function of `sin(u)` and `cos(u)`, integrated by
//!   [`crate::integrals::indefinite::indefinite_integral`] in `x`;
//! * `s*T_o(s**2)/D dt` is `-T_o(1 - v**2)/sqrt(A + B - B*v**2) dv` with
//!   `v = cos(t)` and `c*T_1(s)/D dt` is `T_1(v)/sqrt(A + B*v**2) dv`
//!   with `v = sin(t)`: rational functions of `v` and the square root of a
//!   quadratic, integrated in `v` (elementary) and put back;
//! * `T_e(s**2)/D dt` is `U(w) dw/(2*y)` on the elliptic curve
//!   `y**2 = w*(1 - w)*(1 - m*w)` with `w = s**2` (`y = s*c*sqrt(1 -
//!   m*s**2)`), after `D = sqrt(A)*sqrt(1 - m*s**2)`. Hermite's reduction on
//!   the curve ([`sine_reduction`]) writes it as the derivative of
//!   `s*c*sqrt(1 - m*s**2)*Q(s**2)` plus `(alpha + beta*w + sum_r
//!   gamma_r/(w - r))/sqrt(1 - m*w)`: with `h = w*(1 - w)*(1 - m*w)`,
//!
//!   ```text
//!   \frac{d}{dt}\left[s c \sqrt{1 - m s^2}\, Q(s^2)\right]
//!   = \frac{h'(w) Q(w) + 2 h(w) Q'(w)}{\sqrt{1 - m w}},
//!   ```
//!
//!   so that a pole of order `j + 1 >= 2` at a point `r` with `h(r) !=
//!   0` is lowered by `Q = (w - r)**(-j)` (its leading coefficient is
//!   `-2*j*h(r)`), a pole of order `j >= 1` at a root `0, 1, 1/m` of
//!   `h` disappears (`(1 - 2*j)*h'(r)`), and a power `w**(k + 2)` by `Q
//!   = w**k` (`(2*k + 3)*m`) [Bronstein, section 3 of the tutorial;
//!   the recurrences of Byrd–Friedman 280-290 in one]. What is left is
//!   `alpha*F + beta*(F - E)/m - sum_r gamma_r/r*Pi(1/r)` (Legendre's
//!   forms, Byrd–Friedman 110).
//!   The poles `r` are found in the field of the constants
//!   ([`constant_field`]: the rational numbers, the
//!   number field of the square roots of the discriminants of the quadratic
//!   factors of the denominator, the rational functions of the parameters);
//!   a denominator with an irreducible factor of a higher degree is refused.
//!
//! Real forms
//! ==========
//!
//! With the signs of `A` and `A + B` (the values of the radicand at
//! `s = 0` and `s = 1`) decided, the answer is written so that it is
//! real where the integrand is (DLMF 19.7):
//!
//! * `A > 0`, `A + B > 0`: the radicand is positive, `m = -B/A < 1`,
//!   the amplitude is `t` itself (`m < 0` is kept: `elliptic_f(t, m)` is
//!   real for `m < 0`, Mathematica's choice too). The antiderivative is
//!   continuous on the whole real line, across `t = pi/2 + k*pi` too, except
//!   at the poles of the integrand (and the elementary terms of the odd parts,
//!   whose integrator may write a jump of an `atan`);
//! * `A > 0`, `A + B < 0`: real where `sin(t)**2 < 1/m`, around `t =
//!   k*pi`; the reciprocal modulus (DLMF 19.7.4) with the amplitude
//!   `phi = asin(sqrt(m)*sin(t))` and the parameter `1/m`, times the sign
//!   `cos(t)/sqrt(cos(t)**2)` of `cos(t)`, constant on each interval
//!   (`1/sqrt(1 - 4*sin(x)**2)` gives
//!   `cos(x)*elliptic_f(asin(2*sin(x)), 1/4)/(2*sqrt(cos(x)**2))`);
//! * `A < 0`, `A + B > 0`: real around `t = pi/2 + k*pi`; the same after
//!   `t = t' + pi/2`, with `phi = -asin(sqrt(m')*cos(t))`;
//! * `A < 0`, `A + B < 0`: the integrand is imaginary on the real line;
//!   the answer of `-A - B*s**2` times `sqrt(-A - B*s**2)/sqrt(A +
//!   B*s**2)`, constant on each region where the integrand is analytic;
//! * a characteristic `n > 1` (a pole of the integrand on the real line)
//!   is replaced by `m/n` (the relation of DLMF 19.7.9, with the logarithm
//!   checked here by differentiation): `Pi(n) = F - Pi(m/n) +
//!   log(((c*Delta + p*s)/(c*Delta - p*s))**2)/(4*p)`, `p = sqrt((n -
//!   1)*(n - m)/n)`. The square is positive on the real line, so that the
//!   logarithm is real there and analytic next to it, continuous across
//!   `t = pi/2 + k*pi` (`elliptic_pi(n, t, m)` itself, and the logarithm
//!   of the quotient, have a constant imaginary part beyond the first
//!   pole);
//! * with parameters whose signs are not known the form of the first case is
//!   kept, `m = -B/A` and the factor `sqrt(1 - m*s**2)/sqrt(A + B*s**2)`
//!   (`1/sqrt(A)` for `A > 0`), which is constant on each region where the
//!   integrand is analytic: an antiderivative, not real everywhere it could be.
//!
//! Every answer is checked by differentiation at real points where the
//! integrand is real before it is returned.
//!
//! The module is native: SymPy is not imported.
//!
//! References
//! ==========
//!
//! 1. P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals for
//!    Engineers and Scientists*, 2nd ed., Springer, 1971, 110 (Legendre's
//!    forms), 280-290 (integrals of `sin` and `cos`).
//! 2. NIST Digital Library of Mathematical Functions (DLMF), 19.2 (the
//!    definitions), 19.6 (the special cases `n = m`, `n = 1`), 19.7.4 (the
//!    reciprocal modulus), 19.7.9 (the characteristics `n` and `m/n`).
//! 3. M. Bronstein, *Symbolic Integration Tutorial*, ISSAC 1998, section 3
//!    (Hermite's reduction on an algebraic curve).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{numeric_value, parts, real_int, real_rat, Complex, Real};
use crate::core::expr::{is, polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::functions::apply_function;
use crate::integrals::ellipticfractions::{constant_field, fresh, Fractions};
use crate::integrals::expression::{ex, E};
use crate::integrals::quadrature::modulus;
use crate::numbers::{denom, gcd, lcm, numer, Int, Rat};
use crate::polys::polytools::Poly;
use crate::simplify::radsimp::fraction;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The largest multiple of the argument expanded (`sin(12*x)`)
/// (`_MAX_MULTIPLE`).
const MAX_MULTIPLE: i64 = 12;

const TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];
const HYPERBOLIC: [Function; 6] = [
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
];

/// What the polynomial layer raises on an expression it cannot take
/// (`_FAILURES`); a gap of the port is not one.
fn failure(e: &PolyError) -> bool {
    match e {
        PolyError::Polys(..)
        | PolyError::HeuristicGCDFailed(_)
        | PolyError::Value(_)
        | PolyError::Type(_)
        | PolyError::ZeroDivision(_)
        | PolyError::Arithmetic(_)
        | PolyError::Recursion(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// The value, `None` for one of the [`failure`]s.
fn soft<T>(value: PolyResult<T>) -> PolyResult<Option<T>> {
    match value {
        Ok(v) => Ok(Some(v)),
        Err(e) if failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    int(0)
}
fn one() -> Basic {
    int(1)
}
fn sqrt(e: impl Into<E>) -> E {
    ex(e).pow(Basic::half())
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn function(f: Function, e: impl Into<E>) -> E {
    E::from(ex(e).get().and_then(|v| apply_function(f, &[v])))
}
fn elliptic_f(phi: &Basic, m: &Basic) -> R {
    apply_function(Function::EllipticF, &[phi.clone(), m.clone()])
}
fn elliptic_e(phi: &Basic, m: &Basic) -> R {
    apply_function(Function::EllipticE, &[phi.clone(), m.clone()])
}
fn elliptic_pi(n: &Basic, phi: &Basic, m: &Basic) -> R {
    apply_function(Function::EllipticPi, &[n.clone(), phi.clone(), m.clone()])
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn is_zero(e: &Basic) -> bool {
    is(e, Predicate::zero) == Some(true)
}
/// The function of a node which is one of `functions`.
fn function_of(e: &Basic, functions: &[Function]) -> Option<Function> {
    match e.head() {
        Head::Function(f) if functions.contains(f) => Some(*f),
        _ => None,
    }
}
/// The powers in `e` (`e.atoms(Pow)`).
fn powers_in(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| n.is_pow()))
}
/// The exponent of a power when it is half of an odd integer.
fn half_integer(node: &Basic) -> Option<&Rat> {
    node.args()[1].as_rational().filter(|e| denom(e) == Int::from(2))
}
fn has_nan_zoo(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}

fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// `e` with the symbol `s` replaced by `value`.
fn at(e: &Basic, s: &Basic, value: impl Into<E>) -> R {
    replaced(e, &[(s.clone(), ex(value).get()?)])
}

// ---------------------------------------------------------------------------
// Hermite's reduction on the curve y**2 = w*(1 - w)*(1 - m*w)
// ---------------------------------------------------------------------------

/// A term `coefficient*elliptic_pi(characteristic, t, m)` of a
/// [`SineReduction`] (a pair `(c, n)` of its `third`).
#[derive(Debug, Clone, PartialEq)]
pub struct ThirdKind {
    pub coefficient: Basic,
    pub characteristic: Basic,
}

/// The reduction of `Integral(U(sin(t)**2)/sqrt(1 - m*sin(t)**2), t)`:
///
/// `sin(t)*cos(t)*sqrt(1 - m*sin(t)**2)*algebraic(sin(t)**2) +
/// first*elliptic_f(t, m) + second*elliptic_e(t, m) + sum(c*elliptic_pi(n, t,
/// m) for c, n in third)`, with `algebraic` a rational function of the
/// variable `w` given to [`sine_reduction`] (`SineReduction`).
#[derive(Debug, Clone, PartialEq)]
pub struct SineReduction {
    pub first: Basic,
    pub second: Basic,
    pub third: Vec<ThirdKind>,
    pub algebraic: Basic,
}

/// Whether `p` is one of the roots `0`, `1`, `1/m` of `h` (`None` when the
/// field cannot tell) (`_branch_point`).
fn branch_point(field: &dyn Fractions, p: &Basic, m: &Basic) -> PolyResult<Option<bool>> {
    let decided: [Option<bool>; 3] = [
        field.is_zero(p)?,
        field.is_zero(&(ex(p) - 1).get()?)?,
        field.is_zero(&(ex(m) * p - 1).get()?)?,
    ];
    if decided.contains(&Some(true)) {
        return Ok(Some(true));
    }
    Ok(if decided.contains(&None) { None } else { Some(false) })
}

/// A pole `p` with the coefficients `{k: c}` of `c/(w - p)**k`.
struct Pole {
    point: Basic,
    laurent: BTreeMap<i64, Basic>,
}

/// A field of constants with the partial fractions of a function over it:
/// its poles, and the polynomial part by degree.
struct SplitField {
    field: Box<dyn Fractions>,
    poles: Vec<Pole>,
    polynomial: BTreeMap<i64, Basic>,
}

/// The field of the constants of `U` and `m` in which the denominator of `U`
/// splits, with the partial fractions of `U`: the poles `p` with the
/// coefficients `{k: c}` of `c/(w - p)**k`, and the polynomial part by degree.
/// The square roots of the discriminants of the quadratic factors of the
/// denominator are adjoined; `None` for a factor of a higher degree or a
/// discriminant with parameters (`_split_field`).
fn split_field(u: &Basic, w: &Basic, m: &Basic) -> PolyResult<Option<SplitField>> {
    let mut extra: Vec<Basic> = Vec::new();
    for round in 0..2 {
        let mut exprs: Vec<Basic> = vec![u.clone(), m.clone()];
        exprs.extend(extra.iter().cloned());
        let field: Box<dyn Fractions> = constant_field(&exprs, std::slice::from_ref(w), &[], None, false)?;
        if let Some(parts) = field.partial_fractions(u)? {
            let mut poles: Vec<Pole> = Vec::new();
            for part in &parts.poles {
                let point: Basic = field.normal(&(-ex(&part.beta) / &part.alpha).get()?)?;
                let mut laurent: BTreeMap<i64, Basic> = BTreeMap::new();
                for (k, c) in &part.powers {
                    laurent.insert(*k, field.normal(&(ex(c) / ex(&part.alpha).pow(*k)).get()?)?);
                }
                poles.push(Pole { point, laurent });
            }
            let polynomial: BTreeMap<i64, Basic> = parts.polynomial.clone();
            return Ok(Some(SplitField {
                field,
                poles,
                polynomial,
            }));
        }
        if round == 1 {
            return Ok(None);
        }
        let (_, denominator) = fraction(&cancel(u)?)?;
        let list = soft(crate::polys::polytools::factor_list(
            &denominator,
            std::slice::from_ref(w),
        ))?;
        let Some((_, factors)) = list else {
            return Ok(None);
        };
        for (factor_, _) in &factors {
            let polynomial: Poly = Poly::new(factor_, std::slice::from_ref(w))?;
            let degree: i64 = polynomial.degree(0)?;
            if degree > 2 {
                return Ok(None);
            }
            if degree == 2 {
                let c: Vec<Basic> = polynomial.all_coeffs()?;
                let discriminant: Basic = expand(&(ex(&c[1]).pow(2) - ex(4) * &c[0] * &c[2]).get()?)?;
                if !discriminant.free_symbols().is_empty() {
                    return Ok(None);
                }
                extra.push(sqrt(&discriminant).get()?);
            }
        }
        if extra.is_empty() {
            return Ok(None);
        }
    }
    Ok(None)
}

/// `terms[k] += c` in the field (`add_polynomial` in `sine_reduction`).
fn accumulate(terms: &mut BTreeMap<i64, Basic>, k: i64, c: &Basic, field: &dyn Fractions) -> PolyResult<()> {
    let before: Basic = terms.get(&k).cloned().unwrap_or_else(zero);
    terms.insert(k, field.normal(&(ex(before) + c).get()?)?);
    Ok(())
}

/// The largest order of the terms not known to vanish.
fn highest(terms: &BTreeMap<i64, Basic>, field: &dyn Fractions) -> PolyResult<Option<i64>> {
    for (k, c) in terms.iter().rev() {
        if field.is_zero(c)? != Some(true) {
            return Ok(Some(*k));
        }
    }
    Ok(None)
}

/// Hermite's reduction of `Integral(U(sin(t)**2)/sqrt(1 - m*sin(t)**2), t)`
/// for a rational function `U(w)`: see [`SineReduction`] and the module
/// documentation. `None` when the denominator of `U` does not split over the
/// field of the constants with the square roots of the discriminants of its
/// quadratic factors, or `m` is `0` or `1`.
///
/// The poles of `U` at the roots `0`, `1` and `1/m` of `h = w*(1 - w)*(1 -
/// m*w)` go into the algebraic part entirely: the third kind of
/// characteristic `0`, `1` or `m` never appears (`sine_reduction`).
pub fn sine_reduction(u: &Basic, w: &Basic, m: &Basic) -> PolyResult<Option<SineReduction>> {
    if is_zero(m) || is_zero(&(ex(m) - 1).get()?) {
        return Ok(None);
    }
    let Some(split) = split_field(u, w, m)? else {
        return Ok(None);
    };
    let SplitField {
        field,
        poles,
        mut polynomial,
    } = split;
    let field: &dyn Fractions = field.as_ref();
    let normal = |e: E| -> R { field.normal(&e.get()?) };
    let h = |p: &Basic| -> R { normal(ex(p) * (ex(1) - p) * (ex(1) - ex(m) * p)) };
    let h1 = |p: &Basic| -> R { normal(ex(1) - ex(2) * (ex(1) + m) * p + ex(3) * m * ex(p).pow(2)) };
    let h2 = |p: &Basic| -> R { normal(ex(-2) * (ex(1) + m) + ex(6) * m * p) };
    let mut algebraic: Vec<Basic> = Vec::new();
    let mut third: Vec<ThirdKind> = Vec::new();
    for Pole { point: p, mut laurent } in poles {
        let Some(branch) = branch_point(field, &p, m)? else {
            return Ok(None);
        };
        while let Some(top) = highest(&laurent, field)? {
            crate::timeout::check()?;
            if !branch && top == 1 {
                // (p is not 0, a branch point)
                third.push(ThirdKind {
                    coefficient: normal(-ex(&laurent[&1]) / &p)?,
                    characteristic: normal(ex(1) / &p)?,
                });
                break;
            }
            let j: i64 = if branch { top } else { top - 1 };
            // the Laurent series of L[(w - p)**(-j)] = h'(w)*(w - p)**(-j) + 2*h(w)*((w - p)**(-j))'
            let series: [(i64, Basic); 4] = [
                (j + 1, normal(ex(-2 * j) * h(&p))?),
                (j, normal(ex(1 - 2 * j) * h1(&p))?),
                (j - 1, normal(ex(1 - j) * h2(&p))?),
                (j - 2, normal(ex(3 - 2 * j) * m)?),
            ];
            let leading: &Basic = &series[usize::from(branch)].1;
            if field.is_zero(leading)? != Some(false) {
                return Ok(None);
            }
            let factor_: Basic = normal(ex(&laurent[&top]) / leading)?;
            algebraic.push((ex(&factor_) / (ex(w) - &p).pow(j)).get()?);
            for (order, c) in &series {
                let term: Basic = normal(-ex(&factor_) * c)?;
                if *order >= 1 {
                    accumulate(&mut laurent, *order, &term, field)?;
                } else if *order == 0 {
                    accumulate(&mut polynomial, 0, &term, field)?;
                } else {
                    // (w - p)**1
                    accumulate(&mut polynomial, 1, &term, field)?;
                    accumulate(&mut polynomial, 0, &normal(-ex(&p) * &term)?, field)?;
                }
            }
        }
    }
    while let Some(top) = highest(&polynomial, field)?.filter(|top| *top >= 2) {
        crate::timeout::check()?;
        let k: i64 = top - 2;
        // L[w**k] = (2*k + 1)*w**k - (2*k + 2)*(1 + m)*w**(k + 1) + (2*k + 3)*m*w**(k + 2)
        let factor_: Basic = normal(ex(&polynomial[&top]) / (ex(2 * k + 3) * m))?;
        algebraic.push((ex(&factor_) * ex(w).pow(k)).get()?);
        let terms: [(i64, Basic); 3] = [
            (k + 2, normal(-ex(&factor_) * (2 * k + 3) * m)?),
            (k + 1, normal(ex(&factor_) * (2 * k + 2) * (ex(1) + m))?),
            (k, normal(-ex(&factor_) * (2 * k + 1))?),
        ];
        for (order, c) in &terms {
            accumulate(&mut polynomial, *order, c, field)?;
        }
    }
    let a0: Basic = polynomial.get(&0).cloned().unwrap_or_else(zero);
    let a1: Basic = polynomial.get(&1).cloned().unwrap_or_else(zero);
    Ok(Some(SineReduction {
        first: normal(ex(&a0) + ex(&a1) / m)?,
        second: normal(-ex(&a1) / m)?,
        third,
        algebraic: if algebraic.is_empty() {
            zero()
        } else {
            cancel(&add_all(&algebraic)?)?
        },
    }))
}

// ---------------------------------------------------------------------------
// The integrand as a rational function of sin(u), cos(u) and one square root
// ---------------------------------------------------------------------------

/// `a*x + b`.
struct Line {
    slope: Basic,
    offset: Basic,
}

/// `(a, b)` with `e = a*x + b`, `a` nonzero (`_linear`).
fn linear(e: &Basic, x: &Basic) -> PolyResult<Option<Line>> {
    let slope: Basic = expand(&crate::core::function::derivative(e, x)?)?;
    if slope.has(x) || is(&slope, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let offset: Basic = expand(&(ex(e) - ex(&slope) * x).get()?)?;
    if offset.has(x) {
        return Ok(None);
    }
    Ok(Some(Line { slope, offset }))
}

/// The base `g` of the half-integer powers of `f` which depend on `x`; `None`
/// when there is none, several, or a power of another non-integer exponent of
/// a base with `x` (`_radicand`).
fn radicand(f: &Basic, x: &Basic) -> Option<Basic> {
    let mut found: Option<Basic> = None;
    for node in powers_in(f) {
        let base: &Basic = &node.args()[0];
        if !base.has(x) || node.args()[1].is_integer_value() {
            continue;
        }
        half_integer(&node)?;
        match &found {
            None => found = Some(base.clone()),
            Some(g) if g != base => return None,
            Some(_) => {}
        }
    }
    found
}

/// `(sin(k*u), cos(k*u))` as polynomials in `s = sin(u)`, `c = cos(u)`
/// (`sinh`, `cosh` with `hyperbolic`) (`_multiple_angle`).
fn multiple_angle(k: i64, s: &Basic, c: &Basic, hyperbolic: bool) -> PolyResult<(Basic, Basic)> {
    let n: i64 = k.abs();
    let mut sine: Vec<Basic> = Vec::new();
    let mut cosine: Vec<Basic> = Vec::new();
    let mut choose: i64 = 1;
    for j in 0..=n {
        let term: E = ex(choose) * ex(c).pow(n - j) * ex(s).pow(j);
        choose = choose * (n - j) / (j + 1);
        let term: Basic = if hyperbolic || (j - j % 2) % 4 == 0 {
            term.get()?
        } else {
            (-term).get()?
        };
        if j % 2 == 1 {
            sine.push(term);
        } else {
            cosine.push(term);
        }
    }
    let (s_k, c_k) = (add_all(&sine)?, add_all(&cosine)?);
    Ok((if k < 0 { (-ex(s_k)).get()? } else { s_k }, c_k))
}

/// The common argument `u = a*x + b` of the trigonometric (or hyperbolic)
/// functions of the integrand and the rewriting of each of them as a rational
/// function of `S = sin(u)`, `C = cos(u)` (`_Angle`).
struct Angle {
    u: Basic,
    a: Basic,
    hyperbolic: bool,
    rule: Vec<(Basic, Basic)>,
}

/// The common argument of the functions of `f`, all of them trigonometric or
/// all hyperbolic of arguments `k*u` with integers `k` (`_angle`).
fn angle_of(f: &Basic, x: &Basic, s: &Basic, c: &Basic) -> PolyResult<Option<Angle>> {
    let nodes: Vec<Basic> = f.atoms(Some(&|n: &Basic| {
        (function_of(n, &TRIGONOMETRIC).is_some() || function_of(n, &HYPERBOLIC).is_some()) && n.has(x)
    }));
    let Some(first) = nodes.first() else {
        return Ok(None);
    };
    let hyperbolic: bool = function_of(first, &HYPERBOLIC).is_some();
    if nodes
        .iter()
        .any(|node| function_of(node, &HYPERBOLIC).is_some() != hyperbolic)
    {
        return Ok(None);
    }
    let mut lines: Vec<Line> = Vec::new();
    for node in &nodes {
        let [argument] = node.args() else {
            return Ok(None);
        };
        let Some(line) = linear(argument, x)? else {
            return Ok(None);
        };
        lines.push(line);
    }
    let a0: Basic = lines[0].slope.clone();
    let mut ratios: Vec<Rat> = Vec::new();
    for line in &lines {
        match cancel(&(ex(&line.slope) / &a0).get()?)?.as_rational() {
            None => return Ok(None),
            Some(ratio) => ratios.push(ratio.clone()),
        }
    }
    let numerators: Int = ratios.iter().fold(Int::ZERO, |g, r| gcd(&g, &numer(r)));
    let denominators: Int = ratios.iter().fold(Int::ONE, |l, r| lcm(&l, &denom(r)));
    let unit: Rat = crate::numbers::rat_from_parts(numerators, denominators);
    let mut multiples: Vec<i64> = Vec::new();
    for ratio in &ratios {
        match i64::try_from(numer(&(ratio / &unit))) {
            Ok(k) if k.abs() <= MAX_MULTIPLE => multiples.push(k),
            _ => return Ok(None),
        }
    }
    let a_u: Basic = cancel(&(ex(&a0) * Basic::from_rational(unit)).get()?)?;
    let mut offset: Option<Basic> = None;
    for (line, k) in lines.iter().zip(&multiples) {
        if is_zero(&line.offset) {
            continue;
        }
        let candidate: Basic = cancel(&(ex(&line.offset) / *k).get()?)?;
        match &offset {
            None => offset = Some(candidate),
            Some(known) => {
                if expand(&(ex(known) - candidate).get()?)? != zero() {
                    return Ok(None);
                }
            }
        }
    }
    if let Some(offset) = &offset {
        for (line, k) in lines.iter().zip(&multiples) {
            if expand(&(ex(&line.offset) - ex(*k) * offset).get()?)? != zero() {
                return Ok(None);
            }
        }
    }
    let u: Basic = (ex(&a_u) * x + offset.unwrap_or_else(zero)).get()?;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (node, k) in nodes.iter().zip(&multiples) {
        let (s_k, c_k) = multiple_angle(*k, s, c, hyperbolic)?;
        let Head::Function(kind) = node.head() else {
            return Ok(None);
        };
        let value: E = match kind {
            Function::Sin | Function::Sinh => ex(s_k),
            Function::Cos | Function::Cosh => ex(c_k),
            Function::Tan | Function::Tanh => ex(s_k) / c_k,
            Function::Cot | Function::Coth => ex(c_k) / s_k,
            Function::Sec | Function::Sech => ex(1) / c_k,
            _ => ex(1) / s_k,
        };
        rule.push((node.clone(), value.get()?));
    }
    Ok(Some(Angle {
        u,
        a: a_u,
        hyperbolic,
        rule,
    }))
}

/// The coefficients of the polynomial `e` in `y`, the constant one first
/// (`_coefficients`).
fn coefficients(e: &Basic, y: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if polynomial_like(e, std::slice::from_ref(y), PolynomialKind::Polynomial) != Some(true) {
        return Ok(None);
    }
    let found: PolyResult<Vec<Basic>> = expand(e)
        .and_then(|e| Poly::new(&e, std::slice::from_ref(y)))
        .and_then(|p| p.all_coeffs());
    Ok(soft(found)?.map(|mut c| {
        c.reverse();
        c
    }))
}

/// The two parts `e0 + e1*y` of an expression in a square root `y`.
struct RootParts {
    plain: Basic,
    with_root: Basic,
}

/// `(e0, e1)` with `e = e0 + e1*y` for a rational function `e` of `y` and
/// `y**2 = square`, `e0` and `e1` free of `y` (`_square_root_parts`).
fn square_root_parts(e: &Basic, y: &Basic, square: &Basic) -> PolyResult<Option<RootParts>> {
    let (numerator, denominator) = fraction(&crate::polys::rationaltools::together(e, false, true)?)?;
    let mut pairs: Vec<RootParts> = Vec::new();
    for polynomial in [&numerator, &denominator] {
        let Some(found) = coefficients(polynomial, y)? else {
            return Ok(None);
        };
        let mut even: Vec<Basic> = Vec::new();
        let mut odd: Vec<Basic> = Vec::new();
        for (k, c) in found.iter().enumerate() {
            let term: Basic = (ex(c) * ex(square).pow((k / 2) as i64)).get()?;
            if k % 2 == 1 {
                odd.push(term);
            } else {
                even.push(term);
            }
        }
        pairs.push(RootParts {
            plain: add_all(&even)?,
            with_root: add_all(&odd)?,
        });
    }
    let (n0, n1) = (&pairs[0].plain, &pairs[0].with_root);
    let (d0, d1) = (&pairs[1].plain, &pairs[1].with_root);
    let norm: Basic = expand(&(ex(d0).pow(2) - ex(d1).pow(2) * square).get()?)?;
    if norm == zero() {
        return Ok(None);
    }
    let e0: Basic = cancel(&((ex(n0) * d0 - ex(n1) * d1 * square) / &norm).get()?)?;
    let e1: Basic = cancel(&((ex(n1) * d0 - ex(n0) * d1) / &norm).get()?)?;
    if e0.has(y) || e1.has(y) {
        return Ok(None);
    }
    Ok(Some(RootParts {
        plain: e0,
        with_root: e1,
    }))
}

/// The rational function `E(w)` with `E(s**2) = e(s)` for an even `e`
/// (`_even_part`).
fn even_part(e: &Basic, s: &Basic, w: &Basic) -> OptR {
    let (numerator, denominator) = fraction(&cancel(e)?)?;
    let mut parts_: Vec<Basic> = Vec::new();
    for polynomial in [&numerator, &denominator] {
        let Some(found) = coefficients(polynomial, s)? else {
            return Ok(None);
        };
        if found.iter().skip(1).step_by(2).any(|c| *c != zero()) {
            return Ok(None);
        }
        let terms: Vec<Basic> = found
            .iter()
            .step_by(2)
            .enumerate()
            .map(|(k, c)| (ex(c) * ex(w).pow(k as i64)).get())
            .collect::<PolyResult<_>>()?;
        parts_.push(add_all(&terms)?);
    }
    cancel(&(ex(&parts_[0]) / &parts_[1]).get()?).map(Some)
}

// ---------------------------------------------------------------------------
// The substitutions to t with a radicand A + B*sin(t)**2
// ---------------------------------------------------------------------------

/// `x -> t`: `S = sin(u)` and `C = cos(u)` (or `sinh`, `cosh`) in `s =
/// sin(t)`, `c = cos(t)`; `dx = jacobian*dt`; `sqrt(g) = scale*sqrt(A +
/// B*s**2)`; `t`, `sin(t)` and `cos(t)` as functions of `x` (`_Substitution`).
struct Substitution {
    big_s: Basic,
    big_c: Basic,
    jacobian: Basic,
    scale: Basic,
    a: Basic,
    b: Basic,
    t: Basic,
    sine: Basic,
    cosine: Basic,
}

impl Substitution {
    /// The substitution to `t`, a function of `x`, whose sine and cosine are
    /// those of `v`.
    fn at_angle(forms: [E; 3], radicand: [E; 2], v: &Basic) -> PolyResult<Option<Substitution>> {
        let [big_s, big_c, jacobian] = forms;
        let [a, b] = radicand;
        Ok(Some(Substitution {
            big_s: big_s.get()?,
            big_c: big_c.get()?,
            jacobian: jacobian.get()?,
            scale: one(),
            a: a.get()?,
            b: b.get()?,
            t: v.clone(),
            sine: function(Function::Sin, v).get()?,
            cosine: function(Function::Cos, v).get()?,
        }))
    }

    /// The Gudermannian substitution `sinh(v) = tan(t)`.
    fn gudermannian(forms: [E; 3], radicand: [E; 2], v: &Basic, c: &Basic) -> PolyResult<Option<Substitution>> {
        let [big_s, big_c, jacobian] = forms;
        let [a, b] = radicand;
        Ok(Some(Substitution {
            big_s: big_s.get()?,
            big_c: big_c.get()?,
            jacobian: jacobian.get()?,
            scale: (ex(1) / c).get()?,
            a: a.get()?,
            b: b.get()?,
            t: function(Function::Atan, function(Function::Sinh, v)).get()?,
            sine: function(Function::Tanh, v).get()?,
            cosine: (ex(1) / function(Function::Cosh, v)).get()?,
        }))
    }
}

/// The substitution which brings the radicand `g(S, C)` to `A + B*sin(t)**2`
/// (see the module documentation) (`_substitution`).
fn substitution_of(
    g: &Basic,
    angle: &Angle,
    symbols: (&Basic, &Basic),
    s: &Basic,
    c: &Basic,
) -> PolyResult<Option<Substitution>> {
    let (big_s, big_c) = symbols;
    let square: Basic = if angle.hyperbolic {
        (ex(1) + ex(big_s).pow(2)).get()?
    } else {
        (ex(1) - ex(big_s).pow(2)).get()?
    };
    let Some(split) = square_root_parts(g, big_c, &square)? else {
        return Ok(None);
    };
    let (Some(c0), Some(c1)) = (
        coefficients(&split.plain, big_s)?,
        coefficients(&split.with_root, big_s)?,
    ) else {
        return Ok(None);
    };
    if c0.len() > 3 || c1.len() > 2 {
        return Ok(None);
    }
    let at_degree = |c: &[Basic], k: usize| -> Basic { c.get(k).cloned().unwrap_or_else(zero) };
    let (p0, p1, p3) = (at_degree(&c0, 0), at_degree(&c0, 1), at_degree(&c0, 2));
    let (p2, p4) = (at_degree(&c1, 0), at_degree(&c1, 1));
    let (u, a) = (&angle.u, &angle.a);
    // (a coefficient with parameters is taken to be nonzero: its zeros are the special values of the parameters)
    let (z1, z2, z3, z4) = (is_zero(&p1), is_zero(&p2), is_zero(&p3), is_zero(&p4));
    let s2 = || ex(s).pow(2);
    let c2 = || ex(c).pow(2);
    if angle.hyperbolic {
        if z1 && z2 && z4 && !z3 {
            return Substitution::gudermannian(
                [ex(s) / c, ex(1) / c, ex(1) / (ex(a) * c)],
                [ex(&p0), ex(&p3) - &p0],
                u,
                c,
            );
        }
        if z1 && z3 && z4 && !z2 {
            let v: Basic = (ex(u) / 2).get()?;
            return Substitution::gudermannian(
                [ex(2) * s / c2(), (ex(1) + s2()) / c2(), ex(2) / (ex(a) * c)],
                [ex(&p0) + &p2, ex(&p2) - &p0],
                &v,
                c,
            );
        }
        return Ok(None);
    }
    if z1 && z2 && z4 && !z3 {
        return Substitution::at_angle([ex(s), ex(c), ex(1) / a], [ex(&p0), ex(&p3)], u);
    }
    if z1 && z3 && z4 && !z2 {
        let v: Basic = (ex(u) / 2).get()?;
        return Substitution::at_angle(
            [ex(2) * s * c, ex(1) - ex(2) * s2(), ex(2) / a],
            [ex(&p0) + &p2, ex(-2) * &p2],
            &v,
        );
    }
    let quarter: Basic = (ex(Basic::pi()) / 4).get()?;
    if z2 && z3 && z4 && !z1 {
        let v: Basic = (ex(u) / 2 - &quarter).get()?;
        return Substitution::at_angle(
            [ex(1) - ex(2) * s2(), ex(-2) * s * c, ex(2) / a],
            [ex(&p0) + &p1, ex(-2) * &p1],
            &v,
        );
    }
    if z1 && z2 && z3 && !z4 {
        let v: Basic = (ex(u) - &quarter).get()?;
        return Substitution::at_angle(
            [(ex(s) + c) / sqrt(2), (ex(c) - s) / sqrt(2), ex(1) / a],
            [ex(&p0) + ex(&p4) / 2, -ex(&p4)],
            &v,
        );
    }
    if z3 && z4 && !z1 && !z2 && sign_of(&p1).is_some() && sign_of(&p2).is_some() {
        // p1*sin(u) + p2*cos(u) = R*cos(u - delta), cos(delta) = p2/R, sin(delta) = p1/R: the half
        // angle t = (u - delta)/2, sin(u) = sin(2*t + delta), cos(u) = cos(2*t + delta)
        let r: Basic = sqrt(ex(&p1).pow(2) + ex(&p2).pow(2)).get()?;
        let delta: Basic = crate::functions::elementary::argument::atan2(&p1, &p2)?;
        let sin2: Basic = (ex(2) * s * c).get()?;
        let cos2: Basic = (ex(1) - ex(2) * s2()).get()?;
        let v: Basic = ((ex(u) - &delta) / 2).get()?;
        return Substitution::at_angle(
            [
                ex(&sin2) * &p2 / &r + ex(&cos2) * &p1 / &r,
                ex(&cos2) * &p2 / &r - ex(&sin2) * &p1 / &r,
                ex(2) / a,
            ],
            [ex(&p0) + &r, ex(-2) * &r],
            &v,
        );
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// The elliptic part and its real forms
// ---------------------------------------------------------------------------

/// The amplitude `phi` (a function of `x`) and the parameter `m` of the
/// Legendre forms, with `U` the integrand of [`sine_reduction`] in `phi`; the
/// constant `factor` of the whole part, the sign `sign` (constant on each
/// interval) of its elliptic integrals, `sine = sin(phi)` and `product =
/// sign*cos(phi)*sqrt(1 - m*sin(phi)**2)`, these three written with the symbols
/// `s = sin(t)`, `c = cos(t)` and `r = sqrt(A + B*s**2)`; and whether the
/// characteristics `n > 1` are to be replaced (the real forms) (`_Form`).
struct Form {
    u: Basic,
    m: Basic,
    phi: Basic,
    factor: Basic,
    sign: Basic,
    sine: Basic,
    product: Basic,
    real: bool,
}

/// The constant `e` in a short form: with the radicals out of the
/// denominators for a number, cancelled with parameters (`_constant`).
fn constant(e: &Basic) -> R {
    if e.free_symbols().is_empty() {
        crate::simplify::radsimp::radsimp(e, true, 4)
    } else {
        cancel(e)
    }
}

/// The sign of a real number `e`, `None` when unknown or not real (`_sign`).
fn sign_of(e: &Basic) -> Option<i64> {
    if !e.free_symbols().is_empty() || is(e, Predicate::extended_real) != Some(true) {
        return None;
    }
    if is(e, Predicate::positive) == Some(true) {
        return Some(1);
    }
    if is(e, Predicate::negative) == Some(true) {
        return Some(-1);
    }
    is_zero(e).then_some(0)
}

/// The symbols `s = sin(t)`, `c = cos(t)`, `r = sqrt(A + B*s**2)` and `values`,
/// the functions of `x` which they stand for.
struct Symbols {
    s: Basic,
    c: Basic,
    r: Basic,
    values: Vec<(Basic, Basic)>,
}

/// The Legendre form of `Integral(U(sin(t)**2)/sqrt(A + B*sin(t)**2), t)`
/// (`_forms`).
fn form_of(u: &Basic, w: &Basic, a: &Basic, b: &Basic, t: &Basic, symbols: &Symbols) -> PolyResult<Option<Form>> {
    let (s, c, r) = (&symbols.s, &symbols.c, &symbols.r);
    let end: Basic = (ex(a) + b).get()?;
    let (first, last) = (sign_of(a), sign_of(&end));
    if is_zero(a) || is_zero(b) || is_zero(&end) {
        return Ok(None);
    }
    let (sine, cosine) = (replaced(s, &symbols.values)?, replaced(c, &symbols.values)?);
    if first == Some(1) && last == Some(1) {
        return Ok(Some(Form {
            u: u.clone(),
            m: constant(&(-ex(b) / a).get()?)?,
            phi: t.clone(),
            factor: (ex(1) / sqrt(a)).get()?,
            sign: one(),
            sine: s.clone(),
            product: (ex(c) * r / sqrt(a)).get()?,
            real: true,
        }));
    }
    if first == Some(1) && last == Some(-1) {
        // DLMF 19.7.4, sin(phi) = sqrt(m)*sin(t): sqrt(1 - sin(phi)**2/m) = |cos(t)|
        let m: Basic = constant(&(-ex(b) / a).get()?)?;
        return Ok(Some(Form {
            u: cancel(&at(u, w, ex(w) / &m)?)?,
            m: constant(&(ex(1) / &m).get()?)?,
            phi: function(Function::Asin, sqrt(&m) * &sine).get()?,
            factor: (ex(1) / (sqrt(a) * sqrt(&m))).get()?,
            sign: (ex(c) / sqrt(ex(c).pow(2))).get()?,
            sine: (sqrt(&m) * s).get()?,
            product: (ex(c) * r / sqrt(a)).get()?,
            real: true,
        }));
    }
    if first == Some(-1) && last == Some(1) {
        // t = t' + pi/2: sin(t') = -cos(t), cos(t') = sin(t), the radicand A + B - B*sin(t')**2
        let (a_, b_) = (end, (-ex(b)).get()?);
        let m: Basic = constant(&(-ex(&b_) / &a_).get()?)?;
        return Ok(Some(Form {
            u: cancel(&at(u, w, ex(1) - ex(w) / &m)?)?,
            m: constant(&(ex(1) / &m).get()?)?,
            phi: function(Function::Asin, -sqrt(&m) * &cosine).get()?,
            factor: (ex(1) / (sqrt(&a_) * sqrt(&m))).get()?,
            sign: (ex(s) / sqrt(ex(s).pow(2))).get()?,
            sine: (-sqrt(&m) * c).get()?,
            product: (ex(s) * r / sqrt(&a_)).get()?,
            real: true,
        }));
    }
    if first == Some(-1) && last == Some(-1) {
        let opposite: Basic = sqrt(-ex(a) - ex(b) * ex(s).pow(2)).get()?;
        return Ok(Some(Form {
            u: u.clone(),
            m: constant(&(-ex(b) / a).get()?)?,
            phi: t.clone(),
            factor: (ex(&opposite) / (ex(r) * sqrt(-ex(a)))).get()?,
            sign: one(),
            sine: s.clone(),
            product: (ex(c) * &opposite / sqrt(-ex(a))).get()?,
            real: true,
        }));
    }
    if !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        let m: Basic = constant(&(-ex(b) / a).get()?)?;
        let (factor, product): (Basic, Basic) = if is(a, Predicate::positive) == Some(true) {
            ((ex(1) / sqrt(a)).get()?, (ex(c) * r / sqrt(a)).get()?)
        } else {
            let delta: Basic = sqrt(ex(1) - ex(&m) * ex(s).pow(2)).get()?;
            ((ex(&delta) / r).get()?, (ex(c) * &delta).get()?)
        };
        return Ok(Some(Form {
            u: u.clone(),
            m,
            phi: t.clone(),
            factor,
            sign: one(),
            sine: s.clone(),
            product,
            real: false,
        }));
    }
    Ok(None)
}

/// The factors with the powers of `(y - 1)*(y + 1)` written as powers of
/// `-other**2` (`s**2 - 1 = -c**2`) (`_paired`).
fn paired(factors: Vec<(Basic, i64)>, y: &Basic, other: &Basic) -> PolyResult<Vec<(Basic, i64)>> {
    let (below, above): (Basic, Basic) = ((ex(y) - 1).get()?, (ex(y) + 1).get()?);
    let is_factor = |f: &Basic, g: &Basic| -> PolyResult<bool> { Ok(expand(&(ex(f) - g).get()?)? == zero()) };
    let (mut minus, mut plus): (Option<i64>, Option<i64>) = (None, None);
    let mut linear_: Vec<bool> = Vec::new();
    for (f, k) in &factors {
        let (is_minus, is_plus) = (is_factor(f, &below)?, is_factor(f, &above)?);
        if is_minus {
            minus = minus.or(Some(*k));
        }
        if is_plus {
            plus = plus.or(Some(*k));
        }
        linear_.push(is_minus || is_plus);
    }
    let (Some(minus), Some(plus)) = (minus, plus) else {
        return Ok(factors);
    };
    let k: i64 = minus.min(plus);
    let mut kept: Vec<(Basic, i64)> = Vec::new();
    for ((f, j), is_linear) in factors.into_iter().zip(linear_) {
        if !is_linear {
            kept.push((f, j));
        } else if j > k {
            kept.push((f, j - k));
        }
    }
    kept.push(((-ex(other).pow(2)).get()?, k));
    Ok(kept)
}

/// `e` with `s**2 - 1` written `-c**2` and `c**2 - 1` written `-s**2` in its
/// numerator and denominator (`_tidy`).
fn tidy(e: &Basic, s: &Basic, c: &Basic) -> R {
    let (numerator, denominator) = fraction(&cancel(e)?)?;
    let mut rebuilt: Vec<Basic> = Vec::new();
    for polynomial in [&numerator, &denominator] {
        let Some((constant_, factors)) = soft(crate::polys::polytools::factor_list(polynomial, &[]))? else {
            return Ok(e.clone());
        };
        let mut counted: Vec<(Basic, i64)> = Vec::new();
        for (f, k) in factors {
            let multiplicity: Option<i64> = k
                .as_rational()
                .filter(|k| k.is_int())
                .and_then(|k| i64::try_from(numer(k)).ok());
            let Some(multiplicity) = multiplicity else {
                return Ok(e.clone());
            };
            counted.push((f, multiplicity));
        }
        let mut product: E = ex(constant_);
        for (f, j) in paired(paired(counted, s, c)?, c, s)? {
            product = product * ex(f).pow(j);
        }
        rebuilt.push(product.get()?);
    }
    (ex(&rebuilt[0]) / &rebuilt[1]).get()
}

/// The elliptic part from the reduction in the form (`_legendre`).
fn legendre(form: &Form, reduction: &SineReduction, w: &Basic, symbols: &Symbols) -> R {
    let (m, phi) = (&form.m, &form.phi);
    let mut integrals: Vec<Basic> = vec![
        (ex(&reduction.first) * elliptic_f(phi, m)).get()?,
        (ex(&reduction.second) * elliptic_e(phi, m)).get()?,
    ];
    let mut logarithms: Vec<Basic> = Vec::new();
    for ThirdKind {
        coefficient,
        characteristic: n,
    } in &reduction.third
    {
        if form.real && sign_of(&(ex(n) - 1).get()?) == Some(1) && sign_of(&(ex(m) - 1).get()?) == Some(-1) {
            // DLMF 19.7.9: Pi(n) + Pi(m/n) = F + log((c*Delta + p*s)/(c*Delta - p*s))/(2*p); the
            // logarithm of the square, positive on the real line, is real there and analytic next to it
            // (the quotient is negative between the poles); the sign of the form is taken out of the
            // logarithm: the quotient with -c is the inverse
            let p: Basic = sqrt(constant(&((ex(n) - 1) * (ex(n) - m) / n).get()?)?).get()?;
            let other: Basic = constant(&(ex(m) / n).get()?)?;
            integrals.push((ex(coefficient) * (ex(elliptic_f(phi, m)) - elliptic_pi(&other, phi, m))).get()?);
            let shift: Basic = (ex(&p) * &form.sine).get()?;
            let quotient: E = (ex(&form.product) + &shift) / (ex(&form.product) - &shift);
            logarithms.push((ex(coefficient) * log(&quotient.pow(2).get()?) / (ex(4) * &p)).get()?);
        } else {
            integrals.push((ex(coefficient) * elliptic_pi(n, phi, m)).get()?);
        }
    }
    let moved: R = at(&reduction.algebraic, w, ex(&form.sine).pow(2));
    let algebraic: Basic = tidy(
        &(ex(&form.factor) * &form.sine * &form.product * moved).get()?,
        &symbols.s,
        &symbols.c,
    )?;
    let transcendental: E = ex(&form.sign) * add_all(&integrals) + add_all(&logarithms);
    let total: Basic = (ex(&form.factor) * transcendental + algebraic).get()?;
    replaced(&total, &symbols.values)
}

// ---------------------------------------------------------------------------
// The whole integral
// ---------------------------------------------------------------------------

/// An antiderivative of an integrand without the radical by the methods of
/// [`crate::integrals::indefinite`] (`_antiderivative_of`).
fn antiderivative_of(f: &Basic, x: &Basic) -> OptR {
    if is_zero(f) {
        return Ok(Some(zero()));
    }
    let found: Basic = crate::integrals::indefinite::indefinite_integral(f, x, &[], false)?;
    let unevaluated: bool = found
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Integral | Head::NonElementaryIntegral));
    Ok((!unevaluated).then_some(found))
}

/// An integrand `integrand/sqrt(radicand)` in `v` with the function of `s`,
/// `c` which `v` stands for.
struct OddPart {
    integrand: Basic,
    radicand: Basic,
    value: Basic,
}

/// The elementary integrals of `s*T_o(s**2)/D` (`v = cos(t)`),
/// `c*T_e(s**2)/D` (`v = sin(t)`) and `s*c*T_o(s**2)/D` (`v = sin(t)**2`) for
/// `T0 = ... + s*T_o(s**2)` and `T1 = T_e(s**2) + s*T_o(s**2)`
/// (`_odd_parts`).
fn odd_parts(t0: &Basic, t1: &Basic, a: &Basic, b: &Basic, symbols: &Symbols) -> OptR {
    let (s, c) = (&symbols.s, &symbols.c);
    let v: Basic = fresh("v", &[]);
    let mut total: Vec<Basic> = Vec::new();
    let mut integrands: Vec<OddPart> = Vec::new();
    let opposite = |t: &Basic| -> R { at(t, s, -ex(s)) };
    let odd: Basic = cancel(&((ex(t0) - opposite(t0)?) / 2).get()?)?;
    let root_v: Basic = sqrt(&v).get()?;
    let other_root: Basic = sqrt(ex(1) - ex(&v).pow(2)).get()?;
    if odd != zero() {
        // s*dt = -dv, s**2 = 1 - v**2
        let moved: Basic = at(&(ex(&odd) / s).get()?, s, &other_root)?;
        integrands.push(OddPart {
            integrand: cancel(&(-ex(moved)).get()?)?,
            radicand: (ex(a) + b - ex(b) * ex(&v).pow(2)).get()?,
            value: c.clone(),
        });
    }
    let even1: Basic = cancel(&((ex(t1) + opposite(t1)?) / 2).get()?)?;
    if even1 != zero() {
        integrands.push(OddPart {
            integrand: cancel(&at(&even1, s, &v)?)?,
            radicand: (ex(a) + ex(b) * ex(&v).pow(2)).get()?,
            value: s.clone(),
        });
    }
    let odd1: Basic = cancel(&((ex(t1) - opposite(t1)?) / 2).get()?)?;
    if odd1 != zero() {
        // s*c*dt = dv/2, s**2 = v
        let moved: Basic = at(&(ex(&odd1) / s).get()?, s, &root_v)?;
        integrands.push(OddPart {
            integrand: cancel(&(ex(moved) / 2).get()?)?,
            radicand: (ex(a) + ex(b) * &v).get()?,
            value: ex(s).pow(2).get()?,
        });
    }
    for part in &integrands {
        if part.integrand.has(&root_v) || part.integrand.has(&other_root) {
            return Ok(None);
        }
        let quotient: Basic = (ex(&part.integrand) / sqrt(&part.radicand)).get()?;
        let Some(found) = antiderivative_of(&quotient, &v)? else {
            return Ok(None);
        };
        let value: Basic = replaced(&part.value, &symbols.values)?;
        let root: Basic = replaced(&symbols.r, &symbols.values)?;
        total.push(back(&found, &v, &value, &part.radicand, &root)?);
    }
    add_all(&total).map(Some)
}

/// `F(v)` at `v = value`, the square root of the radicand written with `root`
/// (its value there) (`_back`).
fn back(big_f: &Basic, v: &Basic, value: &Basic, radicand: &Basic, root: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in powers_in(big_f) {
        let base: &Basic = &node.args()[0];
        let Some(exponent) = half_integer(&node).filter(|_| base.has(v)) else {
            continue;
        };
        if expand(&(ex(base) - radicand).get()?)? == zero() {
            rule.push((node.clone(), ex(root).pow(Basic::integer(numer(exponent))).get()?));
        }
    }
    let rooted: Basic = if rule.is_empty() {
        big_f.clone()
    } else {
        replaced(big_f, &rule)?
    };
    at(&rooted, v, value)
}

/// The antiderivative of [`trigonometric_elliptic_antiderivative`] before its
/// check (`_rewritten`).
fn rewritten(f: &Basic, x: &Basic) -> OptR {
    let Some(g) = radicand(f, x) else {
        return Ok(None);
    };
    let d: Basic = fresh("D", &[]);
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in powers_in(f) {
        if node.args()[0] == g {
            if let Some(exponent) = half_integer(&node) {
                rule.push((node.clone(), ex(&d).pow(Basic::integer(numer(exponent))).get()?));
            }
        }
    }
    let f_d: Basic = replaced(f, &rule)?;
    let (big_s, big_c) = (fresh("S", &[]), fresh("C", &[]));
    let Some(angle) = angle_of(&(ex(&f_d) + &g).get()?, x, &big_s, &big_c)? else {
        return Ok(None);
    };
    let (f_sc, g_sc) = (replaced(&f_d, &angle.rule)?, replaced(&g, &angle.rule)?);
    if f_sc.has(x) || g_sc.has(x) {
        return Ok(None);
    }
    let (s, c, r, w) = (fresh("s", &[]), fresh("c", &[]), fresh("r", &[]), fresh("w", &[]));
    let Some(substitution) = substitution_of(&g_sc, &angle, (&big_s, &big_c), &s, &c)? else {
        return Ok(None);
    };
    let Some(split) = square_root_parts(&f_sc, &d, &g_sc)? else {
        return Ok(None);
    };
    let (r0, r1) = (split.plain, split.with_root);
    if r1 == zero() {
        return Ok(None);
    }
    let mut pieces: Vec<Basic> = Vec::new();
    if r0 != zero() {
        let (sine, cosine) = if angle.hyperbolic {
            (Function::Sinh, Function::Cosh)
        } else {
            (Function::Sin, Function::Cos)
        };
        let back_: [(Basic, Basic); 2] = [
            (big_s.clone(), function(sine, &angle.u).get()?),
            (big_c.clone(), function(cosine, &angle.u).get()?),
        ];
        let Some(found) = antiderivative_of(&replaced(&r0, &back_)?, x)? else {
            return Ok(None);
        };
        pieces.push(found);
    }
    let (a, b) = (&substitution.a, &substitution.b);
    let moved: Basic = replaced(
        &(ex(&r1) * &g_sc).get()?,
        &[(big_s, substitution.big_s.clone()), (big_c, substitution.big_c.clone())],
    )?;
    let big_t: Basic = cancel(&(ex(moved) * &substitution.jacobian / &substitution.scale).get()?)?;
    let square: Basic = (ex(1) - ex(&s).pow(2)).get()?;
    let Some(split) = square_root_parts(&big_t, &c, &square)? else {
        return Ok(None);
    };
    let (t0, t1) = (split.plain, split.with_root);
    let mut values: Vec<(Basic, Basic)> = vec![
        (s.clone(), substitution.sine.clone()),
        (c.clone(), substitution.cosine.clone()),
    ];
    let scale: Basic = cancel(&replaced(&substitution.scale, &values)?)?;
    let root: Basic = if scale != one() {
        (sqrt(&g) / &scale).get()?
    } else {
        sqrt(&g).get()?
    };
    values.push((r.clone(), root));
    let symbols: Symbols = Symbols { s, c, r, values };
    let Some(odd) = odd_parts(&t0, &t1, a, b, &symbols)? else {
        return Ok(None);
    };
    pieces.push(odd);
    let even: Basic = cancel(&((ex(&t0) + at(&t0, &symbols.s, -ex(&symbols.s))?) / 2).get()?)?;
    if even != zero() {
        let Some(u) = even_part(&even, &symbols.s, &w)? else {
            return Ok(None);
        };
        let Some(form) = form_of(&u, &w, a, b, &substitution.t, &symbols)? else {
            return Ok(None);
        };
        let Some(reduction) = sine_reduction(&form.u, &w, &form.m)? else {
            return Ok(None);
        };
        pieces.push(legendre(&form, &reduction, &w, &symbols)?);
    }
    add_all(&pieces).map(Some)
}

/// The real points of the check, both signs, across several periods and next
/// to the multiples of `pi/2` (`_POINTS`).
const POINTS: [(i64, i64); 14] = [
    (-37, 10),
    (-19, 10),
    (-13, 10),
    (-2, 5),
    (-1, 20),
    (1, 20),
    (3, 5),
    (13, 10),
    (3, 2),
    (8, 5),
    (19, 10),
    (31, 10),
    (41, 10),
    (47, 10),
];

fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}

fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(data) | Head::Dummy(data, _) => data.name.clone(),
        _ => s.to_string(),
    }
}

/// (`_parameter_values`)
fn parameter_values(f: &Basic, x: &Basic) -> Vec<Vec<(Basic, Basic)>> {
    let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|p| p != x).collect();
    parameters.sort_by_key(symbol_name);
    if parameters.is_empty() {
        return vec![Vec::new()];
    }
    (0..2)
        .map(|shift: i64| {
            parameters
                .iter()
                .zip(0i64..)
                .map(|(p, k)| (p.clone(), rational(2 * k + 3 + 5 * shift, 7 + 2 * shift)))
                .collect()
        })
        .collect()
}

/// The bits of the comparisons of the check.
const BITS: usize = 256;

fn finite(z: Complex) -> Option<(Real, Real)> {
    let pair: (Real, Real) = parts(&z);
    (pair.0.repr().is_finite() && pair.1.repr().is_finite()).then_some(pair)
}

/// `10**-20`.
fn tiny() -> Real {
    real_rat(&crate::numbers::rat_from_parts(Int::ONE, Int::from(10).pow(20)), BITS)
}

fn at_least_one(size: &Real) -> Real {
    let one: Real = real_int(&Int::ONE, BITS);
    if *size > one {
        size.clone()
    } else {
        one
    }
}

/// The value of `e` at the point, at two precisions which agree (a hidden zero
/// under a root, decided by the rounding, does not) (`_value`).
fn value_at(e: &Basic, at: &[(Basic, Basic)]) -> PolyResult<Option<(Real, Real)>> {
    let limit: Option<f64> = crate::settings::settings().timeout;
    let Some(point) = crate::timeout::attempt_within(limit, || replaced(e, at))? else {
        return Ok(None);
    };
    let undefined: bool = point.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    });
    if undefined || !point.free_symbols().is_empty() {
        return Ok(None);
    }
    let low: Option<(Real, Real)> = numeric_value(&point, 128).and_then(finite);
    let high: Option<(Real, Real)> = numeric_value(&point, BITS).and_then(finite);
    let (Some(low), Some(high)) = (low, high) else {
        return Ok(None);
    };
    let extended = |v: &Real| -> Real { v.clone().with_precision(BITS).value() };
    let difference: (Real, Real) = (extended(&low.0) - &high.0, extended(&low.1) - &high.1);
    let tolerance: Real = real_rat(&crate::numbers::rat_from_parts(Int::ONE, Int::from(2).pow(100)), BITS);
    if modulus(&difference) > at_least_one(&modulus(&high)) * tolerance {
        return Ok(None);
    }
    Ok(Some(high))
}

/// The points of the check which agree at each sample of the parameters
/// (`_ENOUGH`).
const ENOUGH: usize = 6;

/// Whether `F' - f` vanishes at the real points of [`POINTS`] where `f` is a
/// finite real number, at least two of them, for sample values of the
/// parameters; where `f` is real at fewer than two of them (an imaginary
/// integrand, the radicand negative on the real line), at those where it is a
/// finite number (`_checks`).
fn checks(big_f: &Basic, f: &Basic, x: &Basic) -> PolyResult<bool> {
    let derivative: Basic = crate::core::function::diff(big_f, &[(x.clone(), 1)])?;
    let difference: Basic = (ex(derivative) - f).get()?;
    for real in [true, false] {
        let mut tested: usize = 0;
        for values in parameter_values(f, x) {
            let mut agreed: usize = 0;
            for (p, q) in POINTS {
                if agreed >= ENOUGH {
                    break;
                }
                let mut at: Vec<(Basic, Basic)> = values.clone();
                at.push((x.clone(), rational(p, q)));
                let Some(value) = value_at(f, &at)? else {
                    continue;
                };
                let size: Real = modulus(&value);
                let imaginary: Real = modulus(&(value.1.clone(), Real::ZERO));
                if size < tiny() || (real && imaginary > &size * tiny()) {
                    continue;
                }
                let Some(residual) = value_at(&difference, &at)? else {
                    continue;
                };
                if modulus(&residual) > at_least_one(&size) * tiny() {
                    return Ok(false);
                }
                agreed += 1;
            }
            tested += agreed;
        }
        if tested >= 2 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// An antiderivative of `R(sin(u), cos(u), sqrt(g))` (or of `sinh`, `cosh`) in
/// Legendre's elliptic integrals and elementary functions, `u` linear in `x`,
/// `g` one of the radicands of the module documentation: `p + q*sin(u)**2`,
/// `p + q*cos(u)`, `p + q*sin(u)`, `p + q*sinh(u)**2`, `p + q*cosh(u)` and those
/// which reduce to them. `None` for another integrand, a denominator whose
/// roots in `sin(t)**2` are not in a quadratic field over the constants, or an
/// answer which does not check by differentiation.
///
/// The answer is real where the integrand is when the signs of the values `A`
/// and `A + B` of the reduced radicand `A + B*sin(t)**2` at `t = 0` and `t =
/// pi/2` are known (see the module documentation for the amplitudes and where
/// the answer is continuous); with parameters of unknown signs it is the form
/// for `A > 0` with a factor constant on each region where the integrand is
/// analytic (`trigonometric_elliptic_antiderivative`).
pub fn trigonometric_elliptic_antiderivative(f: &Basic, x: &Basic) -> OptR {
    let Some(found) = rewritten(f, x)?.filter(|found| !has_nan_zoo(found)) else {
        return Ok(None);
    };
    Ok(checks(&found, f, x)?.then_some(found))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn the_multiple_angles_are_de_moivres() {
        let (s, c) = (symbol("s"), symbol("c"));
        let read = |text: &str| crate::core::parsing::parse(text, true).expect("an expression");
        let (sine, cosine) = multiple_angle(-3, &s, &c, false).expect("no error");
        assert_eq!(sine, read("-3*c**2*s + s**3"));
        assert_eq!(cosine, read("c**3 - 3*c*s**2"));
        let (sine, cosine) = multiple_angle(2, &s, &c, true).expect("no error");
        assert_eq!(sine, read("2*c*s"));
        assert_eq!(cosine, read("c**2 + s**2"));
    }

    #[test]
    fn the_reduction_of_the_fourth_power_of_the_sine() {
        let w: Basic = symbol("w");
        let square: Basic = ex(&w).pow(2).get().expect("a power");
        let found = sine_reduction(&square, &w, &Basic::half())
            .expect("no error")
            .expect("a reduction");
        assert_eq!(found.first, rational(10, 3));
        assert_eq!(found.second, int(-4));
        assert!(found.third.is_empty());
        assert_eq!(found.algebraic, rational(2, 3));
    }
}
