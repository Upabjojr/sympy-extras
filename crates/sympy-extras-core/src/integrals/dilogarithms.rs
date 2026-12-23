//! Definite integrals of logarithms over simple poles, in real
//! dilogarithms: port of `sympy_extras/integrals/dilogarithms.py`.
//!
//! `log(P(x))*R(x)` over a range, for rational functions `P` and `R` whose
//! factors over the field of their coefficients are linear or quadratic, is
//! evaluated directly between the ends, with no antiderivative whose
//! branches have to be followed: each term is a function which is
//! continuous on the whole range. On the real line `log(P)` is
//! `log(Abs(P))`, plus `I*pi` where `P < 0`; the partial fractions of `R`
//! leave the derivative of a rational function, integrated by parts, and
//! simple poles `1/(x - s)`, `s` real or one of a pair `alpha +- I*beta`.
//! With `log(Abs(P))` the sum of `log(Abs(x - r))` over the zeros of `P`
//!
//! - for a real pole: `log|s - r| log|x - s| - re(Li2((x - s)/(r - s)))`,
//!   which is `log|x - s|**2/2` for `r = s`;
//! - for a pole `s = alpha + I*beta`, `beta > 0`, and a real zero:
//!   `log|x - r| log((x - s)/(r - s)) + Li2((x - r)/(s - r))`;
//! - for such a pole and a zero on the same side of the real line:
//!   `log(x - s)**2/2 + Li2((r - s)/(x - s))`, and for its conjugate
//!   `log(s - conj(r)) log(x - s) - Li2((x - s)/(conj(r) - s))`.
//!
//! No argument of a dilogarithm crosses the cut `(1, oo)` for a real `x`
//! (L. Lewin, *Polylogarithms and Associated Functions*, 1981, chapters 1
//! and 5; the module text of the Python has the argument).
//!
//! The signs of the discriminants and the order of the real zeros, of the
//! poles and of the ends are read at a sample of the parameters.

use super::expression::{ex, E};
use super::logarithmic::{
    add_args, atan, cancel, diff, expand, has_fn, has_infinities, int, is_fn, is_rational_function, log, mul_args,
    partial_fraction_terms, polynomial_in, sampled_number, sign_at, soft, subs, Sample,
};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, as_numer_denom, is, polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult};
use crate::functions::special::zeta_functions::polylog;
use crate::numbers::Rat;
use crate::polys::polytools::{factor_list, Poly};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The zeros of the argument and the poles beyond which the value, with a
/// dilogarithm for each pair of them at each end, is not written.
const MAX_PAIRS: usize = 12;

/// The integral diverges, a sign is not known, or a factor has a degree
/// above two (`Undecided`, caught with the errors of the computations).
pub(super) fn undecided() -> PolyError {
    PolyError::Value("undecided".to_string())
}

/// A real zero or pole, with its `weight`: the multiplicity of the zero, or
/// the residue at the pole (`_RealPoint`).
#[derive(Clone)]
struct RealPoint {
    point: Basic,
    weight: Basic,
}

/// A pair `alpha +- I*beta`, `beta > 0`: of zeros with the multiplicity `b`
/// (`c` is 0), or of poles in `(b*(x - alpha) + c*beta)/((x - alpha)**2 +
/// beta**2)` (`_Pair`).
#[derive(Clone)]
struct Pair {
    alpha: Basic,
    beta: Basic,
    b: Basic,
    c: Basic,
}

/// A rational function as the derivative of the rational function
/// `primitive` and simple poles (`_Fractions`).
struct Fractions {
    primitive: Basic,
    poles: Vec<RealPoint>,
    pairs: Vec<Pair>,
}

/// A monic linear or quadratic factor with its multiplicity `weight`
/// (negative in a denominator) and its zeros, of the same weight
/// (`_Factor`).
struct Factor {
    polynomial: Basic,
    weight: Basic,
    real: Vec<RealPoint>,
    pairs: Vec<Pair>,
}

/// The argument of a logarithm, `lead` times the powers of its monic
/// `factors`, and its zeros (`_Argument`).
struct Argument {
    expression: Basic,
    lead: Basic,
    factors: Vec<Factor>,
    real: Vec<RealPoint>,
    pairs: Vec<Pair>,
}

/// The real and the imaginary part of a number (`_Complex`).
struct Parts {
    real: Basic,
    imaginary: Basic,
}

impl Parts {
    fn of(real: E, imaginary: E) -> PolyResult<Parts> {
        Ok(Parts {
            real: real.get()?,
            imaginary: imaginary.get()?,
        })
    }

    fn nothing() -> Parts {
        Parts {
            real: Basic::zero(),
            imaginary: Basic::zero(),
        }
    }

    fn plus(&self, other: &Parts) -> PolyResult<Parts> {
        Parts::of(ex(&self.real) + &other.real, ex(&self.imaginary) + &other.imaginary)
    }

    fn minus(&self, other: &Parts) -> PolyResult<Parts> {
        Parts::of(ex(&self.real) - &other.real, ex(&self.imaginary) - &other.imaginary)
    }

    fn times(&self, other: &Parts) -> PolyResult<Parts> {
        Parts::of(
            ex(&self.real) * &other.real - ex(&self.imaginary) * &other.imaginary,
            ex(&self.real) * &other.imaginary + ex(&self.imaginary) * &other.real,
        )
    }

    fn scaled(&self, c: &Basic) -> PolyResult<Parts> {
        Parts::of(ex(c) * &self.real, ex(c) * &self.imaginary)
    }

    fn half_square(&self) -> PolyResult<Parts> {
        Parts::of(
            (ex(&self.real).pow(2) - ex(&self.imaginary).pow(2)) / 2,
            ex(&self.real) * &self.imaginary,
        )
    }
}

fn pi() -> E {
    ex(Basic::pi())
}

/// `e.is_polynomial()` and its kin in all the symbols of `e`.
pub(super) fn is_polynomial_in_all(e: &Basic, kind: PolynomialKind) -> bool {
    let free: Vec<Basic> = e.free_symbols().into_iter().collect();
    polynomial_like(e, &free, kind) == Some(true)
}

/// Whether `e` is zero, by its canonical form (`is_zero`).
pub fn is_zero(e: &Basic) -> PolyResult<bool> {
    let zero: Basic = Basic::zero();
    if *e == zero {
        return Ok(true);
    }
    if crate::core::assumptions::is_number(e) && is(e, Predicate::zero) == Some(false) {
        return Ok(false);
    }
    let found: Option<bool> = soft((|| {
        let expanded: Basic = expand(e)?;
        if expanded == zero {
            return Ok(true);
        }
        if !expanded.free_symbols().is_empty()
            && is_polynomial_in_all(&expanded, PolynomialKind::Polynomial)
            && !expanded.preorder().iter().any(|node| {
                matches!(node.head(), Head::Function(_)) || (node.is_pow() && node.free_symbols().is_empty())
            })
        {
            // (a polynomial with rational coefficients, written out)
            return Ok(false);
        }
        Ok(cancel(&expanded)? == zero)
    })())?;
    Ok(found.unwrap_or(false))
}

/// A rational function of the parameters in lowest terms; an algebraic one
/// as it is (`normal_form`).
pub fn normal_form(e: &Basic) -> R {
    if e.free_symbols().is_empty() || !is_polynomial_in_all(e, PolynomialKind::Rational) {
        return Ok(e.clone());
    }
    if is_polynomial_in_all(e, PolynomialKind::Polynomial) {
        // (what cancel() gives, without its search for signs)
        return expand(e);
    }
    Ok(soft(cancel(e))?.unwrap_or_else(|| e.clone()))
}

fn normal(e: E) -> R {
    normal_form(&e.get()?)
}

fn vanishing(e: E) -> PolyResult<bool> {
    is_zero(&e.get()?)
}

pub(super) fn is_infinite(y: &Basic) -> bool {
    matches!(y.head(), Head::Infinity | Head::NegativeInfinity)
}

fn is_oo(y: &Basic) -> bool {
    matches!(y.head(), Head::Infinity)
}

/// The value of a real number at the sample, or an infinite end.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Number {
    Below,
    Finite(Rat),
    Above,
}

/// The zeros of a linear or quadratic polynomial: the real ones, or
/// `(alpha, beta)` with `beta > 0` for `alpha +- I*beta`.
pub(super) type Zeros = (Vec<Basic>, Option<(Basic, Basic)>);

/// Signs, zeros and values at the ends of a range, in the cell of the
/// `sample` of the parameters (`RangeValues`).
pub(super) struct RangeValues<'a> {
    pub x: &'a Basic,
    pub lower: &'a Basic,
    pub upper: &'a Basic,
    pub sample: Sample<'a>,
}

impl RangeValues<'_> {
    /// The sign of `e`, 0 when it is zero by its canonical form.
    pub fn sign(&self, e: &Basic) -> PolyResult<i32> {
        if is_zero(e)? {
            return Ok(0);
        }
        sign_at(e, self.sample)?.ok_or_else(undecided)
    }

    /// `log(Abs(e))` for `e` which is not zero.
    pub fn log_abs(&self, e: &Basic) -> R {
        match self.sign(e)? {
            0 => Err(undecided()),
            s if s > 0 => log(&normal_form(e)?),
            _ => log(&normal(-ex(e))?),
        }
    }

    /// The value of a real number at the sample.
    pub fn number(&self, e: &Basic) -> PolyResult<Number> {
        match e.head() {
            Head::Infinity => return Ok(Number::Above),
            Head::NegativeInfinity => return Ok(Number::Below),
            _ => {}
        }
        let size = |q: &Rat| if *q < Rat::ZERO { -q.clone() } else { q.clone() };
        let (re, im) = sampled_number(e, self.sample.unwrap_or(&[]))?.ok_or_else(undecided)?;
        let tiny: Rat = Rat::ONE / Rat::from(crate::numbers::Int::from(10u8).pow(20));
        if size(&im) > tiny * (Rat::ONE + size(&re).max(size(&im))) {
            return Err(undecided());
        }
        Ok(Number::Finite(re))
    }

    /// The sign of `first - second`, infinite ends allowed.
    pub fn order(&self, first: &Basic, second: &Basic) -> PolyResult<i32> {
        if first == second {
            return Ok(0);
        }
        if is_oo(first) || matches!(second.head(), Head::NegativeInfinity) {
            return Ok(1);
        }
        if matches!(first.head(), Head::NegativeInfinity) || is_oo(second) {
            return Ok(-1);
        }
        self.sign(&(ex(first) - second).get()?)
    }

    /// Whether a real point is in the closed range.
    pub fn in_range(&self, point: &Basic) -> PolyResult<bool> {
        Ok(self.order(point, self.lower)? >= 0 && self.order(point, self.upper)? <= 0)
    }

    pub fn zeros(&self, big_d: &Basic) -> PolyResult<Zeros> {
        let d: Poly = polynomial_in(big_d, self.x)?.ok_or_else(undecided)?;
        match d.degree(0)? {
            1 => Ok((vec![normal(-ex(d.nth(&[0])?) / d.nth(&[1])?)?], None)),
            2 => {
                let (a, b, c) = (d.nth(&[2])?, d.nth(&[1])?, d.nth(&[0])?);
                let middle: Basic = normal(-ex(&b) / (ex(2) * &a))?;
                let square: Basic = normal((ex(&b).pow(2) - ex(4) * &a * &c) / (ex(4) * ex(&a).pow(2)))?;
                match self.sign(&square)? {
                    0 => Err(undecided()),
                    s if s > 0 => {
                        let root: Basic = ex(&square).pow(Basic::half()).get()?;
                        Ok((vec![(ex(&middle) - &root).get()?, (ex(&middle) + &root).get()?], None))
                    }
                    _ => Ok((Vec::new(), Some((middle, (-ex(&square)).pow(Basic::half()).get()?)))),
                }
            }
            _ => Err(undecided()),
        }
    }

    /// The two ends with the signs of their values in the integral.
    fn sides(&self) -> [(&Basic, i64); 2] {
        [(self.upper, 1), (self.lower, -1)]
    }

    // -- the values of the terms at the ends (`_Definite`)

    /// The real part of `polylog(2, u)` for a real `u`.
    fn dilogarithm(&self, u: E) -> R {
        let u: Basic = normal(u)?;
        if self.sign(&(ex(&u) - 1).get()?)? <= 0 {
            return polylog(&int(2), &u);
        }
        let inverse: Basic = (ex(1) / &u).get()?;
        (pi().pow(2) / 3 - ex(log(&u)).pow(2) / 2 - polylog(&int(2), &inverse)).get()
    }

    /// `polylog(2, (p + I*q)/(m + I*n))`, never on its cut.
    fn complex_dilogarithm(&self, p: &Basic, q: &Basic, m: &Basic, n: &Basic) -> PolyResult<Parts> {
        let i: Basic = Basic::imaginary_unit();
        let real = |value: Basic| Parts {
            real: value,
            imaginary: Basic::zero(),
        };
        let upright: bool = is_zero(m)?;
        if vanishing(ex(q) * m - ex(p) * n)? {
            return Ok(real(self.dilogarithm(if upright { ex(q) / n } else { ex(p) / m })?));
        }
        if upright && is_zero(p)? {
            return Ok(real(polylog(&int(2), &normal(ex(q) / n)?)?));
        }
        let argument: Basic = if upright {
            // ((p + I*q)/(I*n) is (q - I*p)/n)
            (ex(normal(ex(q) / n)) - ex(&i) * normal(ex(p) / n)).get()?
        } else {
            ((ex(p) + ex(&i) * q) / (ex(m) + ex(&i) * n)).get()?
        };
        let value: Basic = polylog(&int(2), &argument)?;
        Ok(Parts {
            real: crate::functions::elementary::complexes::re(&value)?,
            imaginary: crate::functions::elementary::complexes::im(&value)?,
        })
    }

    // -- partial fractions

    /// The rational function `f` as the derivative of a rational function
    /// and simple poles.
    fn fractions(&self, f: &Basic) -> PolyResult<Fractions> {
        let terms: Vec<(Basic, Basic, i64)> = partial_fraction_terms(f, self.x)?.ok_or_else(undecided)?;
        let x: &Basic = self.x;
        let mut primitive: Basic = Basic::zero();
        let mut poles: Vec<RealPoint> = Vec::new();
        let mut pairs: Vec<Pair> = Vec::new();
        for (numerator, big_d, k) in &terms {
            let k: i64 = *k;
            let p: Poly = polynomial_in(numerator, x)?.ok_or_else(undecided)?;
            if k == 0 {
                for (monomial, c) in p.terms()? {
                    let n: i64 = i64::from(monomial[0]) + 1;
                    primitive = (ex(&primitive) + ex(&c) * ex(x).pow(n) / n).get()?;
                }
                continue;
            }
            let d: Poly = polynomial_in(big_d, x)?.ok_or_else(undecided)?;
            let degree: i64 = d.degree(0)?;
            if !(1..=2).contains(&degree) || p.degree(0)? >= degree {
                return Err(undecided());
            }
            if degree == 1 {
                let slope: Basic = d.nth(&[1])?;
                if k > 1 {
                    let term: E = ex(numerator) * ex(big_d).pow(1 - k) / (ex(1 - k) * &slope);
                    primitive = (ex(&primitive) + term).get()?;
                } else {
                    poles.push(RealPoint {
                        point: normal(-ex(d.nth(&[0])?) / &slope)?,
                        weight: normal(ex(numerator) / &slope)?,
                    });
                }
                continue;
            }
            let (a, b, c) = (d.nth(&[2])?, d.nth(&[1])?, d.nth(&[0])?);
            let (mut big_b, mut big_c) = (p.nth(&[1])?, p.nth(&[0])?);
            if k > 1 {
                // the reduction of [GR] 2.171 down to the first power
                let delta: Basic = normal(ex(4) * &a * &c - ex(&b).pow(2))?;
                let term: E = ex(&big_b) / (ex(2) * &a * (k - 1)) * ex(big_d).pow(1 - k);
                primitive = (ex(&primitive) - term).get()?;
                let mut rest: Basic = normal(ex(&big_c) - ex(&big_b) * &b / (ex(2) * &a))?;
                for j in (2..=k).rev() {
                    let top: E = ex(&rest) * (ex(2) * &a * x + &b);
                    primitive = (ex(&primitive) + top / (ex(j - 1) * &delta * ex(big_d).pow(j - 1))).get()?;
                    rest = normal(ex(&rest) * 2 * &a * (2 * j - 3) / (ex(j - 1) * &delta))?;
                }
                big_b = Basic::zero();
                big_c = rest;
                if is_zero(&big_c)? {
                    continue;
                }
            }
            let (real, pair) = self.zeros(big_d)?;
            if let Some((alpha, beta)) = pair {
                let across: Basic = normal((ex(&big_b) * &alpha + &big_c) / &a)?;
                pairs.push(Pair {
                    b: normal(ex(&big_b) / &a)?,
                    c: (ex(&across) / &beta).get()?,
                    alpha,
                    beta,
                });
                continue;
            }
            let (first, second) = (&real[0], &real[1]);
            let distance: Basic = (ex(second) - first).get()?;
            for (r, width) in [(first, (-ex(&distance)).get()?), (second, distance.clone())] {
                let middle: Basic = normal((ex(&big_b) * (ex(first) + second) / 2 + &big_c) / &a)?;
                let residue: Basic = (ex(&middle) / &width + ex(normal(ex(&big_b) / &a)) / 2).get()?;
                if !is_zero(&residue)? {
                    poles.push(RealPoint {
                        point: r.clone(),
                        weight: residue,
                    });
                }
            }
        }
        Ok(Fractions {
            primitive,
            poles,
            pairs,
        })
    }

    // -- the integral of a rational function

    /// The inverse tangent of `(y - alpha)/beta`.
    fn angle(&self, y: &Basic, pair: &Pair) -> R {
        match y.head() {
            Head::Infinity => (pi() / 2).get(),
            Head::NegativeInfinity => (-pi() / 2).get(),
            _ => atan(&normal((ex(y) - &pair.alpha) / &pair.beta)?),
        }
    }

    /// `log((y - alpha)**2 + beta**2)`, without `log(y)` at infinity.
    fn modulus(&self, y: &Basic, pair: &Pair) -> R {
        if is_infinite(y) {
            return Ok(Basic::zero());
        }
        if vanishing(ex(y) - &pair.alpha)? {
            return (ex(2) * log(&pair.beta)).get();
        }
        let square: Basic = ((ex(y) - &pair.alpha).pow(2) + ex(&pair.beta).pow(2)).get()?;
        log(&normal_form(&expand(&square)?)?)
    }

    /// The primitive of a rational function at `y`, without `log(Abs(y -
    /// s))` at a pole `s = y` when that is `cancelled` by another term.
    fn rational_at(&self, parts: &Fractions, y: &Basic, cancelled: bool) -> R {
        let mut total: Basic = self.rational_function_at(&parts.primitive, y)?;
        for pole in &parts.poles {
            if is_infinite(y) {
                continue;
            }
            let distance: Basic = (ex(y) - &pole.point).get()?;
            if is_zero(&distance)? {
                if !cancelled {
                    return Err(undecided());
                }
                continue;
            }
            total = (ex(&total) + ex(&pole.weight) * self.log_abs(&distance)).get()?;
        }
        for pair in &parts.pairs {
            total = (ex(&total) + ex(&pair.b) * self.modulus(y, pair) / 2 + ex(&pair.c) * self.angle(y, pair)).get()?;
        }
        Ok(total)
    }

    /// The value of a rational function, finite, at `y`.
    fn rational_function_at(&self, g: &Basic, y: &Basic) -> R {
        if !g.has(self.x) {
            return Ok(g.clone());
        }
        if is_infinite(y) {
            let (numerator, denominator) = as_numer_denom(&cancel(g)?)?;
            let p: Poly = polynomial_in(&numerator, self.x)?.ok_or_else(undecided)?;
            let q: Poly = polynomial_in(&denominator, self.x)?.ok_or_else(undecided)?;
            let (m, n) = (p.degree(0)?, q.degree(0)?);
            if m > n {
                return Err(undecided());
            }
            return if m == n {
                normal(ex(p.LC()) / q.LC())
            } else {
                Ok(Basic::zero())
            };
        }
        let value: Basic = subs(g, self.x, y)?;
        if has_infinities(&value) {
            return Err(undecided());
        }
        normal_form(&value)
    }

    // -- the logarithm over the poles

    /// `log(Abs(P(y)))` at a finite point `y`, without the `log(Abs(x - r))`
    /// of the zeros `r = y`: the logarithm of the value of each factor, or
    /// of the distances from its zeros where one of them is zero or the
    /// point is not a rational function of the parameters.
    fn log_abs_at(&self, big_p: &Argument, y: &Basic) -> R {
        let mut total: Basic = self.log_abs(&big_p.lead)?;
        for factor in &big_p.factors {
            let mut away: Vec<&RealPoint> = Vec::new();
            for zero in &factor.real {
                if !vanishing(ex(&zero.point) - y)? {
                    away.push(zero);
                }
            }
            if away.len() == factor.real.len()
                && (!factor.pairs.is_empty() || is_polynomial_in_all(y, PolynomialKind::Rational))
            {
                let value: Basic = expand(&subs(&factor.polynomial, self.x, y)?)?;
                total = (ex(&total) + ex(&factor.weight) * self.log_abs(&value)).get()?;
                continue;
            }
            for zero in away {
                let distance: Basic = (ex(y) - &zero.point).get()?;
                total = (ex(&total) + ex(&zero.weight) * self.log_abs(&distance)).get()?;
            }
        }
        Ok(total)
    }

    /// The integral of `log(Abs(P))/(x - s)` for a real `s`.
    fn over_pole(&self, pole: &RealPoint, big_p: &Argument, inside: bool) -> R {
        let s: &Basic = &pole.point;
        // (with the integrand regular at s: P(s) = 1, which the caller
        // found, and the term with log(Abs(x - s)) is zero)
        let constant: Basic = if inside {
            Basic::zero()
        } else {
            self.log_abs_at(big_p, s)?
        };
        let mut meeting: Basic = Basic::zero();
        let mut apart: Vec<(&RealPoint, Basic)> = Vec::new();
        for zero in &big_p.real {
            let distance: Basic = (ex(&zero.point) - s).get()?;
            if is_zero(&distance)? {
                meeting = (ex(&meeting) + &zero.weight).get()?;
            } else {
                apart.push((zero, distance));
            }
        }
        let mut total: Basic = Basic::zero();
        for (y, side) in self.sides() {
            let mut at: Basic = Basic::zero();
            let infinite: bool = is_infinite(y);
            let here: Basic = (ex(y) - s).get()?;
            if !infinite && !is_zero(&here)? {
                let distance: Basic = self.log_abs(&here)?;
                at = (ex(&at) + ex(&constant) * &distance + ex(&meeting) * ex(&distance).pow(2) / 2).get()?;
            }
            for (zero, distance) in &apart {
                if infinite {
                    let up: bool = (self.sign(distance)? > 0) == is_oo(y);
                    let square: E = ex(self.log_abs(distance)).pow(2) / 2;
                    let limit: E = if up { -pi().pow(2) / 3 } else { pi().pow(2) / 6 };
                    at = (ex(&at) + ex(&zero.weight) * (square + limit)).get()?;
                } else {
                    at = (ex(&at) - ex(&zero.weight) * self.dilogarithm(ex(&here) / distance)).get()?;
                }
            }
            for pair in &big_p.pairs {
                if infinite {
                    let turn: E = if is_oo(y) { -pi() / 2 } else { pi() / 2 };
                    let angle: E = ex(self.angle(s, pair)) + turn;
                    let value: E = pi().pow(2) / 3 + ex(self.modulus(s, pair)).pow(2) / 4 - angle.pow(2);
                    at = (ex(&at) + ex(&pair.b) * value).get()?;
                } else {
                    let across: Basic = (ex(&pair.alpha) - s).get()?;
                    let value: Parts = self.complex_dilogarithm(&here, &Basic::zero(), &across, &pair.beta)?;
                    at = (ex(&at) - ex(2) * &pair.b * &value.real).get()?;
                }
            }
            total = (ex(&total) + ex(side) * &at).get()?;
        }
        Ok(total)
    }

    /// The integral of `log(Abs(P))*(b*(x - alpha) + c*beta)/((x -
    /// alpha)**2 + beta**2)`.
    fn over_pair(&self, pair: &Pair, big_p: &Argument) -> R {
        let zero_: Basic = Basic::zero();
        let sixth = || Parts::of(pi().pow(2) / 6, ex(0));
        let mut total: Parts = Parts::nothing();
        for (y, side) in self.sides() {
            let infinite: bool = is_infinite(y);
            let mut at: Parts = Parts::nothing();
            // log(y - s), without log(Abs(y)) at infinity
            let here: Parts = Parts::of(ex(self.modulus(y, pair)) / 2, ex(self.angle(y, pair)) - pi() / 2)?;
            if big_p.lead != Basic::one() && big_p.lead != Basic::negative_one() {
                at = at.plus(&here.scaled(&self.log_abs(&big_p.lead)?)?)?;
            }
            for zero in &big_p.real {
                let r: &Basic = &zero.point;
                let value: Parts = if infinite {
                    let turn: E = if is_oo(y) { -pi() / 2 } else { pi() / 2 };
                    let angle: E = ex(self.angle(r, pair)) + turn;
                    let logarithm: Parts = Parts::of(-ex(self.modulus(r, pair)) / 2, -angle)?;
                    logarithm
                        .half_square()?
                        .scaled(&Basic::negative_one())?
                        .minus(&sixth()?)?
                } else {
                    let distance: Basic = (ex(y) - r).get()?;
                    if is_zero(&distance)? {
                        continue;
                    }
                    let there: Parts = Parts::of(ex(self.modulus(r, pair)) / 2, ex(self.angle(r, pair)) - pi() / 2)?;
                    let across: Basic = (ex(&pair.alpha) - r).get()?;
                    here.minus(&there)?
                        .scaled(&self.log_abs(&distance)?)?
                        .plus(&self.complex_dilogarithm(&distance, &zero_, &across, &pair.beta)?)?
                };
                at = at.plus(&value.scaled(&zero.weight)?)?;
            }
            for other in &big_p.pairs {
                let mut value: Parts = here.half_square()?;
                let apart: Basic = (ex(&other.alpha) - &pair.alpha).get()?;
                if !infinite {
                    value = value.plus(&self.complex_dilogarithm(
                        &apart,
                        &(ex(&other.beta) - &pair.beta).get()?,
                        &(ex(y) - &pair.alpha).get()?,
                        &(-ex(&pair.beta)).get()?,
                    )?)?;
                }
                let height: Basic = normal(ex(&pair.beta) + &other.beta)?;
                let level: bool = is_zero(&apart)?;
                let turn: Basic = if level {
                    (pi() / 2).get()?
                } else {
                    (pi() / 2 + atan(&normal(ex(&apart) / &height)?)).get()?
                };
                let size: Basic = if level {
                    log(&height)?
                } else {
                    let square: Basic = (ex(&apart).pow(2) + ex(&height).pow(2)).get()?;
                    (ex(log(&normal_form(&expand(&square)?)?)) / 2).get()?
                };
                let between: Parts = Parts {
                    real: size,
                    imaginary: turn.clone(),
                };
                value = value.plus(&between.times(&here)?)?;
                if infinite {
                    let direction: E = if is_oo(y) { -ex(&turn) } else { pi() - &turn };
                    let logarithm: Parts = Parts::of(-ex(&between.real), direction)?;
                    value = value.plus(&logarithm.half_square()?)?.plus(&sixth()?)?;
                } else {
                    value = value.minus(&self.complex_dilogarithm(
                        &(ex(&pair.alpha) - y).get()?,
                        &pair.beta,
                        &(-ex(&apart)).get()?,
                        &height,
                    )?)?;
                }
                at = at.plus(&value.scaled(&other.b)?)?;
            }
            total = total.plus(&at.scaled(&int(side))?)?;
        }
        (ex(&pair.b) * &total.real + ex(&pair.c) * &total.imaginary).get()
    }

    // -- the integral

    /// The argument of a logarithm, a rational function, by its factors.
    fn argument(&self, expression: &Basic) -> PolyResult<Argument> {
        let mut lead: Basic = Basic::one();
        let mut factors: Vec<Factor> = Vec::new();
        let (top, bottom) = as_numer_denom(expression)?;
        for (part, power) in [(top, 1), (bottom, -1)] {
            let (constant, found) = factor_list(&part, std::slice::from_ref(self.x))?;
            lead = (ex(&lead) * ex(&constant).pow(power)).get()?;
            for (factor, m) in found {
                let weight: Basic = (ex(power) * &m).get()?;
                let p: Poly = polynomial_in(&factor, self.x)?.ok_or_else(undecided)?;
                let leading: Basic = p.LC()?;
                lead = (ex(&lead) * ex(&leading).pow(&weight)).get()?;
                if p.degree(0)? == 0 {
                    continue;
                }
                let (points, pair) = self.zeros(&factor)?;
                factors.push(Factor {
                    polynomial: expand(&(ex(&factor) / &leading).get()?)?,
                    real: points
                        .into_iter()
                        .map(|point| RealPoint {
                            point,
                            weight: weight.clone(),
                        })
                        .collect(),
                    pairs: pair
                        .into_iter()
                        .map(|(alpha, beta)| Pair {
                            alpha,
                            beta,
                            b: weight.clone(),
                            c: Basic::zero(),
                        })
                        .collect(),
                    weight,
                });
            }
        }
        Ok(Argument {
            expression: expression.clone(),
            lead: normal_form(&lead)?,
            real: factors.iter().flat_map(|f| f.real.iter().cloned()).collect(),
            pairs: factors.iter().flat_map(|f| f.pairs.iter().cloned()).collect(),
            factors,
        })
    }

    /// The integral of `log(expression)*g`.
    fn logarithm(&self, expression: &Basic, g: &Basic) -> R {
        let big_p: Argument = self.argument(&cancel(expression)?)?;
        if is_infinite(self.lower) || is_infinite(self.upper) {
            let (top, bottom) = as_numer_denom(g)?;
            let top: Poly = polynomial_in(&top, self.x)?.ok_or_else(undecided)?;
            let bottom: Poly = polynomial_in(&bottom, self.x)?.ok_or_else(undecided)?;
            if bottom.degree(0)? < top.degree(0)? + 2 {
                return Err(undecided());
            }
        }
        let parts: Fractions = self.fractions(g)?;
        if (big_p.real.len() + big_p.pairs.len()) * (parts.poles.len() + parts.pairs.len()) > MAX_PAIRS {
            return Err(undecided());
        }
        let mut total: Basic = Basic::zero();
        if parts.primitive != Basic::zero() {
            total = (ex(&total) + self.by_parts(&parts.primitive, &big_p)).get()?;
        }
        for pole in &parts.poles {
            let inside: bool = self.in_range(&pole.point)?;
            if inside && !vanishing(ex(subs(&big_p.expression, self.x, &pole.point)) - 1)? {
                // (the integral diverges, but for an argument which is 1 at the pole)
                return Err(undecided());
            }
            total = (ex(&total) + ex(&pole.weight) * self.over_pole(pole, &big_p, inside)).get()?;
        }
        for pair in &parts.pairs {
            total = (ex(&total) + self.over_pair(pair, &big_p)).get()?;
        }
        let i_pi: E = ex(Basic::imaginary_unit()) * Basic::pi();
        (ex(&total) + i_pi * self.where_negative(&big_p, &parts)).get()
    }

    /// The integral of `log(Abs(P))*S'` for a rational `S`.
    fn by_parts(&self, primitive: &Basic, big_p: &Argument) -> R {
        let (_, denominator) = as_numer_denom(&cancel(primitive)?)?;
        if denominator.has(self.x) {
            // (a higher pole in the range: the integral diverges, or is
            // regular there in a way the terms do not show)
            for (factor, _) in factor_list(&denominator, std::slice::from_ref(self.x))?.1 {
                if !factor.has(self.x) {
                    continue;
                }
                for point in self.zeros(&factor)?.0 {
                    if self.in_range(&point)? {
                        return Err(undecided());
                    }
                }
            }
        }
        let slope: Basic = diff(&big_p.expression, self.x)?;
        let rest: Fractions = self.fractions(&cancel(&(ex(primitive) * &slope / &big_p.expression).get()?)?)?;
        let mut total: Basic = Basic::zero();
        for (y, side) in self.sides() {
            let at: Basic = self.rational_function_at(primitive, y)?;
            let none: bool = is_zero(&at)?;
            if is_infinite(y) {
                // (S*log(P) tends to 0 with S, which is all of a convergent integral)
                if !none {
                    return Err(undecided());
                }
            } else if !none {
                total = (ex(&total) + ex(side) * &at * self.log_abs_at(big_p, y)).get()?;
            }
            total = (ex(&total) - ex(side) * self.rational_at(&rest, y, true)).get()?;
        }
        Ok(total)
    }

    /// The integral of the rational function `parts` over the part of the
    /// range on which the argument of the logarithm is negative.
    fn where_negative(&self, big_p: &Argument, parts: &Fractions) -> R {
        let mut inside: Vec<(Number, &Basic)> = Vec::new();
        for zero in &big_p.real {
            if self.order(&zero.point, self.lower)? > 0 && self.order(&zero.point, self.upper)? < 0 {
                inside.push((self.number(&zero.point)?, &zero.point));
            }
        }
        inside.sort_by(|a, b| a.0.cmp(&b.0));
        let mut nodes: Vec<&Basic> = vec![self.lower];
        nodes.extend(inside.into_iter().map(|(_, point)| point));
        nodes.push(self.upper);
        let mut total: Basic = Basic::zero();
        for piece in nodes.windows(2) {
            let mut sign: i32 = self.sign(&big_p.lead)?;
            for zero in &big_p.real {
                // (the zeros from the end of this piece on are above it)
                let odd: bool = zero
                    .weight
                    .as_rational()
                    .is_some_and(|w| w.is_int() && crate::numbers::bit(&crate::numbers::numer(w), 0));
                if odd && self.order(&zero.point, piece[1])? >= 0 {
                    sign = -sign;
                }
            }
            if sign < 0 {
                total = (ex(&total) + self.rational_at(parts, piece[1], false)
                    - self.rational_at(parts, piece[0], false))
                .get()?;
            }
        }
        Ok(total)
    }
}

/// `f` as a sum of rational functions of `x`, each with the argument of the
/// logarithm it is multiplied by (`None` for the rational term); `None` for
/// another shape (`_logarithm_terms`).
fn logarithm_terms(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Option<Basic>, Basic)>>> {
    let product: bool = f.is_mul()
        && f.args()
            .iter()
            .any(|part| part.is_add() && has_fn(part, &[Function::Log]));
    let expanded: Basic = if product { expand(f)? } else { f.clone() };
    let mut found: Vec<(Option<Basic>, Basic)> = Vec::new();
    for term in add_args(&expanded) {
        let mut argument: Option<Basic> = None;
        let mut rest: Basic = Basic::one();
        for factor in mul_args(&term) {
            if is_fn(&factor, Function::Log) && factor.has(x) && argument.is_none() {
                let inner: &Basic = &factor.args()[0];
                if !is_rational_function(inner, x) {
                    return Ok(None);
                }
                argument = Some(inner.clone());
            } else {
                rest = (ex(&rest) * &factor).get()?;
            }
        }
        if !is_rational_function(&rest, x)
            || rest
                .preorder()
                .iter()
                .any(|node| is_fn(node, Function::Log) && node.has(x))
        {
            return Ok(None);
        }
        match found.iter().position(|(other, _)| *other == argument) {
            Some(i) => found[i].1 = (ex(&found[i].1) + &rest).get()?,
            None => found.push((argument, rest)),
        }
    }
    Ok(Some(found))
}

/// `Integral(f, (x, lower, upper))` for a sum `f` of logarithms of rational
/// functions times rational functions, `lower < upper`, in real logarithms,
/// arctangents and dilogarithms; `None` for another shape, a factor of a
/// degree above two which is not a product over the field of the
/// coefficients, or a term which diverges. The signs on which the form
/// depends are known from the assumptions of the symbols, or read at the
/// `sample` of the parameters: the value is then that of the cell of the
/// sample (`logarithm_over_poles`).
pub fn logarithm_over_poles(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, sample: Sample) -> OptR {
    if !has_fn(f, &[Function::Log])
        || f.preorder()
            .iter()
            .any(|node| node.is_pow() && is_fn(&node.args()[0], Function::Log))
    {
        return Ok(None);
    }
    let Some(terms) = logarithm_terms(f, x)? else {
        return Ok(None);
    };
    let integral: RangeValues = RangeValues {
        x,
        lower,
        upper,
        sample,
    };
    let compute = || -> PolyResult<Basic> {
        let mut total: Basic = Basic::zero();
        for (argument, g) in &terms {
            // (the factors without x may have logarithms of their own)
            let (constant, factor) = as_independent(g, x, false)?;
            let rational: Basic = cancel(&factor)?;
            if rational == Basic::zero() {
                continue;
            }
            let value: Basic = match argument {
                None => {
                    let parts: Fractions = integral.fractions(&rational)?;
                    for pole in &parts.poles {
                        if integral.in_range(&pole.point)? {
                            return Err(undecided());
                        }
                    }
                    (ex(integral.rational_at(&parts, upper, false)) - integral.rational_at(&parts, lower, false))
                        .get()?
                }
                Some(argument) => integral.logarithm(argument, &rational)?,
            };
            total = (ex(&total) + ex(&constant) * &value).get()?;
        }
        Ok(total)
    };
    Ok(soft(compute())?.filter(|total| !has_infinities(total)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn the_logarithm_over_a_pair_of_poles() {
        // Integral(log(x)/(x**2 + s**2), (x, 0, oo)) = pi*log(s)/(2*s)
        let x: Basic = Symbol::new("x", &[]).0;
        let s: Basic = Symbol::new("s", &[(Predicate::positive, true)]).0;
        let f: Basic = (ex(log(&x)) / (ex(&x).pow(2) + ex(&s).pow(2))).get().unwrap();
        let value: Basic = logarithm_over_poles(&f, &x, &Basic::zero(), &Basic::oo(), None)
            .unwrap()
            .unwrap();
        assert_eq!(value.to_string(), "pi*log(s)/(2*s)");
    }
}
