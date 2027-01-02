//! Port of `sympy_extras/integrals/principalvalues.py`: Cauchy principal
//! values of definite integrals, poles on the range of integration and the
//! symmetric limit at infinity.
//!
//! The principal value of an integral whose integrand has poles `c_1 < ... <
//! c_n` inside the range `(a, b)` is the limit of the integral with symmetric
//! holes `(c_i - eps, c_i + eps)` around them, and over the real line the two
//! ends tend to infinity together; where the integral converges it is its
//! value. The limit exists at the poles whose principal part has odd orders
//! only, and not at a pole with a nonzero coefficient of an even order. Six
//! exact methods, each a theorem with the conditions checked:
//!
//! 1. **Rational functions over a segment** `(a, b)`, the ends any (complex
//!    or symbolic) numbers, the path the straight segment
//!    ([`rational_principal_value`]). With the partial fractions `S(x) + sum
//!    c_{r,j}/(x - r)**j` a pole off the closed segment contributes
//!    `c_{r,1}*log((b - r)/(a - r))` and the powers, the principal logarithm
//!    being continuous along the path; a pole inside contributes
//!    `c_{r,1}*log((b - r)/(r - a))` and its terms of odd order, a nonzero term
//!    of even order makes the principal value diverge. A pole at an end makes
//!    the integral diverge and is refused.
//! 2. **Rational functions over the real line** with `deg Q >= deg P + 1`:
//!    the real segment indented above the real poles and closed by a half
//!    circle in the upper half plane gives `2*pi*I` times the residues above
//!    the line, plus `pi*I` times those on it, less `pi*I*lim x*R(x)`. Over a
//!    half line, `deg Q >= deg P + 2`, the formula of the segment as `b ->
//!    oo`: the logarithms `c_{r,1}*log(b)` sum to zero.
//! 3. **Sums of exponentials times rational functions over the real line**,
//!    `f = sum_k R_k(x) exp(I*k*x)` with real frequencies `k`
//!    ([`fourier_principal_value`]): each term by the indented contour of
//!    Jordan's lemma, in the upper half plane for `k > 0` and the lower one
//!    for `k < 0`. A term alone need not have a principal value: each contour
//!    gives Hadamard's finite part, and the principal value of `f` is their
//!    sum exactly when the Laurent coefficients of the even orders sum to
//!    zero at every real pole, which is checked. Over `(0, oo)` an even
//!    integrand gives half of the integral over the line. Parameters not known
//!    to be real give cases (gaps round, task IC): all real, by this method,
//!    and the poles off the real line, where the principal value is the
//!    integral itself
//!    ([`crate::integrals::residues::crossing_oscillatory_integral`]).
//! 4. **An antiderivative over the real line**
//!    ([`symmetric_principal_value`]): `lim (F(R) - F(-R))` less the jumps at
//!    the singular points, each limit taken as one limit; over a finite range
//!    this is [`crate::integrals::antiderivative::principal_value_integral`].
//! 5. **The poles subtracted** ([`subtracted_principal_value`]): with `r_p =
//!    lim (x - p) f` at each pole inside the range and the kernel `K(u) = 1/u`
//!    (a finite range) or `1/(u (1 + u**2))` (an infinite end), `f - sum r_p
//!    K(x - p)` has removable singularities there and is integrated as an
//!    ordinary integral, and the principal values of the kernels are
//!    elementary.
//! 6. **Powers of `x` times rational functions over `(0, oo)`** with simple
//!    poles on the positive axis ([`keyhole_principal_value`], gaps round, task
//!    IC): the keyhole contour indented at those poles, `x**s/(1 - x)` is
//!    `pi*cot(pi*s)` for `-1 < re(s) < 0`.
//!
//! The positions of the poles (on the path or not, in which half plane) are
//! decided exactly, for numbers, or by `ask` under the assumptions; a
//! position decided only at a sample of the parameters is not accepted, and
//! nothing is returned. The references are in the Python module.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::PolyResult;
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::residues::{
    absorb_zero, add, and_, args_of, ask, branch_log, budget, cancel, crossing_oscillatory_integral, diff, divide,
    element, eq, expand, expand_complex, fresh, gt, has_function, has_head, i_unit, int, integer_of, inverse, is_bad,
    is_false, is_number, is_true, light, lt, mul, ne, neg, neg_oo, numerically, oo, or_, part, pi, poles, pow,
    power_and_logs, principal_part, rational_function, reals, replace, replace1, residue, sub, symbol_name, tidy,
    true_, with_facts, within, Fraction, Pole,
};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type OptCV = PolyResult<Option<ConditionalValue>>;

/// The oscillatory functions whose frequencies are read.
const OSCILLATORY: [Function; 3] = [Function::Exp, Function::Sin, Function::Cos];

/// Where a pole lies with respect to the path: off its closure, inside it,
/// or at an end (`_OFF`, `_INSIDE`, `_END`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Off,
    Inside,
    End,
}

/// The most parameters of frequencies split into the cases of their signs
/// (`_MAX_CASES`).
const MAX_CASES: usize = 2;

fn quotient(p: &Basic, q: &Basic) -> R {
    mul(&[p.clone(), inverse(q)?])
}

/// Whether `e` contains an infinity, `zoo` or `nan`.
fn is_singular(e: &Basic) -> bool {
    has_head(e, &|h| {
        matches!(
            h,
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    })
}

/// Whether a limit was not found, or is not finite.
fn no_limit(e: &Basic) -> bool {
    is_singular(e) || has_head(e, &|h| matches!(h, Head::Limit))
}

fn limit(e: &Basic, z: &Basic, z0: &Basic, direction: &str) -> OptR {
    within(budget(), || crate::core::limits::limit(e, z, z0, direction))
}

/// Whether `e` is a finite end (a symbol is one: it stands for a number)
/// (`_finite`).
fn finite(e: &Basic) -> bool {
    is(e, Predicate::finite) == Some(true) || !is_singular(e)
}

/// Whether `c` is zero: `true` when proved, `false` when proved not, `None`
/// when undecided (`_is_zero`).
fn is_zero(c: &Basic) -> PolyResult<Option<bool>> {
    let zero: Basic = Basic::zero();
    if *c == zero {
        return Ok(Some(true));
    }
    if within(budget(), || cancel(&expand(c)?))? == Some(zero) {
        return Ok(Some(true));
    }
    if is(c, Predicate::zero) == Some(false) {
        return Ok(Some(false));
    }
    if is_number(c) {
        if crate::numeric::proved_zero(c) {
            return Ok(Some(true));
        }
        // a number whose reliable value (hidden zeros proved) is clearly not
        // zero
        if let Some((a, b)) = crate::numeric::reliable_complex(c, 30, &[]) {
            if a.hypot(b) > 1e-20 {
                return Ok(Some(false));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Positions of the poles

/// The real (or imaginary) part of `e` for the values of its parameters
/// which the assumptions allow, each replaced by a dummy with the sign the
/// assumptions give it (positive, negative or real), so that `log(I*b)` is
/// `log(b) + I*pi/2` for `b > 0`; `None` when a parameter is not known real
/// or the part keeps `re`, `im` or `I` (the residues' `part` with real
/// dummies only) (`_signed_part`).
fn signed_part(e: &Basic, real: bool, assumptions: &[Basic]) -> OptR {
    let zero: Basic = Basic::zero();
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().collect();
    symbols.sort_by_key(|s| s.to_string());
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for s in symbols {
        if !s.is_symbol() {
            return Ok(None);
        }
        let fact: Predicate =
            if is(&s, Predicate::positive) == Some(true) || ask(&gt(&s, &zero)?, assumptions)? == Some(true) {
                Predicate::positive
            } else if is(&s, Predicate::negative) == Some(true) || ask(&lt(&s, &zero)?, assumptions)? == Some(true) {
                Predicate::negative
            } else if is(&s, Predicate::extended_real) == Some(true)
                || ask(&element(&s, &reals())?, assumptions)? == Some(true)
            {
                Predicate::real
            } else {
                return Ok(None);
            };
        let d: Basic = crate::integrals::definite::fresh(&format!("{}_", symbol_name(&s)), &[(fact, true)]);
        back.insert(d.clone(), s.clone());
        rule.insert(s, d);
    }
    let replaced: Basic = replace(e, &rule)?;
    let found: Option<Basic> = within(budget(), || {
        expand_complex(&if real {
            crate::functions::elementary::complexes::re(&replaced)?
        } else {
            crate::functions::elementary::complexes::im(&replaced)?
        })
    })?;
    let Some(found) = found else {
        return Ok(None);
    };
    if has_function(&found, &[Function::Re, Function::Im]) || found.has(&i_unit()) {
        return Ok(None);
    }
    replace(&found, &back).map(Some)
}

/// Decides the positions of the poles: questions about numbers by their
/// reliable values, about parameters by `ask` under the assumptions; never
/// at a sample of the parameters (the residues' `Locator` does that, and
/// then verifies the value by a quadrature, which a principal value would
/// fail) (`_Placer`).
struct Placer {
    assumptions: Vec<Basic>,
    /// The conditions on the parameters which the assumptions do not settle,
    /// under which the poles are those found (no two of them meet, the
    /// leading coefficient of the denominator is not zero).
    conditions: Vec<Basic>,
}

impl Placer {
    fn new(assumptions: &[Basic]) -> Placer {
        Placer {
            assumptions: assumptions.to_vec(),
            conditions: Vec::new(),
        }
    }

    /// Whether `e != 0`, the statement added to the conditions when the
    /// assumptions do not settle it; `false` when `e` is zero (`require`).
    fn require(&mut self, e: &Basic) -> PolyResult<bool> {
        let zero: Basic = Basic::zero();
        if e.free_symbols().is_empty() {
            return Ok(is_zero(e)? == Some(false));
        }
        if self.decide(&ne(e, &zero)?)? == Some(true) {
            return Ok(true);
        }
        if is_zero(e)? == Some(true) {
            return Ok(false);
        }
        // a real or an imaginary part known not to vanish (b + sqrt(-c**2),
        // the distance of two poles, for b > 0 and c > 0)
        for real in [true, false] {
            if let Some(found) = signed_part(e, real, &self.assumptions)? {
                if found != zero && self.decide(&ne(&found, &zero)?)? == Some(true) {
                    return Ok(true);
                }
            }
        }
        // a number times a product of powers of parameters is zero where one
        // of them is: Ne(b, 0) for 2*b, Ne(b, 0) & Ne(c, 0) for b*c**2
        let (_, rest) = crate::core::expr::as_coeff_mul(e);
        let mut statements: Vec<Basic> = Vec::new();
        for factor in args_of(&rest, false) {
            let positive_power: bool = factor.is_pow() && integer_of(&factor.args()[1]).is_some_and(|k| k > 0);
            let base: &Basic = if positive_power { &factor.args()[0] } else { &factor };
            let statement: Basic = ne(base, &zero)?;
            if !statements.contains(&statement) {
                statements.push(statement);
            }
        }
        for statement in statements {
            if self.decide(&statement)? != Some(true) && !self.conditions.contains(&statement) {
                self.conditions.push(statement);
            }
        }
        Ok(true)
    }

    fn decide(&self, query: &Basic) -> PolyResult<Option<bool>> {
        if is_true(query) {
            return Ok(Some(true));
        }
        if is_false(query) {
            return Ok(Some(false));
        }
        if query.free_symbols().is_empty() {
            if let Some(verdict) = numerically(query)? {
                return Ok(Some(verdict));
            }
        }
        Ok(within(budget(), || ask(query, &self.assumptions))?.flatten())
    }

    /// The sign of the imaginary part of `point`: `1`, `-1`, `0` (real) or
    /// `None`; `numeric` for a `CRootOf` (or an expression of one), whose
    /// value places it (`imaginary_sign`).
    fn imaginary_sign(&self, point: &Basic, numeric: bool) -> PolyResult<Option<i32>> {
        let zero: Basic = Basic::zero();
        let parametric: bool = !point.free_symbols().is_empty();
        if is(point, Predicate::extended_real) == Some(true) {
            return Ok(Some(0));
        }
        if numeric && !parametric {
            let Some(value) = crate::core::evalf::numeric_value(point, 100) else {
                return Ok(None);
            };
            let (_, imaginary) = crate::core::evalf::parts(&value);
            if imaginary.repr().significand().is_zero() {
                // (a real root is known real to the core: not one which rounds
                // to the real line)
                return Ok(None);
            }
            return Ok(Some(if imaginary > crate::core::evalf::Real::ZERO {
                1
            } else {
                -1
            }));
        }
        let on_the_line: Basic = element(point, &reals())?;
        if parametric && self.decide(&on_the_line)? == Some(true) {
            return Ok(Some(0));
        }
        let found: Option<Basic> = if parametric {
            signed_part(point, false, &self.assumptions)?
        } else {
            None
        };
        let imaginary: Basic = match found {
            Some(found) => found,
            None => crate::functions::elementary::complexes::im(point)?,
        };
        if imaginary == zero {
            return Ok(Some(0));
        }
        if self.decide(&gt(&imaginary, &zero)?)? == Some(true) {
            return Ok(Some(1));
        }
        if self.decide(&lt(&imaginary, &zero)?)? == Some(true) {
            return Ok(Some(-1));
        }
        if self.decide(&on_the_line)? == Some(true) {
            return Ok(Some(0));
        }
        Ok(None)
    }

    /// The sign of a real `e`: `1`, `-1`, `0` or `None` (`_sign_of`).
    fn sign_of(&self, e: &Basic) -> PolyResult<Option<i32>> {
        let zero: Basic = Basic::zero();
        if *e == zero {
            return Ok(Some(0));
        }
        if self.decide(&gt(e, &zero)?)? == Some(true) {
            return Ok(Some(1));
        }
        if self.decide(&lt(e, &zero)?)? == Some(true) {
            return Ok(Some(-1));
        }
        if self.decide(&eq(e, &zero)?)? == Some(true) {
            return Ok(Some(0));
        }
        Ok(None)
    }

    /// Whether `e` is real: `None` when undecided (`_is_real`).
    fn is_real(&self, e: &Basic, numeric: bool) -> PolyResult<Option<bool>> {
        Ok(self.imaginary_sign(e, numeric)?.map(|sign| sign == 0))
    }
}

/// The poles of `fraction`, the generic ones when they depend on the
/// parameters: the values at which two of them meet (their multiplicity
/// changes, and with it the value: the principal value of `1/(x**2 - b**2)`
/// over the real line is 0 for real `b != 0` and does not exist at `b = 0`)
/// or the leading coefficient of the denominator vanishes are excluded by
/// conditions on `locator` (`_found_poles`).
fn found_poles(fraction: &Fraction, locator: &mut Placer) -> PolyResult<Option<Vec<Pole>>> {
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let lead: &Basic = &fraction.denominator.coefficients[0];
    if !lead.free_symbols().is_empty() && !locator.require(lead)? {
        return Ok(None);
    }
    for (i, p) in found.iter().enumerate() {
        for q in &found[i + 1..] {
            if p.point.free_symbols().is_empty() && q.point.free_symbols().is_empty() {
                continue;
            }
            let Some(distance) = within(budget(), || cancel(&sub(&p.point, &q.point)?))? else {
                return Ok(None);
            };
            if !locator.require(&distance)? {
                return Ok(None);
            }
        }
    }
    Ok(Some(found))
}

/// Where the pole lies with respect to the straight segment from `lower` to
/// `upper`; `None` when undecided. The pole is on the line of the segment
/// when `t = (r - lower)/(upper - lower)` is real, and on the segment when
/// moreover `0 <= t <= 1` (`_place_on_segment`).
fn place_on_segment(pole: &Pole, lower: &Basic, upper: &Basic, locator: &Placer) -> PolyResult<Option<Place>> {
    let mut t: Basic = quotient(&sub(&pole.point, lower)?, &sub(upper, lower)?)?;
    if !t.free_symbols().is_empty() {
        if let Some(cancelled) = within(budget(), || cancel(&t))? {
            t = cancelled;
        }
    }
    let numeric: bool = pole.numeric && lower.free_symbols().is_empty() && upper.free_symbols().is_empty();
    match locator.is_real(&t, numeric)? {
        None => return Ok(None),
        Some(false) => return Ok(Some(Place::Off)),
        Some(true) => {}
    }
    let below: Option<i32> = locator.sign_of(&t)?;
    let above: Option<i32> = locator.sign_of(&sub(&t, &Basic::one())?)?;
    let (Some(below), Some(above)) = (below, above) else {
        return Ok(None);
    };
    Ok(Some(if below == 0 || above == 0 {
        Place::End
    } else if below < 0 || above > 0 {
        Place::Off
    } else {
        Place::Inside
    }))
}

/// Where the pole lies with respect to the ray `(lower, oo)` of the real
/// line (`lower` real) (`_place_on_ray`).
fn place_on_ray(pole: &Pole, lower: &Basic, locator: &Placer) -> PolyResult<Option<Place>> {
    match locator.is_real(&pole.point, pole.numeric)? {
        None => return Ok(None),
        Some(false) => return Ok(Some(Place::Off)),
        Some(true) => {}
    }
    Ok(locator.sign_of(&sub(&pole.point, lower)?)?.map(|sign| match sign {
        0 => Place::End,
        1 => Place::Inside,
        _ => Place::Off,
    }))
}

// ---------------------------------------------------------------------------
// 1. and 2.: rational functions

/// `c/(1 - j) * (to_upper**(1 - j) - to_lower**(1 - j))`, the integral of
/// `c/(x - r)**j`; without `to_upper` (an infinite end) its term at the
/// lower end only (`_power_term`).
fn power_term(c: &Basic, j: usize, to_upper: Option<&Basic>, to_lower: &Basic) -> R {
    let power: Basic = int(1 - j as i64);
    let at_lower: Basic = pow(to_lower, &power)?;
    let ends: Basic = match to_upper {
        None => neg(&at_lower)?,
        Some(to_upper) => sub(&pow(to_upper, &power)?, &at_lower)?,
    };
    mul(&[c.clone(), inverse(&power)?, ends])
}

/// The terms of the principal part of `proper` at the pole, integrated:
/// `to_upper` and `to_lower` are `upper - r` and `lower - r` (`to_upper`
/// `None` for an infinite end, where the logarithms cancel between the
/// poles), `inside_lower` is `r - lower`, the argument of the logarithm at
/// the lower side of a pole inside (`_principal_terms`).
fn principal_terms(
    proper: &Fraction,
    pole: &Pole,
    place: Place,
    to_upper: Option<&Basic>,
    to_lower: &Basic,
    inside_lower: &Basic,
) -> PolyResult<Option<Vec<Basic>>> {
    use crate::functions::elementary::exponential::log;
    let inside: bool = place == Place::Inside;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in principal_part(proper, pole)?.iter().enumerate() {
        let j: usize = i + 1;
        let zero: Option<bool> = is_zero(c)?;
        if zero == Some(true) {
            continue;
        }
        if inside && j % 2 == 0 {
            // a term of even order: the two sides diverge to infinities of
            // one sign, and the principal value does not exist
            return Ok(None);
        }
        if zero.is_none() && inside && j > 1 {
            return Ok(None);
        }
        if j == 1 {
            let below: &Basic = if inside { inside_lower } else { to_lower };
            terms.push(match to_upper {
                None => neg(&mul(&[c.clone(), log(below)?])?)?,
                Some(to_upper) => mul(&[c.clone(), log(&quotient(to_upper, below)?)?])?,
            });
        } else {
            terms.push(power_term(c, j, to_upper, to_lower)?);
        }
    }
    Ok(Some(terms))
}

/// (`_polynomial_integral`)
fn polynomial_integral(coefficients: &[Basic], lower: &Basic, upper: &Basic) -> R {
    let count: usize = coefficients.len();
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().enumerate() {
        let k: Basic = int((count - i) as i64);
        terms.push(mul(&[
            c.clone(),
            inverse(&k)?,
            sub(&pow(upper, &k)?, &pow(lower, &k)?)?,
        ])?);
    }
    add(&terms)
}

/// The principal value over the straight segment (method 1)
/// (`_segment_value`).
fn segment_value(fraction: &Fraction, lower: &Basic, upper: &Basic, locator: &mut Placer) -> OptR {
    let Some(found) = found_poles(fraction, locator)? else {
        return Ok(None);
    };
    let (whole, remainder) = divide(&fraction.numerator, &fraction.denominator)?;
    let mut terms: Vec<Basic> = Vec::new();
    if !whole.is_zero() {
        terms.push(polynomial_integral(&whole.coefficients, lower, upper)?);
    }
    if !remainder.is_zero() {
        let proper: Fraction = Fraction {
            numerator: remainder,
            denominator: fraction.denominator.clone(),
            x: fraction.x.clone(),
        };
        for pole in &found {
            let Some(place) = place_on_segment(pole, lower, upper, locator)?.filter(|p| *p != Place::End) else {
                return Ok(None);
            };
            let r: &Basic = &pole.point;
            let Some(more) = principal_terms(
                &proper,
                pole,
                place,
                Some(&sub(upper, r)?),
                &sub(lower, r)?,
                &sub(r, lower)?,
            )?
            else {
                return Ok(None);
            };
            terms.extend(more);
        }
    }
    add(&terms).map(Some)
}

/// The principal value over `(lower, oo)`, `deg Q >= deg P + 2` (method 2,
/// the half line) (`_ray_value`).
fn ray_value(fraction: &Fraction, lower: &Basic, locator: &mut Placer) -> OptR {
    if fraction.excess() < 2 {
        return Ok(None);
    }
    let Some(found) = found_poles(fraction, locator)? else {
        return Ok(None);
    };
    let mut terms: Vec<Basic> = Vec::new();
    for pole in &found {
        let Some(place) = place_on_ray(pole, lower, locator)?.filter(|p| *p != Place::End) else {
            return Ok(None);
        };
        let r: &Basic = &pole.point;
        let Some(more) = principal_terms(fraction, pole, place, None, &sub(lower, r)?, &sub(r, lower)?)? else {
            return Ok(None);
        };
        terms.extend(more);
    }
    add(&terms).map(Some)
}

/// The Laurent coefficients `d_1, ..., d_m` at a real pole of a term of the
/// sum of method 3 (method 2 is its term `k = 0`) (`_RealPole`).
struct RealPole {
    point: Basic,
    coefficients: Vec<Basic>,
}

/// The coefficients `d_1, ..., d_m` of `(z - r)**(-j)` in the Laurent
/// expansion of `R(z)*exp(I*k*z)` at the pole `r` of `R`: `d_j = exp(I*k*r)
/// sum_{i >= j} c_i (I*k)**(i - j)/(i - j)!` with `c_i` the principal part of
/// `R` (`_laurent`).
fn laurent(fraction: &Fraction, pole: &Pole, k: &Basic) -> PolyResult<Vec<Basic>> {
    let c: Vec<Basic> = principal_part(fraction, pole)?;
    let phase: Basic = exponential_factor(k, &pole.point)?;
    let ik: Basic = mul(&[i_unit(), k.clone()])?;
    let mut found: Vec<Basic> = Vec::new();
    for j in 0..c.len() {
        let mut total: Basic = Basic::zero();
        for (n, ci) in c[j..].iter().enumerate() {
            let order: Basic = int(n as i64);
            let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&order)?;
            total = add(&[total, mul(&[ci.clone(), pow(&ik, &order)?, inverse(&factorial)?])?])?;
        }
        found.push(mul(&[phase.clone(), total])?);
    }
    Ok(found)
}

/// `exp(I*k*z)`, `1` for `k = 0`.
fn exponential_factor(k: &Basic, z: &Basic) -> R {
    if *k == Basic::zero() {
        return Ok(Basic::one());
    }
    crate::functions::elementary::exponential::exp(&mul(&[i_unit(), k.clone(), z.clone()])?)
}

/// Hadamard's finite part of the symmetric excision of
/// `Integral(R(x)*exp(I*k*x), (x, -oo, oo))` by the indented contour in the
/// upper half plane (`sign` 1, and 0 for `k = 0`, with the half circle at
/// infinity) or the lower one (`sign` -1); the Laurent coefficients at the
/// real poles are appended to `real_poles` (`_line_term`).
fn line_term(fraction: &Fraction, k: &Basic, sign: i32, locator: &mut Placer, real_poles: &mut Vec<RealPole>) -> OptR {
    if fraction.excess() < 1 {
        return Ok(None);
    }
    let Some(found) = found_poles(fraction, locator)? else {
        return Ok(None);
    };
    let z: Basic = fresh("z", false);
    let factor: Basic = exponential_factor(k, &z)?;
    let closed: i32 = if sign >= 0 { 1 } else { -1 };
    let mut total: Basic = Basic::zero();
    for pole in &found {
        let Some(s) = locator.imaginary_sign(&pole.point, pole.numeric)? else {
            return Ok(None);
        };
        if s != 0 && s != closed {
            continue;
        }
        let Some(value) = residue(fraction, pole, &factor, &z, None)? else {
            return Ok(None);
        };
        let mut turns: i64 = i64::from(2 * closed);
        if s == 0 {
            real_poles.push(RealPole {
                point: pole.point.clone(),
                coefficients: laurent(fraction, pole, k)?,
            });
            turns = i64::from(closed);
        }
        total = add(&[total, mul(&[int(turns), pi(), i_unit(), value])?])?;
    }
    if sign == 0 && fraction.excess() == 1 {
        // the half circle at infinity: R = c/z + O(1/z**2)
        let c: Basic = quotient(
            &fraction.numerator.coefficients[0],
            &fraction.denominator.coefficients[0],
        )?;
        total = sub(&total, &mul(&[pi(), i_unit(), c])?)?;
    }
    Ok(Some(total))
}

/// Whether the coefficients of the even orders `j >= 2` of the Laurent
/// expansions at each real pole sum to zero over the terms: the poles equal
/// as expressions are grouped (two equal poles written differently are
/// checked apart, which can only refuse) (`_even_orders_cancel`).
fn even_orders_cancel(real_poles: &[RealPole]) -> PolyResult<bool> {
    let mut groups: Vec<(Basic, Vec<&RealPole>)> = Vec::new();
    for pole in real_poles {
        let key: Basic = expand(&pole.point)?;
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, members)) => members.push(pole),
            None => groups.push((key, vec![pole])),
        }
    }
    for (_, members) in &groups {
        let order: usize = members.iter().map(|p| p.coefficients.len()).max().unwrap_or(0);
        for j in (2..=order).step_by(2) {
            let same_order: Vec<Basic> = members
                .iter()
                .filter_map(|p| p.coefficients.get(j - 1).cloned())
                .collect();
            if is_zero(&add(&same_order)?)? != Some(true) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The principal value of `Integral(R(x), (x, a, b))` for a rational function
/// `R`: over a segment between any two finite ends (the straight path,
/// complex and symbolic ends allowed), over the real line (`deg Q >= deg P +
/// 1`, the symmetric limit at infinity) and over a half line with a real end
/// (`deg Q >= deg P + 2`). `None` when a pole is at an end, a pole on the
/// range has a term of even order, a position is undecided, or the integral
/// diverges at infinity (`rational_principal_value`).
pub fn rational_principal_value(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if !f.has(x) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    let Some(fraction) = rational_function(f, x)? else {
        return Ok(None);
    };
    let mut locator: Placer = Placer::new(assumptions);
    let mut value: Option<Basic> = None;
    if *a == neg_oo() && *b == oo() {
        let mut real_poles: Vec<RealPole> = Vec::new();
        value = line_term(&fraction, &Basic::zero(), 0, &mut locator, &mut real_poles)?;
        if value.is_some() && !even_orders_cancel(&real_poles)? {
            return Ok(None);
        }
    } else if *b == oo() && finite(a) {
        if locator.is_real(a, false)? != Some(true) {
            return Ok(None);
        }
        value = ray_value(&fraction, a, &mut locator)?;
    } else if *a == neg_oo() && finite(b) {
        if locator.is_real(b, false)? != Some(true) {
            return Ok(None);
        }
        let Some(mirrored) = rational_function(&replace1(f, x, &neg(x)?)?, x)? else {
            return Ok(None);
        };
        value = ray_value(&mirrored, &neg(b)?, &mut locator)?;
    } else if finite(a) && finite(b) {
        if is_zero(&sub(b, a)?)? != Some(false) {
            return Ok(None);
        }
        value = segment_value(&fraction, a, b, &mut locator)?;
    }
    let Some(value) = value else {
        return Ok(None);
    };
    let real_path: bool = locator.is_real(a, false)? == Some(true) && locator.is_real(b, false)? == Some(true);
    finished(&value, f, x, real_path, &locator)
}

// ---------------------------------------------------------------------------
// 3.: exponentials times rational functions

/// The most terms of the exponential form of an integrand (a power of a sum
/// of sines multiplies them out) (`_MAX_TERMS`).
const MAX_TERMS: usize = 200;

/// `{k: R_k}`, the sum of `R_k(x)*exp(I*k*x)`, in the order of insertion.
type Form = Vec<(Basic, Basic)>;

/// The term `r` added to the form at the frequency `k`.
fn put(form: &mut Form, k: &Basic, r: Basic) -> PolyResult<()> {
    match form.iter_mut().find(|(key, _)| key == k) {
        Some((_, old)) => *old = add(&[old.clone(), r])?,
        None => form.push((k.clone(), r)),
    }
    Ok(())
}

/// `(k, c)` with `u == I*k*x + c`, `k` and `c` free of `x`
/// (`_linear_frequency`).
fn linear_frequency(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let slope: Basic = expand(&diff(u, x)?)?;
    if slope.has(x) {
        return Ok(None);
    }
    let offset: Basic = expand(&sub(u, &mul(&[slope.clone(), x.clone()])?)?)?;
    if offset.has(x) {
        return Ok(None);
    }
    Ok(Some((expand(&mul(&[int(-1), i_unit(), slope])?)?, offset)))
}

/// The product of the exponential forms `groups`; `None` with more than
/// [`MAX_TERMS`] terms (`_merged` with `product`).
fn product_of(groups: &[&Form]) -> PolyResult<Option<Form>> {
    let mut found: Form = vec![(Basic::zero(), Basic::one())];
    for g in groups {
        let mut step: Form = Vec::new();
        for (k1, r1) in &found {
            for (k2, r2) in g.iter() {
                let k: Basic = expand(&add(&[k1.clone(), k2.clone()])?)?;
                put(&mut step, &k, mul(&[r1.clone(), r2.clone()])?)?;
            }
        }
        if step.len() > MAX_TERMS {
            return Ok(None);
        }
        found = step;
    }
    Ok(Some(found))
}

/// `{k: R_k}` with `e == sum R_k(x)*exp(I*k*x)`, the `R_k` free of
/// exponentials, sines and cosines of `x` (rational functions when the
/// method applies), read off the tree: the sines and cosines of arguments
/// linear in `x` are written as exponentials, the sums and products and
/// nonnegative integer powers multiplied out; `None` when an exponent is not
/// linear in `x` or an exponential is under a negative power (`1/cosh(x)`)
/// (`_exponential_form`).
fn exponential_form(e: &Basic, x: &Basic) -> PolyResult<Option<Form>> {
    use crate::functions::elementary::exponential::exp;
    let zero: Basic = Basic::zero();
    if !e.has(x) || !has_function(e, &OSCILLATORY) {
        return Ok(Some(vec![(zero, e.clone())]));
    }
    if e.is_add() || e.is_mul() {
        let mut parts: Vec<Form> = Vec::new();
        for arg in e.args() {
            let Some(found) = exponential_form(arg, x)? else {
                return Ok(None);
            };
            parts.push(found);
        }
        if e.is_mul() {
            return product_of(&parts.iter().collect::<Vec<&Form>>());
        }
        let mut total: Form = Vec::new();
        for (k, r) in parts.into_iter().flatten() {
            put(&mut total, &k, r)?;
        }
        return Ok(Some(total));
    }
    if e.is_pow() {
        let Some(n) = integer_of(&e.args()[1])
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n <= MAX_TERMS)
        else {
            return Ok(None);
        };
        let Some(base) = exponential_form(&e.args()[0], x)? else {
            return Ok(None);
        };
        return product_of(&vec![&base; n]);
    }
    if e.is_function(Function::Exp) {
        let Some((k, offset)) = linear_frequency(&e.args()[0], x)? else {
            return Ok(None);
        };
        return Ok(Some(vec![(k, exp(&offset)?)]));
    }
    let sine: bool = e.is_function(Function::Sin);
    if sine || e.is_function(Function::Cos) {
        let Some((k, offset)) = linear_frequency(&mul(&[i_unit(), e.args()[0].clone()])?, x)? else {
            return Ok(None);
        };
        let (plus, minus) = (exp(&offset)?, exp(&neg(&offset)?)?);
        if k == zero {
            return Ok(Some(vec![(zero, e.clone())]));
        }
        let opposite: Basic = expand(&neg(&k)?)?;
        if sine {
            let half: Basic = inverse(&mul(&[int(2), i_unit()])?)?;
            return Ok(Some(vec![
                (k, mul(&[half.clone(), plus])?),
                (opposite, mul(&[int(-1), half, minus])?),
            ]));
        }
        return Ok(Some(vec![
            (k, mul(&[Basic::half(), plus])?),
            (opposite, mul(&[Basic::half(), minus])?),
        ]));
    }
    Ok(None)
}

/// [`exponential_form`] under the time limit (`_frequencies`).
fn frequencies(e: &Basic, x: &Basic) -> PolyResult<Option<Form>> {
    Ok(within(budget(), || exponential_form(e, x))?.flatten())
}

/// The sign of a real frequency, `None` when it is not known real or its
/// sign is undecided (`_frequency_sign`).
fn frequency_sign(k: &Basic, locator: &Placer) -> PolyResult<Option<i32>> {
    if *k == Basic::zero() {
        return Ok(Some(0));
    }
    let real: bool = if is_number(k) {
        crate::functions::elementary::complexes::im(k)? == Basic::zero()
    } else {
        ask(&element(k, &reals())?, &locator.assumptions)? == Some(true)
    };
    if !real {
        return Ok(None);
    }
    locator.sign_of(k)
}

/// Whether `e(-x) == e(x)`, proved on the exponential form (`_is_even`).
fn is_even(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let difference: Basic = sub(e, &replace1(e, x, &neg(x)?)?)?;
    let Some(groups) = frequencies(&difference, x)? else {
        return Ok(false);
    };
    for (_, r) in &groups {
        if within(budget(), || cancel(r))? != Some(Basic::zero()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The parameter `s` of a frequency `k` which is a real number times `s`,
/// else `None` (`_single_parameter`).
fn single_parameter(k: &Basic) -> Option<Basic> {
    let (coefficient, rest) = crate::core::expr::as_coeff_mul(k);
    let real: bool = coefficient != Basic::zero() && is(&coefficient, Predicate::extended_real) == Some(true);
    Some(rest).filter(|rest| real && rest.is_symbol())
}

/// `Ci(-c)` and `Chi(-c)` at a positive number `c` written `Ci(c) + I*pi` and
/// `Chi(c) + I*pi`, their values on the principal branch (DLMF 6.2.11 and
/// 6.2.16: `log(-c) = log(c) + I*pi`), so that the imaginary parts which the
/// integrators leave cancel (`-sin(1)*Ci(-1) + sin(1)*Ci(1) + I*pi*sin(1)` is
/// `0`) (`_principal_branches`).
fn principal_branches(value: &Basic) -> R {
    let function_of = |node: &Basic| -> Option<Function> {
        match node.head() {
            Head::Function(f @ (Function::Ci | Function::Chi)) => Some(*f),
            _ => None,
        }
    };
    if !has_function(value, &[Function::Ci, Function::Chi]) {
        return Ok(value.clone());
    }
    let query = |node: &Basic| -> bool {
        function_of(node).is_some()
            && is_number(&node.args()[0])
            && is(&node.args()[0], Predicate::extended_negative) == Some(true)
    };
    let rewritten = |node: &Basic| -> R {
        let Some(f) = function_of(node) else {
            return Ok(node.clone());
        };
        let argument: Basic = neg(&node.args()[0])?;
        add(&[
            crate::functions::apply_function(f, &[argument])?,
            mul(&[i_unit(), pi()])?,
        ])
    };
    crate::core::function::replace_where(value, &query, &rewritten)
}

/// The value tidied: by the residues' `tidy` (`simplify` under a budget),
/// except for a number with logarithms, which `radsimp` and `cancel` tidy
/// (`simplify` spent minutes in `logcombine` on the logarithms of the large
/// rationals of the partial fractions of a quintic over a cubic, out of
/// reach of the time limit) (`_tidied`).
fn tidied(value: &Basic, assumptions: &[Basic]) -> R {
    if !value.free_symbols().is_empty() || !has_function(value, &[Function::Log]) {
        return tidy(value, assumptions);
    }
    light(value)
}

/// The real part of `value` when the integrand `e` is real for real `x` and
/// the real values of its parameters (the principal value over a real path
/// is real then, and its imaginary parts, the half residues at the real
/// poles, cancel) (`_real_value`).
fn real_value(value: &Basic, e: &Basic, x: &Basic, assumptions: &[Basic]) -> R {
    let real: Basic = fresh(&symbol_name(x), true);
    if part(&replace1(e, x, &real)?, false, assumptions)? != Some(Basic::zero()) {
        return Ok(value.clone());
    }
    let value: Basic = principal_branches(value)?;
    Ok(signed_part(&value, true, assumptions)?.unwrap_or(value))
}

/// The value, real for a real integrand on a real path, tidied, under the
/// conditions the placer collected (`_finished`).
fn finished(value: &Basic, e: &Basic, x: &Basic, real_path: bool, locator: &Placer) -> OptCV {
    if is_bad(value) {
        return Ok(None);
    }
    let value: Basic = if real_path {
        real_value(value, e, x, &locator.assumptions)?
    } else {
        value.clone()
    };
    Ok(Some(ConditionalValue::new(
        tidied(&value, &locator.assumptions)?,
        and_(&locator.conditions),
    )))
}

/// The principal value in the cases of the sign of the real parameter `s` of
/// a frequency: `Eq(s, 0)` first, computed at the point (an isolated value),
/// then `s > 0` and `s < 0`; the cases which no method settles are left out
/// of the condition (`_sign_cases`).
fn sign_cases(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    assumptions: &[Basic],
    s: &Basic,
    depth: usize,
) -> OptCV {
    let zero: Basic = Basic::zero();
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    let at_zero: Basic = replace1(e, s, &zero)?;
    let null: Basic = eq(s, &zero)?;
    if at_zero == zero {
        branches.push((zero.clone(), null));
    } else {
        let facts: Vec<Basic> = with_facts(assumptions, std::slice::from_ref(&null));
        if let Some(found) = cauchy_principal_value(&at_zero, x, lower, upper, &facts)? {
            branches.push((found.value, and_(&[null, found.condition])));
        }
    }
    for statement in [gt(s, &zero)?, lt(s, &zero)?] {
        let facts: Vec<Basic> = with_facts(assumptions, std::slice::from_ref(&statement));
        if let Some(found) = fourier(e, x, lower, upper, &facts, depth + 1)? {
            branches.push((found.value, and_(&[statement, found.condition])));
        }
    }
    if branches.is_empty() {
        return Ok(None);
    }
    let conditions: Vec<Basic> = branches.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&branches)?,
        or_(&conditions),
    )))
}

/// (`_fourier`)
fn fourier(e: &Basic, x: &Basic, lower: &Basic, upper: &Basic, assumptions: &[Basic], depth: usize) -> OptCV {
    let half: bool = *lower == Basic::zero() && *upper == oo();
    if !half && !(*lower == neg_oo() && *upper == oo()) {
        return Ok(None);
    }
    if !e.has(x) || !has_function(e, &OSCILLATORY) {
        return Ok(None);
    }
    if half && !is_even(e, x)? {
        return Ok(None);
    }
    let Some(groups) = frequencies(e, x)? else {
        return Ok(None);
    };
    let mut locator: Placer = Placer::new(assumptions);
    let mut real_poles: Vec<RealPole> = Vec::new();
    let mut total: Basic = Basic::zero();
    for (k, r) in &groups {
        if *r == Basic::zero() {
            continue;
        }
        let Some(sign) = frequency_sign(k, &locator)? else {
            let Some(s) = single_parameter(k).filter(|_| depth < MAX_CASES) else {
                return Ok(None);
            };
            if locator.decide(&element(&s, &reals())?)? != Some(true) {
                return Ok(None);
            }
            return sign_cases(e, x, lower, upper, assumptions, &s, depth);
        };
        let Some(fraction) = rational_function(r, x)? else {
            if within(budget(), || cancel(r))? == Some(Basic::zero()) {
                continue;
            }
            return Ok(None);
        };
        let Some(term) = line_term(&fraction, k, sign, &mut locator, &mut real_poles)? else {
            return Ok(None);
        };
        total = add(&[total, term])?;
    }
    if !even_orders_cancel(&real_poles)? {
        return Ok(None);
    }
    if half {
        total = mul(&[total, Basic::half()])?;
    }
    finished(&total, e, x, true, &locator)
}

/// The principal value of `Integral(f, (x, -oo, oo))` for `f` a sum of
/// rational functions times `exp(I*k*x)`, `sin(k*x + c)`, `cos(k*x + c)` with
/// real frequencies (method 3 of the module), and over `(0, oo)` for an even
/// `f`. A frequency `c*s` with a real parameter `s` of unknown sign gives the
/// cases `Eq(s, 0)`, `s > 0`, `s < 0`; the values of the parameters at which
/// two poles meet are excluded by the condition (`fourier_principal_value`).
///
/// Parameters not known to be real give the cases of [`reality_cases`].
pub fn fourier_principal_value(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let found = fourier(f, x, a, b, assumptions, 0)?;
    if found.is_some() {
        return Ok(found);
    }
    reality_cases(f, x, a, b, assumptions)
}

/// The parameters of `e` which are not known to be real (`_unknown_reality`).
fn unknown_reality(e: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s != x).collect();
    symbols.sort_by_key(|s| s.to_string());
    let mut found: Vec<Basic> = Vec::new();
    for s in symbols {
        if !s.is_symbol()
            || is(&s, Predicate::extended_real) == Some(true)
            || ask(&element(&s, &reals())?, assumptions)? == Some(true)
        {
            continue;
        }
        found.push(s);
    }
    Ok(found)
}

/// The principal value of method 3 with parameters not known to be real (gaps
/// round, task IC): the case where they are all real, by [`fourier`] (the poles
/// on the real line as principal values), and the cases where the poles are off
/// the real line, where the principal value is the integral itself
/// ([`crossing_oscillatory_integral`]: the signs of the imaginary parts of the
/// poles and of the frequencies, whose parameters must be real). A value of the
/// parameters which no case covers (a pole real while the others are not) stays
/// out of the condition (`_reality_cases`).
fn reality_cases(e: &Basic, x: &Basic, lower: &Basic, upper: &Basic, assumptions: &[Basic]) -> OptCV {
    let unknown: Vec<Basic> = unknown_reality(e, x, assumptions)?;
    if unknown.is_empty() || unknown.len() > MAX_CASES {
        return Ok(None);
    }
    let mut facts: Vec<Basic> = Vec::new();
    for s in &unknown {
        facts.push(element(s, &reals())?);
    }
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    if let Some(real) = fourier(e, x, lower, upper, &with_facts(assumptions, &facts), 0)? {
        branches.extend(flattened(&real, &facts));
    }
    let off: Option<ConditionalValue> = within(budget(), || {
        crossing_oscillatory_integral(e, x, lower, upper, assumptions)
    })?
    .flatten();
    if let Some(off) = off {
        branches.extend(flattened(&off, &[]));
    }
    of_branches(branches)
}

/// The branches as one value: `None` without any, the value under its condition
/// for a single one, a `Piecewise` under the disjunction otherwise.
fn of_branches(mut branches: Vec<(Basic, Basic)>) -> OptCV {
    if branches.len() < 2 {
        return Ok(branches
            .pop()
            .map(|(value, condition)| ConditionalValue::new(value, condition)));
    }
    let conditions: Vec<Basic> = branches.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&branches)?,
        or_(&conditions),
    )))
}

/// The branches of the value `found` (one when it is not a `Piecewise`) under
/// `facts`, which hold in the whole case (the branches of the cases are
/// disjoint, so that their order is kept) (`_flattened`).
fn flattened(found: &ConditionalValue, facts: &[Basic]) -> Vec<(Basic, Basic)> {
    let under = |condition: &Basic| -> Basic {
        let mut all: Vec<Basic> = facts.to_vec();
        all.push(condition.clone());
        and_(&all)
    };
    if matches!(found.value.head(), Head::Piecewise) {
        return found
            .value
            .args()
            .iter()
            .map(|pair| (pair.args()[0].clone(), under(&pair.args()[1])))
            .collect();
    }
    vec![(found.value.clone(), under(&found.condition))]
}

// ---------------------------------------------------------------------------
// 6.: powers of x times rational functions over (0, oo) (gaps round, task IC)

/// The principal value of `Integral(x**alpha*R(x), (x, 0, oo))` for a rational
/// `R` with simple poles on the positive real axis and `alpha` not an integer,
/// by the keyhole contour indented at those poles.
///
/// With `z**alpha` on the branch `0 < arg z < 2*pi`, the upper edge of the cut
/// passes above a pole `p > 0` by a small half circle (clockwise around it:
/// `-pi*I` times the residue, `z**alpha = p**alpha`), the lower edge below it
/// (clockwise again, `z**alpha = p**alpha*exp(2*pi*I*alpha)`), and the two edges
/// give `1 - exp(2*pi*I*alpha)` times the principal value: it is `2*pi*I` times
/// the residues of `z**alpha*R` off the positive axis plus `pi*I*(1 +
/// exp(2*pi*I*alpha))` times `p**alpha*Res_p R` at the poles on it, over that
/// factor, under the conditions of convergence at the ends, `-1 < re(alpha) <
/// deg Q - deg P - 1` (`alpha` may be complex). The integers `n` in that range
/// where the formula divides by zero are cases `Eq(s, ...)` of their own (the
/// exponent `c*s + d` of a parameter `s`), the principal value of the rational
/// integrand `x**n*R`. `None` when a pole is not placed exactly, a pole on the
/// axis is not simple, or `alpha` is an integer (`keyhole_principal_value`).
pub fn keyhole_principal_value(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptCV {
    use crate::functions::elementary::exponential::exp;
    let (alpha, n, r) = power_and_logs(f, x)?;
    if n != 0 {
        return Ok(None);
    }
    let Some(fraction) = rational_function(&r, x)? else {
        return Ok(None);
    };
    let (fraction, alpha) = absorb_zero(&fraction, &alpha)?;
    if is(&alpha, Predicate::integer) == Some(true) || alpha == Basic::zero() {
        return Ok(None);
    }
    let mut locator: Placer = Placer::new(assumptions);
    let Some(found) = found_poles(&fraction, &mut locator)? else {
        return Ok(None);
    };
    let z: Basic = fresh("z", false);
    let branch: Basic = fresh("L", false);
    let power: Basic = exp(&mul(&[alpha.clone(), branch.clone()])?)?;
    let mut off_axis: Basic = Basic::zero();
    let mut on_axis: Basic = Basic::zero();
    let mut on: bool = false;
    for pole in &found {
        let Some(s) = locator.imaginary_sign(&pole.point, pole.numeric)? else {
            return Ok(None);
        };
        if s == 0 {
            let Some(side) = locator.sign_of(&pole.point)?.filter(|side| *side != 0) else {
                return Ok(None);
            };
            if side > 0 {
                if pole.multiplicity != 1 {
                    return Ok(None);
                }
                let Some(value) = residue(&fraction, pole, &Basic::one(), &z, None)? else {
                    return Ok(None);
                };
                on_axis = add(&[on_axis, mul(&[pow(&pole.point, &alpha)?, value])?])?;
                on = true;
                continue;
            }
        }
        let Some(value) = residue(&fraction, pole, &power, &z, Some(&branch))? else {
            return Ok(None);
        };
        off_axis = add(&[off_axis, replace1(&value, &branch, &branch_log(&pole.point, s)?)?])?;
    }
    if !on {
        // no pole on the axis: the integral itself (residues' keyhole_integral)
        return Ok(None);
    }
    let turn: Basic = exp(&mul(&[int(2), pi(), i_unit(), alpha.clone()])?)?;
    let sum: Basic = add(&[
        mul(&[int(2), pi(), i_unit(), off_axis])?,
        mul(&[pi(), i_unit(), add(&[Basic::one(), turn.clone()])?, on_axis])?,
    ])?;
    let value: Basic = quotient(&sum, &sub(&Basic::one(), &turn)?)?;
    let real_part: Basic = crate::functions::elementary::complexes::re(&alpha)?;
    let bounds: Basic = and_(&[gt(&real_part, &int(-1))?, lt(&real_part, &int(fraction.excess() - 1))?]);
    if is_false(&bounds) {
        return Ok(None);
    }
    let Some(result) = finished(&value, f, x, true, &locator)? else {
        return Ok(None);
    };
    let generic: ConditionalValue = ConditionalValue::new(result.value, and_(&[bounds, result.condition]));
    let integers: Vec<i64> = (0..fraction.excess() - 1).collect();
    if integers.is_empty() {
        return Ok(Some(generic));
    }
    integer_exponents(generic, f, x, &alpha, &integers, assumptions)
}

/// The cases `Eq(alpha, n)` of the integers `n` in the range of the exponent
/// where the value of [`keyhole_principal_value`] divides by zero (`1 -
/// exp(2*pi*I*alpha)` vanishes), each the principal value of the rational
/// integrand at that exponent ([`rational_principal_value`]), before the generic
/// value; the exponent `c*s + d` of a single parameter `s`. `None` when the
/// exponent is not of that form or a case is not found (`_integer_exponents`).
fn integer_exponents(
    generic: ConditionalValue,
    e: &Basic,
    x: &Basic,
    alpha: &Basic,
    integers: &[i64],
    assumptions: &[Basic],
) -> OptCV {
    let symbols: Vec<Basic> = alpha.free_symbols().into_iter().collect();
    let [parameter] = symbols.as_slice() else {
        return Ok(None);
    };
    if !parameter.is_symbol() {
        return Ok(None);
    }
    let slope: Basic = expand(&diff(alpha, parameter)?)?;
    let offset: Basic = expand(&sub(alpha, &mul(&[slope.clone(), parameter.clone()])?)?)?;
    if !slope.free_symbols().is_empty() || !offset.free_symbols().is_empty() || is_zero(&slope)? != Some(false) {
        return Ok(None);
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for n in integers {
        let point: Basic = quotient(&sub(&int(*n), &offset)?, &slope)?;
        if !is_singular(&replace1(&generic.value, parameter, &point)?) {
            continue;
        }
        let integrand: Basic = replace1(e, parameter, &point)?;
        let Some(found) = rational_principal_value(&integrand, x, &Basic::zero(), &oo(), assumptions)? else {
            return Ok(None);
        };
        cases.push((found.value, and_(&[eq(parameter, &point)?, found.condition])));
    }
    if cases.is_empty() {
        return Ok(Some(generic));
    }
    cases.push((generic.value, generic.condition));
    of_branches(cases)
}

// ---------------------------------------------------------------------------
// 4.: an antiderivative with the symmetric limit at infinity

/// A positive symbol (not a dummy: the limits take it as any other) with a
/// name of its own.
fn positive_symbol(name: &str) -> Basic {
    let label: String = symbol_name(&fresh(name, false));
    crate::core::symbol::Symbol::new(&label, &[(Predicate::positive, true)]).0
}

/// The principal value of `Integral(f, (x, -oo, oo))` from an antiderivative
/// `F`: `lim_{R -> oo} (F(R) - F(-R))` less the jumps `lim_{eps -> 0+} (F(c +
/// eps) - F(c - eps))` at the singularities of `f` and the discontinuities of
/// `F` (method 4 of the module); `None` when a limit is infinite or not
/// found (`symmetric_principal_value`).
pub fn symmetric_principal_value(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptCV {
    use crate::integrals::antiderivative::{cut_points, prepared};
    let (lower, upper) = (neg_oo(), oo());
    let Some(big_f) = prepared(f, x, &lower, &upper, assumptions, false, None, None)? else {
        return Ok(None);
    };
    let Some(inside) = cut_points(f, &big_f, x, &lower, &upper, assumptions)? else {
        return Ok(None);
    };
    let radius: Basic = positive_symbol("R");
    let ends: Basic = sub(&replace1(&big_f, x, &radius)?, &replace1(&big_f, x, &neg(&radius)?)?)?;
    let Some(mut total) = limit(&ends, &radius, &upper, "+")?.filter(|t| !no_limit(t) && !t.has(&radius)) else {
        return Ok(None);
    };
    let epsilon: Basic = positive_symbol("epsilon");
    for c in &inside {
        let excised: Basic = sub(
            &replace1(&big_f, x, &add(&[c.clone(), epsilon.clone()])?)?,
            &replace1(&big_f, x, &sub(c, &epsilon)?)?,
        )?;
        let jump: Option<Basic> = limit(&excised, &epsilon, &Basic::zero(), "+")?;
        let Some(jump) = jump.filter(|j| !no_limit(j) && !j.has(&epsilon)) else {
            return Ok(None);
        };
        total = sub(&total, &jump)?;
    }
    let value: Basic = tidied(&real_value(&total, f, x, assumptions)?, assumptions)?;
    Ok(Some(ConditionalValue::new(value, true_())))
}

// ---------------------------------------------------------------------------
// 5.: the poles subtracted

/// `1/u` over a finite range; `1/(u*(1 + u**2))`, the same pole and a decay
/// of `1/u**3` at infinity, over an infinite one (`_kernel`).
fn kernel(u: &Basic, finite_range: bool) -> R {
    if finite_range {
        return inverse(u);
    }
    inverse(&mul(&[u.clone(), one_plus_square(u)?])?)
}

fn one_plus_square(u: &Basic) -> R {
    add(&[Basic::one(), pow(u, &int(2))?])
}

/// The principal value of the integral of the kernel of [`kernel`] at the
/// pole `p` over `(lower, upper)`, `p` inside: `log((upper - p)/(p - lower))`
/// over a finite range, `-log|u| + log(1 + u**2)/2` (the antiderivative) at a
/// finite end otherwise, 0 over the line (the kernel is odd)
/// (`_kernel_value`).
fn kernel_value(p: &Basic, lower: &Basic, upper: &Basic) -> R {
    use crate::functions::elementary::exponential::log;
    if finite(lower) && finite(upper) {
        return log(&quotient(&sub(upper, p)?, &sub(p, lower)?)?);
    }
    let mut terms: Vec<Basic> = Vec::new();
    if finite(lower) {
        // -[log|u| - log(1 + u**2)/2] at u = lower - p < 0
        let u: Basic = sub(p, lower)?;
        terms.push(neg(&log(&u)?)?);
        terms.push(mul(&[Basic::half(), log(&one_plus_square(&u)?)?])?);
    }
    if finite(upper) {
        // [log|u| - log(1 + u**2)/2] at u = upper - p > 0
        let u: Basic = sub(upper, p)?;
        terms.push(log(&u)?);
        terms.push(mul(&[int(-1), Basic::half(), log(&one_plus_square(&u)?)?])?);
    }
    add(&terms)
}

/// The integrator of the regular part: `integrate(g, x, a, b, assumptions)`.
pub type Integrate<'a> = &'a dyn Fn(&Basic, &Basic, &Basic, &Basic, &[Basic]) -> PolyResult<Option<Basic>>;

/// The principal value of `Integral(f, (x, a, b))` (real ends) with the
/// simple poles inside the range subtracted: with `r_p` the residue `lim (x -
/// p) f` at each pole and `K` the kernel `1/u` (a finite range) or `1/(u*(1 +
/// u**2))` (an infinite end), the integral of `f - sum_p r_p K(x - p)`, an
/// ordinary one, its singularities removed, and the elementary `sum_p r_p PV
/// Integral(K(x - p))` (method 5 of the module). `integrate` computes the
/// ordinary integral, `definite_integral` by default; `None` when a singular
/// point is undecided, a limit is infinite (a pole of higher order), or the
/// ordinary integral has no value (`subtracted_principal_value`).
pub fn subtracted_principal_value(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    integrate: Option<Integrate<'_>>,
) -> OptCV {
    use crate::integrals::antiderivative::{bounded, points_in, singularities};
    if !f.has(x) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    if is(a, Predicate::extended_real) != Some(true) || is(b, Predicate::extended_real) != Some(true) {
        return Ok(None);
    }
    let facts: Vec<Basic> = bounded(assumptions, x, a, b)?;
    let Some(found) = within(budget(), || singularities(f, x, &facts, None))?.flatten() else {
        return Ok(None);
    };
    let Some(inside) = points_in(&found, a, b, assumptions)?.filter(|points| !points.is_empty()) else {
        // undecided, or no point inside: the integral itself is not a
        // principal value
        return Ok(None);
    };
    let finite_range: bool = finite(a) && finite(b);
    let mut remainder: Basic = f.clone();
    let mut correction: Basic = Basic::zero();
    for p in &inside {
        let distance: Basic = sub(x, p)?;
        let near: Basic = mul(&[distance.clone(), f.clone()])?;
        let right: Option<Basic> = limit(&near, x, p, "+")?;
        let left: Option<Basic> = limit(&near, x, p, "-")?;
        let (Some(right), Some(left)) = (right, left) else {
            return Ok(None);
        };
        if no_limit(&right) || is_zero(&sub(&right, &left)?)? != Some(true) {
            return Ok(None);
        }
        if is_zero(&right)? == Some(true) {
            continue;
        }
        remainder = sub(&remainder, &mul(&[right.clone(), kernel(&distance, finite_range)?])?)?;
        correction = add(&[correction, mul(&[right, kernel_value(p, a, b)?])?])?;
    }
    let by_default = |g: &Basic, t: &Basic, low: &Basic, high: &Basic, facts: &[Basic]| -> PolyResult<Option<Basic>> {
        use crate::integrals::definite::{definite_integral, Options};
        let options: Options = Options {
            special_values: false,
            ..Options::default()
        };
        definite_integral(g, t, low, high, facts, &options).map(Some)
    };
    let integrator: Integrate<'_> = match integrate {
        Some(given) => given,
        None => &by_default,
    };
    // one fraction, so that the integrator does not take the divergent terms
    // one by one ((sin(x) - sin(1))/(x - 1), not sin(x)/(x - 1) - sin(1)/(x -
    // 1))
    let regular: Basic = within(budget(), || {
        crate::polys::rationaltools::together(&remainder, false, true)
    })?
    .unwrap_or(remainder);
    let value: Option<Basic> = within(budget(), || integrator(&regular, x, a, b, assumptions))?.flatten();
    let unevaluated = |v: &Basic| has_head(v, &|h| matches!(h, Head::Integral | Head::NonElementaryIntegral));
    let Some(value) = value.filter(|v| !no_limit(v) && !unevaluated(v)) else {
        return Ok(None);
    };
    let total: Basic = add(&[value, correction])?;
    let total: Basic = tidied(&real_value(&total, f, x, assumptions)?, assumptions)?;
    Ok(Some(ConditionalValue::new(total, true_())))
}

// ---------------------------------------------------------------------------
// The entry point

/// Cauchy's principal value of `Integral(f, (x, a, b))`: the limit of the
/// integral with symmetric holes around the poles inside the range, and over
/// the real line the symmetric limit `lim_{R -> oo}` of the integral over
/// `(-R, R)`; the integral itself where it converges. `None` when no method
/// of the module applies, or when the principal value does not exist (a pole
/// of even order, a pole at an end, a divergence at an infinite end of a
/// half line). The ends are any two finite numbers for a rational function
/// (the straight path between them), else real ones, `-oo` and `oo` allowed
/// (`cauchy_principal_value`).
pub fn cauchy_principal_value(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if !f.has(x) {
        return Ok(None);
    }
    let (constant, rest) = crate::core::expr::as_independent(f, x, false)?;
    if constant != Basic::one() {
        let Some(found) = cauchy_principal_value(&rest, x, a, b, assumptions)? else {
            return Ok(None);
        };
        let value: Basic = tidied(&mul(&[constant, found.value])?, assumptions)?;
        return Ok(Some(ConditionalValue::new(value, found.condition)));
    }
    let rational: Option<bool> = crate::core::expr::polynomial_like(
        &rest,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Rational,
    );
    if rational == Some(true) {
        return rational_principal_value(&rest, x, a, b, assumptions);
    }
    let line: bool = *a == neg_oo() && *b == oo();
    if (line || (*a == Basic::zero() && *b == oo())) && has_function(&rest, &OSCILLATORY) {
        let found = fourier_principal_value(&rest, x, a, b, assumptions)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    let symbolic_power = |p: &Basic| p.is_pow() && p.args()[0] == *x && !p.args()[1].has(x);
    if *a == Basic::zero() && *b == oo() && rest.preorder().iter().any(symbolic_power) {
        let found = within(budget(), || keyhole_principal_value(&rest, x, assumptions))?.flatten();
        if found.is_some() {
            return Ok(found);
        }
    }
    // half of the time limit for the antiderivative, half for the subtraction
    // of the poles
    let share: Option<f64> = budget().map(|t| t / 2.0);
    let found: Option<ConditionalValue> = if line {
        within(share, || symmetric_principal_value(&rest, x, assumptions))?.flatten()
    } else if is(a, Predicate::extended_real) == Some(true) && is(b, Predicate::extended_real) == Some(true) {
        within(share, || {
            crate::integrals::antiderivative::principal_value_integral(&rest, x, a, b, assumptions, None)
        })?
        .flatten()
    } else {
        return Ok(None);
    };
    if found.is_some() {
        return Ok(found);
    }
    Ok(within(share, || subtracted_principal_value(&rest, x, a, b, assumptions, None))?.flatten())
}
