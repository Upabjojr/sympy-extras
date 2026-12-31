//! Port of `sympy_extras/integrals/realparts.py`: definite integrals of
//! integrands which are not analytic in the variable, or whose principal
//! branches change along the range: real and imaginary parts, absolute
//! values, conjugates, signs and arguments of complex functions of a real
//! variable, principal powers and logarithms of negative and complex bases,
//! inverse trigonometric functions of trigonometric ones, and the straight
//! segment between complex ends.
//!
//! *Real ranges.* On a real range the variable `x` is real: `re(x) = x`,
//! `im(x) = 0`, `conjugate(x) = x`. The range is cut at the real zeros and
//! poles of the real functions `F` whose signs decide a branch (the real
//! factors of the bases of the powers with a non-integer exponent, of the
//! arguments of the logarithms and of the arguments of `re`, `im`, `Abs`,
//! ...): those of a rational function of `sin(w)`, `cos(w)` (`w` linear)
//! exactly, as the real roots of polynomials in `s = tan(w/2)` (and `w = pi`)
//! mapped back by `w = 2*atan(s) + 2*k*pi`, the others by the native solver
//! and [`crate::integrals::antiderivative::singularities`]: on each piece
//! every such `F` is continuous and has a constant sign, read at a sample
//! point. `atanh(B)` and `acoth(B)` of a real `B` are first written as their
//! definitions in logarithms (DLMF 4.37.24, 4.37.26 with the principal
//! logarithm, which hold on the cuts too).
//!
//! *Polar forms.* On such a piece a product `B = c*prod(F_i**k_i)` (`c`
//! constant, `k_i` real) is `|c|*prod(|F_i|**k_i)*exp(I*theta)` with the
//! constant argument `theta = arg(c) + pi*sum(k_i, F_i < 0)`, and by the
//! definition of the principal branches (DLMF 4.2.3, 4.2.26)
//!
//! `B**s = |c|**s*prod(|F_i|**(k_i*s))*exp(I*s*theta')`,
//! `Log(B) = log|c| + sum(k_i*log|F_i|) + I*theta'`,
//! `theta' = theta - 2*pi*ceiling((theta - pi)/(2*pi))`,
//!
//! for every complex `s`, `theta'` being the representative of `theta` in
//! `(-pi, pi]`. The rule applies recursively: `(cos(x)**a)**(1/a)` is `cos(x)`
//! where `cos(x) > 0` and `cos(x)*exp(-2*pi*I*ceiling((a - 1)/2)/a)` where
//! `cos(x) < 0`, for a real `a`. A symbol which must be real for the rule and
//! is not known real is taken real, and the value holds under `element(a,
//! Reals)`. Where a function is not a product of that form its real and
//! imaginary parts are taken by complex expansion with the factors `|F_i|` as
//! positive symbols: `|B| = sqrt(re(B)**2 + im(B)**2)`. Each piece is
//! integrated by the methods of the package
//! ([`crate::integrals::definite::conditional_integral`], or the integrator of
//! the caller) and the values are added.
//!
//! *Inverse trigonometric functions of trigonometric ones.* `F(G(u))` is
//! continuous and linear with slope `+-1` between two consecutive points of
//! `pi/2*Z` in `u`, and its values there are `+-u + m*pi/2` with an integer
//! `m` (DLMF 4.23.(ii)): the slope is the sign of `F'*G'` at a sample point,
//! and `m` the integer nearest to `(F(G(u)) -+ u)/(pi/2)` there. For a linear
//! `u = alpha*x + beta` the range is cut at the `x` where `u` is a multiple of
//! `pi/2`. A rational function of `sin(w)` and `cos(w)` which is `+-tan`,
//! `+-cot` of `w/2` or `w` (or `+-sin`, `+-cos` of `w`) is recognised through
//! `s = tan(w/2)`. Over `(a, oo)` an integrand with `f(x + T) = q*f(x)`, `T`
//! the common period of the compositions and `|q| < 1`, is the sum of the
//! geometric series of its periods.
//!
//! *Constant bases.* `c**g(x)` with a constant `c` which is not positive is
//! `exp(g(x)*Log(c))`: `(-1)**x = exp(I*pi*x)`.
//!
//! *Segments.* An integral between two complex ends is taken along the
//! straight segment from `a` to `b`: `x = a + (b - a)*t` with `t` in `(0, 1)`.
//!
//! Every rewritten integrand is compared with the integrand at points of its
//! piece (when the numerical checks are on), and the value with a quadrature
//! split at the ends of the pieces: a disagreement refuses the value. `None`
//! is returned whenever a zero or a pole cannot be found exactly, a sign
//! cannot be read, a polar form does not exist (a power of a complex sum whose
//! argument is not constant) or a piece has no value.
//!
//! The Python compares the numbers as mpmath floats of 53 bits (the ambient
//! precision, to which `mpmath.mpf(z.real)` rounds the 120 bits of the
//! value): the same operations on `f64` here.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::parts;
use crate::core::expr::{as_numer_denom, is, is_expr};
use crate::core::function::{diff, rebuild_evaluated, xreplace_evaluated};
use crate::core::logic::{and_, true_};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::integrals::antiderivative::{real_candidates, singularities, symbol_name};
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::expression::{ex, E};
use crate::numbers::{denom, gcd, int as big, lcm, numer, rat_ceil, rat_from_parts, rat_is_integer, Int, Rat};
use crate::settings::settings;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type OptCV = PolyResult<Option<ConditionalValue>>;
/// A substitution of subtrees.
type Rule = HashMap<Basic, Basic>;

/// Integrates `g` in `t` over `(lower, upper)`: a value with its condition, or
/// `None` (`IntegrateCallback`).
pub type IntegrateCallback<'a> = &'a dyn Fn(&Basic, &Basic, &Basic, &Basic) -> OptCV;

/// The functions which map real arguments to real values (where they are
/// defined) (`_REAL_FUNCTIONS`).
const REAL_FUNCTIONS: [Function; 23] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
    Function::Atan,
    Function::Acot,
    Function::Asinh,
    Function::Exp,
    Function::Floor,
    Function::Ceiling,
    Function::Frac,
    Function::Heaviside,
    Function::Sign,
    Function::Conjugate,
    Function::Atan2,
];
/// The functions whose values are real for every argument (`_ALWAYS_REAL`).
const ALWAYS_REAL: [Function; 4] = [Function::Abs, Function::Re, Function::Im, Function::Arg];
/// The functions which are not analytic: rewritten from the real and imaginary
/// parts of their arguments (`_PARTS`).
const PARTS: [Function; 6] = [
    Function::Re,
    Function::Im,
    Function::Conjugate,
    Function::Abs,
    Function::Sign,
    Function::Arg,
];
/// The outer functions of the compositions (`_INVERSES`).
const INVERSES: [Function; 4] = [Function::Asin, Function::Acos, Function::Atan, Function::Acot];
/// The functions which a real form may not keep.
const NOT_REAL_FORMS: [Function; 4] = [Function::Re, Function::Im, Function::Conjugate, Function::Arg];
/// The trigonometric functions of a tangent of the half angle.
const TRIGONOMETRIC: [Function; 4] = [Function::Sin, Function::Cos, Function::Tan, Function::Cot];
/// The six trigonometric functions.
const ALL_TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];
/// The most pieces a range is cut into (`_MOST_PIECES`).
const MOST_PIECES: usize = 64;
/// The sample points of a check of a rewritten integrand on a piece
/// (`_CHECKS`).
const CHECKS: [(i64, i64); 2] = [(1, 3), (5, 7)];

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// What stops a step of the rewriting.
enum Halt {
    /// The step has no exact form: the method gives up (`_Refused`).
    Refused,
    /// Any other error.
    Failed(PolyError),
}

impl From<PolyError> for Halt {
    fn from(e: PolyError) -> Halt {
        Halt::Failed(e)
    }
}

type Step<T> = Result<T, Halt>;

/// `None` for a refusal.
fn unless_refused<T>(found: Step<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(value) => Ok(Some(value)),
        Err(Halt::Refused) => Ok(None),
        Err(Halt::Failed(e)) => Err(e),
    }
}

/// `None` for a `ValueError`, a `TypeError` or an `ArithmeticError`.
fn caught<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Arithmetic(_) | PolyError::ZeroDivision(_)) => {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// [`caught`], a `NotImplementedError` and the errors of the polynomials too.
fn caught_polynomial<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Err(PolyError::NotImplemented(_) | PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_)) => Ok(None),
        other => caught(other),
    }
}

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn one() -> Basic {
    Basic::one()
}
fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
fn unit_i() -> Basic {
    Basic::imaginary_unit()
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn exp(a: &Basic) -> R {
    crate::functions::elementary::exponential::exp(a)
}
fn log(a: &Basic) -> R {
    crate::functions::elementary::exponential::log(a)
}
fn sin(a: &Basic) -> R {
    crate::functions::elementary::trigonometric::sin(a)
}
fn cos(a: &Basic) -> R {
    crate::functions::elementary::trigonometric::cos(a)
}
fn abs_(a: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(a)
}
fn sign(a: &Basic) -> R {
    crate::functions::elementary::complexes::sign(a)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn factor_terms(e: &Basic) -> R {
    crate::core::exprtools::factor_terms(e, false, false, false, true)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn is_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e)
}
fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    matches!(e.head(), Head::Function(f) if fs.contains(f))
}
fn has_fn(e: &Basic, fs: &[Function]) -> bool {
    e.preorder().iter().any(|n| is_fn(n, fs))
}
fn nodes_of(e: &Basic, fs: &[Function]) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| is_fn(n, fs)))
}
fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
fn is_minus_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}
fn is_infinity(e: &Basic) -> bool {
    is_oo(e) || is_minus_oo(e)
}
fn small(n: &Int) -> Option<i64> {
    i64::try_from(n).ok()
}
fn reals() -> Basic {
    crate::sets::sets::reals()
}
fn reliable(e: &Basic, digits: usize, values: &[(Basic, Basic)]) -> Option<(f64, f64)> {
    crate::numeric::reliable_complex(e, digits, values)
}
fn push_new(into: &mut Vec<Basic>, e: &Basic) {
    if !into.contains(e) {
        into.push(e.clone());
    }
}

/// A dummy with a name of its own (the polynomials map their symbols by name)
/// (`_fresh`).
fn fresh(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    Dummy::new(
        &format!("{}_rp{}", name, COUNTER.fetch_add(1, Ordering::Relaxed)),
        assumptions,
    )
    .0
}

/// `e` with the subtrees replaced, the rebuilt nodes evaluated (`_xr`).
fn xr(e: &Basic, rule: &Rule) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, rule)
}

/// `e` with one subtree replaced.
fn at(e: &Basic, old: &Basic, new: &Basic) -> R {
    xr(e, &HashMap::from([(old.clone(), new.clone())]))
}

fn argument(node: &Basic) -> &Basic {
    &node.args()[0]
}

// ---------------------------------------------------------------------------
// real values

/// Whether `e` is real wherever it is defined for real values of `t` (and of
/// the symbols known real): structurally, through the functions which map real
/// numbers to real numbers (`_real_valued`).
fn real_valued(e: &Basic, t: &Basic) -> bool {
    use Predicate::{extended_nonnegative, extended_positive, extended_real, integer};
    if !e.has(t) {
        return yes(e, extended_real);
    }
    if e == t || is_fn(e, &ALWAYS_REAL) {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(|term| real_valued(term, t));
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if exponent.has(t) {
            return !base.has(t) && yes(base, extended_positive) && real_valued(exponent, t);
        }
        if yes(exponent, integer) {
            return real_valued(base, t);
        }
        return yes(exponent, extended_real) && real_valued(base, t) && yes(base, extended_nonnegative);
    }
    if e.is_function(Function::Log) {
        return real_valued(argument(e), t) && yes(argument(e), extended_positive);
    }
    if is_fn(e, &REAL_FUNCTIONS) {
        return e.args().iter().filter(|a| is_expr(a)).all(|a| real_valued(a, t));
    }
    yes(e, extended_real)
}

/// The value of a real number (computed to about 35 digits, rounded to the
/// working precision of the Python, see the module), `None` when it is not a
/// real number (`_real_number`).
fn real_number(e: &Basic) -> Option<f64> {
    if !is_number(e) || e.has(&Basic::nan()) || e.has(&Basic::zoo()) {
        return None;
    }
    let (re, im) = number_parts(e)?;
    if !re.is_finite() || !im.is_finite() || im.abs() > 1e-30 * re.abs().max(1.0) {
        return None;
    }
    Some(re)
}

/// The parts of `numeric_value(e, 120)`.
fn number_parts(e: &Basic) -> Option<(f64, f64)> {
    let (re, im) = parts(&crate::core::evalf::numeric_value(e, 120)?);
    Some((re.to_f64().value(), im.to_f64().value()))
}

/// The value of an end of a range (`_end_value`).
fn end_value(e: &Basic) -> Option<f64> {
    if is_oo(e) {
        return Some(f64::INFINITY);
    }
    if is_minus_oo(e) {
        return Some(f64::NEG_INFINITY);
    }
    real_number(e)
}

/// Whether two numbers are equal, proved (`_equal`).
fn equal(p: &Basic, q: &Basic) -> PolyResult<bool> {
    let difference: Basic = (ex(p) - q).get()?;
    if yes(&difference, Predicate::zero) {
        return Ok(true);
    }
    let cancelled: Option<Basic> = caught(expand(&difference).and_then(|d| cancel(&d)))?;
    Ok(cancelled.is_some_and(|d| yes(&d, Predicate::zero)))
}

/// The real numbers of `points` strictly inside `(a, b)`, sorted and without
/// repetitions; `None` when one cannot be placed (a point too close to an end
/// or to another one to be told apart from it, and not provably equal to it)
/// (`_ordered_inside`).
fn ordered_inside(points: &[Basic], a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    const TOLERANCE: f64 = 1e-25;
    let (Some(lower), Some(upper)) = (end_value(a), end_value(b)) else {
        return Ok(None);
    };
    let mut keyed: Vec<(f64, &Basic)> = Vec::new();
    for p in points {
        if is(p, Predicate::extended_real) == Some(false) || is_infinity(p) || *p == Basic::zoo() {
            continue;
        }
        let Some((re, im)) = (if is_number(p) { number_parts(p) } else { None }) else {
            return Ok(None);
        };
        if im.abs() > TOLERANCE * re.abs().max(1.0) {
            // (a point which is not real)
            if yes(p, Predicate::extended_real) {
                return Ok(None);
            }
            continue;
        }
        let mut v: f64 = re;
        for (end, value) in [(a, lower), (b, upper)] {
            if value.is_finite() && (v - value).abs() <= TOLERANCE * value.abs().max(1.0) {
                if !equal(p, end)? {
                    return Ok(None);
                }
                v = value;
            }
        }
        if v <= lower || v >= upper {
            continue;
        }
        keyed.push((v, p));
    }
    keyed.sort_by(|u, v| u.0.total_cmp(&v.0));
    let mut result: Vec<Basic> = Vec::new();
    let mut last: Option<f64> = None;
    for (v, p) in keyed {
        if let (Some(before), Some(previous)) = (last, result.last()) {
            if (v - before).abs() <= TOLERANCE * v.abs().max(1.0) {
                if !equal(p, previous)? {
                    return Ok(None);
                }
                continue;
            }
        }
        result.push(p.clone());
        last = Some(v);
    }
    Ok(Some(result))
}

/// Points strictly inside `(left, right)` at the given fractions of a finite
/// piece, or at distances from the finite end of an infinite one (`_samples`).
fn samples(left: &Basic, right: &Basic, fractions: &[Basic]) -> PolyResult<Vec<Basic>> {
    fractions
        .iter()
        .map(|q| {
            let point: E = if is_minus_oo(left) && is_oo(right) {
                ex(2) * q - 1
            } else if is_oo(right) {
                ex(left) + 1 + ex(3) * q
            } else if is_minus_oo(left) {
                ex(right) - 1 - ex(3) * q
            } else {
                ex(left) + (ex(right) - left) * q
            };
            point.get()
        })
        .collect()
}

/// The middle of a piece, or a point of an infinite one.
fn middle(left: &Basic, right: &Basic) -> R {
    Ok(samples(left, right, &[Basic::half()])?.swap_remove(0))
}

/// The integer nearest to `x`, the even one of two (`mpmath.nint`).
fn nint(x: f64) -> f64 {
    let rounded: f64 = x.round();
    if (x - x.trunc()).abs() == 0.5 && rounded % 2.0 != 0.0 {
        x.trunc()
    } else {
        rounded
    }
}

// ---------------------------------------------------------------------------
// the compositions F(G(u))

/// The names of the inner functions of the compositions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inner {
    Sin,
    Cos,
    Tan,
    Cot,
}

/// An inverse trigonometric function of a trigonometric one of a linear
/// argument, `F(G(u))` with `u = slope*x + offset` (`_Composition`).
struct Composition {
    node: Basic,
    outer: Function,
    inner: Inner,
    argument: Basic,
    slope: Basic,
    offset: Basic,
}

impl Composition {
    /// The period of `F(G(u))` in `u` (`period`).
    fn period(&self) -> R {
        if matches!(self.outer, Function::Atan | Function::Acot) && matches!(self.inner, Inner::Tan | Inner::Cot) {
            return Ok(Basic::pi());
        }
        m2(&int(2), &Basic::pi())
    }

    /// The `x` of `(a, b)` where `u` is a multiple of `pi/2` (`breakpoints`).
    fn breakpoints(&self, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        let (Some(lower), Some(upper)) = (end_value(a), end_value(b)) else {
            return Ok(None);
        };
        if !lower.is_finite() || !upper.is_finite() {
            return Ok(None);
        }
        let (Some(alpha), Some(beta)) = (real_number(&self.slope), real_number(&self.offset)) else {
            return Ok(None);
        };
        let Some(range) = turns_range(alpha, beta, lower, upper, FRAC_PI_2) else {
            return Ok(None);
        };
        let mut points: Vec<Basic> = Vec::new();
        for k in range {
            points.push(((ex(k) * Basic::pi() / 2 - &self.offset) / &self.slope).get()?);
        }
        ordered_inside(&points, a, b)
    }

    /// `F(G(u))` as `sigma*u + m*pi/2` on the piece of `sample`, between two
    /// consecutive multiples of `pi/2` of `u` (`linear_form`).
    fn linear_form(&self, x: &Basic, sample: &Basic) -> OptR {
        let value: Option<f64> = real_number(&at(&self.node, x, sample)?);
        let u: Option<f64> = real_number(&at(&self.argument, x, sample)?);
        let (Some(value), Some(u)) = (value, u) else {
            return Ok(None);
        };
        let outer_sign: i64 = if matches!(self.outer, Function::Asin | Function::Atan) {
            1
        } else {
            -1
        };
        let inner_slope: f64 = match self.inner {
            Inner::Sin => u.cos(),
            Inner::Cos => -u.sin(),
            Inner::Tan => 1.0,
            Inner::Cot => -1.0,
        };
        if inner_slope.abs() < 1e-20 {
            return Ok(None);
        }
        let sigma: i64 = outer_sign * if inner_slope > 0.0 { 1 } else { -1 };
        let turns: f64 = (value - sigma as f64 * u) / FRAC_PI_2;
        let m: f64 = nint(turns);
        if (turns - m).abs() > 1e-20 {
            return Ok(None);
        }
        Ok(Some(
            (ex(sigma) * &self.argument + ex(m as i64) * Basic::pi() / 2).get()?,
        ))
    }
}

/// The integers from one below `(alpha*x + beta)/unit` to one above it for the
/// `x` between the ends; `None` for more than [`MOST_PIECES`].
fn turns_range(alpha: f64, beta: f64, lower: f64, upper: f64, unit: f64) -> Option<std::ops::Range<i64>> {
    let (first, second): (f64, f64) = ((alpha * lower + beta) / unit, (alpha * upper + beta) / unit);
    let (least, most): (f64, f64) = (first.min(second), first.max(second));
    if most - least > MOST_PIECES as f64 {
        return None;
    }
    Some(least.floor() as i64 - 1..most.ceil() as i64 + 2)
}

/// `(R, s, w)`: `inner` as a rational function `R` of `s = tan(w/2)` for the
/// one argument `w` of its trigonometric functions; `None` when it is not one
/// (`_weierstrass`).
fn weierstrass(inner: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let mut nodes: Vec<Basic> = nodes_of(inner, &TRIGONOMETRIC);
    nodes.retain(|node| node.has(x));
    let Some(w) = nodes.first().map(|node| argument(node).clone()) else {
        return Ok(None);
    };
    if nodes.iter().any(|node| *argument(node) != w) {
        return Ok(None);
    }
    let s: Basic = fresh("s", &[]);
    let square = || ex(&s).pow(2);
    let mut rule: Rule = HashMap::new();
    for node in &nodes {
        let value: E = match node.head() {
            Head::Function(Function::Sin) => ex(2) * &s / (ex(1) + square()),
            Head::Function(Function::Cos) => (ex(1) - square()) / (ex(1) + square()),
            Head::Function(Function::Tan) => ex(2) * &s / (ex(1) - square()),
            _ => (ex(1) - square()) / (ex(2) * &s),
        };
        rule.insert(node.clone(), value.get()?);
    }
    let replaced: Basic = xr(inner, &rule)?;
    if replaced.has(x) {
        return Ok(None);
    }
    Ok(caught(cancel(&replaced))?.map(|r| (r, s, w)))
}

/// `(G, u)` with `inner = G(u)` for a trigonometric `G`: `inner` itself, or a
/// rational function of `sin(w)` and `cos(w)` equal to `tan`, `cot` (for
/// `atan`, `acot`) or `sin`, `cos` (for `asin`, `acos`) of `w/2` or `w`, up to
/// the sign (`_recognised`).
fn recognised(outer: Function, inner: &Basic, x: &Basic) -> PolyResult<Option<(Inner, Basic)>> {
    let direct: Option<Inner> = match inner.head() {
        Head::Function(Function::Sin) => Some(Inner::Sin),
        Head::Function(Function::Cos) => Some(Inner::Cos),
        Head::Function(Function::Tan) => Some(Inner::Tan),
        Head::Function(Function::Cot) => Some(Inner::Cot),
        _ => None,
    };
    if let Some(name) = direct {
        return Ok(Some((name, argument(inner).clone())));
    }
    let Some((r, s, w)) = weierstrass(inner, x)? else {
        return Ok(None);
    };
    let square = || ex(&s).pow(2);
    let candidates: Vec<(E, Inner, E)> = if matches!(outer, Function::Atan | Function::Acot) {
        vec![
            (ex(&s), Inner::Tan, ex(&w) / 2),
            (-ex(&s), Inner::Tan, -ex(&w) / 2),
            (ex(1) / &s, Inner::Cot, ex(&w) / 2),
            (ex(-1) / &s, Inner::Cot, -ex(&w) / 2),
            (ex(2) * &s / (ex(1) - square()), Inner::Tan, ex(&w)),
            (ex(-2) * &s / (ex(1) - square()), Inner::Tan, -ex(&w)),
            ((ex(1) - square()) / (ex(2) * &s), Inner::Cot, ex(&w)),
            (-(ex(1) - square()) / (ex(2) * &s), Inner::Cot, -ex(&w)),
        ]
    } else {
        vec![
            (ex(2) * &s / (ex(1) + square()), Inner::Sin, ex(&w)),
            (ex(-2) * &s / (ex(1) + square()), Inner::Sin, -ex(&w)),
            ((ex(1) - square()) / (ex(1) + square()), Inner::Cos, ex(&w)),
            (
                -(ex(1) - square()) / (ex(1) + square()),
                Inner::Cos,
                ex(Basic::pi()) - &w,
            ),
        ]
    };
    for (candidate, name, u) in candidates {
        match caught((ex(&r) - candidate).get().and_then(|d| cancel(&d)))? {
            None => return Ok(None),
            Some(difference) if difference == zero() => return Ok(Some((name, u.get()?))),
            Some(_) => {}
        }
    }
    Ok(None)
}

/// The compositions of `f` with a linear argument; `None` when `f` has one
/// with an argument which is not linear (not handled) (`_compositions`).
fn compositions_of(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<Composition>>> {
    let mut found: Vec<Composition> = Vec::new();
    for node in f.preorder() {
        let outer: Function = match node.head() {
            Head::Function(g) if INVERSES.contains(g) && node.has(x) => *g,
            _ => continue,
        };
        let Some((inner, u)) = recognised(outer, argument(&node), x)? else {
            continue;
        };
        let slope: Basic = diff(&u, &[(x.clone(), 1)])?;
        if slope.has(x)
            || !is_number(&slope)
            || is(&slope, Predicate::zero) != Some(false)
            || real_number(&slope).is_none()
        {
            return Ok(None);
        }
        let offset: Basic = expand(&(ex(&u) - ex(&slope) * x).get()?)?;
        if offset.has(x) || !is_number(&offset) || real_number(&offset).is_none() {
            return Ok(None);
        }
        if found.iter().all(|c| c.node != node) {
            found.push(Composition {
                node,
                outer,
                inner,
                argument: u,
                slope,
                offset,
            });
        }
    }
    Ok(Some(found))
}

// ---------------------------------------------------------------------------
// triggers

/// Whether `f` has `re`, `im`, `conjugate` or `arg` of a function of `x`, or
/// `Abs` or `sign` of one which is not real for real `x` (of any for a complex
/// `x`, `real` false) (`_non_analytic`).
fn non_analytic(f: &Basic, x: &Basic, real: bool) -> PolyResult<bool> {
    let r: Basic = fresh("r", &[(Predicate::real, true)]);
    for node in f.preorder() {
        if is_fn(&node, &NOT_REAL_FORMS) && node.has(x) {
            return Ok(true);
        }
        if is_fn(&node, &[Function::Abs, Function::Sign])
            && node.has(x)
            && (!real || !real_valued(&at(argument(&node), x, &r)?, &r))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `f` (in the real `t`) has a power with a real or symbolic
/// non-integer exponent, or a logarithm, of a function which is not real, or a
/// power of a constant which is not positive to a function of `t`
/// (`_complex_powers`).
fn complex_powers(f: &Basic, t: &Basic) -> bool {
    for node in f.preorder() {
        if !node.has(t) {
            continue;
        }
        if node.is_pow() {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            if exponent.has(t) {
                if !base.has(t) && is_number(base) && !yes(base, Predicate::extended_positive) {
                    return true;
                }
                continue;
            }
            if yes(exponent, Predicate::integer) || is(exponent, Predicate::extended_real) == Some(false) {
                continue;
            }
            if !real_valued(base, t) {
                return true;
            }
        } else if node.is_function(Function::Log)
            && !real_valued(argument(&node), t)
            && !argument(&node).is_function(Function::Exp)
        {
            return true;
        }
    }
    false
}

/// Whether a real base of a power with a non-integer exponent is negative at a
/// sample point of the range (only a trigger: the signs are found exactly
/// afterwards) (`_negative_bases`).
fn negative_bases_of(f: &Basic, t: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let sevenths: Vec<Basic> = (1..7).map(|k| rational(k, 7)).collect();
    let points: Vec<Basic> = samples(a, b, &sevenths)?;
    for node in f.preorder() {
        if !node.is_pow() {
            continue;
        }
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if !base.has(t)
            || exponent.has(t)
            || yes(exponent, Predicate::integer)
            || !yes(exponent, Predicate::extended_real)
            || !real_valued(base, t)
            || base.free_symbols() != BTreeSet::from([t.clone()])
            || yes(base, Predicate::extended_nonnegative)
        {
            continue;
        }
        for point in &points {
            if real_number(&at(base, t, point)?).is_some_and(|value| value < 0.0) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn real_ends(a: &Basic, b: &Basic) -> bool {
    [a, b]
        .iter()
        .all(|end| is_infinity(end) || yes(end, Predicate::extended_real))
}

/// Whether both ends are numbers or infinities.
fn numerical_ends(a: &Basic, b: &Basic) -> bool {
    [a, b].iter().all(|end| is_number(end) || is_infinity(end))
}

/// A real dummy for `x` on `(a, b)`, positive or negative when the range is
/// (`_variable`).
fn variable(x: &Basic, a: &Basic, b: &Basic) -> Basic {
    let kind: Predicate = if !is_infinity(a) && yes(a, Predicate::extended_nonnegative) {
        Predicate::positive
    } else if !is_infinity(b) && yes(b, Predicate::extended_nonpositive) {
        Predicate::negative
    } else {
        Predicate::real
    };
    fresh(&symbol_name(x), &[(kind, true)])
}

/// Whether [`real_parts_integral`] applies to `Integral(f, (x, a, b))`:
/// numerical ends and an integrand with `re`, `im`, `conjugate`, `arg` of a
/// function of `x`, `Abs` or `sign` of a complex one, a power or logarithm of
/// a complex function, a power of a negative or complex constant to a function
/// of `x`, an inverse trigonometric function of a trigonometric one of a
/// linear argument; or complex ends. With `negative_bases`, also a power with
/// a non-integer exponent of a real base which is negative at a sample point
/// of the range (which the definite integrator mostly takes itself). A cheap
/// test for the hooks of the definite integrator (`needs_real_parts`).
pub fn needs_real_parts(f: &Basic, x: &Basic, a: &Basic, b: &Basic, negative_bases: bool) -> PolyResult<bool> {
    if !f.has(x) || a.has(x) || b.has(x) || !numerical_ends(a, b) {
        return Ok(false);
    }
    if !real_ends(a, b) {
        return Ok(yes(a, Predicate::finite) && yes(b, Predicate::finite));
    }
    if non_analytic(f, x, true)? {
        return Ok(true);
    }
    let t: Basic = variable(x, a, b);
    let g: Basic = at(f, x, &t)?;
    if complex_powers(&g, &t) {
        return Ok(true);
    }
    if compositions_of(f, x)?.is_some_and(|c| !c.is_empty()) {
        return Ok(true);
    }
    Ok(negative_bases && negative_bases_of(&g, &t, a, b)?)
}

// ---------------------------------------------------------------------------
// segments and bound variables

/// `(g, t)` with `Integral(f, (x, a, b))` along the straight segment from the
/// complex number `a` to `b` equal to `Integral(g, (t, 0, 1))`: `x = a + (b -
/// a)*t`, `g = (b - a)*f(a + (b - a)*t)`, `t` a positive dummy; `None` unless
/// both ends are finite numbers and one is not real (`segment_integrand`).
pub fn segment_integrand(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if !(is_number(a) && is_number(b))
        || !yes(a, Predicate::finite)
        || !yes(b, Predicate::finite)
        || a.has(x)
        || b.has(x)
        || real_ends(a, b)
    {
        return Ok(None);
    }
    let t: Basic = fresh("t", &[(Predicate::positive, true)]);
    let direction: Basic = add(&[b.clone(), neg(a)?])?;
    let point: Basic = add(&[a.clone(), m2(&direction, &t)?])?;
    Ok(Some((m2(&direction, &at(f, x, &point)?)?, t)))
}

/// `(g, t)` with `t` a new dummy and `g = f(t)` when an end of the range has
/// the variable `x` itself (`Integral(1/z, (z, 1, z))`, the `z` of the end
/// being free and the integrand's bound): the integral is `Integral(g, (t, a,
/// b))`; `None` when no end has `x` (`bound_variable_renamed`).
pub fn bound_variable_renamed(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if !(a.has(x) || b.has(x)) {
        return Ok(None);
    }
    let t: Basic = fresh(&symbol_name(x), &[]);
    Ok(Some((at(f, x, &t)?, t)))
}

// ---------------------------------------------------------------------------
// polar forms on a piece

/// `exp(I*angle)`, as `cos(angle) + I*sin(angle)` when both are algebraic
/// numbers in radicals (`angle` a rational multiple of `pi` whose cosine the
/// core writes out) (`_unit`).
fn unit(angle: &Basic) -> R {
    if (ex(angle) / Basic::pi()).get()?.is_rational_class() {
        let (c, s): (Basic, Basic) = (cos(angle)?, sin(angle)?);
        let both: [Function; 2] = [Function::Cos, Function::Sin];
        if !has_fn(&c, &both) && !has_fn(&s, &both) {
            return add(&[c, m2(&unit_i(), &s)?]);
        }
    }
    exp(&m2(&unit_i(), angle)?)
}

/// `constant * prod(P**r) * exp(I*phase)` with `constant` a positive constant,
/// each `P` positive on the piece, each `r` and the `phase` real constants
/// (`_Polar`).
struct Polar {
    constant: Basic,
    factors: Vec<(Basic, Basic)>,
    phase: Basic,
}

impl Polar {
    fn new(constant: Basic, factors: Vec<(Basic, Basic)>, phase: Basic) -> Polar {
        Polar {
            constant,
            factors,
            phase,
        }
    }

    fn times(&self, other: &Polar) -> PolyResult<Polar> {
        let mut factors: Vec<(Basic, Basic)> = self.factors.clone();
        factors.extend(other.factors.iter().cloned());
        Ok(Polar::new(
            m2(&self.constant, &other.constant)?,
            factors,
            add(&[self.phase.clone(), other.phase.clone()])?,
        ))
    }

    fn modulus(&self) -> R {
        let mut factors: Vec<Basic> = vec![self.constant.clone()];
        for (p, r) in &self.factors {
            factors.push(pow(p, r)?);
        }
        mul(&factors)
    }

    /// The constant and the factors to a constant power, with another phase.
    fn to_power(&self, exponent: &Basic, phase: &Basic) -> PolyResult<Polar> {
        let mut factors: Vec<(Basic, Basic)> = Vec::new();
        for (p, r) in &self.factors {
            factors.push((p.clone(), m2(r, exponent)?));
        }
        Ok(Polar::new(
            pow(&self.constant, exponent)?,
            factors,
            m2(phase, exponent)?,
        ))
    }
}

/// The rewriting of an integrand on a piece of the range where the real
/// functions `signs` has have the signs given (`_PieceForm`).
struct PieceForm {
    t: Basic,
    sample: Basic,
    signs: Vec<(Basic, i64)>,
    /// The expressions known positive on the piece (the moduli of the polar
    /// forms).
    positive: Vec<Basic>,
    /// The expressions known nonnegative (absolute values, sums of squares).
    nonnegative: Vec<Basic>,
}

fn known_real(e: &Basic) -> bool {
    yes(e, Predicate::extended_real)
}

impl PieceForm {
    fn new(t: &Basic, sample: &Basic, signs: Vec<(Basic, i64)>) -> PieceForm {
        PieceForm {
            t: t.clone(),
            sample: sample.clone(),
            signs,
            positive: Vec::new(),
            nonnegative: Vec::new(),
        }
    }

    // -- the parts of the constants and the phases ------------------------

    /// The representative of the real constant `theta` in `(-pi, pi]`
    /// (`principal`).
    fn principal(theta: &Basic) -> Step<Basic> {
        if !known_real(theta) {
            return Err(Halt::Refused);
        }
        let pi: Basic = Basic::pi();
        let symbolic: bool = !theta.free_symbols().is_empty();
        let mut q: Basic = (ex(theta) / &pi).get()?;
        if symbolic {
            q = cancel(&q)?;
        }
        if let Some(fraction) = q.as_rational() {
            let k: Int = rat_ceil(&((fraction - Rat::ONE) / Rat::from(2)));
            return Ok(((ex(&q) - ex(2) * Basic::integer(k)) * pi).get()?);
        }
        let turns: Basic = ((ex(theta) - &pi) / (ex(2) * &pi)).get()?;
        if is_number(theta) {
            let value: f64 = real_number(&turns).ok_or(Halt::Refused)?;
            if (value - nint(value)).abs() < 1e-20 {
                return Err(Halt::Refused);
            }
            return Ok((ex(theta) - ex(2) * pi * value.ceil() as i64).get()?);
        }
        let k: Basic = crate::functions::elementary::integers::ceiling(&cancel(&turns)?)?;
        Ok((ex(theta) - ex(2) * pi * k).get()?)
    }

    /// The polar form of a constant (`_constant_polar`).
    fn constant_polar(c: &Basic) -> Step<Polar> {
        if is(c, Predicate::zero) != Some(false) {
            return Err(Halt::Refused);
        }
        if yes(c, Predicate::extended_positive) {
            return Ok(Polar::new(c.clone(), Vec::new(), zero()));
        }
        if yes(c, Predicate::extended_negative) {
            return Ok(Polar::new(neg(c)?, Vec::new(), Basic::pi()));
        }
        let modulus: Basic = abs_(c)?;
        let phase: Basic = crate::functions::elementary::argument::arg(c)?;
        let open: [Function; 5] = [
            Function::Abs,
            Function::Arg,
            Function::Re,
            Function::Im,
            Function::Atan2,
        ];
        if has_fn(&modulus, &open[..4])
            || has_fn(&phase, &open)
            || !known_real(&phase)
            || !yes(&modulus, Predicate::extended_positive)
        {
            return Err(Halt::Refused);
        }
        Ok(Polar::new(modulus, Vec::new(), phase))
    }

    // -- polar forms -------------------------------------------------------

    /// The sign of the real function `e` on the piece: from the table of the
    /// signs read at the sample, or known to the core (`sign_of`).
    fn sign_of(&self, e: &Basic) -> PolyResult<Option<i64>> {
        let listed = |f: &Basic| self.signs.iter().find(|(g, _)| g == f).map(|(_, s)| *s);
        if let Some(s) = listed(e) {
            return Ok(Some(s));
        }
        if let Some(s) = listed(&neg(e)?) {
            return Ok(Some(-s));
        }
        if self.positive.contains(e) || yes(e, Predicate::extended_positive) {
            return Ok(Some(1));
        }
        if yes(e, Predicate::extended_negative) {
            return Ok(Some(-1));
        }
        Ok(None)
    }

    /// The polar form of `e` on the piece, `None` when it has none (`polar`).
    fn polar(&self, e: &Basic) -> PolyResult<Option<Polar>> {
        let t: &Basic = &self.t;
        if e.is_function(Function::Exp) {
            let Some((real, imaginary)) = self.cartesian(argument(e))?.filter(|p| !p.1.has(t)) else {
                return Ok(None);
            };
            if !known_real(&imaginary) {
                return Ok(None);
            }
            if real.has(t) {
                return Ok(Some(Polar::new(one(), vec![(exp(&real)?, one())], imaginary)));
            }
            return Ok(Some(Polar::new(exp(&real)?, Vec::new(), imaginary)));
        }
        if e.has(t) {
            if self.nonnegative.contains(e) || e.is_function(Function::Abs) {
                return Ok(Some(Polar::new(one(), vec![(e.clone(), one())], zero())));
            }
            if real_valued(e, t) {
                match self.sign_of(e)? {
                    Some(1) => return Ok(Some(Polar::new(one(), vec![(e.clone(), one())], zero()))),
                    Some(-1) => return Ok(Some(Polar::new(one(), vec![(neg(e)?, one())], Basic::pi()))),
                    _ => {}
                }
            }
        }
        if e.is_mul() {
            let mut result = Polar::new(one(), Vec::new(), zero());
            for factor in e.args() {
                let Some(part) = self.polar(factor)? else {
                    return Ok(None);
                };
                result = result.times(&part)?;
            }
            return Ok(Some(result));
        }
        if !e.has(t) {
            return unless_refused(PieceForm::constant_polar(e));
        }
        if e.is_pow() && !e.args()[1].has(t) {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            let Some(inner) = self.polar(base)? else {
                return Ok(None);
            };
            if yes(exponent, Predicate::integer) {
                return Ok(Some(inner.to_power(exponent, &inner.phase)?));
            }
            if !known_real(exponent) {
                return Ok(None);
            }
            let Some(theta) = unless_refused(PieceForm::principal(&inner.phase))? else {
                return Ok(None);
            };
            return Ok(Some(inner.to_power(exponent, &theta)?));
        }
        if e.is_add() {
            let factored: Basic = factor_terms(e)?;
            if factored.is_mul() {
                return self.polar(&factored);
            }
        }
        Ok(None)
    }

    /// The real and imaginary parts of `e` on the piece, by complex expansion
    /// with the positive factors as positive symbols (`cartesian`).
    fn cartesian(&self, e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
        let mut rule: Rule = HashMap::new();
        let mut back: Rule = HashMap::new();
        let mut known: Vec<(usize, bool, &Basic)> = Vec::new();
        for p in &self.positive {
            known.push((p.to_string().chars().count(), true, p));
        }
        for p in self.nonnegative.iter().filter(|p| !self.positive.contains(p)) {
            known.push((p.to_string().chars().count(), false, p));
        }
        // (the longest first, in the order they were found)
        known.sort_by_key(|u| std::cmp::Reverse(u.0));
        for (_, positive, p) in known {
            if p.has(&self.t) && e.has(p) {
                let kind: Predicate = if positive {
                    Predicate::positive
                } else {
                    Predicate::nonnegative
                };
                let q: Basic = fresh("q", &[(kind, true)]);
                rule.insert(p.clone(), q.clone());
                back.insert(q, p.clone());
            }
        }
        for (p, s) in &self.signs {
            let plain: bool = *p == self.t && known_real(&self.t) && is(&self.t, Predicate::zero) == Some(false);
            if !rule.contains_key(p) && e.has(p) && !plain {
                let q: Basic = fresh("q", &[(Predicate::positive, true)]);
                if *s > 0 {
                    rule.insert(p.clone(), q.clone());
                    back.insert(q, p.clone());
                } else {
                    rule.insert(p.clone(), neg(&q)?);
                    back.insert(q, neg(p)?);
                }
            }
        }
        let atomized: Basic = xr(e, &rule)?;
        let Some((real, imaginary)) = crate::functions::elementary::complexes::as_real_imag(&atomized, true, None)?
        else {
            return Ok(None);
        };
        for part in [&real, &imaginary] {
            for node in nodes_of(part, &NOT_REAL_FORMS) {
                if node.free_symbols().iter().any(|s| *s == self.t || back.contains_key(s)) {
                    return Ok(None);
                }
            }
        }
        Ok(Some((xr(&real, &back)?, xr(&imaginary, &back)?)))
    }

    // -- the rewriting -----------------------------------------------------

    /// `P**e` for a `P` positive on the piece; a monomial `c*tan(w/2)**k` in
    /// the half angle (`sin(w)/(1 - cos(w))` is `1/tan(w/2)`) as
    /// `|c|**e*|sin(w/2)|**(k*e)*|cos(w/2)|**(-k*e)`, the signs of `sin(w/2)`
    /// and `cos(w/2)` read at the sample (their zeros are zeros or poles of
    /// `P`, ends of the piece): a product of powers of sines and cosines, which
    /// the definite integrator has in Euler's beta function
    /// (`_positive_power`).
    fn positive_power(&self, p: &Basic, e: &Basic) -> R {
        if !yes(e, Predicate::integer) && has_fn(p, &TRIGONOMETRIC) {
            if let Some(found) = self.half_angle_power(p, e)? {
                return Ok(found);
            }
        }
        pow(p, e)
    }

    /// The product of powers of [`PieceForm::positive_power`], `None` when `p`
    /// is not such a monomial.
    fn half_angle_power(&self, p: &Basic, e: &Basic) -> OptR {
        let Some((r, s, w)) = weierstrass(p, &self.t)? else {
            return Ok(None);
        };
        let (numerator, denominator) = as_numer_denom(&r)?;
        // (the coefficient and the degree of a monomial in s)
        let monomial = |part: &Basic| -> PolyResult<Option<(Basic, i64)>> {
            let (c, k) = crate::solvers::solvers::as_coeff_exponent(part, &s)?;
            if c.has(&s) || !k.is_integer_value() || !equal(part, &m2(&c, &pow(&s, &k)?)?)? {
                return Ok(None);
            }
            Ok(k.as_rational().and_then(|k| small(&numer(k))).map(|k| (c, k)))
        };
        let Some((c_numerator, k_numerator)) = monomial(&numerator)? else {
            return Ok(None);
        };
        let Some((c_denominator, k_denominator)) = monomial(&denominator)? else {
            return Ok(None);
        };
        let k: i64 = k_numerator - k_denominator;
        let half: Basic = (ex(&w) / 2).get()?;
        let (half_sine, half_cosine): (Basic, Basic) = (sin(&half)?, cos(&half)?);
        let signs = (
            sign_at(&half_sine, &self.t, &self.sample),
            sign_at(&half_cosine, &self.t, &self.sample),
        );
        let (Some(sine_sign), Some(cosine_sign)) = signs else {
            return Ok(None);
        };
        if k == 0 {
            return Ok(None);
        }
        let turned: i64 = if k % 2 == 0 { 1 } else { sine_sign * cosine_sign };
        let c: Basic = (ex(&c_numerator) / &c_denominator * turned).get()?;
        if !yes(&c, Predicate::extended_positive) {
            return Ok(None);
        }
        let sine: Basic = pow(&m2(&int(sine_sign), &half_sine)?, &m2(&int(k), e)?)?;
        let cosine: Basic = pow(&m2(&int(cosine_sign), &half_cosine)?, &m2(&int(-k), e)?)?;
        Ok(Some(mul(&[pow(&c, e)?, sine, cosine])?))
    }

    /// `B**exponent` for the polar form of `B` (`_power`).
    fn power(&mut self, polar: &Polar, exponent: &Basic) -> Step<Basic> {
        let theta: Basic = PieceForm::principal(&polar.phase)?;
        let mut factors: Vec<Basic> = vec![pow(&polar.constant, exponent)?];
        for (p, r) in &polar.factors {
            push_new(&mut self.positive, p);
            factors.push(self.positive_power(p, &m2(r, exponent)?)?);
        }
        factors.push(unit(&m2(exponent, &theta)?)?);
        Ok(mul(&factors)?)
    }

    /// `Log(B)` for the polar form of `B` (`_logarithm`).
    fn logarithm(&mut self, polar: &Polar) -> Step<Basic> {
        let theta: Basic = PieceForm::principal(&polar.phase)?;
        let mut terms: Vec<Basic> = vec![log(&polar.constant)?, m2(&unit_i(), &theta)?];
        for (p, r) in &polar.factors {
            push_new(&mut self.positive, p);
            terms.push(m2(r, &log(p)?)?);
        }
        Ok(add(&terms)?)
    }

    /// One of the functions [`PARTS`] of `inner`, rewritten already (`_part`).
    fn part(&mut self, kind: Function, inner: &Basic) -> Step<Basic> {
        if real_valued(inner, &self.t) {
            if matches!(kind, Function::Re | Function::Conjugate) {
                return Ok(inner.clone());
            }
            if kind == Function::Im {
                return Ok(zero());
            }
            let sign_: Option<i64> = self.sign_of(inner)?;
            if kind == Function::Abs {
                let found: Basic = match sign_ {
                    None => abs_(inner)?,
                    Some(s) => m2(&int(s), inner)?,
                };
                push_new(&mut self.nonnegative, &found);
                return Ok(found);
            }
            if kind == Function::Sign {
                return Ok(match sign_ {
                    None => sign(inner)?,
                    Some(s) => int(s),
                });
            }
            return match sign_ {
                Some(s) if s > 0 => Ok(zero()),
                Some(_) => Ok(Basic::pi()),
                None => Err(Halt::Refused),
            };
        }
        if let Some(polar) = self.polar(inner)? {
            let modulus: Basic = polar.modulus()?;
            for (p, _) in &polar.factors {
                push_new(&mut self.positive, p);
            }
            return match kind {
                Function::Abs => {
                    push_new(&mut self.nonnegative, &modulus);
                    Ok(modulus)
                }
                Function::Re => Ok(m2(&modulus, &cos(&polar.phase)?)?),
                Function::Im => Ok(m2(&modulus, &sin(&polar.phase)?)?),
                Function::Conjugate => Ok(m2(&modulus, &unit(&m2(&int(-1), &polar.phase)?)?)?),
                Function::Sign => Ok(unit(&polar.phase)?),
                _ => PieceForm::principal(&polar.phase),
            };
        }
        let (real, imaginary) = self.cartesian(inner)?.ok_or(Halt::Refused)?;
        match kind {
            Function::Re => return Ok(real),
            Function::Im => return Ok(imaginary),
            Function::Conjugate => {
                let turned: Basic = mul(&[int(-1), unit_i(), imaginary])?;
                return Ok(add(&[real, turned])?);
            }
            _ => {}
        }
        if imaginary == zero() {
            return match kind {
                Function::Abs => {
                    let found: Basic = abs_(&real)?;
                    push_new(&mut self.nonnegative, &found);
                    Ok(found)
                }
                Function::Sign => Ok(sign(&real)?),
                _ => Err(Halt::Refused),
            };
        }
        let square: Basic = expand(&(ex(&real).pow(2) + ex(&imaginary).pow(2)).get()?)?;
        push_new(&mut self.nonnegative, &square);
        let modulus: Basic = pow(&square, &Basic::half())?;
        push_new(&mut self.nonnegative, &modulus);
        match kind {
            Function::Abs => Ok(modulus),
            Function::Sign => Ok(m2(inner, &pow(&modulus, &int(-1))?)?),
            _ => Err(Halt::Refused),
        }
    }

    /// `e`, a function which is real on the piece although its form is not
    /// (`exp(I*t) + 2 + exp(-I*t)`), in a real form, its real part; refused
    /// when it is not real (a base or an argument whose polar form has a phase
    /// which is not constant: its principal branch may jump on the piece)
    /// (`_real_form`).
    fn real_form(&self, e: &Basic) -> Step<Basic> {
        match self.cartesian(e)? {
            Some((real, imaginary)) if imaginary == zero() => Ok(real),
            _ => Err(Halt::Refused),
        }
    }

    /// `e` on the piece without the non-analytic functions and with the
    /// principal branches written out (`rewrite`).
    fn rewrite(&mut self, e: &Basic) -> Step<Basic> {
        if !e.has(&self.t) || *e == self.t {
            return Ok(e.clone());
        }
        if e.is_pow() {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            if exponent.has(&self.t) {
                if !base.has(&self.t) {
                    if yes(base, Predicate::extended_positive) {
                        return Ok(pow(base, &self.rewrite(exponent)?)?);
                    }
                    // the principal power c**g = exp(g*Log(c))
                    return Ok(exp(&m2(&self.rewrite(exponent)?, &log(base)?)?)?);
                }
                return self.rewrite(&exp(&m2(exponent, &log(base)?)?)?);
            }
            let inner: Basic = self.rewrite(base)?;
            if yes(exponent, Predicate::integer)
                || yes(&inner, Predicate::extended_nonnegative)
                || self.positive.contains(&inner)
                || self.nonnegative.contains(&inner)
            {
                return Ok(pow(&inner, exponent)?);
            }
            if real_valued(&inner, &self.t) && self.sign_of(&inner)? != Some(-1) {
                // a real base positive on the piece, or whose sign is not
                // known there: as it is
                return Ok(pow(&inner, exponent)?);
            }
            return match self.polar(&inner)? {
                None => Ok(pow(&self.real_form(&inner)?, exponent)?),
                Some(polar) => self.power(&polar, exponent),
            };
        }
        if e.is_function(Function::Log) {
            let inner: Basic = self.rewrite(argument(e))?;
            if yes(&inner, Predicate::extended_positive) || self.positive.contains(&inner) {
                return Ok(log(&inner)?);
            }
            if real_valued(&inner, &self.t) && self.sign_of(&inner)? != Some(-1) {
                return Ok(log(&inner)?);
            }
            return match self.polar(&inner)? {
                None => Ok(log(&self.real_form(&inner)?)?),
                Some(polar) => self.logarithm(&polar),
            };
        }
        match e.head() {
            Head::Function(kind) if PARTS.contains(kind) => {
                let inner: Basic = self.rewrite(argument(e))?;
                return self.part(*kind, &inner);
            }
            Head::Function(Function::Exp) => return Ok(exp(&self.rewrite(argument(e))?)?),
            Head::Piecewise => return Err(Halt::Refused),
            _ => {}
        }
        let mut rewritten: Vec<Basic> = Vec::new();
        for term in e.args() {
            rewritten.push(if is_expr(term) {
                self.rewrite(term)?
            } else {
                term.clone()
            });
        }
        if rewritten.iter().zip(e.args()).all(|(new, old)| new.ptr_eq(old)) {
            return Ok(e.clone());
        }
        Ok(rebuild_evaluated(e, rewritten)?)
    }
}

// ---------------------------------------------------------------------------
// the signs and the pieces

/// The real functions of `t` whose signs decide the polar form of `b`,
/// appended to `into` (`_decomposed`).
fn decomposed(b: &Basic, t: &Basic, into: &mut Vec<Basic>) -> PolyResult<()> {
    if !b.has(t) {
        return Ok(());
    }
    if real_valued(b, t) {
        if !yes(b, Predicate::extended_positive) && !yes(b, Predicate::extended_negative) {
            push_new(into, b);
        }
        return Ok(());
    }
    if b.is_mul() {
        for factor in b.args() {
            decomposed(factor, t, into)?;
        }
    } else if b.is_pow() && !b.args()[1].has(t) {
        decomposed(&b.args()[0], t, into)?;
    } else if b.is_add() {
        let factored: Basic = factor_terms(b)?;
        if factored.is_mul() {
            decomposed(&factored, t, into)?;
        }
    }
    Ok(())
}

/// The real functions of `t` whose signs the rewriting needs: those of the
/// complex bases of powers and arguments of logarithms (required) and the
/// others (the real bases, the arguments of `re`, `Abs`, ...: optional, the
/// rewriting goes on without them) (`_sign_functions`).
fn sign_functions(f: &Basic, t: &Basic) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let mut required: Vec<Basic> = Vec::new();
    let mut optional: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        let decided: &Basic = if node.is_pow() {
            if !node.args()[0].has(t) || yes(&node.args()[1], Predicate::integer) {
                continue;
            }
            &node.args()[0]
        } else if node.is_function(Function::Log) && node.has(t) {
            argument(&node)
        } else if is_fn(&node, &PARTS) && node.has(t) {
            decomposed(argument(&node), t, &mut optional)?;
            continue;
        } else {
            continue;
        };
        let into: &mut Vec<Basic> = if real_valued(decided, t) {
            &mut optional
        } else {
            &mut required
        };
        decomposed(decided, t, into)?;
    }
    optional.retain(|g| !required.contains(g));
    Ok((required, optional))
}

/// `(cos(n*w), sin(n*w))` as rational functions of `s = tan(w/2)`: the parts
/// of `((1 + I*s)**2/(1 + s**2))**n` (`_multiple_angle`).
fn multiple_angle(n: i64, s: &Basic) -> PolyResult<(Basic, Basic)> {
    let size: i64 = n.abs();
    let mut real: Vec<Basic> = Vec::new();
    let mut imaginary: Vec<Basic> = Vec::new();
    // the binomial coefficients of 2*|n|
    let mut coefficient: Int = Int::ONE;
    for k in 0..=2 * size {
        let term: Basic = m2(&Basic::integer(coefficient.clone()), &pow(s, &int(k))?)?;
        let signed: Basic = m2(&int(if k % 4 < 2 { 1 } else { -1 }), &term)?;
        if k % 2 == 0 {
            real.push(signed);
        } else {
            imaginary.push(signed);
        }
        coefficient = coefficient * big(2 * size - k) / big(k + 1);
    }
    let denominator: Basic = (ex(1) + ex(s).pow(2)).pow(size).get()?;
    let inverse: Basic = pow(&denominator, &int(-1))?;
    let sine: Basic = m2(&add(&imaginary)?, &inverse)?;
    let cosine: Basic = m2(&add(&real)?, &inverse)?;
    Ok((cosine, if n > 0 { sine } else { m2(&int(-1), &sine)? }))
}

/// Points of `(left, right)` among which are all the real zeros and poles of
/// `f`, a rational function of the sines and cosines of the multiples `n*w` of
/// one linear `w = alpha*t + beta` (a finite range with numerical ends): by `s
/// = tan(w/2)` (`sin(n*w)`, `cos(n*w)` are the parts of `((1 + I*s)/(1 -
/// I*s))**n`) `f` is a rational function `R(s)`, whose zeros and poles are
/// among the real roots of the numerator and the denominator of `R`, and `w =
/// pi` (`s = oo`); each gives `w = 2*atan(s_j) + 2*k*pi`. `None` when `f` is
/// not of that form (`_trigonometric_points`).
fn trigonometric_points(f: &Basic, t: &Basic, left: &Basic, right: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if is_infinity(left) || is_infinity(right) {
        return Ok(None);
    }
    let mut nodes: Vec<Basic> = nodes_of(f, &ALL_TRIGONOMETRIC);
    nodes.retain(|node| node.has(t));
    let mut slopes: Vec<(Basic, Basic)> = Vec::new();
    for node in &nodes {
        let u: &Basic = argument(node);
        let slope: Basic = diff(u, &[(t.clone(), 1)])?;
        let offset: Basic = expand(&(ex(u) - ex(&slope) * t).get()?)?;
        if slope.has(t)
            || offset.has(t)
            || real_number(&slope).is_none()
            || real_number(&offset).is_none()
            || is(&slope, Predicate::zero) != Some(false)
        {
            return Ok(None);
        }
        slopes.push((slope, offset));
    }
    let Some((base_slope, base_offset)) = slopes.first() else {
        return Ok(None);
    };
    let mut ratios: Vec<Rat> = Vec::new();
    for (slope, _) in &slopes {
        match (ex(slope) / base_slope).get()?.as_rational() {
            Some(ratio) => ratios.push(ratio.clone()),
            None => return Ok(None),
        }
    }
    let common: Rat = rat_from_parts(
        ratios.iter().fold(Int::ZERO, |g, q| gcd(&g, &numer(q))),
        ratios.iter().fold(Int::ONE, |l, q| lcm(&l, &denom(q))),
    );
    let first: Rat = &ratios[0] / &common;
    if !rat_is_integer(&first) {
        return Ok(None);
    }
    // every argument is n*w for an integer n, w = w_slope*t + w_offset
    let w_slope: Basic = (ex(base_slope) * Basic::from_rational(common.clone())).get()?;
    let w_offset: Basic = (ex(base_offset) / Basic::integer(numer(&first))).get()?;
    let s: Basic = fresh("s", &[]);
    let mut rule: Rule = HashMap::new();
    for (node, ratio) in nodes.iter().zip(&ratios) {
        let n: Rat = ratio / &common;
        if !rat_is_integer(&n) {
            return Ok(None);
        }
        let Some(multiple) = small(&numer(&n)) else {
            return Ok(None);
        };
        let rest: Basic = (ex(argument(node)) - ex(multiple) * (ex(&w_slope) * t + &w_offset)).get()?;
        if !equal(&rest, &zero())? {
            return Ok(None);
        }
        let (cosine, sine) = multiple_angle(multiple, &s)?;
        let value: Basic = match node.head() {
            Head::Function(Function::Sin) => sine,
            Head::Function(Function::Cos) => cosine,
            Head::Function(Function::Tan) => m2(&sine, &pow(&cosine, &int(-1))?)?,
            Head::Function(Function::Cot) => m2(&cosine, &pow(&sine, &int(-1))?)?,
            Head::Function(Function::Sec) => pow(&cosine, &int(-1))?,
            _ => pow(&sine, &int(-1))?,
        };
        rule.insert(node.clone(), value);
    }
    let replaced: Basic = xr(f, &rule)?;
    if replaced.has(t) || replaced.free_symbols().iter().any(|v| *v != s) {
        return Ok(None);
    }
    let roots_of_both = || -> PolyResult<Vec<Basic>> {
        let (numerator, denominator) = as_numer_denom(&cancel(&replaced)?)?;
        let mut found: Vec<Basic> = crate::polys::complexrootof::real_roots(&expand(&numerator)?, Some(&s), true)?;
        found.extend(crate::polys::complexrootof::real_roots(
            &expand(&denominator)?,
            Some(&s),
            true,
        )?);
        Ok(found)
    };
    let Some(roots) = caught_polynomial(roots_of_both())? else {
        return Ok(None);
    };
    let mut angles: Vec<Basic> = vec![Basic::pi()];
    for root in roots {
        let angle: Basic = m2(&int(2), &crate::functions::elementary::inverse::atan(&root)?)?;
        let mut listed: bool = false;
        for other in &angles {
            if equal(&angle, other)? {
                listed = true;
                break;
            }
        }
        if !listed {
            angles.push(angle);
        }
    }
    let ends = (real_number(left), real_number(right));
    let line = (real_number(&w_slope), real_number(&w_offset));
    let ((Some(lower), Some(upper)), (Some(alpha), Some(beta))) = (ends, line) else {
        return Ok(None);
    };
    let Some(range) = turns_range(alpha, beta, lower, upper, 2.0 * PI) else {
        return Ok(None);
    };
    let mut points: Vec<Basic> = Vec::new();
    for angle in &angles {
        for k in range.clone() {
            points.push(((ex(angle) + ex(2 * k) * Basic::pi() - &w_offset) / &w_slope).get()?);
        }
    }
    ordered_inside(&points, left, right)
}

/// The real zeros and poles of `f` strictly inside `(left, right)`, sorted
/// (with other points, for a trigonometric `f`); `None` when they cannot be
/// listed exactly (`_zeros_and_poles`).
fn zeros_and_poles(f: &Basic, t: &Basic, left: &Basic, right: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    const NOT_SOLVED: [Function; 10] = [
        Function::Floor,
        Function::Ceiling,
        Function::Frac,
        Function::Sign,
        Function::Heaviside,
        Function::Abs,
        Function::Re,
        Function::Im,
        Function::Arg,
        Function::Conjugate,
    ];
    if has_fn(f, &NOT_SOLVED) || f.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise)) {
        return Ok(None);
    }
    if has_fn(f, &ALL_TRIGONOMETRIC) {
        return trigonometric_points(f, t, left, right);
    }
    let mut facts: Vec<Basic> = Vec::new();
    if !is_minus_oo(left) {
        facts.push(crate::core::relational::gt(t, left)?);
    }
    if !is_oo(right) {
        facts.push(crate::core::relational::lt(t, right)?);
    }
    let budget: Option<f64> = settings().timeout.map(|seconds| seconds / 8.0);
    let zeros: Option<Basic> = crate::timeout::attempt_within(budget, || {
        crate::assumptions::solve::solve(
            std::slice::from_ref(f),
            Some(std::slice::from_ref(t)),
            &facts,
            Some(&reals()),
            false,
        )
    })?;
    let Some(mut points) = zeros.and_then(|zeros| real_candidates(&zeros, t)) else {
        return Ok(None);
    };
    let poles: Option<Vec<Basic>> =
        crate::timeout::attempt_within(budget, || singularities(f, t, &facts, None))?.flatten();
    let Some(poles) = poles else {
        return Ok(None);
    };
    points.extend(poles);
    ordered_inside(&points, left, right)
}

/// The sign of `f` at the sample point (`_sign_at`).
fn sign_at(f: &Basic, t: &Basic, sample: &Basic) -> Option<i64> {
    let (re, im) = reliable(f, 30, &[(t.clone(), sample.clone())])?;
    if im.abs() > 1e-20 * re.abs().max(1.0) || re == 0.0 {
        return None;
    }
    Some(if re > 0.0 { 1 } else { -1 })
}

/// The pieces cut at the points (each strictly inside one of them) (`_cut`).
fn cut(pieces: &[(Basic, Basic)], points: &[Basic]) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut result: Vec<(Basic, Basic)> = Vec::new();
    for (left, right) in pieces {
        let Some(inside) = ordered_inside(points, left, right)? else {
            return Ok(None);
        };
        let mut start: Basic = left.clone();
        for point in inside {
            result.push((start, point.clone()));
            start = point;
        }
        result.push((start, right.clone()));
    }
    Ok((result.len() <= MOST_PIECES).then_some(result))
}

/// `f` with `atanh(B)` and `acoth(B)` of a real function `B` in logarithms,
/// `(log(1 + B) - log(1 - B))/2` and `(log(1 + 1/B) - log(1 - 1/B))/2` (their
/// definitions, which hold on their cuts too: `acoth(1/2)` is `atanh(1/2) -
/// I*pi/2`): the logarithms then get their real forms on the pieces
/// (`_inverse_hyperbolic_logarithms`).
fn inverse_hyperbolic_logarithms(f: &Basic, x: &Basic) -> R {
    let r: Basic = fresh("r", &[(Predicate::real, true)]);
    let mut rule: Rule = HashMap::new();
    for node in f.preorder() {
        if !is_fn(&node, &[Function::Atanh, Function::Acoth]) || !node.has(x) {
            continue;
        }
        let b: &Basic = argument(&node);
        if !real_valued(&at(b, x, &r)?, &r) {
            continue;
        }
        let u: E = if node.is_function(Function::Atanh) {
            ex(b)
        } else {
            ex(1) / b
        };
        let above: Basic = log(&(ex(1) + u.clone()).get()?)?;
        let below: Basic = log(&(ex(1) - u).get()?)?;
        rule.insert(node.clone(), ((ex(above) - below) / 2).get()?);
    }
    xr(f, &rule)
}

/// The compositions as real symbols, one for each.
fn placeholders(compositions: &[Composition]) -> Rule {
    compositions
        .iter()
        .map(|c| (c.node.clone(), fresh("c", &[(Predicate::real, true)])))
        .collect()
}

/// A piece `(left, right)` of the range with the integrand in the real
/// `variable` on it (`RealPiece`).
#[derive(Debug, Clone)]
pub struct RealPiece {
    pub left: Basic,
    pub right: Basic,
    pub variable: Basic,
    pub integrand: Basic,
}

/// The pieces of a range with the integrand on each, holding under `condition`
/// (`element(a, Reals)` for the symbols the polar forms took real)
/// (`RealForm`).
#[derive(Debug, Clone)]
pub struct RealForm {
    pub pieces: Vec<RealPiece>,
    pub condition: Basic,
}

/// Whether the rewritten integrand `g` has the values of `f` at two points of
/// the piece (`true` when the numerical checks are off or no value is
/// reliable) (`_agrees`).
fn agrees(
    f: (&Basic, &Basic),
    g: (&Basic, &Basic),
    left: &Basic,
    right: &Basic,
    values: &[(Basic, Basic)],
) -> PolyResult<bool> {
    if !settings().numerical_checks {
        return Ok(true);
    }
    let checks: Vec<Basic> = CHECKS.iter().map(|(p, q)| rational(*p, *q)).collect();
    for point in samples(left, right, &checks)? {
        let value = |(e, v): (&Basic, &Basic)| -> PolyResult<Option<(f64, f64)>> {
            let mut rule: Rule = HashMap::from([(v.clone(), point.clone())]);
            rule.extend(values.iter().cloned());
            let moved: Basic = xr(e, &rule)?;
            Ok(if moved.free_symbols().is_empty() {
                reliable(&moved, 30, &[])
            } else {
                None
            })
        };
        let (Some(expected), Some(got)) = (value(f)?, value(g)?) else {
            continue;
        };
        if (expected.0 - got.0).hypot(expected.1 - got.1) > 1e-10 * expected.0.hypot(expected.1).max(1.0) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Values of the parameters for the checks of the rewritten integrands:
/// irrational-looking rationals, real (`_parameter_samples`).
fn parameter_samples(symbols: &[Basic]) -> Vec<(Basic, Basic)> {
    symbols
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let p: i64 = 37 + 11 * i as i64;
            let negative: bool = yes(s, Predicate::extended_negative);
            (s.clone(), rational(if negative { -p } else { p }, 13))
        })
        .collect()
}

/// The integrand of `Integral(f, (x, a, b))` over a real range with numerical
/// ends, piece by piece, without `re`, `im`, `conjugate`, `Abs` and `sign` of
/// complex functions, with the principal powers and logarithms of negative and
/// complex bases in their polar forms and the inverse trigonometric functions
/// of trigonometric ones as linear functions (see the module documentation);
/// `None` when a step has no exact form. Each piece has a dummy variable of
/// its own (`real_form`).
pub fn real_form(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<RealForm>> {
    if !real_ends(a, b) || !numerical_ends(a, b) {
        return Ok(None);
    }
    match (end_value(a), end_value(b)) {
        (Some(lower), Some(upper)) if lower < upper => {}
        _ => return Ok(None),
    }
    let original: &Basic = f;
    let f: Basic = inverse_hyperbolic_logarithms(f, x)?;
    let Some(compositions) = compositions_of(&f, x)? else {
        return Ok(None);
    };
    let mut points: Vec<Basic> = Vec::new();
    for composition in &compositions {
        let Some(found) = composition.breakpoints(a, b)? else {
            return Ok(None);
        };
        points.extend(found);
    }
    let Some(mut pieces) = cut(&[(a.clone(), b.clone())], &points)? else {
        return Ok(None);
    };
    // each composition, real and continuous on a piece, as a real symbol (the
    // signs of the functions around it do not depend on its form;
    // `_with_placeholders`)
    let placeholder: Basic = xr(&f, &placeholders(&compositions))?;
    // the zeros of the sign functions, found again on the pieces with the
    // signs of the variable they have (1 - x**(1/3) is real on (0, 1) only)
    for _ in 0..2 {
        let mut cut_again: bool = false;
        let mut refined: Vec<(Basic, Basic)> = Vec::new();
        for (left, right) in &pieces {
            let t: Basic = variable(x, left, right);
            let g: Basic = at(&placeholder, x, &t)?;
            let (required, optional) = sign_functions(&g, &t)?;
            let mut inside: Vec<Basic> = Vec::new();
            for (i, function) in required.iter().chain(&optional).enumerate() {
                match zeros_and_poles(function, &t, left, right)? {
                    Some(found) => inside.extend(found),
                    None if i < required.len() => return Ok(None),
                    None => {}
                }
            }
            let Some(more) = cut(&[(left.clone(), right.clone())], &inside)? else {
                return Ok(None);
            };
            refined.extend(more);
            cut_again = cut_again || !inside.is_empty();
        }
        pieces = refined;
        if !cut_again {
            break;
        }
    }
    let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(symbol_name);
    let mut unknown: Vec<Basic> = Vec::new();
    for p in &parameters {
        let real: Basic = crate::assumptions::facts::element(p, &reals())?;
        if !known_real(p) && crate::assumptions::ask::ask(&real, assumptions, None)? != Some(true) {
            unknown.push(p.clone());
        }
    }
    let form: Option<RealForm> = pieces_form(&f, original, x, &pieces, &compositions, &[], &parameters)?;
    if form.is_some() || unknown.is_empty() {
        return Ok(form);
    }
    pieces_form(&f, original, x, &pieces, &compositions, &unknown, &parameters)
}

/// The rewritten integrand `f` on each piece, the symbols of `real_symbols`
/// taken real, checked against the `original` integrand (`_pieces_form`).
fn pieces_form(
    f: &Basic,
    original: &Basic,
    x: &Basic,
    pieces: &[(Basic, Basic)],
    compositions: &[Composition],
    real_symbols: &[Basic],
    parameters: &[Basic],
) -> PolyResult<Option<RealForm>> {
    let taken: Rule = real_symbols
        .iter()
        .map(|s| (s.clone(), fresh(&symbol_name(s), &[(Predicate::real, true)])))
        .collect();
    let back: Rule = taken.iter().map(|(s, v)| (v.clone(), s.clone())).collect();
    let g0: Basic = xr(f, &taken)?;
    let compared: Basic = xr(original, &taken)?;
    let replaced: Vec<Basic> = parameters
        .iter()
        .map(|symbol| taken.get(symbol).unwrap_or(symbol).clone())
        .collect();
    let values: Vec<(Basic, Basic)> = parameter_samples(&replaced);
    let mut result: Vec<RealPiece> = Vec::new();
    for (left, right) in pieces {
        let t: Basic = variable(x, left, right);
        let sample: Basic = middle(left, right)?;
        let mut rule: Rule = HashMap::new();
        for composition in compositions {
            let Some(linear) = composition.linear_form(x, &sample)? else {
                return Ok(None);
            };
            rule.insert(xr(&composition.node, &taken)?, linear);
        }
        let g: Basic = at(&xr(&g0, &rule)?, x, &t)?;
        let (required, optional) = sign_functions(&g, &t)?;
        let mut signs: Vec<(Basic, i64)> = Vec::new();
        for (i, function) in required.iter().chain(&optional).enumerate() {
            let free: bool = function.free_symbols().iter().all(|s| *s == t);
            match if free { sign_at(function, &t, &sample) } else { None } {
                Some(found) => signs.push((function.clone(), found)),
                None if i < required.len() => return Ok(None),
                None => {}
            }
        }
        let mut form = PieceForm::new(&t, &sample, signs);
        let Some(h) = unless_refused(form.rewrite(&g))? else {
            return Ok(None);
        };
        if h.preorder().iter().any(|n| is_fn(n, &NOT_REAL_FORMS) && n.has(&t)) {
            return Ok(None);
        }
        if !agrees((&compared, x), (&h, &t), left, right, &values)? {
            return Ok(None);
        }
        result.push(RealPiece {
            left: left.clone(),
            right: right.clone(),
            variable: t,
            integrand: xr(&h, &back)?,
        });
    }
    let mut condition: Basic = true_();
    for s in real_symbols {
        if result.iter().any(|piece| piece.integrand.free_symbols().contains(s)) {
            condition = and_(&[condition, crate::assumptions::facts::element(s, &reals())?]);
        }
    }
    Ok(Some(RealForm {
        pieces: result,
        condition,
    }))
}

// ---------------------------------------------------------------------------
// periodic integrands over half-lines

/// The least common multiple of the periods in `x` of the compositions,
/// rational multiples of `pi` (`_common_period`).
fn common_period(compositions: &[Composition]) -> OptR {
    let mut multiple: Option<Rat> = None;
    for c in compositions {
        let ratio: Basic = (ex(c.period()?) / Basic::pi() / abs_(&c.slope)?).get()?;
        let Some(fraction) = ratio.as_rational() else {
            return Ok(None);
        };
        multiple = Some(match multiple {
            None => fraction.clone(),
            Some(before) => {
                let numerator: Int = numer(&before) * denom(fraction);
                let other: Int = numer(fraction) * denom(&before);
                rat_from_parts(lcm(&numerator, &other), denom(&before) * denom(fraction))
            }
        });
    }
    match multiple {
        None => Ok(None),
        Some(multiple) => Ok(Some(m2(&Basic::from_rational(multiple), &Basic::pi())?)),
    }
}

/// `q` with `f(x + T) = q*f(x)`, the compositions being periodic of period
/// `T`; `None` when the quotient is not a constant (`_periodic_ratio`).
fn periodic_ratio(f: &Basic, x: &Basic, compositions: &[Composition], period: &Basic) -> OptR {
    use crate::simplify::powsimp::{powsimp, Combine};
    let rule: Rule = placeholders(compositions);
    let h: Basic = xr(f, &rule)?;
    if h == zero() {
        return Ok(None);
    }
    let shifted: Basic = at(&h, x, &(ex(x) + period).get()?)?;
    let quotient = || -> R {
        let ratio: Basic = powsimp(
            &(ex(&shifted) / &h).get()?,
            true,
            Combine::All,
            false,
            &crate::core::function::count_ops,
        )?;
        if ratio.has(x) {
            cancel(&expand(&ratio)?)
        } else {
            Ok(ratio)
        }
    };
    Ok(caught(quotient())?
        .filter(|ratio| !ratio.has(x) && !ratio.free_symbols().iter().any(|s| rule.values().any(|v| v == s))))
}

// ---------------------------------------------------------------------------
// the integral

/// A value without infinities (`_finite_value`).
fn finite_value(found: Option<ConditionalValue>) -> Option<ConditionalValue> {
    found.filter(|found| {
        !found.value.preorder().iter().any(|n| {
            matches!(
                n.head(),
                Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
            )
        })
    })
}

/// The sum of the integrals over the pieces (`_integrate_form`).
fn integrate_form(form: &RealForm, integrate: IntegrateCallback) -> OptCV {
    let mut total = ConditionalValue::new(zero(), form.condition.clone());
    for piece in &form.pieces {
        let found = integrate(&piece.integrand, &piece.variable, &piece.left, &piece.right)?;
        let Some(found) = finite_value(found) else {
            return Ok(None);
        };
        total = total.add(&found)?;
    }
    Ok(Some(total))
}

/// The integral over a real range (`_real_range_integral`).
fn real_range_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    integrate: IntegrateCallback,
    depth: usize,
) -> OptCV {
    let (Some(lower), Some(upper)) = (end_value(a), end_value(b)) else {
        return Ok(None);
    };
    if lower > upper {
        return match real_range_integral(f, x, b, a, assumptions, integrate, depth)? {
            None => Ok(None),
            Some(found) => Ok(Some(found.scaled(&int(-1))?)),
        };
    }
    if lower == upper {
        return Ok(Some(ConditionalValue::new(zero(), true_())));
    }
    let Some(compositions) = compositions_of(f, x)? else {
        return Ok(None);
    };
    if !compositions.is_empty() && (is_minus_oo(a) || is_oo(b)) {
        if depth > 1 {
            return Ok(None);
        }
        if is_minus_oo(a) && is_oo(b) {
            let Some(left) = real_range_integral(f, x, a, &zero(), assumptions, integrate, depth + 1)? else {
                return Ok(None);
            };
            let Some(right) = real_range_integral(f, x, &zero(), b, assumptions, integrate, depth + 1)? else {
                return Ok(None);
            };
            return Ok(Some(left.add(&right)?));
        }
        if is_minus_oo(a) {
            // x = -y over (-b, oo)
            let mirrored: Basic = at(f, x, &neg(x)?)?;
            let start: Basic = neg(b)?;
            return real_range_integral(&mirrored, x, &start, &Basic::oo(), assumptions, integrate, depth + 1);
        }
        let Some(period) = common_period(&compositions)? else {
            return Ok(None);
        };
        let Some(q) = periodic_ratio(f, x, &compositions, &period)? else {
            return Ok(None);
        };
        match reliable(&q, 20, &[]) {
            Some((re, im)) if re.hypot(im) < 1.0 - 1e-12 => {}
            _ => return Ok(None),
        }
        let end: Basic = (ex(a) + &period).get()?;
        return match real_range_integral(f, x, a, &end, assumptions, integrate, depth + 1)? {
            None => Ok(None),
            Some(found) => Ok(Some(found.scaled(&(ex(1) / (ex(1) - &q)).get()?)?)),
        };
    }
    let Some(form) = real_form(f, x, a, b, assumptions)? else {
        return Ok(None);
    };
    let Some(found) = integrate_form(&form, integrate)? else {
        return Ok(None);
    };
    if !settings().numerical_checks {
        return Ok(Some(found));
    }
    // the value against a quadrature split at the ends of the pieces (a
    // disagreement refuses it; an inconclusive check within a quarter of the
    // time limit does not)
    let inside: Vec<Basic> = form.pieces[..form.pieces.len() - 1]
        .iter()
        .map(|piece| piece.right.clone())
        .collect();
    let budget: Option<f64> = settings().timeout.map(|seconds| seconds / 4.0);
    let verdict: Option<bool> = crate::timeout::attempt_within(budget, || {
        crate::integrals::definite::verify_numerically(&found.value, f, x, a, b, assumptions, 2, &inside)
    })?
    .flatten();
    Ok((verdict != Some(false)).then_some(found))
}

/// `Integral(f, (x, a, b))` for an integrand with `re`, `im`, `conjugate`,
/// `Abs`, `sign` or `arg` of complex functions, principal powers and
/// logarithms of negative or complex bases, powers of negative constants to
/// functions of `x`, or inverse trigonometric functions of trigonometric ones,
/// over a real range or the straight segment between complex ends (see the
/// module documentation for the method): the value with the condition under
/// which it holds, `None` when the method does not apply or a piece has no
/// value.
///
/// The ends are real numbers, `-oo`, `oo`, or complex numbers (the straight
/// segment from `a` to `b`). `integrate(g, t, lower, upper)` integrates the
/// rewritten integrand of a piece; by default
/// [`crate::integrals::definite::conditional_integral`] under the assumptions
/// (the definite integrator passes its own). The condition of the value is
/// `element(a, Reals)` for the symbols which the polar forms take real
/// (`(cos(x)**a)**(1/a)`), `true` otherwise, together with the conditions of
/// the pieces. A piece which diverges gives `None` (the verdicts on divergence
/// are the definite integrator's) (`real_parts_integral`).
pub fn real_parts_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    integrate: Option<IntegrateCallback>,
) -> OptCV {
    if !f.has(x) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    // (`_default_callback`)
    let default = |g: &Basic, t: &Basic, lower: &Basic, upper: &Basic| -> OptCV {
        crate::integrals::definite::conditional_integral(g, t, lower, upper, assumptions, false, false, false)
    };
    let callback: IntegrateCallback = integrate.unwrap_or(&default);
    let found: Option<ConditionalValue> = match segment_integrand(f, x, a, b)? {
        Some((g, t)) => {
            if needs_real_parts(&g, &t, &zero(), &one(), true)? {
                real_range_integral(&g, &t, &zero(), &one(), assumptions, callback, 0)?
            } else if non_analytic(f, x, false)? {
                // (re, im, ... of the point of the segment evaluated on it: an
                // integrand over (0, 1) which the methods take as it is)
                finite_value(callback(&g, &t, &zero(), &one())?)
            } else {
                None
            }
        }
        None if needs_real_parts(f, x, a, b, true)? => real_range_integral(f, x, a, b, assumptions, callback, 0)?,
        None => None,
    };
    let Some(found) = found else {
        return Ok(None);
    };
    if is_number(&found.value) && found.value.has(&unit_i()) {
        // (the real and imaginary parts gathered: the phases of the pieces
        // written out in radicals cancel)
        let expanded: Basic = expand(&found.value)?;
        if crate::core::function::count_ops(&expanded)? < crate::core::function::count_ops(&found.value)? {
            return Ok(Some(ConditionalValue::new(expanded, found.condition)));
        }
    }
    Ok(Some(found))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_integers_are_even_on_ties() {
        let cases: [(f64, f64); 7] = [
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
            (-0.5, 0.0),
            (-1.5, -2.0),
            (2.4, 2.0),
            (-2.6, -3.0),
        ];
        for (x, n) in cases {
            assert_eq!(nint(x), n, "{}", x);
        }
    }

    #[test]
    fn the_multiple_angles_of_a_right_angle() {
        // s = tan(pi/4) = 1: cos(n*pi/2), sin(n*pi/2)
        for (n, cosine, sine) in [(1, 0, 1), (2, -1, 0), (3, 0, -1), (-1, 0, -1)] {
            assert_eq!(multiple_angle(n, &one()).unwrap(), (int(cosine), int(sine)));
        }
    }

    #[test]
    fn the_representative_of_a_phase() {
        let of = |p: i64, q: i64| -> Basic {
            let theta: Basic = m2(&rational(p, q), &Basic::pi()).unwrap();
            unless_refused(PieceForm::principal(&theta)).unwrap().unwrap()
        };
        assert_eq!(of(3, 1), Basic::pi());
        assert_eq!(of(-1, 1), Basic::pi());
        assert_eq!(of(3, 2).to_string(), "-pi/2");
    }
}
