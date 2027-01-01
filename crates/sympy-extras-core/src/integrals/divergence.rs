//! Port of `sympy_extras/integrals/divergence.py`: proofs that a definite
//! integral diverges.
//!
//! [`integral_divergence`] proves that `Integral(f, (x, a, b))` does not
//! converge and says why: a non-integrable singularity at a point of the range,
//! growth at an infinite end, or an oscillation which does not decay there. It
//! gives `None` when it cannot prove it, never a verdict for an integral which
//! converges, conditionally convergent integrals (`sin(x)/x` over `(0, oo)`)
//! included. The integral is the improper Riemann integral: it converges when
//! the integrals over the pieces between the singular points and the ends
//! converge on their own, so that one piece which diverges makes the whole
//! integral diverge, and a principal value is not a value.
//!
//! # The method
//!
//! Every local question is moved to a tail `int^oo g(u) du`: the end `+oo` by
//! `x = u`, the end `-oo` by `x = -u`, and a finite point `p` approached from
//! the side `sigma = +-1` along the direction `d` of the range by `x = p +
//! sigma*d/u`, `g(u) = f(p + sigma*d/u)/u^2` (a constant factor `d` changes
//! nothing). The sines, cosines, hyperbolic functions and exponentials of
//! arguments linear in `u` are written as exponentials, and `g` as a finite sum
//! `g(u) = sum_j exp(lambda_j*u)*R_j(u)` with distinct constants `lambda_j` and
//! `R_j` free of exponentials of linear arguments, each with a leading term
//! `R_j(u) = c_j*u^alpha_j*(log u)^k_j*(1 + o(1))`, `c_j != 0`, `k_j` an integer
//! (from the leading term of `R_j(1/h)` at `h = 0+`). Call a term **bad** when
//!
//! * `Re lambda_j > 0`; or
//! * `Re lambda_j = 0`, `lambda_j != 0` and `(Re alpha_j, k_j) >= (0, 0)`
//!   lexicographically; or
//! * `lambda_j = 0` and `Re alpha_j > -1`, or `Re alpha_j = -1` and `k_j >= 0`,
//!   or `alpha_j = -1` and `k_j = -1`.
//!
//! **Theorem.** If some term is bad, `int^oo g` diverges.
//!
//! *Proof.* Call a term *strong* when `Re lambda > 0`, or `Re lambda = 0` and
//! `(Re alpha, k) >= (0, 0)`. If a strong term exists, let `D` be the terms with
//! the largest `(Re lambda, Re alpha, k)`; for a fixed `t > 0` the integral over
//! `[X, X + t]` is `exp(sigma*X)*X^(Re alpha)*(log X)^k` times a sum of
//! exponentials with distinct frequencies and slowly varying phases plus
//! `o(1)`. The prefactor is bounded below, the sum has a positive mean square
//! over long windows, so the increments do not tend to `0`, and Cauchy's
//! criterion fails. If no term is strong, the bad term is the one with `lambda =
//! 0`, whose integral diverges, while the others converge: absolutely for `Re
//! lambda < 0`, by Dirichlet's test for `Re lambda = 0`, `lambda != 0` and an
//! amplitude which tends to `0`. Hence the sum diverges.
//!
//! The theorem is the exact criterion: with no bad term the integral converges.
//! With parameters the verdict carries the condition where it holds: the
//! disjunction of "`c_j != 0` and term `j` is bad", in `re` and `im` of the
//! parameters, together with `lambda_i != lambda_j` where that is not known (two
//! terms which merge may cancel) and, for a term whose dependence on `u` has
//! parameters in it, the statements under which its leading term is the one
//! computed (its numerator and denominator not `0`). A term `c*S(u)` with `S`
//! free of parameters vanishes exactly where `c` does.
//!
//! Two other proofs are tried where the sum does not apply:
//!
//! * **periodic integrands** at an infinite end: if `f(x + T) = f(x)` and `f` is
//!   not zero almost everywhere, then `F(X) = int_a^X f` satisfies `F(X + T) -
//!   F(X) = M`: for `M != 0` it is unbounded, for `M = 0` it is periodic and not
//!   constant. The integral diverges (`atan(tan(x))` over `(0, oo)`); this route
//!   is used for integrands without parameters only;
//! * **comparison with** `1/u` and `1/(u*log u)` for `g` itself, then for the
//!   real and the imaginary part `P` of `g`: if `u*P(u)` or `u*log(u)*P(u)` tends
//!   to a nonzero number or to a signed infinity (Gruntz's algorithm), then `P`
//!   keeps a sign and is at least `c/u` (`c/(u*log u)`) in absolute value on a
//!   tail, so that its integral, and that of `g`, diverge (`sinh(sqrt(x))` over
//!   `(0, oo)`, `exp(1/x)` near `0`); used where the limit is a number free of
//!   parameters.
//!
//! The candidate points are the ends of the range and the real singularities of
//! [`super::antiderivative::singularities`] proved to lie strictly inside it.
//! The verdict needs one point only: the search need not be complete for the
//! verdict to be proved, and a point which is not found only means that the
//! integral may be left without a verdict.
//!
//! The leading terms are those of the core's series (`leadterm`), except for
//! powers with exponents in the parameters, which are taken factor by factor
//! (`(c*(1 + o(1)))^n = c^n*(1 + o(1))` for `c > 0`). Each leading term without
//! parameters is checked numerically at two points of the tail when the
//! numerical checks are on ([`crate::settings`]).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_coeff_add, as_independent, as_numer_denom, is, is_integer_class};
use crate::core::logic::{and_, false_, is_boolean, or_, true_};
use crate::core::relational::{eq, evaluate_relation, ge, gt, ne};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::numeric::reliable_complex;
use crate::polys::polytools::{Poly, PolyOrExpr};
use crate::timeout::{attempt_within, clock};

type R = PolyResult<Basic>;
type Rule = HashMap<Basic, Basic>;
/// `(c, p, k)`: the leading term `c*h**p*log(h)**k`.
type Leading = (Basic, Basic, i64);

/// The kinds of divergence (`KINDS`).
pub const KINDS: [&str; 3] = ["singularity", "growth", "oscillation"];

// ---------------------------------------------------------------------------
// the operations of the core

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn oo() -> Basic {
    Basic::oo()
}
fn minus_oo() -> Basic {
    Basic::negative_oo()
}
fn i_unit() -> Basic {
    Basic::imaginary_unit()
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn plus(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), b.clone()])
}
fn minus(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn times(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
fn over(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn re(e: &Basic) -> R {
    crate::functions::elementary::complexes::re(e)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn limit_at_oo(e: &Basic, u: &Basic) -> R {
    crate::core::limits::limit(e, u, &oo(), "+")
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn nsimplify(e: &Basic, tolerance: Option<f64>) -> R {
    crate::simplify::nsimplify::nsimplify(e, &[Basic::pi()], tolerance, false, None, "base10")
}
fn element_of_reals(e: &Basic) -> R {
    crate::assumptions::facts::element(e, &Basic::atom(Head::Reals))
}
fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn has_where(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn has_bounds(e: &Basic) -> bool {
    has_where(e, &|n| matches!(n.head(), Head::AccumBounds))
}
fn has_infinity(e: &Basic) -> bool {
    has_where(e, &is_infinity)
}
/// `e.has(AccumBounds, nan, zoo)`.
fn has_undefined(e: &Basic) -> bool {
    has_where(e, &|n| {
        matches!(n.head(), Head::AccumBounds | Head::NaN | Head::ComplexInfinity)
    })
}
fn has_float(e: &Basic) -> bool {
    has_where(e, &|n| n.is_float())
}
/// `e.has(Piecewise, DiracDelta)`.
fn has_cases(e: &Basic) -> bool {
    has_where(e, &|n| {
        matches!(n.head(), Head::Piecewise) || n.is_function(Function::DiracDelta)
    })
}
fn atoms_where(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> Vec<Basic> {
    e.atoms(Some(p))
}
fn factors(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
/// The value of an `Integer` node.
fn integer_of(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
/// `sign*e` for `sign = 1, -1`.
fn signed(sign: i64, e: &Basic) -> R {
    times(&int(sign), e)
}
/// The free symbols of `e` other than `x`.
fn parameters_of(e: &Basic, x: &Basic) -> BTreeSet<Basic> {
    let mut found: BTreeSet<Basic> = e.free_symbols();
    found.remove(x);
    found
}
fn checks_are_on() -> bool {
    crate::settings::settings().numerical_checks
}
fn in_order<T: PartialEq>(items: &mut Vec<T>, item: T) {
    if !items.contains(&item) {
        items.push(item);
    }
}

// ---------------------------------------------------------------------------

/// A proof that an integral diverges (`Divergence`).
///
/// `point` is where: a finite point of the range or `oo`, `-oo`; `side` the side
/// from which the range reaches it (`+` from above, the piece `(point, point +
/// delta)`; `-` from below; for a range which is a segment of the complex plane,
/// along it and against it); `kind` one of `singularity` (a point of the range
/// at which the integrand is not integrable), `growth` (an infinite end at which
/// it does not decay fast enough, without oscillating) and `oscillation` (an
/// infinite end at which it oscillates without decaying); `condition` the
/// statement on the parameters under which the proof holds (`true` when it holds
/// under the assumptions given); `reason` the leading behaviour which proves it,
/// in words.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Divergence {
    pub point: Basic,
    pub side: String,
    pub kind: String,
    pub condition: Basic,
    pub reason: String,
}

impl Divergence {
    pub fn new(point: Basic, side: &str, kind: &str, condition: Basic, reason: String) -> PolyResult<Divergence> {
        checked_side(side)?;
        if !KINDS.contains(&kind) {
            return Err(value_error(format!(
                "kind must be one of ('singularity', 'growth', 'oscillation'), got '{}'",
                kind
            )));
        }
        Ok(Divergence {
            point,
            side: side.to_string(),
            kind: kind.to_string(),
            condition,
            reason,
        })
    }
}

fn checked_side(side: &str) -> PolyResult<()> {
    if side != "+" && side != "-" {
        return Err(value_error(format!("side must be '+' or '-', got '{}'", side)));
    }
    Ok(())
}

/// `repr`.
impl fmt::Display for Divergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Divergence({} at {}", self.kind, self.point)?;
        if !is_infinity(&self.point) {
            write!(f, " from the {}", if self.side == "+" { "right" } else { "left" })?;
        }
        write!(f, ": {}", self.reason)?;
        if !is_true(&self.condition) {
            write!(f, "; where {}", self.condition)?;
        }
        write!(f, ")")
    }
}

/// A term `c*exp(lam*u)*u**alpha*log(u)**k` of the leading behaviour of a tail,
/// with the statements under which it is that term (`valid`) (`_Term`).
#[derive(Debug, Clone)]
struct Term {
    lam: Basic,
    coefficient: Basic,
    alpha: Basic,
    k: i64,
    valid: Basic,
}

/// The divergence of a tail: the condition, the kind, and the terms which
/// diverge (or the reason in words for the other proofs) (`_Verdict`).
#[derive(Debug, Clone)]
struct Verdict {
    condition: Basic,
    kind: &'static str,
    terms: Vec<Term>,
    reason: String,
}

impl Verdict {
    /// A verdict without a condition, by the reason in words.
    fn proved(kind: &'static str, reason: String) -> Verdict {
        Verdict {
            condition: true_(),
            kind,
            terms: Vec::new(),
            reason,
        }
    }
}

/// `e` with the replacements made and the rebuilt nodes evaluated (`_replaced`,
/// `_replaced_boolean`).
fn replaced(e: &Basic, rule: &Rule) -> R {
    crate::core::function::xreplace_evaluated(e, rule)
}

fn replaced_one(e: &Basic, old: &Basic, new: &Basic) -> R {
    let rule: Rule = [(old.clone(), new.clone())].into_iter().collect();
    replaced(e, &rule)
}

/// A share of the time limit of the settings (`_budget`).
fn budget(share: f64) -> Option<f64> {
    crate::settings::settings().timeout.map(|s| s * share)
}

fn ask(statement: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    if is_true(statement) {
        return Ok(Some(true));
    }
    if is_false(statement) {
        return Ok(Some(false));
    }
    Ok(attempt_within(budget(0.05), || {
        crate::assumptions::ask::ask(statement, assumptions, None)
    })?
    .flatten())
}

fn follows(statement: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(ask(statement, assumptions)? == Some(true))
}

// ---------------------------------------------------------------------------
// leading terms at h = 0+

/// Whether `e` has a power of a base in `h` whose exponent is not a number (the
/// core's series would have to know its sign) (`_symbolic_powers`).
fn symbolic_powers(e: &Basic, h: &Basic) -> bool {
    has_where(e, &|n| n.is_pow() && n.args()[0].has(h) && !is_number(&n.args()[1]))
}

fn proved_positive(c: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is_number(c) {
        return Ok(reliable_complex(c, 20, &[]).is_some_and(|(x, y)| y == 0.0 && x > 0.0));
    }
    follows(&gt(c, &zero())?, assumptions)
}

/// Whether the number `c` is not on the cut `(-oo, 0]` of the principal powers:
/// then `(c*(1 + o(1)))**n = c**n*(1 + o(1))` (`_off_the_cut`).
fn off_the_cut(c: &Basic) -> bool {
    is_number(c) && reliable_complex(c, 20, &[]).is_some_and(|(x, y)| y != 0.0 || x > 0.0)
}

/// Whether the number `c` is proved not zero (`Some(false)`: zero; `None`: not
/// decided).
fn nonzero_number(c: &Basic) -> Option<bool> {
    reliable_complex(c, 20, &[]).map(|v| v != (0.0, 0.0))
}

/// The top term `c*log(h)**k` of a coefficient of a leading term, a polynomial
/// in `log(h)` (`-2*log(h) + I*pi` gives `(-2, 1)`) (`_log_polynomial`).
fn log_polynomial(coefficient: &Basic, h: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    use crate::polys::polytools::Poly;
    if !coefficient.has(h) {
        return Ok(Some((coefficient.clone(), 0)));
    }
    let expanded: Basic = crate::core::function::expand_log(coefficient, true, true, false)?;
    let marker: Basic = Dummy::new("L", &[]).0;
    let moved: Basic = replaced_one(&expanded, &log(h)?, &marker)?;
    if moved.has(h) || has_bounds(&moved) {
        return Ok(None);
    }
    let (numerator, denominator) = as_numer_denom(&together(&moved)?)?;
    let gens: &[Basic] = std::slice::from_ref(&marker);
    let polynomials = || -> PolyResult<(Poly, Poly)> {
        Ok((
            Poly::new(&expand(&numerator)?, gens)?,
            Poly::new(&expand(&denominator)?, gens)?,
        ))
    };
    let (above, below) = match polynomials() {
        Ok(found) => found,
        Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::NotImplemented(_),
        ) => return Ok(None),
        Err(e) => return Err(e),
    };
    let (m, n) = (above.degree(0)?, below.degree(0)?);
    if m < 0 || n < 0 {
        return Ok(None);
    }
    let top: Basic = over(&above.LC()?, &below.LC()?)?;
    if top.has(h) || top == zero() {
        return Ok(None);
    }
    Ok(Some((top, m - n)))
}

fn core_leading(e: &Basic, h: &Basic) -> PolyResult<Option<Leading>> {
    let found = match attempt_within(budget(0.1), || crate::core::series::leadterm(e, h, None, &zero())) {
        Ok(found) => found,
        Err(
            PolyError::Pole(_)
            | PolyError::Value(_)
            | PolyError::NotImplemented(_)
            | PolyError::Type(_)
            | PolyError::ZeroDivision(_),
        ) => None,
        Err(e) => return Err(e),
    };
    let Some((coefficient, exponent)) = found else {
        return Ok(None);
    };
    if exponent.has(h) || !is_number(&exponent) || !yes(&exponent, Predicate::extended_real) {
        return Ok(None);
    }
    if has_undefined(&coefficient) || has_infinity(&coefficient) {
        return Ok(None);
    }
    Ok(log_polynomial(&coefficient, h)?.map(|(top, k)| (top, exponent, k)))
}

/// `(c, p, k)` with `e = c*h**p*log(h)**k*(1 + o(1))` as `h -> 0+`, `c` free of
/// `h`; `None` when not found. Powers with an exponent in the parameters are
/// taken factor by factor: `(b*(1 + o(1)))**n` is `b**n*(1 + o(1))` when `b =
/// c*h**p` has `c > 0` (`_leading`).
fn leading(e: &Basic, h: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Leading>> {
    if !e.has(h) {
        return Ok(Some((e.clone(), zero(), 0)));
    }
    if !symbolic_powers(e, h) {
        return core_leading(e, h);
    }
    if e.is_mul() {
        let (mut c, mut p, mut k): Leading = (Basic::one(), zero(), 0);
        for factor in e.args() {
            let Some(found) = leading(factor, h, assumptions)? else {
                return Ok(None);
            };
            c = times(&c, &found.0)?;
            p = plus(&p, &found.1)?;
            k += found.2;
        }
        return Ok(Some((c, p, k)));
    }
    if e.is_pow() && !e.args()[1].has(h) {
        let n: &Basic = &e.args()[1];
        let Some(base) = leading(&e.args()[0], h, assumptions)? else {
            return Ok(None);
        };
        if let Some(whole) = integer_of(n) {
            return Ok(Some((pow(&base.0, n)?, times(&base.1, n)?, base.2 * whole)));
        }
        if base.2 != 0 || !(off_the_cut(&base.0) || proved_positive(&base.0, assumptions)?) {
            return Ok(None);
        }
        return Ok(Some((pow(&base.0, n)?, times(&base.1, n)?, 0)));
    }
    Ok(None)
}

/// Whether `e/(c*h**p*log(h)**k)` is near 1 at `h = 10**-8` and `10**-16` (an
/// expression without parameters; `true` when the numerical checks are off or
/// the values cannot be computed) (`_checked_leading`).
fn checked_leading(e: &Basic, h: &Basic, found: &Leading) -> PolyResult<bool> {
    if !checks_are_on() || !parameters_of(e, h).is_empty() {
        return Ok(true);
    }
    let (c, p, k) = found;
    let form: Basic = times(&times(c, &pow(h, p)?)?, &pow(&log(h)?, &int(*k))?)?;
    let ratio: Basic = over(e, &form)?;
    for power in [8usize, 16] {
        let at: Basic = Basic::rational(Int::ONE, Int::from(10).pow(power))?;
        let Some((x, y)) = reliable_complex(&ratio, 15, &[(h.clone(), at)]) else {
            return Ok(true);
        };
        if power == 16 && (x - 1.0).hypot(y) > 0.5 {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// the exponential terms of a tail

fn linear_slope(argument: &Basic, u: &Basic) -> PolyResult<Option<Basic>> {
    let slope: Basic = diff(argument, u)?;
    Ok(if slope.has(u) || slope == zero() {
        None
    } else {
        Some(slope)
    })
}

/// `g` with its sines, cosines and hyperbolic functions of arguments linear in
/// `u` written as exponentials (`_as_exponentials`).
fn as_exponentials(g: &Basic, u: &Basic) -> R {
    let mut rule: Rule = HashMap::new();
    let wanted = |n: &Basic| {
        matches!(
            n.head(),
            Head::Function(Function::Sin | Function::Cos | Function::Sinh | Function::Cosh)
        )
    };
    for node in atoms_where(g, &wanted) {
        let argument: &Basic = &node.args()[0];
        if !argument.has(u) || linear_slope(argument, u)?.is_none() {
            continue;
        }
        let circular: bool = node.is_function(Function::Sin) || node.is_function(Function::Cos);
        let (above, below) = if circular {
            (
                exp(&times(&i_unit(), argument)?)?,
                exp(&times(&neg(&i_unit())?, argument)?)?,
            )
        } else {
            (exp(argument)?, exp(&neg(argument)?)?)
        };
        let written: Basic = if node.is_function(Function::Sin) {
            over(&minus(&above, &below)?, &times(&int(2), &i_unit())?)?
        } else if node.is_function(Function::Sinh) {
            over(&minus(&above, &below)?, &int(2))?
        } else {
            over(&plus(&above, &below)?, &int(2))?
        };
        rule.insert(node, written);
    }
    if rule.is_empty() {
        return Ok(g.clone());
    }
    replaced(g, &rule)
}

/// `g` as `sum(exp(lam*u)*R)` over distinct `lam` (as expressions), each `R`
/// free of exponentials of arguments linear in `u`; `None` when such an
/// exponential is not a factor of a term of the expanded sum (`1/cosh(u)`,
/// `log(1 + exp(u))`). The exponentials are placeholders during the expansion,
/// which would otherwise multiply out denominators with exponentials in them
/// (`_exponential_terms`).
fn exponential_terms(g: &Basic, u: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let written: Basic = as_exponentials(g, u)?;
    let mut placeholders: Rule = HashMap::new();
    let mut data: HashMap<Basic, (Basic, Basic)> = HashMap::new();
    for node in atoms_where(&written, &|n| n.is_function(Function::Exp) && n.has(u)) {
        let argument: &Basic = &node.args()[0];
        let Some(slope) = linear_slope(argument, u)? else {
            continue;
        };
        let offset: Basic = expand(&minus(argument, &times(&slope, u)?)?)?;
        if offset.has(u) {
            continue;
        }
        let marker: Basic = Dummy::new("E", &[]).0;
        placeholders.insert(node.clone(), marker.clone());
        data.insert(marker, (slope, offset));
    }
    let expanded: Basic = expand(&replaced(&written, &placeholders)?)?;
    // (the groups in the order of their first terms)
    let mut groups: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for term in terms_of(&expanded) {
        let mut lam: Basic = zero();
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors(&term) {
            if let Some((slope, offset)) = data.get(&factor) {
                lam = plus(&lam, slope)?;
                rest.push(exp(offset)?);
                continue;
            }
            let power: Option<&(Basic, Basic)> =
                if factor.is_pow() && integer_of(&factor.args()[1]).is_some_and(|n| n > 0) {
                    data.get(&factor.args()[0])
                } else {
                    None
                };
            if let Some((slope, offset)) = power {
                let n: &Basic = &factor.args()[1];
                lam = plus(&lam, &times(slope, n)?)?;
                rest.push(exp(&times(offset, n)?)?);
            } else if has_where(&factor, &|n| data.contains_key(n)) {
                return Ok(None);
            } else {
                rest.push(factor);
            }
        }
        lam = expand(&lam)?;
        let product: Basic = mul(&rest)?;
        match groups.iter_mut().find(|(known, _)| *known == lam) {
            Some((_, members)) => members.push(product),
            None => groups.push((lam, vec![product])),
        }
    }
    let mut terms: Vec<(Basic, Basic)> = Vec::new();
    for (lam, members) in groups {
        let total: Basic = add(&members)?;
        if total != zero() {
            terms.push((lam, total));
        }
    }
    Ok(Some(terms))
}

/// `Ne(e, 0)` without the factors which are never zero: numbers proved not
/// zero, exponentials, and powers of such numbers (`2**n`); a factor with an
/// integer exponent becomes its base (`Ne(b, 0)` for `1/b`, where the term is
/// not defined); `false` when a factor is a number not proved to be different
/// from 0, since `Ne` would decide it by a numerical value (`_not_zero`).
fn not_zero(e: &Basic) -> R {
    let mut statements: Vec<Basic> = Vec::new();
    for factor in factors(e) {
        let mut base: Basic = factor;
        while base.is_pow() && is_integer_class(&base.args()[1]) && base.args()[1] != zero() {
            // a negative power: zero nowhere, infinite where its base is 0
            base = base.args()[0].clone();
        }
        if base.is_function(Function::Exp) {
            continue;
        }
        let number: &Basic = if base.is_pow() && is_number(&base.args()[0]) {
            &base.args()[0]
        } else {
            &base
        };
        if is_number(number) {
            if nonzero_number(number) != Some(true) {
                // a number not proved to be zero or not: the statement is
                // not trusted (false keeps every use of it on the safe side)
                return Ok(false_());
            }
            continue;
        }
        statements.push(ne(&base, &zero())?);
    }
    Ok(and_(&statements))
}

/// The leading term of `R` at `u = oo`, with the statements under which it is
/// the leading term (`_amplitude`).
fn amplitude(lam: &Basic, r: &Basic, u: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Term>> {
    let h: Basic = Dummy::new("h", &[(Predicate::positive, true)]).0;
    let inverse: Basic = over(&Basic::one(), &h)?;
    let (constant, varying) = as_independent(r, u, false)?;
    let (coefficient, p, k, valid) = if parameters_of(&varying, u).is_empty() {
        // R = constant*S(u) with S free of parameters: R vanishes exactly
        // where the constant does
        let inverted: Basic = replaced_one(&varying, u, &inverse)?;
        let Some(found) = leading(&inverted, &h, assumptions)? else {
            return Ok(None);
        };
        if !checked_leading(&inverted, &h, &found)? || nonzero_number(&found.0) != Some(true) {
            return Ok(None);
        }
        (times(&constant, &found.0)?, found.1, found.2, true_())
    } else {
        let inverted: Basic = replaced_one(r, u, &inverse)?;
        let Some(found) = leading(&inverted, &h, assumptions)? else {
            return Ok(None);
        };
        let (numerator, denominator) = as_numer_denom(&together(&found.0)?)?;
        // the leading term computed is the leading term where neither its
        // numerator nor its denominator vanishes, and its exponent is defined
        let exponent_denominator: Basic = as_numer_denom(&together(&found.1)?)?.1;
        let valid: Basic = and_(&[
            not_zero(&numerator)?,
            not_zero(&denominator)?,
            not_zero(&exponent_denominator)?,
        ]);
        (found.0, found.1, found.2, valid)
    };
    if is_number(&p) && !re(&p)?.is_rational_class() {
        // an exponent whose real part is not a rational number: its
        // comparisons with 0 and -1 would rest on a numerical value
        return Ok(None);
    }
    // R(u) = c*h**p*log(h)**k with h = 1/u: c*(-1)**k*u**(-p)*log(u)**k
    let sign: i64 = if k.rem_euclid(2) == 0 { 1 } else { -1 };
    Ok(Some(Term {
        lam: lam.clone(),
        coefficient: times(&coefficient, &int(sign))?,
        alpha: neg(&p)?,
        k,
        valid,
    }))
}

/// The terms with their numerical data proved: a coefficient which is a number
/// proved not zero (a term proved zero is dropped), the real part of a numerical
/// `lam` either structurally `0` or of a proved sign, and two numerical `lam`
/// proved different; `None` when a hidden zero could decide the verdict
/// (`sin(1)**2 + cos(1)**2 - 1`) (`_decided_numbers`).
fn decided_numbers(amplitudes: Vec<Term>) -> PolyResult<Option<Vec<Term>>> {
    let mut kept: Vec<Term> = Vec::new();
    for term in amplitudes {
        if is_number(&term.coefficient) {
            match nonzero_number(&term.coefficient) {
                None => return Ok(None),
                Some(false) => continue,
                Some(true) => {}
            }
        }
        if is_number(&term.lam) {
            let real: Basic = re(&term.lam)?;
            if real != zero() && !real.is_rational_class() && nonzero_number(&real) != Some(true) {
                return Ok(None);
            }
        }
        kept.push(term);
    }
    for (i, first) in kept.iter().enumerate() {
        for second in &kept[i + 1..] {
            let difference: Basic = expand(&minus(&first.lam, &second.lam)?)?;
            if is_number(&difference) && nonzero_number(&difference) != Some(true) {
                return Ok(None);
            }
        }
    }
    Ok(Some(kept))
}

/// `(re(alpha), k) >= (0, 0)` (`_strong`).
fn strong(term: &Term) -> R {
    let alpha: Basic = re(&term.alpha)?;
    if term.k >= 0 {
        ge(&alpha, &zero())
    } else {
        gt(&alpha, &zero())
    }
}

/// The statement that the term is bad (see the module documentation) (`_bad`).
fn bad(term: &Term) -> R {
    let zero: Basic = zero();
    let lam_real: Basic = re(&term.lam)?;
    let alpha_real: Basic = re(&term.alpha)?;
    let oscillating: Basic = strong(term)?;
    let level: Basic = if term.k >= 0 {
        ge(&alpha_real, &int(-1))?
    } else if term.k == -1 {
        or_(&[gt(&alpha_real, &int(-1))?, eq(&term.alpha, &int(-1))?])
    } else {
        gt(&alpha_real, &int(-1))?
    };
    if is_true(&oscillating) {
        // every term with re(lam) = 0 is bad (lam = 0 included: level holds too)
        return ge(&lam_real, &zero);
    }
    let growing: Basic = gt(&lam_real, &zero)?;
    if is_false(&level) {
        return Ok(growing);
    }
    let constant: Basic = eq(&term.lam, &zero)?;
    if is_true(&level) && is_false(&oscillating) {
        return Ok(or_(&[growing, constant]));
    }
    Ok(or_(&[
        growing,
        and_(&[eq(&lam_real, &zero)?, oscillating]),
        and_(&[constant, level]),
    ]))
}

/// The relations of a condition written with the numbers on the right and no
/// leading minus sign: `re(v) <= 7` for `re(v) - 7 <= 0` (`_tidy`).
fn tidy(condition: &Basic) -> R {
    let mut rule: Rule = HashMap::new();
    for node in atoms_where(condition, &|n| matches!(n.head(), Head::Relational(_))) {
        let Head::Relational(given) = node.head() else {
            continue;
        };
        let mut op: RelOp = *given;
        let difference: Basic = expand(&minus(&node.args()[0], &node.args()[1])?)?;
        let (mut constant, mut rest) = as_coeff_add(&difference);
        if rest == zero() {
            continue;
        }
        if crate::core::printing::could_extract_minus_sign(&rest) {
            rest = neg(&rest)?;
            constant = neg(&constant)?;
            op = op.reversed();
        }
        let written: Basic = evaluate_relation(op, &rest, &neg(&constant)?)?;
        rule.insert(node, written);
    }
    if rule.is_empty() {
        return Ok(condition.clone());
    }
    replaced(condition, &rule)
}

/// The condition decided or simplified under the assumptions: `true`, `None`
/// for `false`, or the simplest form found (`_simplified`).
fn simplified(condition: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    if is_false(condition) {
        return Ok(None);
    }
    match ask(condition, assumptions)? {
        Some(false) => return Ok(None),
        Some(true) => return Ok(Some(true_())),
        None => {}
    }
    let simpler: Option<Basic> = attempt_within(budget(0.05), || {
        crate::assumptions::refine::simplify(condition, &[], None, 1.7, false, true)
    })?;
    if let Some(simpler) = simpler.filter(|s| is_boolean(s) && !is_true(s)) {
        if is_false(&simpler) {
            return Ok(None);
        }
        return Ok(Some(tidy(&simpler)?));
    }
    Ok(Some(tidy(condition)?))
}

/// The statement that some coefficient is not zero: `true` when a number among
/// them is proved not zero (`None` when a number is not decided), `Ne(p, 0)` for
/// one of the parameters when the coefficients are linear forms in them with
/// numerical coefficients of full rank (their only common zero is the origin: `b
/// + I*a` and `b - I*a`), the disjunction of the `Ne(c, 0)` otherwise
/// (`_nonzero`).
fn nonzero(coefficients: &[Basic]) -> PolyResult<Option<Basic>> {
    let mut symbolic: Vec<&Basic> = Vec::new();
    for c in coefficients {
        if !is_number(c) {
            symbolic.push(c);
            continue;
        }
        match nonzero_number(c) {
            None => return Ok(None),
            Some(true) => return Ok(Some(true_())),
            Some(false) => {}
        }
    }
    if symbolic.is_empty() {
        return Ok(None);
    }
    let names: BTreeSet<Basic> = symbolic.iter().flat_map(|c| c.free_symbols()).collect();
    let mut parameters: Vec<Basic> = names.into_iter().collect();
    parameters.sort_by_key(name_of);
    let direct: Basic = or_(&symbolic
        .iter()
        .map(|c| ne(c, &zero()))
        .collect::<PolyResult<Vec<Basic>>>()?);
    if parameters.is_empty() || symbolic.len() < parameters.len() {
        return Ok(Some(direct));
    }
    let zeros: Rule = parameters.iter().map(|p| (p.clone(), zero())).collect();
    let mut entries: Vec<Basic> = Vec::new();
    for c in &symbolic {
        if replaced(c, &zeros)? != zero() {
            return Ok(Some(direct));
        }
        let row: Vec<Basic> = parameters.iter().map(|p| diff(c, p)).collect::<PolyResult<_>>()?;
        if !row.iter().all(is_number) {
            return Ok(Some(direct));
        }
        entries.extend(row);
    }
    let rank: Option<usize> = attempt_within(budget(0.02), || {
        let matrix = crate::matrices::dense::ExprMatrix::new(symbolic.len(), parameters.len(), entries)?;
        crate::matrices::linalg::rank(&matrix)
    })?;
    if rank != Some(parameters.len()) {
        return Ok(Some(direct));
    }
    Ok(Some(or_(&parameters
        .iter()
        .map(|p| ne(p, &zero()))
        .collect::<PolyResult<Vec<Basic>>>()?)))
}

fn name_of(s: &Basic) -> String {
    Symbol(s.clone()).name().to_string()
}

/// For a trigonometric polynomial with constant coefficients (every `lam`
/// imaginary, every `R` free of `u`), whose integral diverges exactly where it
/// is not identically zero: that statement, factor by factor (a product of
/// trigonometric polynomials vanishes identically only where one of them does).
/// `None` for other tails (`_trigonometric_condition`).
fn trigonometric_condition(g: &Basic, u: &Basic, terms: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    for (lam, r) in terms {
        if r.has(u) || !is_number(lam) || !is_true(&eq(&re(lam)?, &zero())?) {
            return Ok(None);
        }
    }
    let mut statements: Vec<Basic> = Vec::new();
    for factor in factors(g) {
        let base: Basic = if factor.is_pow() && integer_of(&factor.args()[1]).is_some_and(|n| n > 0) {
            factor.args()[0].clone()
        } else {
            factor
        };
        let coefficients: Vec<Basic> = if !base.has(u) {
            vec![base]
        } else {
            match exponential_terms(&base, u)? {
                Some(parts) if !parts.iter().any(|(_, r)| r.has(u)) => parts.into_iter().map(|(_, r)| r).collect(),
                _ => return Ok(None),
            }
        };
        let Some(statement) = nonzero(&coefficients)? else {
            return Ok(None);
        };
        statements.push(statement);
    }
    Ok(Some(and_(&statements)))
}

/// The verdict of the theorem of the module documentation on `int^oo g`;
/// `restore` maps the dummies of the parameters known real back to them
/// (`_exponential_verdict`).
fn exponential_verdict(g: &Basic, u: &Basic, assumptions: &[Basic], restore: &Rule) -> PolyResult<Option<Verdict>> {
    let terms: Vec<(Basic, Basic)> = attempt_within(budget(0.1), || exponential_terms(g, u))?
        .flatten()
        .unwrap_or_default();
    if terms.is_empty() {
        return Ok(None);
    }
    let mut found: Vec<Term> = Vec::new();
    for (lam, r) in &terms {
        if has_cases(r) {
            return Ok(None);
        }
        let Some(term) = amplitude(lam, r, u, assumptions)? else {
            return Ok(None);
        };
        found.push(term);
    }
    let amplitudes: Vec<Term> = decided_numbers(found)?.unwrap_or_default();
    if amplitudes.is_empty() {
        return Ok(None);
    }
    let mut statements: Vec<Basic> = Vec::new();
    for (i, first) in amplitudes.iter().enumerate() {
        for second in &amplitudes[i + 1..] {
            let difference: Basic = expand(&minus(&first.lam, &second.lam)?)?;
            if is_number(&difference) && difference != zero() {
                continue;
            }
            statements.push(ne(&difference, &zero())?);
        }
    }
    statements.extend(amplitudes.iter().map(|term| term.valid.clone()));
    let mut divergent: Vec<Basic> = Vec::new();
    for term in &amplitudes {
        divergent.push(replaced(&and_(&[not_zero(&term.coefficient)?, bad(term)?]), restore)?);
    }
    let stated: Basic = match trigonometric_condition(g, u, &terms)? {
        Some(trigonometric) => trigonometric,
        None => {
            statements.push(or_(&divergent));
            and_(&statements)
        }
    };
    let Some(condition) = simplified(&replaced(&stated, restore)?, assumptions)? else {
        return Ok(None);
    };
    let mut culprits: Vec<Term> = Vec::new();
    for (term, statement) in amplitudes.into_iter().zip(&divergent) {
        if ask(statement, assumptions)? != Some(false) {
            culprits.push(term);
        }
    }
    if culprits.is_empty() {
        return Ok(None);
    }
    let mut oscillating: bool = true;
    for term in &culprits {
        if !(is_true(&eq(&re(&term.lam)?, &zero())?) && is_true(&ne(&term.lam, &zero())?)) {
            oscillating = false;
            break;
        }
    }
    Ok(Some(Verdict {
        condition,
        kind: if oscillating { "oscillation" } else { "growth" },
        terms: culprits,
        reason: String::new(),
    }))
}

fn numeric_sign(e: &Basic, u: &Basic, value: &Basic) -> Option<f64> {
    let (x, y) = reliable_complex(e, 15, &[(u.clone(), value.clone())])?;
    if y != 0.0 || x == 0.0 {
        None
    } else {
        Some(x)
    }
}

/// The weights `u` and `u*log(u)` of the comparisons, with their texts.
fn weights(u: &Basic) -> PolyResult<[(Basic, &'static str); 2]> {
    Ok([(u.clone(), "u"), (times(u, &log(u)?)?, "u*log(u)")])
}

/// `w*g(u) -> L` for the weights `w = u` and `u*log(u)`, with `L` a number not
/// zero or one of `oo`, `-oo`, `I*oo`, `-I*oo`: the real (or imaginary) part of
/// `w*g` has then eventually the sign of that of `L` and is at least half of it
/// (or tends to infinity), so that part of `g` is of one sign and at least of the
/// order of `1/w`, whose integral diverges. The flag says that `u*log(u)*g(u) ->
/// 0`: the real and imaginary parts then tend to 0 too, and their comparisons
/// can give nothing (`_direct_comparison`).
fn direct_comparison(g: &Basic, u: &Basic) -> PolyResult<(Option<Verdict>, bool)> {
    let sample_point: Basic = int(1_000_000_000_000);
    for (weight, text) in weights(u)? {
        let weighted: Basic = times(&weight, g)?;
        let Some(found) = attempt_within(budget(0.05), || limit_at_oo(&weighted, u))? else {
            return Ok((None, false));
        };
        if !found.free_symbols().is_empty() || has_undefined(&found) {
            return Ok((None, false));
        }
        if found == zero() {
            continue;
        }
        let expected: (f64, f64) = if found == oo() {
            (1.0, 0.0)
        } else if found == minus_oo() {
            (-1.0, 0.0)
        } else if found == times(&i_unit(), &oo())? {
            (0.0, 1.0)
        } else if found == times(&neg(&i_unit())?, &oo())? {
            (0.0, -1.0)
        } else if is_number(&found) && !has_infinity(&found) {
            match reliable_complex(&found, 20, &[]) {
                Some(value) if value != (0.0, 0.0) => value,
                _ => return Ok((None, false)),
            }
        } else {
            return Ok((None, false));
        };
        if checks_are_on() {
            if let Some(sample) = reliable_complex(&weighted, 15, &[(u.clone(), sample_point.clone())]) {
                // the part of L which is not zero has the sign of L's at the
                // sample point (a failed limit would show here)
                if expected.0 != 0.0 && sample.0 * expected.0 < 0.0 {
                    return Ok((None, false));
                }
                if expected.0 == 0.0 && sample.1 * expected.1 < 0.0 {
                    return Ok((None, false));
                }
            }
        }
        let reason: String = format!("{}*g(u) -> {} as u -> oo", text, found);
        return Ok((Some(Verdict::proved("growth", reason)), false));
    }
    Ok((None, true))
}

/// Comparison of `g`, then of its real and imaginary parts, with `1/u` and
/// `1/(u*log(u))` by Gruntz's limits, for `g` without parameters
/// (`_comparison_verdict`).
fn comparison_verdict(g: &Basic, u: &Basic) -> PolyResult<Option<Verdict>> {
    use crate::functions::elementary::complexes::{as_real_imag, im};
    if !parameters_of(g, u).is_empty() {
        return Ok(None);
    }
    let (direct, vanishing) = direct_comparison(g, u)?;
    if direct.is_some() || vanishing {
        return Ok(direct);
    }
    let parts: Option<(Basic, Basic)> = attempt_within(budget(0.05), || match as_real_imag(g, true, None)? {
        Some(parts) => Ok(parts),
        None => Ok((re(g)?, im(g)?)),
    })?;
    let Some(parts) = parts else {
        return Ok(None);
    };
    for (name, part) in [("re", &parts.0), ("im", &parts.1)] {
        if *part == zero() || has_bounds(part) {
            continue;
        }
        for (weight, text) in weights(u)? {
            let weighted: Basic = times(&weight, part)?;
            let found: Option<Basic> = attempt_within(budget(0.05), || limit_at_oo(&weighted, u))?;
            let Some(found) = found.filter(|l| l.free_symbols().is_empty() && !has_undefined(l)) else {
                // no limit (or none found): the weight log(u) does not help
                break;
            };
            if found == zero() {
                continue;
            }
            let sign: f64 = if found == oo() {
                1.0
            } else if found == minus_oo() {
                -1.0
            } else {
                match reliable_complex(&found, 20, &[]) {
                    Some((x, y)) if y == 0.0 && x != 0.0 => x.signum(),
                    _ => continue,
                }
            };
            if checks_are_on()
                && numeric_sign(&weighted, u, &int(1_000_000_000_000)).is_some_and(|sample| sample * sign < 0.0)
            {
                continue;
            }
            let reason: String = format!("{}*{}(g(u)) -> {} as u -> oo", text, name, found);
            return Ok(Some(Verdict::proved("growth", reason)));
        }
    }
    Ok(None)
}

fn tail_verdict(g: &Basic, u: &Basic, assumptions: &[Basic], restore: &Rule) -> PolyResult<Option<Verdict>> {
    if let Some(found) = exponential_verdict(g, u, assumptions, restore)? {
        return Ok(Some(found));
    }
    comparison_verdict(g, u)
}

// ---------------------------------------------------------------------------
// the points of the range

/// Whether `x` is the only free symbol of `f`.
fn only_in(f: &Basic, x: &Basic) -> bool {
    let symbols: BTreeSet<Basic> = f.free_symbols();
    symbols.len() == 1 && symbols.contains(x)
}

/// The beginning of the reason of [`periodic_verdict`].
const PERIODIC: &str = "the integrand is periodic";

/// A periodic integrand without parameters, not zero almost everywhere
/// (`_periodic_verdict`).
fn periodic_verdict(f: &Basic, x: &Basic) -> PolyResult<Option<Verdict>> {
    if !only_in(f, x) || has_cases(f) {
        return Ok(None);
    }
    let period: Option<Basic> =
        attempt_within(budget(0.1), || crate::calculus::util::periodicity(f, x, true))?.flatten();
    let Some(period) = period.filter(|p| *p != zero() && is_number(p)) else {
        return Ok(None);
    };
    let shifted: Option<Basic> = attempt_within(budget(0.05), || {
        simplify(&minus(&replaced_one(f, x, &plus(x, &period)?)?, f)?)
    })?;
    if shifted != Some(zero()) {
        return Ok(None);
    }
    for (p, q) in [(3, 7), (5, 11)] {
        let point: Basic = times(&Basic::from_rational(crate::numbers::rat(p, q)), &period)?;
        match reliable_complex(f, 20, &[(x.clone(), point)]) {
            Some((a, b)) if (a, b) != (0.0, 0.0) && a.hypot(b).is_finite() => {}
            _ => return Ok(None),
        }
    }
    Ok(Some(Verdict::proved(
        "oscillation",
        format!("{} with period {} and not zero", PERIODIC, period),
    )))
}

fn sign_of_side(side: &str) -> i64 {
    if side == "+" {
        1
    } else {
        -1
    }
}

/// `g(u)` with `int f(x) dx` near the point the tail `int^oo g(u) du` (up to a
/// constant factor) (`_tail_of`).
fn tail_of(f: &Basic, x: &Basic, point: &Basic, side: &str, direction: &Basic, u: &Basic) -> R {
    if *point == oo() {
        return replaced_one(f, x, u);
    }
    if *point == minus_oo() {
        return replaced_one(f, x, &neg(u)?);
    }
    let step: Basic = over(&signed(sign_of_side(side), direction)?, u)?;
    over(&replaced_one(f, x, &plus(point, &step)?)?, &pow(u, &int(2))?)
}

fn substitution_text(x: &Basic, point: &Basic, side: &str, direction: &Basic) -> PolyResult<String> {
    if *point == oo() {
        return Ok(format!("u = {}", x));
    }
    if *point == minus_oo() {
        return Ok(format!("u = {}", neg(x)?));
    }
    let form: Basic = over(&signed(sign_of_side(side), direction)?, &minus(x, point)?)?;
    Ok(format!("u = {}", form))
}

/// The term `c*exp(lam*u)*u**alpha*log(u)**k` of `g` as a function of `x`: that
/// of `f` itself, `f(x) = g(u)*u**2` at a finite point (`_asymptotic_form`).
fn asymptotic_form(term: &Term, x: &Basic, point: &Basic, side: &str, direction: &Basic, restore: &Rule) -> R {
    let (exponential, base, power, logarithm) = if is_infinity(point) {
        let u: Basic = if *point == oo() { x.clone() } else { neg(x)? };
        let logarithm: Basic = log(&u)?;
        (times(&term.lam, &u)?, u, term.alpha.clone(), logarithm)
    } else {
        let s: Basic = over(&signed(sign_of_side(side), &minus(x, point)?)?, direction)?;
        let logarithm: Basic = neg(&log(&s)?)?;
        (over(&term.lam, &s)?, s, minus(&neg(&term.alpha)?, &int(2))?, logarithm)
    };
    let form: Basic = times(&term.coefficient, &exp(&exponential)?)?;
    let form: Basic = times(&form, &pow(&base, &power)?)?;
    replaced(&times(&form, &pow(&logarithm, &int(term.k))?)?, restore)
}

fn reason_of(
    x: &Basic,
    point: &Basic,
    side: &str,
    direction: &Basic,
    verdict: &Verdict,
    restore: &Rule,
) -> PolyResult<String> {
    if !verdict.terms.is_empty() {
        let forms: Vec<Basic> = verdict
            .terms
            .iter()
            .map(|term| asymptotic_form(term, x, point, side, direction, restore))
            .collect::<PolyResult<_>>()?;
        if forms.len() == 1 {
            return Ok(format!("the integrand is asymptotic to {}", forms[0]));
        }
        if is_infinity(point) {
            return Ok(format!("the integrand is asymptotic to {}", add(&forms)?));
        }
        let shown: Vec<String> = forms.iter().map(|form| form.to_string()).collect();
        return Ok(format!("the integrand is asymptotic to one of {}", shown.join(", ")));
    }
    if verdict.reason.starts_with(PERIODIC) {
        return Ok(verdict.reason.clone());
    }
    Ok(format!(
        "with {} and g(u) du the integrand, {}",
        substitution_text(x, point, side, direction)?,
        verdict.reason
    ))
}

/// Dummies for the parameters known real under the assumptions, with their
/// signs where known, and the map back (`_real_parameters`).
fn real_parameters(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<(Rule, Rule)> {
    let mut forward: Rule = HashMap::new();
    let mut restore: Rule = HashMap::new();
    let mut symbols: Vec<Basic> = parameters_of(f, x).into_iter().collect();
    symbols.sort_by_key(name_of);
    for s in symbols {
        if yes(&s, Predicate::extended_real) || !follows(&element_of_reals(&s)?, assumptions)? {
            continue;
        }
        let known: Predicate = if follows(&gt(&s, &zero())?, assumptions)? {
            Predicate::positive
        } else if follows(&gt(&zero(), &s)?, assumptions)? {
            Predicate::negative
        } else {
            Predicate::real
        };
        let dummy: Basic = Dummy::new(&name_of(&s), &[(known, true)]).0;
        forward.insert(s.clone(), dummy.clone());
        restore.insert(dummy, s);
    }
    Ok((forward, restore))
}

/// A proof that the integral of `f` diverges at `point`, approached from `side`
/// (`+`: the piece `(point, point + delta)`; `-`: `(point - delta, point)`;
/// along `direction`, 1 by default in the Python, for a segment of the complex
/// plane), or `None`. `oo` is approached from `-`, `-oo` from `+`
/// (`local_divergence`).
pub fn local_divergence(
    f: &Basic,
    x: &Basic,
    point: &Basic,
    side: &str,
    assumptions: &[Basic],
    direction: &Basic,
) -> PolyResult<Option<Divergence>> {
    checked_side(side)?;
    if (*point == oo() && side != "-") || (*point == minus_oo() && side != "+") {
        return Err(value_error("oo is approached from below, -oo from above".to_string()));
    }
    let (forward, restore) = real_parameters(f, x, assumptions)?;
    let u: Basic = Dummy::new("u", &[(Predicate::positive, true)]).0;
    let g: Basic = tail_of(
        &replaced(f, &forward)?,
        x,
        &replaced(point, &forward)?,
        side,
        &replaced(direction, &forward)?,
        &u,
    )?;
    let infinite: bool = is_infinity(point);
    let mut verdict: Option<Verdict> = None;
    if infinite {
        verdict = periodic_verdict(f, x)?;
    } else if let Some((c, m)) = root_object_pole(f, x, point)? {
        // f = c*(x - p)**(-m)*(1 + o(1)), so g(u) = c*(sign*d)**(-m)*u**(m - 2)*(1 + o(1)): a bad term
        let step: Basic = signed(sign_of_side(side), direction)?;
        let term: Term = Term {
            lam: zero(),
            coefficient: times(&c, &pow(&step, &int(-m))?)?,
            alpha: int(m - 2),
            k: 0,
            valid: true_(),
        };
        verdict = Some(Verdict {
            condition: true_(),
            kind: "singularity",
            terms: vec![term],
            reason: String::new(),
        });
    }
    if verdict.is_none() {
        verdict = attempt_within(budget(0.4), || tail_verdict(&g, &u, assumptions, &restore))?.flatten();
    }
    let Some(verdict) = verdict else {
        return Ok(None);
    };
    let kind: &str = if infinite { verdict.kind } else { "singularity" };
    let reason: String = reason_of(x, point, side, direction, &verdict, &restore)?;
    Ok(Some(Divergence::new(
        point.clone(),
        side,
        kind,
        verdict.condition,
        reason,
    )?))
}

/// `(c, m)` with `f` asymptotic to `c*(x - point)**(-m)`, `m >= 1`, when `f` is a
/// rational function of `x` with rational coefficients and `point` a root object
/// (`CRootOf`, `IndexedRoot`) at which it has a pole; `None` otherwise. The value
/// of `f` there is the reciprocal of a hidden zero, which evaluates to a large
/// finite number, and the series there does not see the zero `M(point)` of the
/// minimal polynomial `M` of the point (known bugs, batch 39: the divergent
/// integral of `1/(x**3 - 3*x + 1)` over `(0, 1)` had no proof). Exactly: with
/// `f = N/D` in lowest terms and `D = M**m*R`, `M` not dividing `R`, `c =
/// N(point)/(M'(point)**m*R(point))`, not zero (`_root_object_pole`).
fn root_object_pole(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let symbols: BTreeSet<Basic> = f.free_symbols();
    if symbols.len() != 1 || !symbols.contains(x) || !is_number(point) {
        return Ok(None);
    }
    let Some((minimal, _)) = crate::polys::roots::polynomial_root(point)? else {
        return Ok(None);
    };
    let found = match leading_at_root(f, x, point, &minimal) {
        Ok(found) => found,
        // (the errors after which the Python gives up)
        Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_)) => None,
        Err(e) => return Err(e),
    };
    let Some((c, m)) = found else {
        return Ok(None);
    };
    Ok(reliable_complex(&c, 15, &[])
        .filter(|value| *value != (0.0, 0.0))
        .map(|_| (c, m)))
}

/// The coefficient and the order of [`root_object_pole`], `minimal` the minimal
/// polynomial of the point.
fn leading_at_root(f: &Basic, x: &Basic, point: &Basic, minimal: &Poly) -> PolyResult<Option<(Basic, i64)>> {
    let of_x: &[Basic] = std::slice::from_ref(x);
    let rational = |p: &Poly| -> bool {
        let domain = &p.domain;
        domain.params.is_empty() && !domain.ex && domain.algebraic.is_none()
    };
    let (numerator, denominator) = as_numer_denom(&crate::polys::polytools::cancel(f, &[])?)?;
    let (n, mut d) = (Poly::new(&numerator, of_x)?, Poly::new(&denominator, of_x)?);
    let in_x: Basic = minimal
        .as_expr()?
        .xreplace(&HashMap::from([(minimal.gens[0].clone(), x.clone())]));
    let big_m: Poly = Poly::new(&in_x, of_x)?;
    if !rational(&n) || !rational(&d) || big_m.degree(0)? < 1 {
        return Ok(None);
    }
    let mut m: i64 = 0;
    while d.rem(&big_m)?.is_zero() {
        d = d.quo(&big_m)?;
        m += 1;
    }
    if m == 0 {
        return Ok(None);
    }
    let mut values: Vec<Basic> = Vec::new();
    for polynomial in [&n, &big_m.diff(0), &d] {
        match polynomial.eval(0, point)? {
            PolyOrExpr::Expr(value) => values.push(value),
            PolyOrExpr::Poly(_) => return Ok(None),
        }
    }
    let c: Basic = over(&values[0], &times(&pow(&values[1], &int(m))?, &values[2])?)?;
    Ok(Some((c, m)))
}

/// Whether `f` has a finite value at `point` (a point where it is continuous:
/// no proof of divergence is looked for there). A pole at a root object is seen
/// exactly ([`root_object_pole`]) (`_finite_at`).
fn finite_at(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<bool> {
    if root_object_pole(f, x, point)?.is_some() {
        return Ok(false);
    }
    let value: Option<Basic> = attempt_within(budget(0.02), || replaced_one(f, x, point))?;
    Ok(value.is_some_and(|v| !has_undefined(&v) && !has_infinity(&v) && yes(&v, Predicate::finite)))
}

/// Whether `p` lies strictly inside the range from `a` to `b` (`_inside`).
fn inside(p: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let statement: Basic = match (*a == minus_oo(), *b == oo()) {
        (true, true) => element_of_reals(p)?,
        (true, false) => and_(&[element_of_reals(p)?, gt(&minus(b, p)?, &zero())?]),
        (false, true) => and_(&[element_of_reals(p)?, gt(&minus(p, a)?, &zero())?]),
        (false, false) => {
            let t: Basic = together(&over(&minus(p, a)?, &minus(b, a)?)?)?;
            and_(&[
                element_of_reals(&t)?,
                gt(&t, &zero())?,
                gt(&minus(&Basic::one(), &t)?, &zero())?,
            ])
        }
    };
    follows(&statement, assumptions)
}

/// `value` rounded to `digits` significant decimal digits, half to even (the
/// division in a `decimal.Context` of that precision).
fn decimal_rounded(value: &Rat, digits: usize) -> Rat {
    use crate::numbers::{abs, div_mod_floor, is_negative, rat_from_parts};
    let (p, q) = (crate::numbers::numer(value), crate::numbers::denom(value));
    if p == Int::ZERO {
        return value.clone();
    }
    let size: Int = abs(&p);
    let ten: Int = Int::from(10);
    let (least, most) = (ten.pow(digits - 1), ten.pow(digits));
    // size/q*10**shift between least and most
    let mut above: Int = size;
    let mut below: Int = q;
    let mut shift: Rat = crate::numbers::rat(1, 1);
    while above >= &most * &below {
        below *= &ten;
        shift *= crate::numbers::rat(10, 1);
    }
    while above < &least * &below {
        above *= &ten;
        shift *= crate::numbers::rat(1, 10);
    }
    let (mut n, left) = div_mod_floor(&above, &below);
    let twice: Int = left * Int::from(2);
    if twice > below || (twice == below && &n % Int::from(2) != Int::ZERO) {
        n += Int::ONE;
    }
    let n: Int = if is_negative(&p) { -n } else { n };
    rat_from_parts(n, Int::ONE) * shift
}

/// An exact number (rational, radical, multiple of `pi`) equal to `value` to 25
/// digits, `None` when none is found. A guess only: the local analysis at the
/// point is the proof (`_exact_guess`).
fn exact_guess(value: &Rat) -> PolyResult<Option<Basic>> {
    let digits: Rat = decimal_rounded(value, 40);
    let float: Basic = Basic::float(&digits, crate::numeric::dps_to_prec(35) as u32);
    let guess: Option<Basic> = attempt_within(budget(0.02), || nsimplify(&float, Some(1e-25)))?;
    let Some(guess) = guess.filter(|g| !has_float(g) && is_number(g)) else {
        return Ok(None);
    };
    let approximate: f64 = value.to_f64().value();
    Ok(match reliable_complex(&guess, 20, &[]) {
        Some((x, y)) if (x - approximate).hypot(y) <= 1e-12 * approximate.abs().max(1.0) => Some(guess),
        _ => None,
    })
}

/// Exact guesses of the zeros of a real function without parameters at which it
/// changes sign in `(lower, upper)`: brackets on a grid, bisection on exact
/// rationals evaluated at 128 bits, [`exact_guess`] (`_sign_changes`).
fn sign_changes(base: &Basic, x: &Basic, lower: f64, upper: f64) -> PolyResult<Vec<Basic>> {
    use crate::core::evalf::{numeric_value, parts};
    const COUNT: i64 = 96;
    let value_at = |point: &Rat, bits: usize| -> PolyResult<Option<f64>> {
        crate::timeout::check()?;
        let at: Basic = replaced_one(base, x, &Basic::from_rational(point.clone()))?;
        let Some(found) = numeric_value(&at, bits) else {
            return Ok(None);
        };
        let (a, b) = parts(&found);
        let (real, imaginary) = (a.to_f64().value(), b.to_f64().value());
        let size: f64 = real.hypot(imaginary);
        if !size.is_finite() || imaginary.abs() > 1e-12 * (1.0 + size) {
            return Ok(None);
        }
        // (the sign of the real part itself, which may be below the floats)
        let zero = crate::core::evalf::Real::ZERO;
        Ok(Some(if a > zero {
            1.0
        } else if a < zero {
            -1.0
        } else {
            0.0
        }))
    };
    let start: Rat = crate::simplify::nsimplify::f64_to_rat(lower)?;
    let span: Rat = crate::simplify::nsimplify::f64_to_rat(upper)? - &start;
    let points: Vec<Rat> = (0..COUNT)
        .map(|i| &start + &span * crate::numbers::rat(2 * i + 1, 2 * COUNT))
        .collect();
    let signs: Vec<Option<f64>> = points.iter().map(|p| value_at(p, 64)).collect::<PolyResult<_>>()?;
    let half: Rat = crate::numbers::rat(1, 2);
    let mut guesses: Vec<Basic> = Vec::new();
    for i in 0..points.len() - 1 {
        let (Some(left), Some(right)) = (signs[i], signs[i + 1]) else {
            continue;
        };
        if left * right >= 0.0 {
            continue;
        }
        let (mut lo, mut hi) = (points[i].clone(), points[i + 1].clone());
        for _ in 0..96 {
            let middle: Rat = (&lo + &hi) * &half;
            let Some(sign) = value_at(&middle, 128)? else {
                break;
            };
            if sign == left {
                lo = middle;
            } else {
                hi = middle;
            }
        }
        if let Some(guess) = exact_guess(&((&lo + &hi) * &half))? {
            in_order(&mut guesses, guess);
        }
    }
    Ok(guesses)
}

/// Exact guesses of the poles of `f` without parameters inside a finite range:
/// the sign changes of the bases of its negative powers, the trigonometric
/// functions written in sines and cosines (`_pole_guesses`).
fn pole_guesses(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::core::rewriting::{rewrite, RewriteHints};
    if !only_in(f, x) || !(is_number(a) && is_number(b)) {
        return Ok(Vec::new());
    }
    let mut ends: Vec<f64> = Vec::new();
    for end in [a, b] {
        match reliable_complex(end, 15, &[]) {
            Some((value, 0.0)) => ends.push(value),
            _ => return Ok(Vec::new()),
        }
    }
    let (lower, upper) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
    let written: Basic = rewrite(
        f,
        &[Function::Sec, Function::Csc, Function::Cot, Function::Tan],
        "cos",
        &RewriteHints::default(),
    )?;
    let mut guesses: Vec<Basic> = Vec::new();
    let is_pole = |n: &Basic| {
        n.is_pow() && n.args()[0].has(x) && is_number(&n.args()[1]) && yes(&n.args()[1], Predicate::negative)
    };
    for node in atoms_where(&written, &is_pole) {
        for guess in sign_changes(&node.args()[0], x, lower, upper)? {
            in_order(&mut guesses, guess);
        }
    }
    Ok(guesses)
}

/// Points strictly inside the range where `f` may not be integrable: the
/// singularities of [`super::antiderivative::singularities`] (floats among them
/// replaced by exact guesses) and the poles guessed numerically. Whether `f`
/// diverges there is for the local analysis to prove (`_interior_points`).
fn interior_points(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut facts: Vec<Basic> = assumptions.to_vec();
    if yes(a, Predicate::extended_real) && yes(b, Predicate::extended_real) {
        let (lower, upper) = if follows(&gt(b, a)?, assumptions)? {
            (a, b)
        } else {
            (b, a)
        };
        if *lower != minus_oo() {
            facts.push(gt(x, lower)?);
        }
        if *upper != oo() {
            facts.push(gt(upper, x)?);
        }
    }
    let found: Option<Vec<Basic>> = attempt_within(budget(0.05), || {
        crate::integrals::antiderivative::singularities(f, x, &facts, None)
    })?
    .flatten();
    let mut candidates: Vec<Basic> = Vec::new();
    for p in found.iter().flatten() {
        if p.has(x) {
            continue;
        }
        if !has_float(p) {
            in_order(&mut candidates, p.clone());
            continue;
        }
        // a root found numerically: an exact guess at its digits
        let guess: Option<Basic> = attempt_within(budget(0.02), || nsimplify(p, None))?;
        if let Some(guess) = guess.filter(|g| !has_float(g) && is_number(g)) {
            in_order(&mut candidates, guess);
        }
    }
    if found.is_none() {
        for p in attempt_within(budget(0.05), || pole_guesses(f, x, a, b))?.unwrap_or_default() {
            in_order(&mut candidates, p);
        }
    }
    // the numbers in increasing order (the order of singularities is that of
    // its sets), the others as found
    let mut numbers: Vec<(f64, Basic)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for p in candidates {
        if !inside(&p, a, b, assumptions)? {
            continue;
        }
        let value: Option<(f64, f64)> = if is_number(&p) {
            reliable_complex(&p, 15, &[])
        } else {
            None
        };
        match value {
            Some((real, 0.0)) => numbers.push((real, p)),
            _ => others.push(p),
        }
    }
    numbers.sort_by(|first, second| first.0.total_cmp(&second.0));
    Ok(numbers.into_iter().map(|(_, p)| p).chain(others).collect())
}

fn real_range(a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    for end in [a, b] {
        if !is_infinity(end) && !follows(&element_of_reals(end)?, assumptions)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The candidate points with the side from which the range reaches them and the
/// direction of the range there: the infinite ends, the finite ends where `f` is
/// not finite, then the singularities inside (`_points`).
fn points_of(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Vec<(Basic, &'static str, Basic)>> {
    let finite: bool = !is_infinity(a) && !is_infinity(b);
    let real: bool = real_range(a, b, assumptions)?;
    if !finite && !real {
        // a ray from a point which may not be real: not the real tail
        return Ok(Vec::new());
    }
    let segment: bool = finite && !real;
    let one: Basic = Basic::one();
    let mut direction: Basic = one.clone();
    if segment {
        // a segment of the complex plane, x = a + t*(b - a) for 0 < t < 1
        direction = expand(&minus(b, a)?)?;
        if is_number(&direction) && yes(&direction, Predicate::extended_real) {
            direction = if yes(&direction, Predicate::extended_positive) {
                one.clone()
            } else {
                Basic::negative_one()
            };
        }
    }
    let (mut lower, mut upper) = (a, b);
    if *a == oo() || *b == minus_oo() || (finite && !segment && follows(&gt(a, b)?, assumptions)?) {
        (lower, upper) = (b, a);
    }
    if !(segment || *lower == minus_oo() || *upper == oo() || follows(&gt(upper, lower)?, assumptions)?) {
        // a real range whose orientation is not known: the sides are not known
        return Ok(Vec::new());
    }
    let mut points: Vec<(Basic, &'static str, Basic)> = Vec::new();
    if *upper == oo() {
        points.push((oo(), "-", one.clone()));
    }
    if *lower == minus_oo() {
        points.push((minus_oo(), "+", one));
    }
    if *lower != minus_oo() && !finite_at(f, x, lower)? {
        points.push((lower.clone(), "+", direction.clone()));
    }
    if *upper != oo() && !finite_at(f, x, upper)? {
        points.push((upper.clone(), "-", direction.clone()));
    }
    for p in interior_points(f, x, lower, upper, assumptions)? {
        points.push((p.clone(), "+", direction.clone()));
        points.push((p, "-", direction.clone()));
    }
    Ok(points)
}

/// The proofs found point by point, within half the time limit; with `first`,
/// up to the first one without a condition (`_collect`).
fn collect(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    first: bool,
) -> PolyResult<Vec<Divergence>> {
    let mut found: Vec<Divergence> = Vec::new();
    if a == b || *f == zero() {
        return Ok(found);
    }
    let started: f64 = clock();
    let total: Option<f64> = budget(0.5);
    for (point, side, direction) in points_of(f, x, a, b, assumptions)? {
        if total.is_some_and(|t| clock() - started > t) {
            break;
        }
        let Some(verdict) = local_divergence(f, x, &point, side, assumptions, &direction)? else {
            continue;
        };
        let settled: bool = first && is_true(&verdict.condition);
        found.push(verdict);
        if settled {
            break;
        }
    }
    Ok(found)
}

/// The proofs found that `Integral(f, (x, a, b))` diverges, one for each point
/// of the range at which it diverges (see the module documentation), each with
/// the condition on the parameters under which it holds (`divergences`).
pub fn divergences(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Divergence>> {
    collect(f, x, a, b, assumptions, false)
}

/// A proof that `Integral(f, (x, a, b))` diverges under the assumptions, or
/// `None` (it converges, or no proof was found) (`integral_divergence`).
///
/// The verdict returned holds without a condition where one is found; otherwise
/// it is the first one found, whose `condition` says where it holds (`a*sin(x) +
/// b*cos(x)` over `(0, oo)` diverges unless `a = b = 0`);
/// [`divergence_condition`] joins the conditions of all the points.
pub fn integral_divergence(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<Divergence>> {
    let mut found: Vec<Divergence> = collect(f, x, a, b, assumptions, true)?;
    if found.is_empty() {
        return Ok(None);
    }
    let chosen: usize = found.iter().position(|v| is_true(&v.condition)).unwrap_or(0);
    Ok(Some(found.swap_remove(chosen)))
}

/// The statement on the parameters under which `Integral(f, (x, a, b))` is
/// proved to diverge: the disjunction of the conditions of [`divergences`]
/// (`false` when none is found; the integral may diverge elsewhere too)
/// (`divergence_condition`).
pub fn divergence_condition(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> R {
    let conditions: Vec<Basic> = divergences(f, x, a, b, assumptions)?
        .into_iter()
        .map(|verdict| verdict.condition)
        .collect();
    Ok(or_(&conditions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_rounding() {
        let third: Rat = crate::numbers::rat(1, 3);
        assert_eq!(decimal_rounded(&third, 3), crate::numbers::rat(333, 1000));
        assert_eq!(
            decimal_rounded(&crate::numbers::rat(-12345, 1), 4),
            crate::numbers::rat(-12340, 1)
        );
        assert_eq!(
            decimal_rounded(&crate::numbers::rat(12355, 1), 4),
            crate::numbers::rat(12360, 1)
        );
        assert_eq!(
            decimal_rounded(&crate::numbers::rat(9999, 100000), 3),
            crate::numbers::rat(1, 10)
        );
        assert_eq!(
            decimal_rounded(&crate::numbers::rat(1, 8), 40),
            crate::numbers::rat(1, 8)
        );
    }

    #[test]
    fn sides_and_kinds_are_checked() {
        let at = |side: &str, kind: &str| Divergence::new(Basic::zero(), side, kind, true_(), "r".to_string());
        assert!(at("0", "growth").is_err());
        assert!(at("+", "jump").is_err());
        assert_eq!(
            at("+", "singularity").unwrap().to_string(),
            "Divergence(singularity at 0 from the right: r)"
        );
    }
}
