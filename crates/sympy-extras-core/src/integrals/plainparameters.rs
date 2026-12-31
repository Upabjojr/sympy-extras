//! Port of `sympy_extras/integrals/plainparameters.py`: definite integrals
//! with plain (complex) parameters, under the exact conditions of
//! convergence.
//!
//! A *plain* parameter is one which is not known to be real: it ranges over
//! the complex numbers, and the condition under which an integral converges
//! is a region of the complex parameters, typically a half-plane `Re v > 7`.
//! The methods of [`super::definite`] work on real parameters and give their
//! conditions as they come out of the Mellin strips and the theorems on
//! G-functions (`Abs(arg(v - 7)) < pi/2`, `I*v > -1` for a strip `Re(I v) >
//! -1`, sufficient conditions in a region of the real parameters, or no
//! value at all for a complex parameter). This module has three rules which
//! give the value together with the region where the integral converges
//! absolutely, written with `re` and `im` of the parameters:
//!
//! 1. **Exponential polynomials** over `(0, oo)`: a sum of terms `C
//!    x**alpha log(x)**m exp(beta x)` (`sinh`, `cosh`, `sin` and `cos` of
//!    linear arguments rewritten as exponentials, `log(a*x)` as `log(a) +
//!    log(x)`, which holds for `x > 0`), the Laplace transforms of Maxima's
//!    tests: `Integral(x**alpha exp(beta x), (x, 0, oo)) = gamma(alpha + 1)
//!    (-beta)**(-alpha - 1)` for `Re beta < 0`, `Re alpha > -1`, with the
//!    principal power (both sides are analytic in `alpha` and `beta` on that
//!    region and agree for real values), and its `m`-th derivative in
//!    `alpha` for a factor `log(x)**m`. At infinity the terms cannot cancel
//!    (exponentials of distinct rates are linearly independent with
//!    polynomial coefficients, and the mean of the square of an almost
//!    periodic sum is the sum of the squares of its amplitudes): the
//!    integral converges absolutely exactly when every `Re beta < 0`. At `0`
//!    the terms whose exponents differ by integers are expanded together, and
//!    the condition is that on the first power with a nonzero coefficient
//!    (`(exp(-a x) - exp(-b x))/x` converges at `0`), the value being the
//!    limit of the sum at the poles of the gamma functions which cancel. Over
//!    `(c, oo)` and `(-oo, c)` the same for a polynomial times exponentials,
//!    by the shift `x = c +- y`; over `(c, oo)` with `c > 0` and no
//!    logarithm, `Integral(x**alpha exp(beta x), (x, c, oo)) = (-beta)**(-alpha
//!    - 1) uppergamma(alpha + 1, -beta c)` (the incomplete gamma function is
//!    entire in `alpha` and analytic in `beta` off its cut, which `Re beta <
//!    0` avoids). An exponential of `log(x)` is a power. Exponentials of
//!    exponentials, `exp(-a*exp(u) - v*u)` over `(c, oo)` or the real line,
//!    are taken by `w = exp(u)` to a sum of this kind over `(exp(c), oo)` or
//!    `(0, oo)`.
//! 2. **Gaussians** `P(x) exp(-A x**2 + B x + C)` with a polynomial `P` over
//!    `(c, oo)`, `(-oo, c)` and the real line (sums of them, `sin`, `cos`,
//!    `sinh` and `cosh` of linear arguments as exponentials, each exponent on
//!    its own): completing the square, `x0 = B/(2A)`, by the recurrence
//!    `T_n(z) = z**(n-1) exp(-A z**2)/(2A) + (n-1)/(2A) T_{n-2}(z)` of the
//!    tails `T_n(z) = Integral(y**n exp(-A y**2), (y, z, oo))`, `T_0(z) =
//!    sqrt(pi)/(2 sqrt(A)) erfc(sqrt(A) z)`, at `z = c - x0` for the Taylor
//!    coefficients of `P` at `x0`, all entire in `z` and analytic in `A` for
//!    `Re A > 0`, which is the condition of convergence (with the principal
//!    square root).
//! 3. **Continuation from real values**: an integrand `h(x) exp(sum_j p_j
//!    g_j(x))` in which the plain parameters `p_j` occur only linearly in one
//!    exponent, with `g_j` real and `h` of one sign on the range. With `p_j =
//!    s_j q_j`, `q_j > 0` (the sign `s_j` makes the exponent decay where
//!    `g_j` grows), the integral is computed for positive `q_j` by the other
//!    methods: a value `F(q)` under a condition which is a conjunction of
//!    linear inequalities in the `q_j`, a convex open set `R`. Since `|h
//!    exp(sum_j p_j g_j)|` is the integrand at the real point `Re q`, the
//!    integral converges absolutely on the tube `T = {q : Re q in R}` and is
//!    analytic there (dominated convergence on compact sets, by the convexity
//!    of the exponential); when `F` is proved analytic on `T` (each function
//!    of a branch cut has an argument whose real part is positive on `T`,
//!    each denominator has no zero in `T`), the identity theorem gives `I =
//!    F` on the whole tube, which is connected, from their agreement on `R`.
//!    `exp(-t*cosh(x))` over `(0, oo)` is `besselk(0, t)` for `Re t > 0` from
//!    the value for `t > 0`. The tube lies in the orthant of the signs of
//!    decay, and the region where the integral converges may be larger: this
//!    rule is tried after the other methods of [`super::definite`], when they
//!    have no value.
//!
//! The conditions of rules 1 and 2 are those of absolute convergence (rule 3
//! gives a region where the integral converges) and are open: on their
//! boundary, where an integral may converge conditionally (`exp(-t*cosh(x))`
//! for an imaginary `t`), the integral is left unevaluated; at the isolated
//! values of the parameters where a coefficient vanishes the region may be
//! larger than the one given. See `docs/conventions.md`. The rules apply only
//! when a plain parameter occurs in the exponents (otherwise the methods of
//! [`super::definite`] decide the cases of the real parameters) and return
//! `None` for any other integrand.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_coeff_mul, as_independent, factors_of, is, terms_of};
use crate::core::logic::{and_, false_, true_};
use crate::core::relational::{ge, gt, lt};
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::{decide, real_part, ConditionalValue};
use crate::numbers::{rat, rat_is_negative, Rat};
use crate::polys::polytools::Poly;
use crate::timeout::attempt_within;

pub(crate) type R = PolyResult<Basic>;
pub(crate) type OptCV = PolyResult<Option<ConditionalValue>>;

/// The most powers of `x` beyond the lowest one of a class of terms which
/// are looked at for a nonzero coefficient at 0 (`_MAX_ORDER`).
const MAX_ORDER: i64 = 8;
/// The largest degree of the polynomial factor of a Gaussian (`_MAX_DEGREE`).
const MAX_DEGREE: usize = 8;

/// A linear inequality `sum(c*X) + c0 > 0` on real atoms `X` (`re(p)`,
/// `im(p)`, a real symbol) (`Linear`).
#[derive(Clone, Debug)]
struct Linear {
    coefficients: Vec<(Basic, Rat)>,
    constant: Rat,
}

impl Linear {
    /// The same form, whatever the order of its atoms.
    fn same(&self, other: &Linear) -> bool {
        self.constant == other.constant
            && self.coefficients.len() == other.coefficients.len()
            && self
                .coefficients
                .iter()
                .all(|(atom, c)| other.coefficients.iter().any(|(a, d)| a == atom && c == d))
    }
}

/// An integral computed by the other methods: integrand, variable, ends,
/// assumptions (`Integrator`).
pub type IntegratorOf<'a> = &'a dyn Fn(&Basic, &Basic, &Basic, &Basic, &[Basic]) -> OptCV;

/// Coefficients of the variables of a tube, in the order of their
/// occurrence, and the constant: `sum(c*q) + c0`.
pub type Inequality = (Vec<(Basic, Rat)>, Basic);

// -- the small helpers, shared with [`super::segments`]

pub(crate) fn add2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
pub(crate) fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
pub(crate) fn mul2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
pub(crate) fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
pub(crate) fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
pub(crate) fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
pub(crate) fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
pub(crate) fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
pub(crate) fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::derivative(e, x)
}
pub(crate) fn factorial(n: i64) -> R {
    crate::functions::apply_function(Function::Factorial, &[Basic::int(n)])
}
pub(crate) fn number(r: &Rat) -> Basic {
    Basic::from_rational(r.clone())
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn gamma(e: &Basic) -> R {
    crate::functions::apply_function(Function::Gamma, std::slice::from_ref(e))
}
fn sqrt(e: &Basic) -> R {
    pow(e, &number(&rat(1, 2)))
}
pub(crate) fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
pub(crate) fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
}
pub(crate) fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
pub(crate) fn has_head(e: &Basic, f: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| f(n.head()))
}
pub(crate) fn has_any(e: &Basic, symbols: &[Basic]) -> bool {
    symbols.iter().any(|s| e.has(s))
}
fn undefined(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity))
}
fn is_false(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanFalse)
}
fn is_true(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanTrue)
}
fn is_function(e: &Basic, fs: &[Function]) -> bool {
    matches!(e.head(), Head::Function(f) if fs.contains(f))
}
pub(crate) fn dummy(name: &str, facts: &[(Predicate, bool)]) -> Basic {
    crate::core::symbol::Dummy::new(name, facts).0
}
/// The value of an integer node.
pub(crate) fn integer_of(e: &Basic) -> Option<i64> {
    let r: &Rat = e.as_rational()?;
    if !crate::numbers::rat_is_integer(r) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
fn nonnegative_integer(e: &Basic) -> bool {
    e.as_rational()
        .is_some_and(|r| crate::numbers::rat_is_integer(r) && !rat_is_negative(r))
}
/// The settings' time limit divided by `share`.
fn budget(share: f64) -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / share)
}

/// The errors of the polynomial and evaluation routines on an expression
/// they cannot take (`_FAILURES`): `None`; a time limit and a gap of the port
/// go on.
pub(crate) fn failed<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::NotImplemented(_)
            | PolyError::ZeroDivision(_)
            | PolyError::Arithmetic(_),
        ) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether `ask` says that the statement holds.
pub(crate) fn known(query: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(crate::assumptions::ask::ask(query, assumptions, None)? == Some(true))
}

/// Whether `e` is real, by its flags or under the assumptions (`_is_real`).
pub(crate) fn is_real(e: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if yes(e, Predicate::extended_real) {
        return Ok(true);
    }
    known(
        &crate::assumptions::facts::element(e, &Basic::atom(Head::Reals))?,
        assumptions,
    )
}

/// Symbols sorted by name.
pub(crate) fn by_name(symbols: BTreeSet<Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = symbols.into_iter().filter(|s| s.is_symbol()).collect();
    found.sort_by_key(crate::integrals::antiderivative::symbol_name);
    found
}

/// The symbols of `e` other than `x` which are not known to be real, by
/// their flags or under the assumptions, sorted by name
/// (`plain_parameters`).
pub fn plain_parameters(e: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut symbols: BTreeSet<Basic> = e.free_symbols();
    symbols.remove(x);
    let mut found: Vec<Basic> = Vec::new();
    for p in by_name(symbols) {
        if !is_real(&p, assumptions)? {
            found.push(p);
        }
    }
    Ok(found)
}

// -- conditions

/// A real variable of a linear form: `re(p)`, `im(p)` of a symbol, or a
/// symbol (which `re` gave back: a real one) (`_is_atom`).
fn is_atom(e: &Basic) -> bool {
    if is_function(e, &[Function::Re, Function::Im]) {
        return e.args()[0].is_symbol();
    }
    e.is_symbol()
}

/// `r` as `sum(c*X) + c0` with rational `c` and real atoms `X`, or `None`
/// (`_linear_form`).
fn linear_form(r: &Basic) -> PolyResult<Option<Linear>> {
    let mut coefficients: Vec<(Basic, Rat)> = Vec::new();
    let mut constant: Rat = Rat::ZERO;
    for term in terms_of(&expand(r)?) {
        if let Some(value) = term.as_rational() {
            constant += value.clone();
            continue;
        }
        let (c, rest) = as_coeff_mul(&term);
        let Some(c) = c.as_rational() else {
            return Ok(None);
        };
        if !is_atom(&rest) {
            return Ok(None);
        }
        match coefficients.iter_mut().find(|(atom, _)| *atom == rest) {
            Some((_, known)) => *known += c.clone(),
            None => coefficients.push((rest, c.clone())),
        }
    }
    coefficients.retain(|(_, c)| *c != Rat::ZERO);
    Ok(Some(Linear { coefficients, constant }))
}

/// `(0, re), (1, a symbol), (2, im)` with the name (`_atom_key`).
fn atom_key(atom: &Basic) -> (u8, String) {
    if is_function(atom, &[Function::Re]) {
        return (0, atom.args()[0].to_string());
    }
    if is_function(atom, &[Function::Im]) {
        return (2, atom.args()[0].to_string());
    }
    (1, atom.to_string())
}

fn absolute(r: &Rat) -> Rat {
    if rat_is_negative(r) {
        -r.clone()
    } else {
        r.clone()
    }
}

/// The form divided by the largest absolute value of its coefficients (the
/// same half-space compares equal) (`_normalized`).
fn normalized(form: Linear) -> Linear {
    let Some(scale) = form.coefficients.iter().map(|(_, c)| absolute(c)).max() else {
        return form;
    };
    Linear {
        coefficients: form
            .coefficients
            .into_iter()
            .map(|(atom, c)| (atom, c / &scale))
            .collect(),
        constant: form.constant / &scale,
    }
}

/// `sum(c*X) + c0 > 0` with one atom alone on the left: the one with a
/// positive coefficient which occurs in the most conditions (`_written`).
fn written(form: &Linear, counts: &[(Basic, usize)]) -> R {
    let count = |atom: &Basic| counts.iter().find(|(a, _)| a == atom).map_or(0, |(_, n)| *n);
    let mut atoms: Vec<&(Basic, Rat)> = form.coefficients.iter().collect();
    atoms.sort_by_cached_key(|(atom, c)| {
        (
            rat_is_negative(c),
            std::cmp::Reverse(count(atom)),
            absolute(c),
            atom_key(atom),
        )
    });
    let Some((lead, c)) = atoms.first().map(|pair| (&pair.0, &pair.1)) else {
        return Ok(if form.constant > Rat::ZERO { true_() } else { false_() });
    };
    let mut rest: Vec<Basic> = Vec::new();
    for (atom, d) in &atoms[1..] {
        rest.push(mul2(&number(d), atom)?);
    }
    rest.push(number(&form.constant));
    let bound: Basic = expand(&div(&neg(&crate::core::add::add(&rest)?)?, &number(c))?)?;
    if rat_is_negative(c) {
        lt(lead, &bound)
    } else {
        gt(lead, &bound)
    }
}

/// `e` without a positive rational factor (`_primitive`).
fn primitive(e: Basic) -> Basic {
    let (c, rest) = as_coeff_mul(&e);
    match c.as_rational() {
        Some(c) if *c > Rat::ZERO => rest,
        _ => e,
    }
}

/// A real dummy for each atom of the forms (`_dummies`).
fn dummies(forms: &[Linear]) -> Vec<(Basic, Basic)> {
    let mut atoms: Vec<(Basic, Basic)> = Vec::new();
    for form in forms {
        for (atom, _) in &form.coefficients {
            if !atoms.iter().any(|(a, _)| a == atom) {
                atoms.push((atom.clone(), dummy("r", &[(Predicate::real, true)])));
            }
        }
    }
    atoms
}

/// `sum(c*X) + c0` with the atoms replaced by their dummies.
fn combination(coefficients: &[(Basic, Rat)], constant: &Basic, reals: &[(Basic, Basic)]) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (atom, c) in coefficients {
        let real: &Basic = reals.iter().find(|(a, _)| a == atom).map_or(atom, |(_, d)| d);
        terms.push(mul2(&number(c), real)?);
    }
    terms.push(constant.clone());
    crate::core::add::add(&terms)
}

/// The inequality of a form on the dummies (`_relation`).
fn relation(form: &Linear, atoms: &[(Basic, Basic)]) -> R {
    gt(
        &combination(&form.coefficients, &number(&form.constant), atoms)?,
        &Basic::zero(),
    )
}

/// The conjunction of `re(e) > 0` for the expressions `e`, the real parts
/// taken with the parameters the assumptions make real, the conditions which
/// are linear in the real and imaginary parts written with one of them alone
/// on a side, without repetitions and without those which follow from the
/// others (`positive_real_parts`).
pub fn positive_real_parts(expressions: &[Basic], assumptions: &[Basic]) -> R {
    let mut forms: Vec<Linear> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for e in expressions {
        let e_: Basic = primitive(expand(e)?);
        let r: Basic = real_part(&e_, assumptions)?;
        if let Some(form) = linear_form(&r)? {
            let form: Linear = normalized(form);
            if form.coefficients.is_empty() {
                if form.constant > Rat::ZERO {
                    continue;
                }
                return Ok(false_());
            }
            if !forms.iter().any(|other| other.same(&form)) {
                forms.push(form);
            }
            continue;
        }
        let statement: Basic =
            if crate::core::function::count_ops(&r)? <= crate::core::function::count_ops(&e_)? + 2 {
                gt(&r, &Basic::zero())?
            } else {
                // (re(1/n) > -1 rather than re(1/n + 1) > 0, and the real part unevaluated: re(n)/(re(n)**2 +
                // im(n)**2) > -1 is longer)
                let (free, dependent): (Vec<Basic>, Vec<Basic>) =
                    terms_of(&e_).into_iter().partition(|t| t.free_symbols().is_empty());
                let (constant, moving) = (crate::core::add::add(&free)?, crate::core::add::add(&dependent)?);
                let real_node = |u: &Basic| Basic::new(Head::Function(Function::Re), vec![u.clone()]);
                if yes(&constant, Predicate::extended_real) {
                    gt(&real_node(&moving), &neg(&constant)?)?
                } else {
                    gt(&real_node(&e_), &Basic::zero())?
                }
            };
        if is_false(&statement) {
            return Ok(false_());
        }
        if !is_true(&statement) && !others.contains(&statement) {
            others.push(statement);
        }
    }
    if forms.len() > 1 {
        let atoms: Vec<(Basic, Basic)> = dummies(&forms);
        let mut kept: Vec<usize> = (0..forms.len()).collect();
        for (i, form) in forms.iter().enumerate() {
            let rest: Vec<usize> = kept.iter().copied().filter(|j| *j != i).collect();
            if rest.is_empty() {
                break;
            }
            let query: Basic = relation(form, &atoms)?;
            let facts: Vec<Basic> = rest
                .iter()
                .map(|j| relation(&forms[*j], &atoms))
                .collect::<PolyResult<_>>()?;
            if attempt_within(Some(2.0), || known(&query, &facts))? == Some(true) {
                kept = rest;
            }
        }
        forms = kept.into_iter().map(|i| forms[i].clone()).collect();
    }
    let mut counts: Vec<(Basic, usize)> = Vec::new();
    for form in &forms {
        for (atom, _) in &form.coefficients {
            match counts.iter_mut().find(|(a, _)| a == atom) {
                Some((_, n)) => *n += 1,
                None => counts.push((atom.clone(), 1)),
            }
        }
    }
    let mut parts: Vec<Basic> = forms
        .iter()
        .map(|form| written(form, &counts))
        .collect::<PolyResult<_>>()?;
    parts.extend(others);
    Ok(and_(&parts))
}

// -- exponential polynomials

/// `coefficient * x**alpha * log(x)**logs * exp(rate*x)` (`_Term`).
#[derive(Clone, Debug)]
struct Term {
    coefficient: Basic,
    alpha: Basic,
    logs: usize,
    rate: Basic,
}

/// `(slope, intercept)` of `e` affine in `x`, or `None` (`_affine`).
fn affine(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let slope: Basic = diff(e, x)?;
    if slope.has(x) {
        return Ok(None);
    }
    let intercept: Basic = expand(&sub(e, &mul2(&slope, x)?)?)?;
    if intercept.has(x) {
        return Ok(None);
    }
    Ok(Some((slope, intercept)))
}

/// `e = kappa*x + lam*log(x) + gamma` (`exp(e)` is
/// `x**lam*exp(gamma)*exp(kappa*x)` for `x > 0`): `(kappa, lam, gamma)`, or
/// `None` (`_exponent_parts`).
fn exponent_parts(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let (mut kappa, mut lam, mut rest_): (Basic, Basic, Basic) = (Basic::zero(), Basic::zero(), Basic::zero());
    for term in terms_of(&expand(e)?) {
        if !term.has(x) {
            rest_ = add2(&rest_, &term)?;
            continue;
        }
        let (c, rest) = as_independent(&term, x, false)?;
        if rest == *x {
            kappa = add2(&kappa, &c)?;
        } else if is_function(&rest, &[Function::Log]) && rest.args()[0] == *x {
            lam = add2(&lam, &c)?;
        } else {
            return Ok(None);
        }
    }
    Ok(Some((kappa, lam, rest_)))
}

/// The term of a product, `None` when it is not of the form (`_term`).
fn term_of(term: &Basic, x: &Basic) -> PolyResult<Option<Term>> {
    let mut coefficient: Basic = Basic::one();
    let mut alpha: Basic = Basic::zero();
    let mut rate: Basic = Basic::zero();
    let mut logs: usize = 0;
    let is_log = |e: &Basic| is_function(e, &[Function::Log]) && e.args()[0] == *x;
    for factor in factors_of(term) {
        if !factor.has(x) {
            coefficient = mul2(&coefficient, &factor)?;
        } else if factor == *x {
            alpha = add2(&alpha, &Basic::one())?;
        } else if is_function(&factor, &[Function::Exp]) {
            let Some((kappa, lam, rest)) = exponent_parts(&factor.args()[0], x)? else {
                return Ok(None);
            };
            rate = add2(&rate, &kappa)?;
            alpha = add2(&alpha, &lam)?;
            coefficient = mul2(&coefficient, &exp(&rest)?)?;
        } else if is_log(&factor) {
            logs += 1;
        } else if factor.is_pow() {
            let (base, exponent) = (&factor.args()[0], &factor.args()[1]);
            if base == x && !exponent.has(x) {
                alpha = add2(&alpha, exponent)?;
            } else if is_function(base, &[Function::Exp]) && exponent.is_integer_value() {
                let Some((slope, intercept)) = affine(&base.args()[0], x)? else {
                    return Ok(None);
                };
                rate = add2(&rate, &mul2(exponent, &slope)?)?;
                coefficient = mul2(&coefficient, &exp(&mul2(exponent, &intercept)?)?)?;
            } else if is_log(base) {
                match integer_of(exponent) {
                    Some(n) if n > 0 => logs += n as usize,
                    _ => return Ok(None),
                }
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        }
    }
    Ok(Some(Term {
        coefficient,
        alpha: expand(&alpha)?,
        logs,
        rate: expand(&rate)?,
    }))
}

/// The functions rewritten as exponentials, the hyperbolic ones first
/// (`_REWRITTEN`).
const REWRITTEN: [Function; 4] = [Function::Sinh, Function::Cosh, Function::Sin, Function::Cos];

fn as_exponentials(node: &Basic) -> R {
    crate::core::rewriting::rewrite(node, &[], "exp", &crate::core::rewriting::RewriteHints::default())
}

/// `f` expanded, its functions `sinh`, `cosh`, `sin` and `cos` of affine
/// arguments of `x` as exponentials; `None` where the routines cannot take
/// it.
fn affine_functions_as_exponentials(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let failure: RefCell<Option<PolyError>> = RefCell::new(None);
    let rewritten = |node: &Basic| -> bool {
        if !is_function(node, &REWRITTEN) || !node.has(x) {
            return false;
        }
        match affine(&node.args()[0], x) {
            Ok(found) => found.is_some(),
            Err(e) => {
                failure.borrow_mut().get_or_insert(e);
                false
            }
        }
    };
    let replaced: R = crate::core::function::replace_where(f, &rewritten, &as_exponentials);
    let replaced: R = match failure.into_inner() {
        Some(e) => Err(e),
        None => replaced.and_then(|g| expand(&g)),
    };
    failed(replaced)
}

/// `f` as a sum of terms `C*x**alpha*log(x)**m*exp(beta*x)` with distinct
/// `(alpha, beta, m)` and nonzero `C`, for a positive `x`; `None` when it is
/// not of that form (`_exponential_terms`).
fn exponential_terms(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<Term>>> {
    let Some(g) = affine_functions_as_exponentials(f, x)? else {
        return Ok(None);
    };
    let mut merged: Vec<Term> = Vec::new();
    for term in terms_of(&g) {
        let Some(parsed) = term_of(&term, x)? else {
            return Ok(None);
        };
        match merged
            .iter_mut()
            .find(|t| t.alpha == parsed.alpha && t.rate == parsed.rate && t.logs == parsed.logs)
        {
            Some(t) => t.coefficient = add2(&t.coefficient, &parsed.coefficient)?,
            None => merged.push(parsed),
        }
    }
    let mut terms: Vec<Term> = Vec::new();
    for term in merged {
        let coefficient: Basic = expand(&term.coefficient)?;
        if coefficient != Basic::zero() {
            terms.push(Term { coefficient, ..term });
        }
    }
    Ok(Some(terms))
}

/// Whether `e` is zero, by `expand` or `cancel` (`_vanishes`).
fn vanishes(e: &Basic) -> PolyResult<bool> {
    if expand(e)? == Basic::zero() {
        return Ok(true);
    }
    Ok(failed(crate::polys::polytools::cancel(e, &[]))?.is_some_and(|c| c == Basic::zero()))
}

/// A class of terms: the lowest exponent and the terms with their offsets.
type Class = (Basic, Vec<(Term, i64)>);

/// The terms in classes of exponents which differ by integers: the lowest
/// exponent of each and its terms with their offsets (`_classes`).
fn classes(terms: &[Term]) -> PolyResult<Vec<Class>> {
    let mut groups: Vec<Vec<(Term, i64)>> = Vec::new();
    for term in terms {
        let mut place: Option<(usize, i64)> = None;
        for (i, group) in groups.iter().enumerate() {
            if let Some(offset) = integer_of(&expand(&sub(&term.alpha, &group[0].0.alpha)?)?) {
                place = Some((i, offset));
                break;
            }
        }
        match place {
            Some((i, offset)) => groups[i].push((term.clone(), offset)),
            None => groups.push(vec![(term.clone(), 0)]),
        }
    }
    let mut found: Vec<Class> = Vec::new();
    for group in groups {
        let lowest: i64 = group.iter().map(|(_, offset)| *offset).min().unwrap_or(0);
        let base: Basic = expand(&add2(&group[0].0.alpha, &Basic::int(lowest))?)?;
        found.push((
            base,
            group.into_iter().map(|(term, offset)| (term, offset - lowest)).collect(),
        ));
    }
    Ok(found)
}

/// The powers of the logarithm in a class, in order.
fn powers_of_log(members: &[(Term, i64)]) -> BTreeSet<usize> {
    members.iter().map(|(term, _)| term.logs).collect()
}

/// The coefficient of `x**(alpha + j)*log(x)**m` in the expansion at `0` of
/// the terms of a class.
fn coefficient_at(members: &[(Term, i64)], j: i64, m: usize) -> R {
    let mut coefficient: Basic = Basic::zero();
    for (term, offset) in members {
        let n: i64 = j - offset;
        if term.logs == m && n >= 0 {
            let power: Basic = div(&pow(&term.rate, &Basic::int(n))?, &factorial(n)?)?;
            coefficient = add2(&coefficient, &mul2(&term.coefficient, &power)?)?;
        }
    }
    Ok(coefficient)
}

/// The first `j` at which the expansion at `0` of the terms of a class has a
/// nonzero coefficient of `x**(alpha + j)*log(x)**m` for some `m`
/// (`_leading_order`).
fn leading_order(members: &[(Term, i64)]) -> PolyResult<Option<i64>> {
    let logs: BTreeSet<usize> = powers_of_log(members);
    for j in 0..MAX_ORDER {
        for m in &logs {
            if !vanishes(&coefficient_at(members, j, *m)?)? {
                return Ok(Some(j));
            }
        }
    }
    Ok(None)
}

/// `Integral(x**alpha*log(x)**m*exp(beta*x), (x, 0, oo))` times the
/// coefficient: the `m`-th derivative in `alpha` of `gamma(alpha +
/// 1)*(-beta)**(-alpha - 1)` (`_term_value`).
fn term_value(term: &Term, alpha: &Basic) -> R {
    let w: Basic = expand(&neg(&term.rate)?)?;
    let one: Basic = Basic::one();
    let transform = |s: &Basic| -> PolyResult<[Basic; 2]> {
        Ok([gamma(&add2(s, &one)?)?, pow(&w, &sub(&neg(s)?, &one)?)?])
    };
    if term.logs == 0 {
        let [g, power] = transform(alpha)?;
        return crate::core::mul::mul(&[term.coefficient.clone(), g, power]);
    }
    let s: Basic = dummy("s", &[]);
    let mut e: Basic = crate::core::mul::mul(&transform(&s)?)?;
    for _ in 0..term.logs {
        e = diff(&e, &s)?;
    }
    mul2(&term.coefficient, &subs(&e, &s, alpha)?)
}

/// Whether `gamma(alpha + 1)` has a pole: `alpha` a negative integer
/// (`_at_pole`).
fn at_pole(alpha: &Basic) -> bool {
    alpha.is_integer_value() && !nonnegative_integer(alpha)
}

/// The integral of the terms of a class: their values summed, or the limit
/// of the sum when some of them are at a pole of the gamma function which
/// the others cancel (`_class_value`).
fn class_value(members: &[(Term, i64)]) -> PolyResult<Option<Basic>> {
    let sum = |shift: Option<&Basic>| -> R {
        let mut values: Vec<Basic> = Vec::new();
        for (term, _) in members {
            values.push(match shift {
                None => term_value(term, &term.alpha)?,
                Some(epsilon) => term_value(term, &add2(&term.alpha, epsilon)?)?,
            });
        }
        crate::core::add::add(&values)
    };
    if !members.iter().any(|(term, _)| at_pole(&term.alpha)) {
        return Ok(Some(sum(None)?));
    }
    let epsilon: Basic = dummy("epsilon", &[]);
    let total: Basic = sum(Some(&epsilon))?;
    let found: Option<Basic> = attempt_within(budget(8.0), || {
        crate::core::limits::limit(&total, &epsilon, &Basic::zero(), "+")
    })?;
    Ok(found.filter(|value| {
        !has_head(value, &|h| {
            matches!(
                h,
                Head::Limit | Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
            )
        }) && !value.has(&epsilon)
    }))
}

/// Python's `factor_terms(e)` with its defaults.
fn factor_terms(e: &Basic) -> R {
    crate::core::exprtools::factor_terms(e, false, false, false, true)
}

/// A rational value cancelled, another with its common factors pulled out
/// (`_tidied`).
fn tidied(value: Basic, terms: &[Term]) -> R {
    let found: R = if terms.iter().all(|t| t.alpha.is_integer_value() && t.logs == 0) {
        crate::polys::polytools::cancel(&value, &[])
    } else {
        factor_terms(&value)
    };
    Ok(failed(found)?.unwrap_or(value))
}

/// A finite real end (`_real_end`).
fn real_end(end: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(yes(end, Predicate::finite)
        && is_real(end, assumptions)?
        && !has_head(end, &|h| matches!(h, Head::Integral)))
}

/// The integral of the terms over `(c, oo)`, `c > 0`, as upper incomplete
/// gamma functions, `(-beta)**(-alpha - 1)*uppergamma(alpha + 1, -beta*c)`,
/// and the expressions with a positive real part under which it converges:
/// the `-beta` (`_upper_tail_terms`).
fn upper_tail_terms(terms: &[Term], c: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    if terms.iter().any(|term| term.logs > 0) {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let mut total: Vec<Basic> = Vec::new();
    let mut rates: Vec<Basic> = Vec::new();
    for term in terms {
        let opposite: Basic = neg(&term.rate)?;
        let rate: Basic = expand(&opposite)?;
        total.push(crate::core::mul::mul(&[
            term.coefficient.clone(),
            pow(&rate, &sub(&neg(&term.alpha)?, &one)?)?,
            crate::functions::apply_function(
                Function::UpperGamma,
                &[add2(&term.alpha, &one)?, expand(&mul2(&opposite, c)?)?],
            )?,
        ])?);
        rates.push(rate);
    }
    Ok(Some((crate::core::add::add(&total)?, rates)))
}

fn meets(e: &Basic, plain: &[Basic]) -> bool {
    e.free_symbols().iter().any(|s| plain.contains(s))
}

/// `Integral(f, (x, a, b))` for a sum of terms
/// `C*x**alpha*log(x)**m*exp(beta*x)` over `(0, oo)` (over `(c, oo)` with `c
/// > 0` and `m = 0` in incomplete gamma functions; a polynomial times
/// exponentials over `(c, oo)` and `(-oo, c)`), with a plain parameter in
/// some `alpha` or `beta`: rule 1 of the module, under the exact condition of
/// absolute convergence; `None` for another integrand
/// (`exponential_polynomial_integral`).
pub fn exponential_polynomial_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let plain: Vec<Basic> = plain_parameters(f, x, assumptions)?;
    if plain.is_empty() {
        return Ok(None);
    }
    let y: Basic = dummy("y", &[(Predicate::positive, true)]);
    let mut shifted: bool = false;
    let mut tail: bool = false;
    let g: Basic = if *a == Basic::zero() && *b == oo() {
        subs(f, x, &y)?
    } else if *b == oo() && real_end(a, assumptions)? {
        shifted = true;
        expand(&subs(f, x, &add2(a, &y)?)?)?
    } else if *a == neg_oo() && real_end(b, assumptions)? {
        shifted = true;
        expand(&subs(f, x, &sub(b, &y)?)?)?
    } else {
        return Ok(None);
    };
    let mut terms: Option<Vec<Term>> = exponential_terms(&g, &y)?;
    let polynomial =
        |terms: &Vec<Term>| -> bool { terms.iter().all(|t| nonnegative_integer(&t.alpha) && t.logs == 0) };
    if shifted && !terms.as_ref().is_some_and(polynomial) {
        // (powers of x - c which are no polynomial: over (c, oo) with c > 0, the variable itself is positive and
        // the tails are incomplete gamma functions)
        terms = None;
        if *b == oo() && (yes(a, Predicate::extended_positive) || known(&gt(a, &Basic::zero())?, assumptions)?) {
            terms = exponential_terms(&subs(f, x, &y)?, &y)?;
            tail = true;
        }
    }
    let Some(terms) = terms.filter(|t| !t.is_empty()) else {
        return Ok(None);
    };
    if !terms.iter().any(|t| meets(&t.alpha, &plain) || meets(&t.rate, &plain)) {
        return Ok(None);
    }
    let (total, expressions): (Basic, Vec<Basic>) = if tail {
        match upper_tail_terms(&terms, a)? {
            None => return Ok(None),
            Some(found) => found,
        }
    } else {
        let mut expressions: Vec<Basic> = Vec::new();
        for term in &terms {
            expressions.push(expand(&neg(&term.rate)?)?);
        }
        let mut total: Basic = Basic::zero();
        for (alpha, members) in classes(&terms)? {
            let Some(order) = leading_order(&members)? else {
                return Ok(None);
            };
            expressions.push(expand(&add2(&alpha, &Basic::int(order + 1))?)?);
            let Some(value) = class_value(&members)? else {
                return Ok(None);
            };
            total = add2(&total, &value)?;
        }
        (total, expressions)
    };
    let condition: Option<Basic> = decide(&positive_real_parts(&expressions, assumptions)?, assumptions)?;
    match condition {
        Some(condition) if !is_false(&condition) && !undefined(&total) => {
            Ok(Some(ConditionalValue::new(tidied(total, &terms)?, condition)))
        }
        _ => Ok(None),
    }
}

/// Whether an exponential of `x` has another one in its argument
/// (`_nested_exponential`).
fn nested_exponential(f: &Basic, x: &Basic) -> bool {
    let is_exp = |n: &Basic| is_function(n, &[Function::Exp]);
    f.preorder()
        .iter()
        .any(|node| is_exp(node) && node.args()[0].preorder().iter().any(|inner| is_exp(inner) && inner.has(x)))
}

/// `Integral(f, (x, a, b))` over `(c, oo)` or the real line for an integrand
/// with exponentials of exponentials of `x`: `w = exp(x)` makes it
/// `f(log(w))/w` over `(exp(c), oo)` or `(0, oo)`, taken by
/// [`exponential_polynomial_integral`] (`exp(-a*exp(u) - v*u)` is `w**(-v -
/// 1)*exp(-a*w)`); `None` otherwise (`exponential_substitution_integral`).
pub fn exponential_substitution_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if *b != oo() || !nested_exponential(f, x) || !(*a == neg_oo() || real_end(a, assumptions)?) {
        return Ok(None);
    }
    let w: Basic = dummy("w", &[(Predicate::positive, true)]);
    let rewritten: Basic = crate::core::function::replace_where(
        f,
        &|node: &Basic| is_function(node, &REWRITTEN[..2]) && node.has(x),
        &as_exponentials,
    )?;
    let log_w: Basic = crate::functions::elementary::exponential::log(&w)?;
    let g: Basic = mul2(&subs(&rewritten, x, &log_w)?, &div(&Basic::one(), &w)?)?;
    if g.has(x) {
        return Ok(None);
    }
    let lower: Basic = if *a == neg_oo() { Basic::zero() } else { exp(a)? };
    exponential_polynomial_integral(&g, &w, &lower, &oo(), assumptions)
}

/// The sign of the real part of a number: `1`, `0`, `-1`, or `None` when it
/// is not decided (`_sign_of_real_part`).
fn sign_of_real_part(e: &Basic) -> PolyResult<Option<i32>> {
    let r: Basic = crate::functions::elementary::complexes::re(e)?;
    Ok(if yes(&r, Predicate::zero) {
        Some(0)
    } else if yes(&r, Predicate::extended_positive) {
        Some(1)
    } else if yes(&r, Predicate::extended_negative) {
        Some(-1)
    } else {
        None
    })
}

/// Whether a sum of terms with nonzero coefficients, merged by exponents,
/// has no limit of its integral at infinity: a term which grows
/// exponentially, a constant rate with a power `x**alpha`, `re(alpha) >=
/// -1`, or an oscillation `exp(I*w*x)` with `re(alpha) >= 0` (exponentials of
/// distinct rates are linearly independent, and the terms of the largest
/// order of a rate cannot cancel) (`_diverges_at_infinity`).
fn diverges_at_infinity(terms: &[Term]) -> PolyResult<bool> {
    for term in terms {
        match sign_of_real_part(&term.rate)? {
            Some(1) => return Ok(true),
            Some(0) => {
                let shift: i64 = i64::from(term.rate == Basic::zero());
                if sign_of_real_part(&add2(&term.alpha, &Basic::int(shift))?)?.is_some_and(|power| power >= 0) {
                    return Ok(true);
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

/// Whether the integral of a sum of terms has no limit at `0`: the first
/// power with a nonzero coefficient of a class of exponents, `x**(alpha +
/// j)`, has `re(alpha + j) <= -1` (powers of distinct classes, or with
/// distinct powers of the logarithm, cannot cancel) (`_diverges_at_zero`).
fn diverges_at_zero(terms: &[Term]) -> PolyResult<bool> {
    for (alpha, members) in classes(terms)? {
        let logs: BTreeSet<usize> = powers_of_log(&members);
        for j in 0..MAX_ORDER {
            let mut nonzero: bool = false;
            for m in &logs {
                match is(&expand(&coefficient_at(&members, j, *m)?)?, Predicate::zero) {
                    None => return Ok(false),
                    Some(zero) => nonzero = nonzero || !zero,
                }
            }
            if nonzero {
                if sign_of_real_part(&add2(&alpha, &Basic::int(j + 1))?)?.is_some_and(|sign| sign <= 0) {
                    return Ok(true);
                }
                break;
            }
        }
    }
    Ok(false)
}

/// Whether `Integral(f, (x, 0, oo))` is proved to diverge, `f` a sum of
/// terms `C*x**alpha*log(x)**m*exp(beta*x)` with numbers for all of them, at
/// `0` or at infinity; `false` when it is not decided.
/// [`super::definite::definite_integral`] skips such points among the
/// candidates of the cases of a value of rule 1, which converges exactly
/// where its condition holds (`divergent_exponential_polynomial`).
pub fn divergent_exponential_polynomial(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let free: BTreeSet<Basic> = f.free_symbols();
    if *a != Basic::zero() || *b != oo() || free.len() != 1 || !free.contains(x) {
        return Ok(false);
    }
    let y: Basic = dummy("y", &[(Predicate::positive, true)]);
    let Some(found) = exponential_terms(&subs(f, x, &y)?, &y)? else {
        return Ok(false);
    };
    let mut merged: Vec<Term> = Vec::new();
    for term in found {
        let mut place: Option<usize> = None;
        for (i, other) in merged.iter().enumerate() {
            if other.logs == term.logs
                && expand(&sub(&other.rate, &term.rate)?)? == Basic::zero()
                && expand(&sub(&other.alpha, &term.alpha)?)? == Basic::zero()
            {
                place = Some(i);
                break;
            }
        }
        match place {
            Some(i) => merged[i].coefficient = add2(&merged[i].coefficient, &term.coefficient)?,
            None => merged.push(term),
        }
    }
    let mut terms: Vec<Term> = Vec::new();
    for term in merged {
        match is(&expand(&term.coefficient)?, Predicate::zero) {
            None => return Ok(false),
            Some(false) => terms.push(term),
            Some(true) => {}
        }
    }
    Ok(!terms.is_empty() && (diverges_at_infinity(&terms)? || diverges_at_zero(&terms)?))
}

// -- Gaussians

/// `Integral(y**n*exp(-A*y**2), (y, z, oo))` for `re(A) > 0`, `s = sqrt(A)`
/// (`_upper_tail`).
fn upper_tail(n: i64, z: &Basic, scale: &Basic, s: &Basic) -> R {
    let two: Basic = Basic::int(2);
    if n == 0 {
        // (erfc(s*z) as 1 - erf(s*z): erf is odd, and 1 + erf(s*mu) reads better than 2 - erfc(s*mu))
        let erf: Basic = crate::functions::apply_function(Function::Erf, &[mul2(s, z)?])?;
        return mul2(
            &div(&sqrt(&Basic::pi())?, &mul2(&two, s)?)?,
            &sub(&Basic::one(), &erf)?,
        );
    }
    let gaussian: Basic = exp(&mul2(&neg(scale)?, &pow(z, &two)?)?)?;
    let double: Basic = mul2(&two, scale)?;
    if n == 1 {
        return div(&gaussian, &double);
    }
    let first: Basic = div(&mul2(&pow(z, &Basic::int(n - 1))?, &gaussian)?, &double)?;
    let second: Basic = mul2(&div(&Basic::int(n - 1), &double)?, &upper_tail(n - 2, z, scale, s)?)?;
    add2(&first, &second)
}

/// `Integral(y**n*exp(-A*y**2), (y, -oo, oo))`, `s = sqrt(A)`
/// (`_whole_line`).
fn whole_line(n: i64, s: &Basic) -> R {
    if n % 2 != 0 {
        return Ok(Basic::zero());
    }
    div(&gamma(&number(&rat(n + 1, 2)))?, &pow(s, &Basic::int(n + 1))?)
}

/// `f` as a sum of polynomials times exponentials of quadratic polynomials
/// in `x`, by exponent (`sin`, `cos`, `sinh`, `cosh` of affine arguments as
/// exponentials): `(exponent, polynomial)`; `None` for another integrand
/// (`_gaussian_terms`).
fn gaussian_terms(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let Some(g) = affine_functions_as_exponentials(f, x)? else {
        return Ok(None);
    };
    let mut grouped: Vec<(Basic, Basic)> = Vec::new();
    let is_exp = |e: &Basic| is_function(e, &[Function::Exp]);
    for term in terms_of(&g) {
        let mut polynomial: Basic = Basic::one();
        let mut exponent: Basic = Basic::zero();
        for factor in factors_of(&term) {
            if is_exp(&factor) && factor.has(x) {
                exponent = add2(&exponent, &factor.args()[0])?;
            } else if factor.is_pow()
                && is_exp(&factor.args()[0])
                && factor.args()[1].is_integer_value()
                && factor.has(x)
            {
                exponent = add2(&exponent, &mul2(&factor.args()[1], &factor.args()[0].args()[0])?)?;
            } else {
                polynomial = mul2(&polynomial, &factor)?;
            }
        }
        if polynomial_like(&polynomial, std::slice::from_ref(x), PolynomialKind::Polynomial) != Some(true) {
            return Ok(None);
        }
        let key: Basic = expand(&exponent)?;
        match grouped.iter_mut().find(|(e, _)| *e == key) {
            Some((_, known)) => *known = add2(known, &polynomial)?,
            None => grouped.push((key, polynomial)),
        }
    }
    Ok(Some(grouped))
}

/// `cancel(e)`, or `e` where the polynomial layer cannot take it
/// (coefficients in `ZZ_I`) (`_cancelled`).
fn cancelled(e: &Basic) -> R {
    match failed(crate::polys::polytools::cancel(e, &[]))? {
        Some(found) => Ok(found),
        None => expand(e),
    }
}

/// The coefficients of `x**0`, ..., `x**degree` of a polynomial of degree at
/// most `degree` (by derivatives at 0: the polynomial layer does not take
/// every coefficient domain), or `None` (`_polynomial_coefficients`).
fn polynomial_coefficients(e: &Basic, x: &Basic, degree: usize) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Vec<Basic> = Vec::new();
    let mut derivative: Basic = expand(e)?;
    for k in 0..=degree {
        found.push(expand(&div(
            &subs(&derivative, x, &Basic::zero())?,
            &factorial(k as i64)?,
        )?)?);
        derivative = expand(&diff(&derivative, x)?)?;
    }
    Ok((derivative == Basic::zero()).then_some(found))
}

/// The integral of `polynomial*exp(exponent)` for a quadratic exponent
/// `-A*x**2 + B*x + C`: `(value, A, B)` (`_gaussian_term`, whose `C` no
/// caller reads).
fn gaussian_term(
    polynomial: &Basic,
    exponent: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let q: Option<Vec<Basic>> = polynomial_coefficients(exponent, x, 2)?;
    let p: Option<Vec<Basic>> = polynomial_coefficients(polynomial, x, MAX_DEGREE)?;
    let (Some(q), Some(p)) = (q, p) else {
        return Ok(None);
    };
    if q[2] == Basic::zero() {
        return Ok(None);
    }
    let (scale, linear): (Basic, Basic) = (expand(&neg(&q[2])?)?, q[1].clone());
    let two: Basic = Basic::int(2);
    let x0: Basic = cancelled(&div(&linear, &mul2(&two, &scale)?)?)?;
    let shift: Basic = cancelled(&add2(
        &q[0],
        &div(&pow(&linear, &two)?, &mul2(&Basic::int(4), &scale)?)?,
    )?)?;
    let mut moved: Vec<Basic> = Vec::new();
    for (k, c) in p.iter().enumerate() {
        moved.push(mul2(c, &pow(&add2(x, &x0)?, &Basic::int(k as i64))?)?);
    }
    let Some(taylor) = polynomial_coefficients(&crate::core::add::add(&moved)?, x, MAX_DEGREE)? else {
        return Ok(None);
    };
    let s: Basic = sqrt(&scale)?;
    let mut total: Basic = Basic::zero();
    for (n, c) in taylor.iter().enumerate() {
        if *c == Basic::zero() {
            continue;
        }
        let n: i64 = n as i64;
        let part: Basic = if *a == neg_oo() && *b == oo() {
            whole_line(n, &s)?
        } else if *b == oo() {
            upper_tail(n, &expand(&sub(a, &x0)?)?, &scale, &s)?
        } else {
            let sign: Basic = Basic::int(if n % 2 == 0 { 1 } else { -1 });
            mul2(&sign, &upper_tail(n, &expand(&sub(&x0, b)?)?, &scale, &s)?)?
        };
        total = add2(&total, &mul2(c, &part)?)?;
    }
    Ok(Some((mul2(&exp(&shift)?, &total)?, scale, linear)))
}

/// `Integral(P(x)*exp(-A*x**2 + B*x + C), (x, a, b))` for a polynomial `P`
/// over `(c, oo)`, `(-oo, c)` or the real line (a sum of such, with `sin`,
/// `cos`, `sinh` and `cosh` of affine arguments as exponentials), with a
/// plain parameter in some `A` or `B`: rule 2 of the module, under the
/// condition that every `re(A) > 0`; `None` for another integrand
/// (`gaussian_integral`).
pub fn gaussian_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if (*a != neg_oo() && *b != oo()) || *a == oo() || *b == neg_oo() {
        return Ok(None);
    }
    for end in [a, b] {
        if *end != oo() && *end != neg_oo() && !real_end(end, assumptions)? {
            return Ok(None);
        }
    }
    let plain: Vec<Basic> = plain_parameters(f, x, assumptions)?;
    if plain.is_empty() {
        return Ok(None);
    }
    let Some(grouped) = gaussian_terms(f, x)? else {
        return Ok(None);
    };
    let mut total: Basic = Basic::zero();
    let mut scales: Vec<Basic> = Vec::new();
    let mut parametric: bool = false;
    for (exponent, polynomial) in &grouped {
        if *polynomial == Basic::zero() {
            continue;
        }
        let Some((value, scale, linear)) = gaussian_term(polynomial, exponent, x, a, b)? else {
            return Ok(None);
        };
        parametric = parametric || meets(&scale, &plain) || meets(&linear, &plain);
        total = add2(&total, &value)?;
        if !scales.contains(&scale) {
            scales.push(scale);
        }
    }
    if !parametric || scales.is_empty() {
        return Ok(None);
    }
    let condition: Option<Basic> = decide(&positive_real_parts(&scales, assumptions)?, assumptions)?;
    let Some(condition) = condition.filter(|c| !is_false(c) && !undefined(&total)) else {
        return Ok(None);
    };
    let value: Basic = failed(factor_terms(&total))?.unwrap_or(total);
    Ok(Some(ConditionalValue::new(value, condition)))
}

// -- continuation from real values

/// The tube `{q : re(q) in R}` over the open polyhedron `R` of the real
/// parts of the variables, given by strict linear inequalities
/// `sum(c*re(q)) + c0 > 0` with rational coefficients and a real number `c0`
/// (`_Tube`).
pub struct Tube {
    variables: Vec<Basic>,
    inequalities: Vec<Inequality>,
    /// a real symbol for the real part of each variable
    reals: Vec<(Basic, Basic)>,
}

impl Tube {
    pub fn new(variables: &[Basic], inequalities: Vec<Inequality>) -> Tube {
        Tube {
            variables: variables.to_vec(),
            inequalities,
            reals: variables
                .iter()
                .map(|q| (q.clone(), dummy("r", &[(Predicate::real, true)])))
                .collect(),
        }
    }

    fn statement(&self, coefficients: &[(Basic, Rat)], constant: &Basic) -> R {
        gt(&combination(coefficients, constant, &self.reals)?, &Basic::zero())
    }

    fn statements(&self) -> PolyResult<Vec<Basic>> {
        self.inequalities.iter().map(|(c, c0)| self.statement(c, c0)).collect()
    }

    /// Whether `sum(c*re(q)) + c0 > 0` on the whole tube (`implies`).
    fn implies(&self, coefficients: &[(Basic, Rat)], constant: &Basic) -> PolyResult<bool> {
        if coefficients.is_empty() {
            return Ok(yes(constant, Predicate::extended_positive));
        }
        for (own, c0) in &self.inequalities {
            // (a positive multiple of one of the inequalities, at least as large)
            if own.len() != coefficients.len() {
                continue;
            }
            let ratios: Option<Vec<Rat>> = own
                .iter()
                .map(|(q, c)| coefficients.iter().find(|(p, _)| p == q).map(|(_, d)| d.clone() / c))
                .collect();
            let Some(ratios) = ratios else {
                continue;
            };
            let ratio: &Rat = &ratios[0];
            if ratios.iter().all(|r| r == ratio)
                && *ratio > Rat::ZERO
                && yes(
                    &expand(&sub(constant, &mul2(&number(ratio), c0)?)?)?,
                    Predicate::extended_nonnegative,
                )
            {
                return Ok(true);
            }
        }
        let query: Basic = self.statement(coefficients, constant)?;
        Ok(attempt_within(Some(2.0), || known(&query, &self.statements()?))? == Some(true))
    }

    /// The bounds of `re(q)` on a tube whose inequalities have one variable
    /// each, `None` otherwise (`interval`).
    fn interval(&self, q: &Basic) -> PolyResult<Option<(f64, f64)>> {
        let (mut low, mut high): (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
        for (coefficients, constant) in &self.inequalities {
            let [(variable, c)] = coefficients.as_slice() else {
                return Ok(None);
            };
            if variable != q {
                continue;
            }
            let quotient: Basic = div(&neg(constant)?, &number(c))?;
            let Some(bound) = failed(crate::core::evalf::to_float(&quotient))? else {
                return Ok(None);
            };
            if rat_is_negative(c) {
                high = high.min(bound);
            } else {
                low = low.max(bound);
            }
        }
        Ok(Some((low, high)))
    }
}

/// The rational coefficients of the variables in `e` and what is left,
/// expanded; `None` when a coefficient is not a rational number.
fn affine_in(e: Basic, variables: &[Basic]) -> PolyResult<Option<Inequality>> {
    let mut coefficients: Vec<(Basic, Rat)> = Vec::new();
    let mut linear: Vec<Basic> = Vec::new();
    for q in variables {
        let c: Basic = diff(&e, q)?;
        if c == Basic::zero() {
            continue;
        }
        let Some(value) = c.as_rational() else {
            return Ok(None);
        };
        coefficients.push((q.clone(), value.clone()));
        linear.push(mul2(&c, q)?);
    }
    let constant: Basic = expand(&sub(&e, &crate::core::add::add(&linear)?)?)?;
    Ok(Some((coefficients, constant)))
}

/// `e` as `sum(c*q) + c0` with rational `c` and a number `c0`: the
/// coefficients and `re(c0)`; `None` otherwise (`_real_affine`).
fn real_affine(e: &Basic, variables: &[Basic]) -> PolyResult<Option<Inequality>> {
    let Some((coefficients, constant)) = affine_in(expand(e)?, variables)? else {
        return Ok(None);
    };
    if !constant.free_symbols().is_empty() || !crate::core::assumptions::is_number(&constant) {
        return Ok(None);
    }
    let real: Basic = real_part(&constant, &[])?;
    Ok(yes(&real, Predicate::extended_real).then_some((coefficients, real)))
}

/// Whether `re(e) > 0` on the tube, for `e` affine in the variables with
/// real coefficients (`_right_half_plane`).
fn right_half_plane(e: &Basic, tube: &Tube) -> PolyResult<bool> {
    match real_affine(e, &tube.variables)? {
        None => Ok(false),
        Some((coefficients, constant)) => tube.implies(&coefficients, &constant),
    }
}

/// (`_left_half_plane`)
fn left_half_plane(e: &Basic, tube: &Tube) -> PolyResult<bool> {
    let Some((coefficients, constant)) = real_affine(e, &tube.variables)? else {
        return Ok(false);
    };
    let opposite: Vec<(Basic, Rat)> = coefficients.into_iter().map(|(q, c)| (q, -c)).collect();
    tube.implies(&opposite, &neg(&constant)?)
}

/// The real parts of the roots of a polynomial with real coefficients, by
/// mpmath's `polyroots`; `None` when they are not found.
fn real_parts_of_roots(factor: &Poly) -> PolyResult<Option<Vec<f64>>> {
    const EXTRA: usize = 60;
    let coefficients: PolyResult<Vec<f64>> = factor
        .all_coeffs()
        .and_then(|cs| cs.iter().map(crate::core::evalf::to_float).collect());
    let Some(coefficients) = failed(coefficients)? else {
        return Ok(None);
    };
    let exact: Option<Vec<Rat>> = coefficients.into_iter().map(|c| Rat::try_from(c).ok()).collect();
    let Some(exact) = exact else {
        return Ok(None);
    };
    let values: Vec<crate::core::evalf::Complex> = exact
        .iter()
        .map(|c| crate::core::evalf::complex_real(crate::core::evalf::real_rat(c, 53 + EXTRA), 53 + EXTRA))
        .collect();
    let roots = crate::polys::regularchains::solutions::polyroots_complex(&values, 100, EXTRA, 53);
    Ok(roots.map(|roots| {
        roots
            .iter()
            .map(|root| crate::core::evalf::parts(root).0.to_f64().value())
            .collect()
    }))
}

/// Whether `e` has no zero on the tube: a product of factors affine in the
/// variables with real coefficients, each with a real part of one sign, or
/// of polynomials in one variable whose roots have their real parts off the
/// interval of that variable (`_no_zero`).
fn no_zero(e: &Basic, tube: &Tube) -> PolyResult<bool> {
    if !has_any(e, &tube.variables) {
        return Ok(yes(e, Predicate::nonzero) || (crate::core::assumptions::is_number(e) && *e != Basic::zero()));
    }
    if e.is_pow() && e.args()[1].is_integer_value() {
        return no_zero(&e.args()[0], tube);
    }
    if e.is_mul() {
        for factor in e.args() {
            if !no_zero(factor, tube)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if right_half_plane(e, tube)? || left_half_plane(e, tube)? {
        return Ok(true);
    }
    let variables: Vec<&Basic> = tube.variables.iter().filter(|q| e.has(q)).collect();
    let [q] = variables.as_slice() else {
        return Ok(false);
    };
    let gens: &[Basic] = std::slice::from_ref(*q);
    let interval: Option<(f64, f64)> = tube.interval(q)?;
    let Some((_, factors)) = failed(crate::polys::polytools::factor_list(e, gens))? else {
        return Ok(false);
    };
    for (factor, _) in &factors {
        let Some(factor) = failed(Poly::new(factor, gens))? else {
            return Ok(false);
        };
        if factor.degree(0)? == 1 {
            let written: Basic = factor.as_expr()?;
            if !right_half_plane(&written, tube)? && !left_half_plane(&written, tube)? {
                return Ok(false);
            }
            continue;
        }
        let Some((low, high)) = interval else {
            return Ok(false);
        };
        let Some(reals) = real_parts_of_roots(&factor)? else {
            return Ok(false);
        };
        if reals.iter().any(|real| low - 1e-9 < *real && *real < high + 1e-9) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `e` stays off `(-oo, 0]` on the tube (its real part positive
/// there) (`_off_the_cut`).
fn off_the_cut(e: &Basic, tube: &Tube) -> PolyResult<bool> {
    if !has_any(e, &tube.variables) {
        return Ok(yes(e, Predicate::extended_positive)
            || (crate::core::assumptions::is_number(e)
                && is(e, Predicate::extended_nonpositive) == Some(false)
                && *e != Basic::zero()));
    }
    right_half_plane(e, tube)
}

/// Whether `e`, an expression in the variables of the tube, is proved
/// analytic on it: built from the variables by sums, products, entire
/// functions, powers with integer exponents of factors without zeros there,
/// and functions with a branch cut on `(-oo, 0]` (logarithms, powers,
/// `besselk`, `uppergamma`, ...) of arguments whose real part is positive
/// there; `gamma` of an argument with a positive real part. `false` when it
/// cannot be proved (`analytic_on_tube`).
pub fn analytic_on_tube(e: &Basic, tube: &Tube) -> PolyResult<bool> {
    if !has_any(e, &tube.variables) || tube.variables.contains(e) {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        for argument in e.args() {
            if !analytic_on_tube(argument, tube)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if exponent.is_integer_value() {
            return Ok(analytic_on_tube(base, tube)? && (nonnegative_integer(exponent) || no_zero(base, tube)?));
        }
        return Ok(analytic_on_tube(exponent, tube)? && analytic_on_tube(base, tube)? && off_the_cut(base, tube)?);
    }
    let Head::Function(function) = e.head() else {
        return Ok(false);
    };
    let arguments: &[Basic] = e.args();
    let constant = |argument: &Basic| !has_any(argument, &tube.variables);
    match function {
        Function::Exp
        | Function::Sin
        | Function::Cos
        | Function::Sinh
        | Function::Cosh
        | Function::Erf
        | Function::Erfc
        | Function::Erfi => analytic_on_tube(&arguments[0], tube),
        Function::Log => Ok(analytic_on_tube(&arguments[0], tube)? && off_the_cut(&arguments[0], tube)?),
        Function::Gamma => Ok(analytic_on_tube(&arguments[0], tube)? && right_half_plane(&arguments[0], tube)?),
        Function::PolyGamma => Ok(arguments[0].is_integer_value()
            && analytic_on_tube(&arguments[1], tube)?
            && right_half_plane(&arguments[1], tube)?),
        Function::BesselK | Function::BesselY => Ok(constant(&arguments[0])
            && analytic_on_tube(&arguments[1], tube)?
            && off_the_cut(&arguments[1], tube)?),
        Function::BesselJ | Function::BesselI => {
            if !constant(&arguments[0]) || !analytic_on_tube(&arguments[1], tube)? {
                return Ok(false);
            }
            Ok(arguments[0].is_integer_value() || off_the_cut(&arguments[1], tube)?)
        }
        // (entire in the order, analytic in the argument off the cut)
        Function::UpperGamma | Function::Expint => Ok(analytic_on_tube(&arguments[0], tube)?
            && analytic_on_tube(&arguments[1], tube)?
            && off_the_cut(&arguments[1], tube)?),
        // gamma(s)*z**s*(an entire function of s and z): poles of gamma(s)
        Function::LowerGamma => Ok(analytic_on_tube(&arguments[0], tube)?
            && right_half_plane(&arguments[0], tube)?
            && analytic_on_tube(&arguments[1], tube)?
            && off_the_cut(&arguments[1], tube)?),
        _ => Ok(false),
    }
}

/// A conjunction of strict inequalities linear in the variables with
/// rational coefficients, as `(coefficients, constant)` for `> 0`; `None` for
/// another condition (`_linear_inequalities`).
fn linear_inequalities(condition: &Basic, variables: &[Basic]) -> PolyResult<Option<Vec<Inequality>>> {
    if is_true(condition) {
        return Ok(Some(Vec::new()));
    }
    let mut found: Vec<Inequality> = Vec::new();
    for part in crate::integrals::conditions::conjuncts(condition) {
        let difference: Basic = match part.head() {
            Head::Relational(RelOp::Gt) => sub(&part.args()[0], &part.args()[1])?,
            Head::Relational(RelOp::Lt) => sub(&part.args()[1], &part.args()[0])?,
            _ => return Ok(None),
        };
        let Some((coefficients, constant)) = affine_in(expand(&difference)?, variables)? else {
            return Ok(None);
        };
        if !constant.free_symbols().is_empty() || !yes(&constant, Predicate::extended_real) {
            return Ok(None);
        }
        found.push((coefficients, constant));
    }
    Ok(Some(found))
}

/// The sign `sigma` which makes `sigma*q*g` decay to `-oo` at an infinite
/// end of the range: `-1` where `g` grows to `oo`, `1` where it goes to
/// `-oo` (`_direction`).
fn direction(g: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<i64>> {
    for (end, side) in [(b, "-"), (a, "+")] {
        if *end != oo() && *end != neg_oo() {
            continue;
        }
        let found: Option<Basic> = attempt_within(budget(16.0), || crate::core::limits::limit(g, x, end, side))?;
        match found {
            Some(value) if value == oo() => return Ok(Some(-1)),
            Some(value) if value == neg_oo() => return Ok(Some(1)),
            _ => {}
        }
    }
    Ok(None)
}

/// `f = h*exp(E)` with the plain parameters in `E` alone: `(h, E)`; a power
/// `x**e` with the parameters in `e` and `x` positive on the range is
/// `exp(e*log(x))` (`_split`).
fn split(f: &Basic, x: &Basic, plain: &[Basic], positive_variable: bool) -> PolyResult<Option<(Basic, Basic)>> {
    let mut h: Basic = Basic::one();
    let mut exponent: Basic = Basic::zero();
    for factor in factors_of(f) {
        if !has_any(&factor, plain) {
            h = mul2(&h, &factor)?;
        } else if is_function(&factor, &[Function::Exp]) {
            exponent = add2(&exponent, &factor.args()[0])?;
        } else if factor.is_pow() && factor.args()[0] == *x && positive_variable {
            // (x**e = exp(e*log(x)) for x > 0)
            let log_x: Basic = Basic::new(Head::Function(Function::Log), vec![x.clone()]);
            exponent = add2(&exponent, &mul2(&factor.args()[1], &log_x)?)?;
        } else {
            return Ok(None);
        }
    }
    Ok(Some((h, exponent)))
}

/// `Integral(f, (x, a, b))` for an integrand `h(x)*exp(sum(p*g(x)))` in
/// which the plain parameters `p` occur only linearly in the exponent, `g`
/// real and `h` of one sign on the range: rule 3 of the module, the value
/// computed by `integrate` for positive parameters (`p = sigma*q`, `q > 0`)
/// and continued to the tube of the complex parameters on which it is proved
/// analytic; `None` otherwise (`continued_integral`).
pub fn continued_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    integrate: IntegratorOf,
) -> OptCV {
    let zero: Basic = Basic::zero();
    let plain: Vec<Basic> = plain_parameters(f, x, assumptions)?;
    if plain.is_empty() || has_any(a, &plain) || has_any(b, &plain) {
        return Ok(None);
    }
    let positive_variable: bool = yes(a, Predicate::extended_nonnegative) || known(&ge(a, &zero)?, assumptions)?;
    let Some((h, exponent)) = split(f, x, &plain, positive_variable)? else {
        return Ok(None);
    };
    let exponent: Basic = expand(&exponent)?;
    let mut slopes: Vec<Basic> = Vec::new();
    let mut linear: Vec<Basic> = Vec::new();
    for p in &plain {
        let g: Basic = diff(&exponent, p)?;
        if has_any(&g, &plain) || !g.has(x) {
            return Ok(None);
        }
        linear.push(mul2(p, &g)?);
        slopes.push(g);
    }
    let rest: Basic = expand(&sub(&exponent, &crate::core::add::add(&linear)?)?)?;
    if has_any(&rest, &plain) {
        return Ok(None);
    }
    let mut on_range: Vec<Basic> = assumptions.to_vec();
    if *a != neg_oo() {
        on_range.push(gt(x, a)?);
    }
    if *b != oo() {
        on_range.push(lt(x, b)?);
    }
    for g in &slopes {
        if attempt_within(budget(8.0), || is_real(g, &on_range))? != Some(true) {
            return Ok(None);
        }
    }
    let weight: Basic = mul2(&h, &exp(&rest)?)?;
    let one_sign = || -> PolyResult<bool> {
        Ok(known(&ge(&weight, &zero)?, &on_range)?
            || known(&crate::core::relational::le(&weight, &zero)?, &on_range)?)
    };
    if attempt_within(budget(8.0), one_sign)? != Some(true) {
        return Ok(None);
    }
    let mut signs: Vec<Basic> = Vec::new();
    for g in &slopes {
        let Some(sign) = direction(g, x, a, b)? else {
            return Ok(None);
        };
        signs.push(Basic::int(sign));
    }
    let variables: Vec<Basic> = plain
        .iter()
        .map(|p| {
            dummy(
                &crate::integrals::antiderivative::symbol_name(p),
                &[(Predicate::positive, true)],
            )
        })
        .collect();
    let mut forward: Vec<(Basic, Basic)> = Vec::new();
    let mut backward: Vec<(Basic, Basic)> = Vec::new();
    for ((p, q), sign) in plain.iter().zip(&variables).zip(&signs) {
        forward.push((p.clone(), mul2(sign, q)?));
        backward.push((q.clone(), mul2(sign, p)?));
    }
    let g: Basic = crate::core::subs::subs_mapping(f, &forward)?;
    let Some(found) = integrate(&g, x, a, b, assumptions)? else {
        return Ok(None);
    };
    let value: Basic = found.value;
    let unusable = |h: &Head| {
        matches!(
            h,
            Head::Integral
                | Head::Piecewise
                | Head::NaN
                | Head::ComplexInfinity
                | Head::Infinity
                | Head::NegativeInfinity
        )
    };
    if has_head(&value, &unusable) || meets(&value, &plain) {
        return Ok(None);
    }
    let Some(given) = linear_inequalities(&found.condition, &variables)? else {
        return Ok(None);
    };
    let mut inequalities: Vec<Inequality> = variables
        .iter()
        .map(|q| (vec![(q.clone(), Rat::ONE)], zero.clone()))
        .collect();
    inequalities.extend(given);
    let mut expressions: Vec<Basic> = Vec::new();
    for (coefficients, constant) in &inequalities {
        expressions.push(combination(coefficients, constant, &backward)?);
    }
    let tube: Tube = Tube::new(&variables, inequalities);
    if attempt_within(budget(8.0), || analytic_on_tube(&value, &tube))? != Some(true) {
        return Ok(None);
    }
    let condition: Option<Basic> = decide(&positive_real_parts(&expressions, assumptions)?, assumptions)?;
    let Some(condition) = condition.filter(|c| !is_false(c)) else {
        return Ok(None);
    };
    Ok(Some(ConditionalValue::new(
        crate::core::subs::subs_mapping(&value, &backward)?,
        condition,
    )))
}

/// The exact rules of the module in turn (exponential polynomials,
/// Gaussians, exponentials of exponentials): `Integral(f, (x, a, b))` with
/// plain parameters under the exact condition of absolute convergence, or
/// `None`. [`super::definite::conditional_integral`] tries them before its
/// other methods (`plain_parameter_integral`).
pub fn plain_parameter_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if plain_parameters(f, x, assumptions)?.is_empty() {
        return Ok(None);
    }
    for rule in [
        exponential_polynomial_integral,
        gaussian_integral,
        exponential_substitution_integral,
    ] {
        if let Some(found) = rule(f, x, a, b, assumptions)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// [`continued_integral`] under a quarter of the time limit, or `None`.
/// [`super::definite::conditional_integral`] tries it after its other
/// methods, when they have no value: the region it gives lies in the orthant
/// of the signs of decay, and may be smaller than the one of another method
/// (`x**p*exp(-x**2)` over `(0, oo)` would be taken for `-1 < re(p) < 0`
/// only) (`continued_plain_integral`).
pub fn continued_plain_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    integrate: IntegratorOf,
) -> OptCV {
    if plain_parameters(f, x, assumptions)?.is_empty() {
        return Ok(None);
    }
    Ok(attempt_within(budget(4.0), || continued_integral(f, x, a, b, assumptions, integrate))?.flatten())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn conditions_in_real_and_imaginary_parts() {
        let (s, a, v) = (symbol("s"), symbol("a"), symbol("v"));
        let twice: Basic = mul2(&Basic::int(2), &a).unwrap();
        // a redundant inequality is dropped, the leading parameter alone on the left
        let found = positive_real_parts(&[sub(&s, &twice).unwrap(), s.clone(), add2(&s, &twice).unwrap()], &[]);
        assert_eq!(found.unwrap().to_string(), "(re(s) > -2*re(a)) & (re(s) > 2*re(a))");
        let rotated: Basic = add2(&mul2(&Basic::imaginary_unit(), &v).unwrap(), &Basic::one()).unwrap();
        assert_eq!(positive_real_parts(&[rotated], &[]).unwrap().to_string(), "im(v) < 1");
    }

    #[test]
    fn laplace_transform_of_one() {
        let (x, a) = (symbol("x"), symbol("a"));
        let f: Basic = exp(&neg(&mul2(&a, &x).unwrap()).unwrap()).unwrap();
        let found = exponential_polynomial_integral(&f, &x, &Basic::zero(), &oo(), &[]).unwrap();
        assert_eq!(found.unwrap().repr(), "ConditionalValue(1/a, re(a) > 0)");
        // no plain parameter in the exponent
        let g: Basic = exp(&neg(&x).unwrap()).unwrap();
        assert!(exponential_polynomial_integral(&g, &x, &Basic::zero(), &oo(), &[])
            .unwrap()
            .is_none());
        assert!(!divergent_exponential_polynomial(&g, &x, &Basic::zero(), &oo()).unwrap());
    }
}
