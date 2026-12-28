//! Port of `sympy_extras/solvers/nonlinear_ode.py`: nonlinear ordinary
//! differential equations of order two and higher reduced by their form.
//!
//! An equation `F(x, y, y', \dots, y^{(n)}) = 0` of order `n \ge 2` which is
//! not linear is reduced to one of lower order by the classical
//! substitutions of the textbooks, in this order:
//!
//! * **the dependent variable missing.** When `y, y', \dots, y^{(k-1)}` do
//!   not occur, `p = y^{(k)}` satisfies an equation of order `n - k`; its
//!   solution is integrated `k` times (Kamke 4.4, Murphy A.2).
//! * **exact equations and integrating factors.** `F` is the total
//!   derivative `D G` of an expression of order `n - 1` exactly when its
//!   Euler operator vanishes; `G` is built from the top down: `F` is then
//!   linear in `y^{(n)}`, `F = A y^{(n)} + B`, the part `P = \int A\,
//!   dy^{(n-1)}` of `G` is subtracted (`F - D P` has order `n - 1`) and the
//!   step repeated down to a function of `x` alone, which is integrated.
//!   `G = C_1` is the first integral (Kamke 4.1, Polyanin 0.2.6).
//!   The multipliers `1/x, 1/x^2, x, 1/y^2, 1/y'^2, \dots` are tried
//!   (a first integral which is a sum of logarithms is exponentiated), and
//!   for `n = 2` the
//!   integrating factors `\mu(x, y)` and `\mu(y')` of Cheb-Terrab and Roche
//!   (`integrating_factor_xy`,
//!   `integrating_factor_p`), which
//!   cover Liouville's equations `y'' + g(y) y'^2 + f(x) y' = 0`.
//! * **the independent variable missing** (autonomous equations). `y' =
//!   p(y)` takes `y^{(k)}` to `(p\, d/dy)^{k-1} p`, an equation of order
//!   `n - 1` for `p(y)`; then `x = \int dy/p(y) + C` is a quadrature, made
//!   explicit when the native `solve` inverts it (Kamke 4.3).
//! * **the inversion** `x = 1/t, y = u/t`, when it makes the equation
//!   autonomous (the projective symmetry `x^2 \partial_x + x y
//!   \partial_y`: `y'' = A x^n y^m` with `n + m + 3 = 0`, Polyanin
//!   2.3.1).
//! * **scale invariance.** When the equation is invariant under `x \to
//!   \lambda x, y \to \lambda^b y` (equidimensional equations for `b = 0`,
//!   the Emden--Fowler and Lane--Emden equations which have the symmetry),
//!   `x = e^t, y = e^{b t} u(t)` makes it autonomous; under `x \to \lambda x,
//!   y \to y + c \log \lambda` (`e^y` terms, Liouville--Bratu--Gelfand),
//!   `y = u(t) + c t`; under `y \to \lambda y` alone, `w = y'/y` lowers the
//!   order by one and `y = C e^{\int w\, dx}` (Kamke 4.5-4.7,
//!   Hydon 4.1).
//!
//! Each reduced equation is solved by
//! `solve_ode`'s chain of methods (the
//! classical hints, the first order solvers, these reductions again, the
//! point symmetries), and every solution is substituted into the equation
//! before it is returned. An equation with no closed form (the Painlevé
//! equations, Blasius' equation) is left unsolved.
//!
//! The choices (`docs/conventions.md`, "Nonlinear ODEs of order two and
//! more"): the first reduction which gives a solution is taken, and among
//! the first integrals those whose equation is linear come first; the
//! singular solutions (`y' = 0` in `y' = p(y)`) are not returned; a
//! quadrature without an elementary antiderivative is left as an
//! `Integral` in an implicit relation; a root of an inverted relation is
//! kept only when it solves the relation at a quarter at least of the real
//! sample points where it is real; the constants of an explicit solution
//! under a root of constants alone are renamed `-C`, `C^2`, `-C^2`, those
//! in exponentials only `\log C`, when the solution gets shorter.
//!
//! The module works on the objects of the core and imports no SymPy: the
//! quadratures come from the native indefinite integration
//! (`closed_antiderivative`), an
//! unevaluated `Integral` being left
//! in an implicit solution when there is none in closed form; the
//! inversions are those of the native `solve`.
//!
//! # References
//!
//! * Kamke: E. Kamke, Differentialgleichungen: Lösungsmethoden und
//!   Lösungen I, Teubner 1977, Teil A, Kapitel 4 (equations of order n).
//! * Polyanin: A. D. Polyanin, V. F. Zaitsev, Handbook of Exact Solutions
//!   for Ordinary Differential Equations, 2nd ed., Chapman & Hall/CRC
//!   2003, sections 0.2, 2.3 (Emden--Fowler) and 2.9 (Liouville).
//! * Murphy: G. M. Murphy, Ordinary Differential Equations and Their
//!   Solutions, Van Nostrand 1960, part A, chapter 2.
//! * Hydon: P. E. Hydon, Symmetry Methods for Differential Equations,
//!   Cambridge University Press 2000, section 4.1.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::{as_coeff_mul, factors_of, is_expr, terms_of};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, rat, Int, Rat};
use crate::random::PyRandom;
use crate::solvers::implicit_forms::{derivatives_in, variable_counts};
use crate::solvers::kovacic::replaced;
use crate::solvers::linear_ode::normal;
use crate::solvers::names::{free_name, is_constant_name, name_of, names_in, Aside};

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;
type Timeout = Option<f64>;
type Rule = Vec<(Basic, Basic)>;

/// The deepest nesting of reductions (each lowers the order, or makes the
/// equation autonomous) (`_MAX_DEPTH`).
const MAX_DEPTH: usize = 4;
/// The random points at which the weights of a scaling are guessed
/// (`_SCALING_POINTS`).
const SCALING_POINTS: usize = 3;
/// The random points at which a root of a relation is tested
/// (`_ROOT_SAMPLES`).
const ROOT_SAMPLES: usize = 24;
/// The seconds spent on the inversion of a relation by `solve`, with no time
/// limit (`_INVERSION_TIME`).
const INVERSION_TIME: f64 = 30.0;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn reciprocal(a: &Basic) -> R {
    pow(a, &int(-1))
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), reciprocal(b)?])
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
/// `f` or its `k`-th derivative (`diff(f, x, k) if k else f`).
fn derivative(f: &Basic, x: &Basic, k: usize) -> R {
    if k == 0 {
        return Ok(f.clone());
    }
    crate::core::function::diff(f, &[(x.clone(), k as u64)])
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[]).0
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn eq(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
fn is_eq(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn function_of(name: &str, x: &Basic) -> R {
    Arc::new(UndefinedFunction::new(name, None, &[])).apply(vec![x.clone()])
}
fn expr(e: &Basic) -> R {
    if is_expr(e) {
        return Ok(e.clone());
    }
    Err(PolyError::Type(format!("expected an expression, got {}", e)))
}
fn as_zero(equation: &Basic) -> R {
    if is_eq(equation) {
        return sub(&expr(&equation.args()[0])?, &expr(&equation.args()[1])?);
    }
    expr(equation)
}
/// The variable of `f(x)`, the `ValueError` of the Python otherwise.
fn variable_of(f: &Basic) -> R {
    match f.args().first() {
        Some(x) if x.is_symbol() => Ok(x.clone()),
        _ => Err(PolyError::Value(format!(
            "the unknown must be a function of a symbol, not {}",
            f
        ))),
    }
}
fn within<T>(timeout: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout, f)
}
/// The time limit of the tidying of a solution: a tenth of a step's
/// (`_fraction_of`).
fn fraction_of(timeout: Timeout) -> Timeout {
    timeout.map(|t| t / 10.0)
}
fn contains_free(e: &Basic, s: &Basic) -> bool {
    e.free_symbols().contains(s)
}
fn joined(taken: &BTreeSet<String>, e: &Basic) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = taken.clone();
    names.extend(names_in(std::slice::from_ref(e)));
    names
}
fn sorted_by_name(symbols: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut sorted: Vec<Basic> = symbols.into_iter().collect();
    sorted.sort_by_key(|s| name_of(s).to_string());
    sorted
}

/// The jet coordinates `y_0 = y, y_1 = y', \dots` of one unknown `f(x)`,
/// dummies made as they are needed (`_Jets`).
struct Jets {
    f: Basic,
    x: Basic,
    y: RefCell<Vec<Basic>>,
}

impl Jets {
    fn new(f: &Basic, x: &Basic) -> Jets {
        Jets {
            f: f.clone(),
            x: x.clone(),
            y: RefCell::new(Vec::new()),
        }
    }

    /// The jet of order `k` (`__getitem__`).
    fn get(&self, k: usize) -> Basic {
        let mut y = self.y.borrow_mut();
        while y.len() <= k {
            let name: String = format!("y{}", y.len());
            y.push(dummy(&name));
        }
        y[k].clone()
    }

    /// `e` with `f` and its derivatives replaced by the jets (`None` when `f`
    /// occurs otherwise, under an integral or with another argument).
    fn forward(&self, e: &Basic) -> R2 {
        let mut e: Basic = e.clone();
        let mut done: Rule = Vec::new();
        for d in derivatives_in(&e) {
            if d.args()[0] != self.f {
                let value: Basic = crate::core::function::doit(&d)?;
                done.push((d, value));
            }
        }
        if !done.is_empty() {
            e = replaced(&e, &done)?;
        }
        let mut rule: Rule = Vec::new();
        for d in derivatives_in(&e) {
            let counts: Vec<(Basic, u64)> = variable_counts(&d)?;
            if d.args()[0] != self.f || counts.iter().any(|(v, _)| *v != self.x) {
                return Ok(None);
            }
            let order: u64 = counts.iter().map(|(_, n)| *n).sum();
            rule.push((d, self.get(order as usize)));
        }
        rule.push((self.f.clone(), self.get(0)));
        let jet: Basic = replaced(&e, &rule)?;
        Ok(Some(jet).filter(|j| !j.has(&self.f)))
    }

    /// The jets of `e` replaced by `f` and its derivatives.
    fn back(&self, e: &Basic) -> R {
        let jets: Vec<Basic> = self.y.borrow().clone();
        let mut rule: Rule = Vec::new();
        for (k, s) in jets.into_iter().enumerate() {
            rule.push((s, derivative(&self.f, &self.x, k)?));
        }
        replaced(e, &rule)
    }

    /// The orders of the jets in `e`, ascending.
    fn orders(&self, e: &Basic) -> Vec<usize> {
        let symbols: BTreeSet<Basic> = e.free_symbols();
        let y = self.y.borrow();
        (0..y.len()).filter(|k| symbols.contains(&y[*k])).collect()
    }

    /// The highest order of a jet in `e` (`None` for none, Python's -1).
    fn order(&self, e: &Basic) -> Option<usize> {
        self.orders(e).last().copied()
    }

    /// The lowest order of a jet in `e` (`None` for none).
    fn lowest(&self, e: &Basic) -> Option<usize> {
        self.orders(e).first().copied()
    }

    /// The total derivative `D_x e`.
    fn total(&self, e: &Basic) -> R {
        let mut result: Basic = diff(e, &self.x)?;
        if let Some(top) = self.order(e) {
            for k in 0..=top {
                let partial: Basic = diff(e, &self.get(k))?;
                if !is_zero(&partial) {
                    result = add(&[result, mul(&[self.get(k + 1), partial])?])?;
                }
            }
        }
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// the steps handed to the other solvers

/// An antiderivative of `e` in `v` (the generic one, without the cases of the
/// parameters; with `closed` none with a `Piecewise`), `None` when none is
/// found in time (`_antiderivative`).
fn antiderivative(e: &Basic, v: &Basic, timeout: Timeout, closed: bool) -> R2 {
    if is_zero(e) {
        return Ok(Some(Basic::zero()));
    }
    Ok(within(timeout, || {
        crate::integrals::indefinite::closed_antiderivative(e, v, false, closed, None)
    })?
    .flatten())
}

/// An antiderivative, or the unevaluated `Integral` (`_quadrature`).
fn quadrature(e: &Basic, v: &Basic, timeout: Timeout) -> R {
    match antiderivative(e, v, timeout, false)? {
        Some(found) => Ok(found),
        None => crate::integrals::integral::integral(e, v, None),
    }
}

/// The solutions of `relation = 0` for `target` by the native `solve`. When
/// the relation is not solved as it is, it is divided by the common factor of
/// its terms in `target` (`c*(log(t - a) - log(t + a)) = x` with a symbolic
/// `c`), an inverse function of its only term in `target` is taken off
/// (`log(g(t)) = k` is `g(t) = exp(k)`) and its parts free of `target` are
/// replaced by symbols ([`abstracted`]). The roots which squaring introduces
/// are left out ([`holds_somewhere`]) (`_solved`).
fn solved(relation: &Basic, target: &Basic, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    let mut forms: Vec<Basic> = vec![relation.clone()];
    let mut current: Basic = divided(relation, target)?;
    if current != *relation {
        forms.push(current.clone());
    }
    for _ in 0..3 {
        let Some(next) = peeled(&current, target)? else { break };
        current = divided(&next, target)?;
        forms.push(current.clone());
    }
    forms.extend(exponentiated(&current, target)?);
    let mut rule: Rule = Vec::new();
    let form: Basic = abstracted(&current, target, &mut rule)?;
    if !rule.is_empty() {
        forms.push(form);
    }
    let back: Rule = rule.into_iter().map(|(k, v)| (v, k)).collect();
    // the forms share a quarter of the time limit (INVERSION_TIME seconds
    // without one): the relation is kept when no form is inverted, and
    // y'' = 1/sqrt(y) spent 215 seconds on the cubic in sqrt(y) of x =
    // Q(y) with the whole limit for each form; the inversion of y'' =
    // exp(y) takes 9 seconds (on a loaded machine)
    let limit: Timeout = Some(timeout.filter(|t| *t > 0.0).map_or(INVERSION_TIME, |t| t / 4.0));
    let first_solved = || -> PolyResult<Vec<Basic>> {
        for form in &forms {
            let found: Vec<Basic> = within(limit, || {
                crate::solvers::solvers::solve_equation_cases(form, target, false)
            })?
            .flatten()
            .unwrap_or_default();
            if !found.is_empty() {
                return found
                    .iter()
                    .filter(|v| !v.has(target))
                    .map(|v| replaced(v, &back))
                    .collect();
            }
        }
        Ok(Vec::new())
    };
    let mut kept: Vec<Basic> = Vec::new();
    for v in within(limit, first_solved)?.unwrap_or_default() {
        if holds_somewhere(relation, target, &v)? {
            kept.push(v);
        }
    }
    Ok(kept)
}

/// The relation divided by the common factor of its terms in `target`
/// (`_divided`).
fn divided(relation: &Basic, target: &Basic) -> R {
    let terms: Vec<Basic> = terms_of(relation);
    let dependent: Vec<Basic> = terms.iter().filter(|t| t.has(target)).cloned().collect();
    if dependent.is_empty() {
        return Ok(relation.clone());
    }
    let common: Basic = crate::core::exprtools::factor_terms(&add(&dependent)?, false, false, false, true)?;
    let factors: Vec<Basic> = factors_of(&common).into_iter().filter(|g| !g.has(target)).collect();
    let c: Basic = mul(&factors)?;
    if c == Basic::one() || is_zero(&c) {
        return Ok(relation.clone());
    }
    let parts: Vec<Basic> = terms.iter().map(|t| div(t, &c)).collect::<PolyResult<_>>()?;
    add(&parts)
}

/// `F^{-1}` of an inverse function `F` which is taken off a relation
/// `F(g(t)) = k` (`_INVERSES`).
fn inverse_of(f: Function) -> Option<fn(&Basic) -> R> {
    use crate::functions::elementary::{hyperbolic, trigonometric};
    Some(match f {
        Function::Log => exp,
        Function::Asin => trigonometric::sin,
        Function::Acos => trigonometric::cos,
        Function::Atan => trigonometric::tan,
        Function::Asinh => hyperbolic::sinh,
        Function::Acosh => hyperbolic::cosh,
        Function::Atanh => hyperbolic::tanh,
        _ => return None,
    })
}

/// `g(t) - F^{-1}(k)` for a relation `c*F(g(t)) - k` with an inverse function
/// `F` of [`inverse_of`], `None` for another one (`_peeled`).
fn peeled(relation: &Basic, target: &Basic) -> R2 {
    let dependent: Vec<Basic> = terms_of(relation).into_iter().filter(|t| t.has(target)).collect();
    let [term] = dependent.as_slice() else {
        return Ok(None);
    };
    let rest: Basic = neg(&sub(relation, term)?)?;
    let inner: Vec<Basic> = factors_of(term).into_iter().filter(|g| g.has(target)).collect();
    let [h] = inner.as_slice() else {
        return Ok(None);
    };
    let Head::Function(f) = h.head() else {
        return Ok(None);
    };
    let Some(inverse) = inverse_of(*f) else {
        return Ok(None);
    };
    let c: Basic = normal(&div(term, h)?)?;
    sub(&h.args()[0], &inverse(&div(&rest, &c)?)?).map(Some)
}

/// `g**c` for a term `c*log(g)` with a rational `c`, `None` for another one.
fn power_of_logarithm(term: &Basic) -> R2 {
    let (c, h) = as_coeff_mul(term);
    if h.is_function(Function::Log) && c.as_rational().is_some() {
        return pow(&h.args()[0], &c).map(Some);
    }
    Ok(None)
}

/// `exp` of the part of the relation in `target` less `exp` of the rest, when
/// that part is a sum of rational multiples of logarithms and of other terms
/// (`t - log(a + exp(t)) = k` is `exp(t)/(a + exp(t)) = exp(k)`), `None` when
/// it has no logarithm (`_exponentiated`).
fn exponentiated(relation: &Basic, target: &Basic) -> R2 {
    let (dependent, free): (Vec<Basic>, Vec<Basic>) = terms_of(relation).into_iter().partition(|t| t.has(target));
    let rest: Basic = add(&free)?;
    let mut factors: Vec<Basic> = Vec::new();
    let mut logarithms: bool = false;
    for term in &dependent {
        match power_of_logarithm(term)? {
            Some(factor) => {
                factors.push(factor);
                logarithms = true;
            }
            None => factors.push(exp(term)?),
        }
    }
    if !logarithms || dependent.len() < 2 {
        return Ok(None);
    }
    sub(&mul(&factors)?, &exp(&neg(&rest)?)?).map(Some)
}

/// Whether `value` solves `relation = 0` at a quarter at least of the sample
/// points at which the value and the relation are real (or no such point is
/// found): the test which leaves out a root introduced by squaring, `-X/sqrt(1
/// - X**2)` for `t/sqrt(1 + t**2) = X`, which solves the relation off the real
/// line and at `X = 0` only. The roots of a relation which holds on a part of
/// the real line (`t = X**2` for `sqrt(t) = X`) are kept. Every root is kept
/// when the numerical checks are off (`_holds_somewhere`).
fn holds_somewhere(relation: &Basic, target: &Basic, value: &Basic) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(true);
    }
    let residual: Basic = replaced(relation, &[(target.clone(), value.clone())])?;
    let terms: Vec<Basic> = terms_of(&residual);
    let symbols: Vec<Basic> = sorted_by_name(residual.free_symbols());
    let mut rng: PyRandom = PyRandom::from_string(&residual.to_string());
    let (mut real, mut holds): (usize, usize) = (0, 0);
    for _ in 0..ROOT_SAMPLES {
        crate::timeout::check()?;
        let point: Rule = random_point(&symbols, &mut rng, (-24, 24), (7, 17))?;
        let at = |e: &Basic| crate::numeric::reliable_complex(e, 20, &point);
        let (Some(v), Some(r)) = (at(value), at(&residual)) else {
            continue;
        };
        let Some(sizes) = terms.iter().map(at).collect::<Option<Vec<(f64, f64)>>>() else {
            continue;
        };
        if v.1.abs() > 1e-10 * (1.0 + v.0.hypot(v.1)) {
            continue;
        }
        let scale: f64 = 1.0 + sizes.iter().map(|z| z.0.hypot(z.1)).fold(0.0, f64::max);
        if r.1.abs() > 1e-10 * scale {
            continue;
        }
        real += 1;
        if r.0.hypot(r.1) < 1e-10 * scale {
            holds += 1;
        }
    }
    Ok(4 * holds >= real)
}

/// Random rational values of the symbols, the numerators and the denominators
/// in the ranges given.
fn random_point(symbols: &[Basic], rng: &mut PyRandom, p: (i64, i64), q: (i64, i64)) -> PolyResult<Rule> {
    let mut point: Rule = Vec::new();
    for s in symbols {
        let (a, b): (i64, i64) = (rng.randint(p.0, p.1), rng.randint(q.0, q.1));
        point.push((s.clone(), Basic::rational(Int::from(a), Int::from(b))?));
    }
    Ok(point)
}

/// `e` with its largest subexpressions free of `target` (the terms of a sum
/// and the factors of a product taken together) replaced by dummies, recorded
/// in `rule`: the native `solve` inverts `c*log(t + a) - c*log(t + b) = k` with
/// symbols `a, b, c, k` where it does not with the expressions they stand for
/// (`_abstracted`).
fn abstracted(e: &Basic, target: &Basic, rule: &mut Rule) -> R {
    if !e.has(target) {
        if is_number(e) {
            return Ok(e.clone());
        }
        if let Some((_, k)) = rule.iter().find(|(known, _)| known == e) {
            return Ok(k.clone());
        }
        let k: Basic = dummy("k");
        rule.push((e.clone(), k.clone()));
        return Ok(k);
    }
    if e.is_add() || e.is_mul() {
        let combine: fn(&[Basic]) -> R = if e.is_add() { add } else { mul };
        let mut free: Vec<Basic> = Vec::new();
        let mut parts: Vec<Basic> = Vec::new();
        for a in e.args() {
            if a.has(target) {
                parts.push(abstracted(a, target, rule)?);
            } else {
                free.push(a.clone());
            }
        }
        if !free.is_empty() {
            parts.push(abstracted(&combine(&free)?, target, rule)?);
        }
        return combine(&parts);
    }
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    let mut changed: Rule = Vec::new();
    for a in e.args() {
        if is_expr(a) {
            changed.push((a.clone(), abstracted(a, target, rule)?));
        }
    }
    replaced(e, &changed)
}

/// The explicit values of `g` from a solution, explicit or implicit (solved by
/// the native `solve`); none when it cannot be inverted (`_values`).
fn values(solution: &Basic, g: &Basic, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    let (lhs, rhs) = (expr(&solution.args()[0])?, expr(&solution.args()[1])?);
    if lhs == *g && !rhs.has(g) {
        return Ok(vec![rhs]);
    }
    if rhs == *g && !lhs.has(g) {
        return Ok(vec![lhs]);
    }
    let relation: Basic = sub(&lhs, &rhs)?;
    if !derivatives_in(&relation).is_empty() {
        return Ok(Vec::new());
    }
    let t: Basic = dummy("t");
    let moved: Basic = replaced(&relation, &[(g.clone(), t.clone())])?;
    if moved.has(g) {
        return Ok(Vec::new());
    }
    solved(&moved, &t, timeout)?
        .iter()
        .map(|v| replaced(v, &[(t.clone(), g.clone())]))
        .collect()
}

/// `e` with each constant `C` of the solution which occurs under a root
/// (`sqrt(-1/C1)`) replaced by `-C`, `C**2` or `-C**2`, and each which occurs
/// in exponentials only (`exp(C1)`) by `log(C)`, when the simplified result is
/// shorter: the constants are arbitrary, `-C1/tan(C1*(C2 + x))` is the same
/// family as the exponentials in `sqrt(-1/C1)` which the inversion of a
/// logarithm gives, and `C1**2*exp(x/C1)/4 + exp(-x/C1)` the same as
/// `(exp(2*(C1*exp(C1) + x)*exp(-C1)) + 4)*exp(-x*exp(-C1))/4` (`_tidy`).
fn tidy(e: &Basic, timeout: Timeout) -> R {
    let mut e: Basic = e.clone();
    let constants: Vec<Basic> = sorted_by_name(e.free_symbols().into_iter().filter(|s| is_constant_name(name_of(s))));
    for c in constants {
        let p: Basic = crate::core::symbol::Symbol::new(name_of(&c), &[(Predicate::positive, true)]).0;
        let mut renames: Vec<Basic> = Vec::new();
        if under_root(&e, &c) {
            let square: Basic = pow(&p, &int(2))?;
            renames.extend([p.clone(), neg(&p)?, square.clone(), neg(&square)?]);
        }
        if in_exponentials(&e, &c)? {
            renames.push(log(&p)?);
        }
        let (mut best, mut smallest): (Basic, i64) = (e.clone(), size(&e)?);
        for g in renames {
            let renamed: Option<Basic> = within(fraction_of(timeout), || simplify(&replaced(&e, &[(c.clone(), g)])?))?;
            let Some(renamed) = renamed else { continue };
            let candidate: Basic = replaced(&renamed, &[(p.clone(), c.clone())])?;
            let n: i64 = size(&candidate)?;
            if n < smallest {
                (best, smallest) = (candidate, n);
            }
        }
        e = best;
    }
    Ok(e)
}

/// Whether `C` occurs in `e` in the arguments of exponentials only
/// (`_in_exponentials`).
fn in_exponentials(e: &Basic, c: &Basic) -> PolyResult<bool> {
    let powers: Rule = e
        .atoms(Some(&|n: &Basic| n.is_function(Function::Exp) && n.has(c)))
        .into_iter()
        .map(|n| (n, Basic::one()))
        .collect();
    Ok(!powers.is_empty() && !replaced(e, &powers)?.has(c))
}

/// Whether `C` occurs in the base of a power with a fractional exponent, a
/// base of constants alone (`sqrt(-1/C1)`, not `sqrt(C1 + x)`)
/// (`_under_root`).
fn under_root(e: &Basic, c: &Basic) -> bool {
    e.preorder().iter().any(|node| {
        node.is_pow()
            && node.args()[0].has(c)
            && node.args()[1]
                .as_rational()
                .is_some_and(|r| !crate::numbers::rat_is_integer(r))
            && node.args()[0]
                .free_symbols()
                .iter()
                .all(|s| is_constant_name(name_of(s)))
    })
}

/// (`_size`)
fn size(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

/// Whether the solution is `Eq(g, value)` with `g` not in the value
/// (`_explicit_in`).
fn explicit_in(solution: &Basic, g: &Basic) -> bool {
    solution.args()[0] == *g && !solution.args()[1].has(g)
}

/// `n` constants `C1, C2, ...` whose names are not taken (`_constants`).
fn constants(taken: &BTreeSet<String>, n: usize) -> Vec<Basic> {
    (1usize..)
        .map(|k| format!("C{}", k))
        .filter(|name| !taken.contains(name))
        .take(n)
        .map(|name| symbol(&name))
        .collect()
}

/// The first constant whose name is not that of a symbol of the equation or
/// of `e` (`[C] = _constants(taken | names_in([e]), 1)`).
fn new_constant(taken: &BTreeSet<String>, e: &Basic) -> Basic {
    constants(&joined(taken, e), 1).remove(0)
}

/// The solutions of a reduced equation by the chain of `solve_ode` (no cases
/// of the parameters: the constants of the reduction are among them)
/// (`_inner`).
fn inner(equation: &Basic, g: &Basic, check: bool, timeout: Timeout, depth: usize) -> PolyResult<Vec<Basic>> {
    Ok(within(timeout, || solve_ode_inner(equation, g, 2, check, timeout, depth + 1))?.unwrap_or_default())
}

// WAVE17: owned by ivp: `ode::solve_ode_inner(ode, y, degree, check, timeout,
// depth)` (`_solve_ode` of ode.py, with the reductions of this module and the
// nesting `depth`), to be made `pub(crate)` there; this copy is dropped then.
fn solve_ode_inner(
    ode: &Basic,
    y: &Basic,
    degree: u32,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let proved = |s: &Basic| -> PolyResult<bool> {
        Ok(crate::solvers::ode::check_ode_solution_locally(ode, s, y, timeout, true)? == Some(true))
    };
    let mut accepted: Vec<Basic> = Vec::new();
    for candidate in within(timeout, || crate::solvers::dsolve::dsolve(ode, y))?.unwrap_or_default() {
        let refused: bool = candidate
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::Order | Head::NaN));
        if accepted.contains(&candidate) || refused || (check && !proved(&candidate)?) {
            continue;
        }
        accepted.push(candidate);
    }
    if !accepted.is_empty() {
        return Ok(accepted);
    }
    // (`_first_order_solutions`)
    let mut highest: u64 = 0;
    for d in derivatives_in(&as_zero(ode)?) {
        if d.args()[0] == *y {
            highest = variable_counts(&d)?.iter().map(|(_, n)| *n).fold(highest, u64::max);
        }
    }
    if highest == 1 {
        let found: Vec<Basic> = within(timeout, || crate::solvers::first_order::first_order_solutions(ode, y))?
            .flatten()
            .unwrap_or_default();
        for s in found {
            if !check || proved(&s)? {
                accepted.push(s);
            }
        }
        if !accepted.is_empty() {
            return Ok(accepted);
        }
    }
    let reduced: Vec<Basic> = reduced_solutions(ode, y, check, timeout, depth)?;
    if !reduced.is_empty() {
        return Ok(reduced);
    }
    crate::solvers::ode::dsolve_lie(ode, y, degree, &[], None, check, timeout, false)
}

/// Whether `candidate` is proved to solve `ode` or, failing that, the equation
/// `fallback` (`_verified`).
fn verified(
    ode: &Basic,
    candidate: &Basic,
    f: &Basic,
    check: bool,
    timeout: Timeout,
    fallback: Option<&Basic>,
) -> PolyResult<bool> {
    let proved = |e: &Basic| -> PolyResult<bool> {
        Ok(crate::solvers::ode::check_ode_solution_locally(e, candidate, f, timeout, true)? == Some(true))
    };
    if !check || proved(ode)? {
        return Ok(true);
    }
    match fallback {
        Some(e) => proved(e),
        None => Ok(false),
    }
}

/// (`_add`)
fn push_new(found: &mut Vec<Basic>, candidate: Basic) {
    if !found.contains(&candidate) {
        found.push(candidate);
    }
}

// ---------------------------------------------------------------------------
// exact equations

/// An expression `G` of order `n - 1` in `f` whose total derivative is the
/// expression of order `n` given, `D_x G = F`, or `None` when `F` is not exact
/// (or an integration in the construction fails).
///
/// `F` is exact only if it is linear in its highest derivative, `F = A y^{(n)}
/// + B`; `P = \int A\, dy^{(n-1)}` is the part of `G` with `y^{(n-1)}`, and `F
/// - D_x P` is exact of order `n - 1`. The last remainder must be a function of
/// `x` alone (`total_antiderivative`).
pub fn total_antiderivative(expression: &Basic, f: &Basic, timeout: Timeout) -> R2 {
    let x: Basic = variable_of(f)?;
    let jets: Jets = Jets::new(f, &x);
    let Some(big_f) = jets.forward(&as_zero(expression)?)? else {
        return Ok(None);
    };
    match potential(&big_f, &jets, timeout)? {
        Some(g) => jets.back(&g).map(Some),
        None => Ok(None),
    }
}

/// `G` in the jets with `D_x G = F`, or `None` (`_potential`).
fn potential(big_f: &Basic, jets: &Jets, timeout: Timeout) -> R2 {
    let mut r: Basic = normal(big_f)?;
    let mut g: Basic = Basic::zero();
    for m in (1..=jets.order(&r).unwrap_or(0)).rev() {
        if jets.order(&r).map_or(true, |k| k < m) {
            continue;
        }
        let jet: Basic = jets.get(m);
        let a: Basic = normal(&diff(&r, &jet)?)?;
        if contains_free(&a, &jet) {
            return Ok(None);
        }
        let Some(p) = antiderivative(&a, &jets.get(m - 1), timeout, false)? else {
            return Ok(None);
        };
        g = add(&[g, p.clone()])?;
        r = normal(&sub(&r, &jets.total(&p)?)?)?;
        if contains_free(&r, &jet) {
            match within(timeout, || simplify(&r))? {
                Some(simplified) if !contains_free(&simplified, &jet) => r = simplified,
                _ => return Ok(None),
            }
        }
    }
    if jets.order(&r).is_some() {
        match within(timeout, || simplify(&r))? {
            Some(simplified) if jets.order(&simplified).is_none() => r = simplified,
            _ => return Ok(None),
        }
    }
    match antiderivative(&r, &jets.x, timeout, false)? {
        Some(q) => add(&[g, q]).map(Some),
        None => Ok(None),
    }
}

/// The integrating factors tried for an equation of order `n`: `1`, `1/x`,
/// `1/x^2`, `x`, then `1/y_k^2`, `1/y_k` for `k = n - 1, 0, 1` (the exact forms
/// of `(x y')' + (y^2/2)'`, `(y''/y')'`, `(y'/y)'`, `(y''/y)'`, ...)
/// (`_multipliers`).
fn multipliers(big_f: &Basic, jets: &Jets, n: usize) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = vec![Basic::one()];
    if contains_free(big_f, &jets.x) {
        found.extend([reciprocal(&jets.x)?, pow(&jets.x, &int(-2))?, jets.x.clone()]);
    }
    for k in [n - 1, 0, 1] {
        if k < n && contains_free(big_f, &jets.get(k)) {
            for e in [-2, -1] {
                push_new(&mut found, pow(&jets.get(k), &int(e))?);
            }
        }
    }
    Ok(found)
}

/// First integrals `G` (in the jets, of order `n - 1`) with `D_x G = \mu F` for
/// the multipliers tried; for the second order, those of the integrating
/// factors `\mu(x, y)` and `\mu(y')` when none of the multipliers gives one
/// (`_first_integrals`).
fn first_integrals(big_f: &Basic, jets: &Jets, timeout: Timeout) -> PolyResult<Vec<Basic>> {
    use crate::solvers::second_order::{integrating_factor_p, integrating_factor_xy, FirstIntegral};
    let mut integrals: Vec<Basic> = Vec::new();
    let Some(n) = jets.order(big_f).filter(|n| *n > 0) else {
        return Ok(integrals);
    };
    for mu in multipliers(big_f, jets, n)? {
        let exact: Option<Basic> = potential(&normal(&mul(&[mu, big_f.clone()])?)?, jets, timeout)?;
        integrals.extend(exact.filter(|g| jets.order(g) == Some(n - 1)));
    }
    if n != 2 || !integrals.is_empty() {
        return Ok(integrals);
    }
    let (y0, y1, y2) = (jets.get(0), jets.get(1), jets.get(2));
    let a: Basic = diff(big_f, &y2)?;
    if is_zero(&a) || contains_free(&a, &y2) {
        return Ok(integrals);
    }
    let rest: Basic = sub(big_f, &mul(&[a.clone(), y2.clone()])?)?;
    let phi: Basic = normal(&div(&neg(&rest)?, &a)?)?;
    if contains_free(&phi, &y2) {
        return Ok(integrals);
    }
    type Method = fn(&Basic, &Basic, &Basic, &Basic) -> PolyResult<Option<FirstIntegral>>;
    let methods: [Method; 2] = [integrating_factor_xy, integrating_factor_p];
    for method in methods {
        let found: Option<FirstIntegral> = within(timeout, || method(&phi, &jets.x, &y0, &y1))?.flatten();
        integrals.extend(found.map(|f| f.integral).filter(|g| jets.order(g) == Some(1)));
    }
    Ok(integrals)
}

// ---------------------------------------------------------------------------
// the reductions

/// `p = y^{(k)}` when `y, \dots, y^{(k-1)}` are missing: the reduced equation
/// solved, its solution integrated `k` times (`_missing_dependent`).
fn missing_dependent(
    ode: &Basic,
    big_f: &Basic,
    jets: &Jets,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let (Some(k), Some(n)) = (jets.lowest(big_f), jets.order(big_f)) else {
        return Ok(Vec::new());
    };
    if k < 1 || n - k < 1 {
        return Ok(Vec::new());
    }
    let (x, f) = (&jets.x, &jets.f);
    let taken: BTreeSet<String> = names_in(&[ode.clone(), f.clone()]);
    let p: Basic = function_of(&free_name("p", &taken), x)?;
    let mut rule: Rule = Vec::new();
    for i in k..=n {
        rule.push((jets.get(i), derivative(&p, x, i - k)?));
    }
    let reduced: Basic = replaced(big_f, &rule)?;
    let mut found: Vec<Basic> = Vec::new();
    for solution in inner(&reduced, &p, check, timeout, depth)? {
        for value in values(&solution, &p, timeout)? {
            let constants: Vec<Basic> = constants(&joined(&taken, &value), k);
            let mut y: Basic = value.clone();
            for _ in 0..k {
                y = quadrature(&y, x, timeout)?;
            }
            let mut polynomial: Vec<Basic> = Vec::new();
            for (j, c) in constants.iter().rev().enumerate() {
                polynomial.push(mul(&[c.clone(), pow(x, &int(j as i64))?])?);
            }
            y = add(&[y, add(&polynomial)?])?;
            let candidate: Basic = eq(f, &y);
            // (y^(k) = P: what the quadratures must give)
            let quadratures: Basic = sub(&derivative(f, x, k)?, &value)?;
            if verified(&quadratures, &candidate, f, check, timeout, Some(ode))? {
                push_new(&mut found, candidate);
            }
        }
    }
    Ok(found)
}

/// `exp(G)` as a product of powers when `G` is a sum of rational multiples of
/// logarithms (`log(x) + log(sin(y)) + log(y')` is `x sin(y) y'`: `G = C` and
/// `exp(G) = C` are the same first integral, the second the separable equation
/// the first order solvers know), `G` otherwise (`_without_logarithms`).
fn without_logarithms(g: &Basic) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    for term in terms_of(g) {
        match power_of_logarithm(&term)? {
            Some(factor) => factors.push(factor),
            None => return Ok(g.clone()),
        }
    }
    if factors.len() > 1 {
        return mul(&factors);
    }
    Ok(g.clone())
}

/// A first integral `G = C` of the equation (an integrating factor applied)
/// solved as an equation of order `n - 1` (`_exact`).
fn exact(
    ode: &Basic,
    big_f: &Basic,
    jets: &Jets,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let f: &Basic = &jets.f;
    let taken: BTreeSet<String> = names_in(&[ode.clone(), f.clone()]);
    let mut reductions: Vec<Basic> = Vec::new();
    for g in first_integrals(big_f, jets, timeout)? {
        let c: Basic = new_constant(&taken, &g);
        push_new(&mut reductions, sub(&jets.back(&without_logarithms(&g)?)?, &c)?);
    }
    // the linear first integrals first (y''/y = C1 rather than y y'' - y'^2 = C1
    // for y y''' = y' y''), then the shorter ones
    let mut keyed: Vec<((bool, i64), Basic)> = Vec::new();
    for r in reductions {
        let nonlinear: bool = crate::solvers::dsolve::linear_coefficients(&r, f)?.is_none();
        keyed.push(((nonlinear, size(&r)?), r));
    }
    keyed.sort_by_key(|(key, _)| *key);
    for (_, reduced) in keyed {
        let mut found: Vec<Basic> = Vec::new();
        for solution in inner(&reduced, f, check, timeout, depth)? {
            // the solutions of G = C solve the equation, D G being mu F: the
            // inner chain checked them (an explicit form found here is
            // checked on G = C)
            if explicit_in(&solution, f) {
                push_new(&mut found, solution);
                continue;
            }
            let mut explicit: Vec<Basic> = Vec::new();
            for v in values(&solution, f, timeout)? {
                let candidate: Basic = eq(f, &v);
                if verified(&reduced, &candidate, f, check, timeout, None)? {
                    explicit.push(candidate);
                }
            }
            if explicit.is_empty() {
                explicit.push(solution);
            }
            for candidate in explicit {
                push_new(&mut found, candidate);
            }
        }
        if !found.is_empty() {
            return Ok(found);
        }
    }
    Ok(Vec::new())
}

/// The inversions of `Q(u) = s` already found, by `Q`, the values in the dummy
/// `s` (`_INVERTED`).
struct Inversions {
    s: Basic,
    known: Vec<(Basic, Vec<Basic>)>,
}

/// `y' = p(y)` for an equation without `x`: the equation of order `n - 1` for
/// `p` solved, then the quadrature `x = \int dy/p + C` (`_autonomous`).
fn autonomous(
    ode: &Basic,
    big_f: &Basic,
    jets: &Jets,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let (x, f) = (&jets.x, &jets.f);
    let Some(n) = jets.order(big_f).filter(|_| !contains_free(big_f, x)) else {
        return Ok(Vec::new());
    };
    let taken: BTreeSet<String> = names_in(&[ode.clone(), f.clone()]);
    let u_name: String = free_name("u", &taken);
    let u: Basic = symbol(&u_name);
    let mut names: BTreeSet<String> = taken.clone();
    names.insert(u_name);
    let p: Basic = function_of(&free_name("p", &names), &u)?;
    let mut w: Vec<Basic> = vec![u.clone(), p.clone()];
    for k in 2..=n {
        let next: Basic = mul(&[p.clone(), diff(&w[k - 1], &u)?])?;
        w.push(next);
    }
    let rule: Rule = (0..=n).map(|i| (jets.get(i), w[i].clone())).collect();
    let reduced: Basic = replaced(big_f, &rule)?;
    let mut found: Vec<Basic> = Vec::new();
    let mut inversions: Inversions = Inversions {
        s: dummy("s"),
        known: Vec::new(),
    };
    for solution in inner(&reduced, &p, check, timeout, depth)? {
        for value in values(&solution, &p, timeout)? {
            let general: bool = value.free_symbols().iter().any(|s| is_constant_name(name_of(s)));
            if is_zero(&value) || (!value.has(&u) && !general) {
                continue;
            }
            let c: Basic = new_constant(&taken, &value);
            let first: Basic = sub(&diff(f, x)?, &replaced(&value, &[(u.clone(), f.clone())])?)?;
            let abscissa: Basic = add(&[x.clone(), c])?;
            let integrand: Basic = normal(&reciprocal(&value)?)?;
            let (explicit, implicit) = quadrature_solutions(&integrand, &u, &abscissa, f, timeout, &mut inversions)?;
            // the solutions of y' = P(y) solve the equation (the implicit
            // relation when no explicit form is proved); checked on the
            // equation first, in which no root of a square is left to
            // choose a branch: y' = sqrt(2 exp(y) + 2 C**2) took 27 seconds
            // to be found not proved for y = log(2 C**2/(1 - cos(sqrt(2) C
            // (x + C2)))), y'' = exp(y) is proved at once
            let mut proved: Vec<Basic> = Vec::new();
            for candidate in explicit {
                if verified(ode, &candidate, f, check, timeout, Some(&first))? {
                    proved.push(candidate);
                }
            }
            if proved.is_empty() && verified(ode, &implicit, f, check, timeout, Some(&first))? {
                proved.push(implicit);
            }
            for candidate in proved {
                push_new(&mut found, candidate);
            }
        }
    }
    Ok(found)
}

/// The solutions of `\int integrand\, du = value` at `u = f`: the explicit ones
/// when the antiderivative is found and inverted, and the implicit relation
/// (with the unevaluated `Integral` when there is no antiderivative). The
/// inversions of `Q(u) = s` are kept in `inversions` (by `Q`, the values in
/// `s`): the branch `-Q` of `y' = -P(y)` is inverted once with `Q` (`y'' =
/// 1/\sqrt y` spent the time limit on each of two cubics)
/// (`_quadrature_solutions`).
fn quadrature_solutions(
    integrand: &Basic,
    u: &Basic,
    value: &Basic,
    f: &Basic,
    timeout: Timeout,
    inversions: &mut Inversions,
) -> PolyResult<(Vec<Basic>, Basic)> {
    let Some(q) = antiderivative(integrand, u, timeout, true)? else {
        let integral: Basic = crate::integrals::integral::integral(integrand, u, None)?;
        let at_f: Basic = expr(&crate::core::subs::subs(&integral, u, f)?)?;
        return Ok((Vec::new(), eq(&at_f, value)));
    };
    let implicit: Basic = eq(&replaced(&q, &[(u.clone(), f.clone())])?, value);
    let s: Basic = inversions.s.clone();
    let (key, negated) = (normal(&q)?, normal(&neg(&q)?)?);
    let known = |k: &Basic| inversions.known.iter().find(|(q, _)| q == k).map(|(_, r)| r.clone());
    let (inverted, at): (Vec<Basic>, Basic) = if let Some(roots) = known(&key) {
        (roots, value.clone())
    } else if let Some(roots) = known(&negated) {
        (roots, neg(value)?)
    } else {
        let roots: Vec<Basic> = solved(&sub(&q, &s)?, u, timeout)?;
        inversions.known.push((key, roots.clone()));
        (roots, value.clone())
    };
    let mut explicit: Vec<Basic> = Vec::new();
    for root in inverted {
        explicit.push(eq(f, &replaced(&root, &[(s.clone(), at.clone())])?));
    }
    Ok((explicit, implicit))
}

/// The kinds of the scalings (`Scaling.kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalingKind {
    /// `x \to \lambda x, y \to \lambda^w y`
    Power,
    /// `x \to \lambda x, y \to y + w \log \lambda`
    Log,
    /// `y \to \lambda y` (the weight 1)
    Dependent,
}

impl ScalingKind {
    /// The name in the Python (`'power'`, `'log'`, `'dependent'`).
    pub fn name(self) -> &'static str {
        match self {
            ScalingKind::Power => "power",
            ScalingKind::Log => "log",
            ScalingKind::Dependent => "dependent",
        }
    }
}

/// A scaling symmetry of an ordinary differential equation (`Scaling`).
#[derive(Clone, Debug, PartialEq)]
pub struct Scaling {
    pub kind: ScalingKind,
    pub weight: Rat,
}

impl Scaling {
    /// (`__repr__`)
    pub fn repr(&self) -> String {
        format!("Scaling('{}', {})", self.kind.name(), self.weight)
    }
}

/// A scaling symmetry of the equation: `x \to \lambda x, y \to \lambda^w y`, `x
/// \to \lambda x, y \to y + w \log\lambda` or `y \to \lambda y` under which the
/// equation is multiplied by a power of `\lambda`; `None` when there is none
/// (the weight is guessed at random points and proved symbolically)
/// (`scaling_symmetry`).
pub fn scaling_symmetry(ode: &Basic, f: &Basic) -> PolyResult<Option<Scaling>> {
    let x: Basic = variable_of(f)?;
    let jets: Jets = Jets::new(f, &x);
    match jets.forward(&as_zero(ode)?)? {
        Some(big_f) => scaling_of(&big_f, &jets),
        None => Ok(None),
    }
}

/// (`_scaling`)
fn scaling_of(big_f: &Basic, jets: &Jets) -> PolyResult<Option<Scaling>> {
    let Some(n) = jets.order(big_f).filter(|n| *n > 0) else {
        return Ok(None);
    };
    let x: &Basic = &jets.x;
    let ys: Vec<Basic> = (0..=n).map(|k| jets.get(k)).collect();
    let partials: Vec<Basic> = ys.iter().map(|s| diff(big_f, s)).collect::<PolyResult<_>>()?;
    let mut euler: Vec<Basic> = Vec::new();
    let mut weighted: Vec<Basic> = Vec::new();
    for (k, (s, d)) in ys.iter().zip(&partials).enumerate() {
        euler.push(mul(&[s.clone(), d.clone()])?);
        weighted.push(mul(&[int(k as i64), s.clone(), d.clone()])?);
    }
    let q: Basic = add(&euler)?;
    let p: Basic = sub(&mul(&[x.clone(), diff(big_f, x)?])?, &add(&weighted)?)?;
    // X F = m F for X = x d/dx + w y d/dy (prolonged), X = x d/dx + w d/dy, X = y d/dy
    let zero: Basic = Basic::zero();
    let tried: [(ScalingKind, &Basic, &Basic); 3] = [
        (ScalingKind::Power, &p, &q),
        (ScalingKind::Log, &p, &partials[0]),
        (ScalingKind::Dependent, &zero, &q),
    ];
    for (kind, base, direction) in tried {
        let dependent: bool = kind == ScalingKind::Dependent;
        if !dependent && !contains_free(big_f, x) {
            continue;
        }
        if let Some(weight) = weight_of(big_f, base, direction, x, &ys, dependent)? {
            return Ok(Some(Scaling { kind, weight }));
        }
    }
    Ok(None)
}

/// The arithmetic of Python's `complex`.
#[derive(Clone, Copy)]
struct C(f64, f64);

impl C {
    fn plus(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn minus(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn times(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn over(self, o: C) -> C {
        if o.0.abs() >= o.1.abs() {
            let ratio: f64 = o.1 / o.0;
            let scale: f64 = o.0 + o.1 * ratio;
            C((self.0 + self.1 * ratio) / scale, (self.1 - self.0 * ratio) / scale)
        } else {
            let ratio: f64 = o.0 / o.1;
            let scale: f64 = o.0 * ratio + o.1;
            C((self.0 * ratio + self.1) / scale, (self.1 * ratio - self.0) / scale)
        }
    }
    fn modulus(self) -> f64 {
        self.0.hypot(self.1)
    }
}

/// The rational `w` (1 when `fixed`) with `P + w Q = m F` for a rational `m`:
/// guessed at random points, proved by `cancel` (`_weight`).
fn weight_of(big_f: &Basic, p: &Basic, q: &Basic, x: &Basic, ys: &[Basic], fixed: bool) -> PolyResult<Option<Rat>> {
    let mut rng: PyRandom = PyRandom::from_string(&big_f.to_string());
    let mut rows: Vec<[C; 3]> = Vec::new();
    let mut variables: Vec<Basic> = vec![x.clone()];
    variables.extend(ys.iter().cloned());
    for _ in 0..SCALING_POINTS * 3 {
        let point: Rule = random_point(&variables, &mut rng, (5, 29), (3, 11))?;
        let at = |e: &Basic| crate::numeric::reliable_complex(e, 20, &point).map(|z| C(z.0, z.1));
        let (Some(a), Some(b), Some(c)) = (at(p), at(q), at(big_f)) else {
            continue;
        };
        if c.modulus() < 1e-8 {
            continue;
        }
        rows.push([a, b, c]);
        if rows.len() == SCALING_POINTS {
            break;
        }
    }
    if rows.len() < 2 {
        return Ok(None);
    }
    let [a1, b1, c1] = rows[0];
    let guessed: (Option<Rat>, Option<Rat>) = if fixed {
        (Some(rat(1, 1)), fraction(a1.plus(b1).over(c1)))
    } else {
        let [a2, b2, c2] = rows[1];
        // a + w b = m c at both points
        let det: C = b2.times(c1).minus(b1.times(c2));
        if det.modulus() < 1e-12 {
            return Ok(None);
        }
        let guess: C = a1.times(c2).minus(a2.times(c1)).over(det);
        (fraction(guess), fraction(a1.plus(guess.times(b1)).over(c1)))
    };
    let (Some(w), Some(m)) = guessed else {
        return Ok(None);
    };
    let scaled = |r: &Rat, e: &Basic| -> R { mul(&[Basic::rational(numer(r), denom(r))?, e.clone()]) };
    let defect: Basic = sub(&add(&[p.clone(), scaled(&w, q)?])?, &scaled(&m, big_f)?)?;
    Ok(is_zero(&normal(&defect)?).then_some(w))
}

/// The fraction nearest to the real part with a denominator of 60 at most
/// (`_fraction`: `Fraction(z.real).limit_denominator(60)`), `None` when it is
/// not finite.
fn fraction(z: C) -> Option<Rat> {
    if !z.0.is_finite() {
        return None;
    }
    let exact: Basic = crate::core::sympify::from_f64(z.0).ok()?;
    let Head::Float { value, .. } = exact.head() else {
        // (the zero)
        return exact.as_rational().cloned();
    };
    Some(limit_denominator(value, &Int::from(60)))
}

/// `Fraction.limit_denominator(bound)`: the closest fraction with a
/// denominator of `bound` at most, by the continued fraction.
fn limit_denominator(value: &Rat, bound: &Int) -> Rat {
    if denom(value) <= *bound {
        return value.clone();
    }
    let (mut p0, mut q0, mut p1, mut q1): (Int, Int, Int, Int) = (Int::ZERO, Int::ONE, Int::ONE, Int::ZERO);
    let (mut n, mut d): (Int, Int) = (numer(value), denom(value));
    loop {
        let a: Int = crate::numbers::div_floor(&n, &d);
        let q2: Int = &q0 + &a * &q1;
        if q2 > *bound {
            break;
        }
        let p2: Int = &p0 + &a * &p1;
        (p0, q0, p1, q1) = (p1, q1, p2, q2);
        let next: Int = &n - &a * &d;
        (n, d) = (d, next);
    }
    let k: Int = crate::numbers::div_floor(&(bound - &q0), &q1);
    let bound1: Rat = crate::numbers::rat_from_parts(&p0 + &k * &p1, &q0 + &k * &q1);
    let bound2: Rat = crate::numbers::rat_from_parts(p1, q1.clone());
    // bound2 is the closer one when 2 d (q0 + k q1) <= the denominator of value
    if Int::from(2) * &d * (&q0 + &k * &q1) <= denom(value) {
        bound2
    } else {
        bound1
    }
}

/// The reduction by a scaling symmetry: to an autonomous equation in `t = \log
/// x` (`Power`, `Log`), or of the order by `w = y'/y` (`Dependent`)
/// (`_scaled`).
fn scaled(
    ode: &Basic,
    big_f: &Basic,
    jets: &Jets,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let (Some(scaling), Some(n)) = (scaling_of(big_f, jets)?, jets.order(big_f)) else {
        return Ok(Vec::new());
    };
    let (x, f) = (&jets.x, &jets.f);
    let taken: BTreeSet<String> = names_in(&[ode.clone(), f.clone()]);
    let mut found: Vec<Basic> = Vec::new();
    if scaling.kind == ScalingKind::Dependent {
        let w: Basic = function_of(&free_name("w", &taken), x)?;
        let mut z: Vec<Basic> = vec![Basic::one()];
        for k in 0..n {
            let next: Basic = add(&[diff(&z[k], x)?, mul(&[w.clone(), z[k].clone()])?])?;
            z.push(next);
        }
        let rule: Rule = (0..=n).map(|k| (jets.get(k), z[k].clone())).collect();
        let reduced: Basic = replaced(big_f, &rule)?;
        for solution in inner(&reduced, &w, check, timeout, depth)? {
            for v in values(&solution, &w, timeout)? {
                let c: Basic = new_constant(&taken, &v);
                let candidate: Basic = eq(f, &mul(&[c, exp(&quadrature(&v, x, timeout)?)?])?);
                // (y'/y = w)
                let first: Basic = sub(&diff(f, x)?, &mul(&[v, f.clone()])?)?;
                if verified(&first, &candidate, f, check, timeout, Some(ode))? {
                    push_new(&mut found, candidate);
                }
            }
        }
        return Ok(found);
    }
    let power: bool = scaling.kind == ScalingKind::Power;
    let (t, u) = new_unknown(&taken)?;
    let b: Basic = Basic::rational(numer(&scaling.weight), denom(&scaling.weight))?;
    // y_k = x**(b - k) W_k(u) ('power'), x**(-k) W_k ('log'), with x = exp(t)
    let mut w: Vec<Basic> = vec![if power {
        u.clone()
    } else {
        add(&[u.clone(), mul(&[b.clone(), t.clone()])?])?
    }];
    for k in 0..n {
        let shift: Basic = if power {
            sub(&b, &int(k as i64))?
        } else {
            int(-(k as i64))
        };
        let next: Basic = add(&[diff(&w[k], &t)?, mul(&[shift, w[k].clone()])?])?;
        w.push(next);
    }
    let mut rule: Rule = (1..=n).map(|k| (jets.get(k), w[k].clone())).collect();
    rule.push((jets.get(0), u.clone()));
    rule.push((x.clone(), Basic::one()));
    let reduced: Basic = replaced(big_f, &rule)?;
    // (the scaling made the equation autonomous: t occurs in u(t) only)
    if contains_free(&replaced(&reduced, &unknowns_of(&reduced, &u))?, &t) {
        return Ok(Vec::new());
    }
    let log_x: Basic = log(x)?;
    let back_u: Basic = if power {
        mul(&[f.clone(), pow(x, &neg(&b)?)?])?
    } else {
        sub(f, &mul(&[b.clone(), log_x.clone()])?)?
    };
    for solution in inner(&reduced, &u, check, timeout, depth)? {
        // the inner chain checked the solutions in t, the change of variables
        // is exact: an explicit u = V(t) is y = x**b V(log x) (or V(log x) +
        // b log x) unchecked again (the check of y = acos(-C1*(C2 + log(x)))
        // on y'' + cot(y) y'^2 + y'/x = 0 does not conclude, cot(acos(z))
        // being left unevaluated by the core); an inverted relation is
        // checked (a root of a square may be spurious)
        if explicit_in(&solution, &u) {
            let v: Basic = replaced(&expr(&solution.args()[1])?, &[(t.clone(), log_x.clone())])?;
            let value: Basic = if power {
                mul(&[pow(x, &b)?, v])?
            } else {
                add(&[v, mul(&[b.clone(), log_x.clone()])?])?
            };
            push_new(&mut found, eq(f, &value));
            continue;
        }
        let relation: Basic = sub(&expr(&solution.args()[0])?, &expr(&solution.args()[1])?)?;
        if let Some(relation) = in_x(&relation, &u, &t, &back_u, x, &log_x)? {
            for candidate in relation_solutions(ode, &relation, f, check, timeout)? {
                push_new(&mut found, candidate);
            }
        }
    }
    Ok(found)
}

/// A new variable `t` and a new function `u(t)`, their names not taken.
fn new_unknown(taken: &BTreeSet<String>) -> PolyResult<(Basic, Basic)> {
    let mut names: BTreeSet<String> = taken.clone();
    let t_name: String = free_name("t", &names);
    names.insert(t_name.clone());
    let t: Basic = symbol(&t_name);
    let u: Basic = function_of(&free_name("u", &names), &t)?;
    Ok((t, u))
}

/// Dummies for the derivatives in `e` and for `u`.
fn unknowns_of(e: &Basic, u: &Basic) -> Rule {
    let mut unknowns: Rule = derivatives_in(e).into_iter().map(|d| (d, dummy("d"))).collect();
    unknowns.push((u.clone(), dummy("u")));
    unknowns
}

/// The explicit solutions of an implicit `relation = 0` which are proved to
/// solve the equation, the relation itself when there is none.
fn relation_solutions(
    ode: &Basic,
    relation: &Basic,
    f: &Basic,
    check: bool,
    timeout: Timeout,
) -> PolyResult<Vec<Basic>> {
    let mut proved: Vec<Basic> = Vec::new();
    if derivatives_in(relation).is_empty() {
        let s: Basic = dummy("s");
        for v in solved(&replaced(relation, &[(f.clone(), s.clone())])?, &s, timeout)? {
            let candidate: Basic = eq(f, &v);
            if verified(ode, &candidate, f, check, timeout, None)? {
                proved.push(candidate);
            }
        }
    }
    if proved.is_empty() {
        proved.push(eq(relation, &Basic::zero()));
    }
    Ok(proved)
}

/// `e`, an expression in `t` and `u(t)`, at `t = T(x)`, `u = U(x)`: the
/// derivatives in `t` are `1/T'(x) d/dx`, an integral in `t` one in `x` (`dt =
/// T'(x) dx`); `None` for an integral of another kind (`_in_x`).
fn in_x(e: &Basic, u: &Basic, t: &Basic, big_u: &Basic, x: &Basic, big_t: &Basic) -> R2 {
    let slope: Basic = diff(big_t, x)?;
    let mut rule: Rule = Vec::new();
    for node in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Integral))) {
        let (function, variable, bounds) = crate::integrals::integral::parts(&node);
        if bounds.is_some() || variable != t {
            if node.has(t) || node.has(u) {
                return Ok(None);
            }
            continue;
        }
        let Some(inner) = in_x(function, u, t, big_u, x, big_t)? else {
            return Ok(None);
        };
        let integrand: Basic = normal(&mul(&[inner, slope.clone()])?)?;
        let moved: Basic = crate::integrals::integral::integral(&integrand, x, None)?;
        rule.push((node.clone(), moved));
    }
    for d in derivatives_in(e) {
        if d.args()[0] == *u {
            let mut v: Basic = big_u.clone();
            let order: u64 = variable_counts(&d)?.iter().map(|(_, n)| *n).sum();
            for _ in 0..order {
                v = normal(&div(&diff(&v, x)?, &slope)?)?;
            }
            rule.push((d, v));
        }
    }
    rule.push((u.clone(), big_u.clone()));
    rule.push((t.clone(), big_t.clone()));
    replaced(e, &rule).map(Some)
}

/// The inversion `x = 1/t, y = u/t` (the projective symmetry `x^2 \partial_x +
/// x y \partial_y`) when it makes the equation autonomous: `y'' = A x^n y^m`
/// with `n + m + 3 = 0` becomes `u'' = A u^m` (Polyanin 2.3.1-2), `y'' =
/// y^2/x^5` becomes `u'' = u^2`. The derivatives are `y^{(k)} = (-t^2 d/dt)^k
/// (u/t)` (`_inverted`).
fn inverted(
    ode: &Basic,
    big_f: &Basic,
    jets: &Jets,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let (x, f) = (&jets.x, &jets.f);
    let Some(n) = jets.order(big_f).filter(|_| contains_free(big_f, x)) else {
        return Ok(Vec::new());
    };
    let taken: BTreeSet<String> = names_in(&[ode.clone(), f.clone()]);
    let (t, u) = new_unknown(&taken)?;
    let factor: Basic = neg(&pow(&t, &int(2))?)?;
    let mut w: Vec<Basic> = vec![div(&u, &t)?];
    for k in 0..n {
        let next: Basic = normal(&mul(&[factor.clone(), diff(&w[k], &t)?])?)?;
        w.push(next);
    }
    let mut rule: Rule = (0..=n).map(|k| (jets.get(k), w[k].clone())).collect();
    rule.push((x.clone(), reciprocal(&t)?));
    let transformed: Basic = replaced(big_f, &rule)?;
    // autonomous up to a factor h(t): the quotient by its value at t = 1
    // is free of u and its derivatives
    let unknowns: Rule = unknowns_of(&transformed, &u);
    let e: Basic = replaced(&transformed, &unknowns)?;
    let g: Basic = normal(&replaced(&e, &[(t.clone(), Basic::one())])?)?;
    if is_zero(&g) || g.has(&t) || !unknowns.iter().any(|(_, v)| g.has(v)) {
        return Ok(Vec::new());
    }
    let quotient: Option<Basic> = within(fraction_of(timeout), || {
        crate::polys::polytools::cancel(&div(&e, &g)?, &[])
    })?;
    if quotient.map_or(true, |q| unknowns.iter().any(|(_, v)| q.has(v))) {
        return Ok(Vec::new());
    }
    let back: Rule = unknowns.into_iter().map(|(k, v)| (v, k)).collect();
    let reduced: Basic = replaced(&g, &back)?;
    let inverse_x: Basic = reciprocal(x)?;
    let mut found: Vec<Basic> = Vec::new();
    for solution in inner(&reduced, &u, check, timeout, depth)? {
        // u = y/x, t = 1/x; the inner chain checked the solutions in t
        if explicit_in(&solution, &u) {
            let v: Basic = replaced(&expr(&solution.args()[1])?, &[(t.clone(), inverse_x.clone())])?;
            push_new(&mut found, eq(f, &mul(&[x.clone(), v])?));
            continue;
        }
        let relation: Basic = sub(&expr(&solution.args()[0])?, &expr(&solution.args()[1])?)?;
        if let Some(relation) = in_x(&relation, &u, &t, &div(f, x)?, x, &inverse_x)? {
            for candidate in relation_solutions(ode, &relation, f, check, timeout)? {
                push_new(&mut found, candidate);
            }
        }
    }
    Ok(found)
}

type Reduction = fn(&Basic, &Basic, &Jets, bool, Timeout, usize) -> PolyResult<Vec<Basic>>;

/// (`_METHODS`)
const METHODS: [Reduction; 5] = [missing_dependent, exact, autonomous, inverted, scaled];

/// The solutions of a nonlinear equation of order two or more by the first
/// reduction of the module which gives some (the step of `solve_ode`; no
/// cases) (`reduced_solutions`; `depth` is 0 for the equation of the caller).
pub fn reduced_solutions(
    ode: &Basic,
    f: &Basic,
    check: bool,
    timeout: Timeout,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    if depth > MAX_DEPTH {
        return Ok(Vec::new());
    }
    let x: Basic = match f.args().first() {
        Some(x) if x.is_symbol() => x.clone(),
        _ => return Ok(Vec::new()),
    };
    let equation: Basic = as_zero(ode)?;
    if crate::solvers::ode_cases::ode_order(&equation, f) < 2
        || crate::solvers::dsolve::linear_coefficients(&equation, f)?.is_some()
    {
        return Ok(Vec::new());
    }
    let jets: Jets = Jets::new(f, &x);
    let Some(big_f) = jets.forward(&equation)? else {
        return Ok(Vec::new());
    };
    for method in METHODS {
        let found: Vec<Basic> = method(&equation, &big_f, &jets, check, timeout, depth)?;
        if !found.is_empty() {
            if depth > 0 {
                return Ok(found);
            }
            let mut tidied_all: Vec<Basic> = Vec::new();
            for s in found {
                push_new(&mut tidied_all, tidied(&equation, s, f, timeout)?);
            }
            return Ok(tidied_all);
        }
    }
    Ok(Vec::new())
}

/// An explicit solution with its constants tidied ([`tidy`]), when the new form
/// is checked; the solution as it is otherwise (`_tidied`).
fn tidied(ode: &Basic, solution: Basic, f: &Basic, timeout: Timeout) -> R {
    if solution.args()[0] != *f {
        return Ok(solution);
    }
    let rhs: Basic = expr(&solution.args()[1])?;
    let shorter: Basic = tidy(&rhs, timeout)?;
    if shorter == rhs {
        return Ok(solution);
    }
    let candidate: Basic = eq(f, &shorter);
    if verified(ode, &candidate, f, true, fraction_of(timeout), None)? {
        return Ok(candidate);
    }
    Ok(solution)
}

/// Solutions of a nonlinear ordinary differential equation of order two or more
/// by the reductions of the module (see the module documentation): the
/// dependent variable missing, an exact equation or one with an integrating
/// factor, the independent variable missing, a scaling symmetry; none when none
/// of them gives a solution.
///
/// Explicit solutions `Eq(f, ...)` are returned when the quadratures and the
/// inversions are elementary, implicit ones (with an unevaluated integral when
/// a quadrature has no closed form) otherwise. With `check` only the solutions
/// verified by `check_ode_solution_locally` are returned; every step is
/// abandoned after `timeout` seconds (the caller passes
/// [`crate::solvers::ode::default_timeout`] for Python's default). With
/// `special_values` explicit solutions get cases for the isolated values of the
/// parameters, as in `solve_ode` (`dsolve_nonlinear`).
pub fn dsolve_nonlinear(
    ode: &Basic,
    f: &Basic,
    check: bool,
    timeout: Timeout,
    special_values: bool,
) -> PolyResult<Vec<Basic>> {
    let aside: Aside = Aside::new(&[ode.clone(), f.clone()], &[], 1);
    if aside.clashing() {
        let apart: Vec<Basic> = dsolve_nonlinear(&aside.out(ode)?, &aside.out(f)?, check, timeout, special_values)?;
        return aside.back(&apart);
    }
    let found: Vec<Basic> = reduced_solutions(ode, f, check, timeout, 0)?;
    if special_values {
        let solve = |at: &Basic| reduced_solutions(at, f, check, timeout, 0);
        if let Some(cased) = crate::solvers::ode_cases::solution_cases(&found, ode, f, &solve)? {
            return Ok(cased);
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractions_of_small_denominator() {
        assert_eq!(fraction(C(-0.5, 0.0)), Some(rat(-1, 2)));
        assert_eq!(fraction(C(0.0, 0.0)), Some(rat(0, 1)));
        assert_eq!(fraction(C(-1.0 / 3.0, 0.0)), Some(rat(-1, 3)));
        // Fraction(pi).limit_denominator(60) is 179/57
        assert_eq!(fraction(C(std::f64::consts::PI, 0.0)), Some(rat(179, 57)));
        assert_eq!(fraction(C(f64::NAN, 0.0)), None);
    }

    #[test]
    fn total_derivative_of_a_jet_expression() {
        let x: Basic = symbol("x");
        let f: Basic = function_of("y", &x).unwrap();
        let jets: Jets = Jets::new(&f, &x);
        // D (y y') = y'^2 + y y''
        let e: Basic = mul(&[jets.get(0), jets.get(1)]).unwrap();
        let total: Basic = jets.back(&jets.total(&e).unwrap()).unwrap();
        assert_eq!(
            total.to_string(),
            "y(x)*Derivative(y(x), (x, 2)) + Derivative(y(x), x)**2"
        );
        assert_eq!((jets.order(&e), jets.lowest(&e)), (Some(1), Some(0)));
    }

    fn example() -> (Basic, Basic, Basic, Basic) {
        let x: Basic = symbol("x");
        let f: Basic = function_of("y", &x).unwrap();
        let (p, q) = (derivative(&f, &x, 1).unwrap(), derivative(&f, &x, 2).unwrap());
        (x, f, p, q)
    }

    #[test]
    fn scaling_of_lane_emden() {
        // y'' + 2*y'/x + y**5: y -> y/sqrt(c)
        let (x, f, p, q) = example();
        let damping: Basic = div(&mul(&[int(2), p]).unwrap(), &x).unwrap();
        let equation: Basic = add(&[q, damping, pow(&f, &int(5)).unwrap()]).unwrap();
        let found: Scaling = scaling_symmetry(&equation, &f).unwrap().unwrap();
        assert_eq!(found.repr(), "Scaling('power', -1/2)");
    }

    #[test]
    fn exact_and_missing_dependent_variable() {
        let (_, f, p, q) = example();
        let square: Basic = pow(&p, &int(2)).unwrap();
        // y y'' + y'^2 - 1 is the derivative of y y' - x
        let exact: Basic = add(&[mul(&[f.clone(), q.clone()]).unwrap(), square.clone(), int(-1)]).unwrap();
        let potential: Basic = total_antiderivative(&exact, &f, None).unwrap().unwrap();
        assert_eq!(potential.to_string(), "-x + y(x)*Derivative(y(x), x)");
        // y'' = y'^2 + 1
        let missing: Basic = add(&[q, neg(&square).unwrap(), int(-1)]).unwrap();
        let found: Vec<Basic> = dsolve_nonlinear(&missing, &f, true, Some(60.0), true).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].to_string(), "Eq(y(x), C2 - log(cos(C1 + x)))");
    }
}
