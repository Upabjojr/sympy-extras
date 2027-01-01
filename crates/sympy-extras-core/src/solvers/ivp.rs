//! Port of `sympy_extras/solvers/ivp.py`: initial and boundary value
//! problems of ordinary differential equations.
//!
//! [`apply_conditions`] keeps, of the general solutions of an ordinary
//! differential equation (those of [`crate::solvers::ode::solve_ode`]), what
//! satisfies conditions on the values of the function and of its derivatives
//! at given points (`y(0)`, `Subs(Derivative(y(x), x), x, 0)`), given as
//! pairs of a key and its value; `solve_ode` with conditions calls it. The
//! constants of a solution are found
//!
//! * by **linear algebra** when the solution is affine in its constants (the
//!   solutions of every linear equation): the conditions are linear equations
//!   in the constants, solved by Gauss-Jordan elimination over the expressions
//!   in the parameters. A pivot which vanishes for some values of the
//!   parameters splits the problem, as in the comprehensive solution of
//!   parametric linear systems (Sit 1992): its zeros, found by
//!   [`crate::solvers::solveset::solveset`] over the complex numbers (points
//!   `k = v` and families `k = v + p*n` for the integers `n`), are substituted
//!   and the system is solved again there, while the generic case divides by
//!   the pivot. This is what gives the eigenvalue problems of Sturm-Liouville
//!   type (Coddington and Levinson 1955, chapters 7 and 11) their cases: `y''
//!   + k**2*y = 0` with `y(0) = y(pi) = 0` has the only solution `0` but where
//!   `k` is a nonzero integer, where `C1*sin(k*x)` is a solution for every
//!   `C1` (the factors which are numbers of the coefficient of a free
//!   constant, `2*I` of `exp(I*k*x) - exp(-I*k*x)`, are dropped). On a family
//!   the exponentials and the trigonometric functions of the parameter whose
//!   period divides the period of the family are constants (the family is
//!   split into residue classes until they are: `exp(I*pi*k)` is `1` on the
//!   even integers, `-1` on the odd ones), so that the entries of the system
//!   there are decided exactly. A case where the conditions cannot hold is
//!   `nan`, as the roots which do not exist for some values of the parameters
//!   in [`crate::solvers::solvers::solve_equation`];
//! * by [`crate::solvers::solvers::solve_system`] otherwise, which gives
//!   several solutions when there are several (`y = x*y' + y'**2` with `y(0) =
//!   1` has `y = 1 + x` and `y = 1 - x`); each is checked against the
//!   conditions (the branch `-sqrt(...)` of a solution takes no positive
//!   value);
//! * for an implicit solution `F(x, y, C) = G`, from the relation and its
//!   derivatives at the points of the conditions, with the values given
//!   substituted (the values not given are unknowns of the system too).
//!
//! A member of a family which satisfies the conditions for some values of the
//! data only (a branch `+-sqrt(...)` through `y(0) = c`) comes with the
//! condition on the data, found from its residual `R(sqrt(A))`: the root `W`
//! of `R(W) = 0` with `W**2 = A` is the value the branch must take, and
//! `sqrt(A) = W` where `re(W) > 0`, or `re(W) = 0` and `im(W) >= 0` (`W >= 0`
//! for real data); two branches which cover the data share one `Piecewise`,
//! and the values of the data at a branch point (`c = 0` for `sqrt(c**2 +
//! x**2)`) or where a member is undefined get cases of their own, solved again
//! there. A radical whose radicand vanishes at the point of a condition to an
//! order its index divides is replaced by its analytic branches there
//! (`+-sqrt(x**2)` at `0` by `x` and `-x`). Where the initial value problem is
//! not analytic at its data (`y' = 3*y**(2/3)` at `y = 0`), the constant
//! solutions and the limits of the families are added; where it is, a solution
//! exists (Cauchy), and none found is a `NotImplementedError` rather than `[]`.
//!
//! A condition at a point where the general solution is not defined (a
//! singular point of the equation: `x*y' + y = cos(x)` with `y(0) = 1`), and a
//! condition at `oo` or `-oo`, is a condition on the **limit** of the solution
//! there (at a finite point from the right, or from the left when all the
//! other points of the conditions are left of it). The parts `u_i` of a
//! solution `u_0 + C1*u_1 + ... + Cm*u_m` are compared by the limits of their
//! ratios: a divergent part is reduced by another of the same order of growth
//! (`u_a - r*u_b` with `r` the limit of `u_a/u_b`) until the divergent parts
//! which are left have pairwise different orders of growth; then a
//! combination of them has a limit only when all their coefficients vanish
//! (the dominant one would diverge), and the limit of what is left must be
//! the value given. `C1/x + C2*x` with `y(0) = 0`: `C1 = 0`. Parts which are
//! powers `(x - x0)**e*h` with a symbolic exponent (at an exponential
//! `exp(e*x)*h` at infinity) split the parameters into the cases `e = 0`,
//! decay (`re(e) > 0`) and the rest, where the part has no limit: `x*y' = k*y`
//! with `y(0) = 0` is `C1*x**k` for `re(k) > 0` and `0` otherwise. A part which
//! oscillates without a limit (`sin(x)` at `oo`) must have the coefficient `0`
//! when it is the only one; several such parts at infinity must all have the
//! coefficient `0` when they have a common period and are linearly independent
//! together with `1` (a combination of them is periodic, and has a limit only
//! when it is constant). Otherwise, or when a limit is not found, the
//! condition is not applied.
//!
//! The solutions of a **linear** equation make up its general solution, so
//! that an empty list (or a `nan` case) proves that the conditions cannot
//! hold. A nonlinear equation may have solutions outside its general
//! solution: when no member of the families satisfies the conditions, the
//! limits of a family with one constant as the constant grows (`y' = y**2` has
//! `y = 1/(-C1 - x)`, whose limit `0` solves `y(0) = 0`), the constant
//! solutions and the members translated by a period of the equation in `y`
//! (`y' = cos(y)**2` is the same for `y + pi`: `pi + atan(x)` with `y(0) =
//! pi`, which the family `atan(C1 + x)` does not reach) are tried; an empty
//! list then means that none of these satisfies the conditions. When the
//! conditions cannot be applied to a solution (an implicit solution undefined
//! at their point) and the initial value problem has one solution only, by
//! the theorem of Picard and Lindelöf (the conditions give `y, ..., y^(n-1)`
//! at one point, where the equation solved for `y^(n)` is analytic), a
//! solution found among these which satisfies the conditions is the solution.
//!
//! Every answer is checked: each condition by substitution (or by its limit),
//! exactly or at a sample point by [`crate::numeric::reliable_complex`], in
//! every case of the parameters at a value inside it; the equation was
//! checked for the general solution by `solve_ode`, and it is checked for a
//! limit of a family and a constant solution. A failed check is a
//! `NotImplementedError` rather than a wrong answer, and so is a condition
//! which cannot be applied (as in SymPy's `dsolve`).

#![allow(clippy::mutable_key_type, clippy::too_many_arguments)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::function::xreplace_evaluated;
use crate::core::logic::{and_, false_, is_boolean, or_, true_};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::random::PyRandom;
use crate::solvers::kovacic::failure;
use crate::solvers::names::{is_constant_name, name_of};
use crate::solvers::ode_cases::{as_zero, determinant, ode_order, proved_identically_zero};
use crate::special_values::{replaced as replaced_at_point, undefined_at};

type R = PolyResult<Basic>;
type Timeout = Option<f64>;
type Rule = HashMap<Basic, Basic>;

/// The conditions as SymPy's `dsolve` takes them, `{y(0): 1,
/// y(x).diff(x).subs(x, 0): 0}`, as pairs of a key and its value
/// (`ConditionsLike`).
pub type Conditions = [(Basic, Basic)];
/// The values of the constants which are solved for (the others are free)
/// (`Assignment`).
pub type Assignment = Vec<(Basic, Basic)>;
/// A case of a parametric linear system: the values of its constants
/// (`None`: no solution) and the condition on the parameters (`LinearCase`).
type LinearCase = (Option<Assignment>, Basic);
/// An equation of the constants `sum a_i C_i = b`, as `[a_1, ..., a_m, b]`
/// (`Row`).
type Row = Vec<Basic>;
type Matrix = Vec<Row>;

/// The seconds of a proof that an entry vanishes (`_ZERO_SECONDS`).
const ZERO_SECONDS: f64 = 2.0;
/// The seconds of the simplification of a part of a solution
/// (`_SIMPLIFY_SECONDS`).
const SIMPLIFY_SECONDS: f64 = 2.0;
/// The most steps of the reduction of the divergent parts of a solution
/// (`_MOST_REDUCTIONS`).
const MOST_REDUCTIONS: usize = 24;
/// The deepest nesting of the cases of a parametric system (`_DEEPEST`).
const DEEPEST: usize = 6;
/// The digits of the numerical checks (`_DIGITS`).
const DIGITS: usize = 30;
/// The tolerance of the numerical checks (`_TOLERANCE`).
const TOLERANCE: f64 = 1e-20;

fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sqrt(a: &Basic) -> R {
    pow(a, &Basic::half())
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn equation(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
fn rational(p: i64, q: i64) -> R {
    Basic::rational(Int::from(p), Int::from(q))
}
fn is_eq(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}
fn is_nan(e: &Basic) -> bool {
    matches!(e.head(), Head::NaN)
}
fn is_dummy(s: &Basic) -> bool {
    matches!(s.head(), Head::Dummy(..))
}
fn is_piecewise(e: &Basic) -> bool {
    matches!(e.head(), Head::Piecewise)
}
/// `isinstance(e, Rational)`: its value.
fn rational_value(e: &Basic) -> Option<Rat> {
    if e.is_rational_class() {
        e.as_rational().cloned()
    } else {
        None
    }
}
/// `isinstance(e, Integer)`.
fn is_integer(e: &Basic) -> bool {
    e.is_rational_class() && e.is_integer_value()
}
fn has_head(e: &Basic, test: fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| test(n.head()))
}
/// `e.has(oo, -oo)`.
fn has_infinity(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Infinity | Head::NegativeInfinity))
}
/// `e.has(oo, -oo, zoo)`.
fn at_infinity(e: &Basic) -> bool {
    has_head(e, |h| {
        matches!(h, Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity)
    })
}
fn has_piecewise(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Piecewise))
}
fn has_integral(e: &Basic) -> bool {
    has_head(e, |h| matches!(h, Head::Integral))
}
fn mapping(pairs: &[(Basic, Basic)]) -> Rule {
    pairs.iter().cloned().collect()
}
fn one_rule(old: &Basic, new: &Basic) -> Rule {
    HashMap::from([(old.clone(), new.clone())])
}
/// `_expr(e._xreplace_evaluated(rule))`.
fn put(e: &Basic, rule: &Rule) -> R {
    as_expr(xreplace_evaluated(e, rule)?)
}
/// (`_expr`)
fn as_expr(b: Basic) -> R {
    if crate::core::expr::is_expr(&b) {
        return Ok(b);
    }
    Err(PolyError::Type(format!("an expression is expected, got {}", b)))
}
fn attempt<T>(seconds: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
/// What the polynomial and solving routines raise on what they cannot take
/// (`_FAILURES`).
fn gives_up(e: &PolyError) -> bool {
    failure(e) || matches!(e, PolyError::Arithmetic(_) | PolyError::Recursion(_))
}
fn not_applied(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}
fn shown(items: &[Basic]) -> String {
    let texts: Vec<String> = items.iter().map(|e| e.to_string()).collect();
    format!("[{}]", texts.join(", "))
}
fn shown_conditions(conditions: &[Condition]) -> String {
    let texts: Vec<String> = conditions.iter().map(Condition::repr).collect();
    format!("[{}]", texts.join(", "))
}
fn by_name(symbols: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = symbols.into_iter().filter(|s| s.is_symbol()).collect();
    v.sort_by(|a, b| name_of(a).cmp(name_of(b)));
    v
}
/// The number after the `C` of the name of a constant, as a sorting key.
fn constant_index(s: &Basic) -> (usize, String) {
    let digits: String = name_of(s)[1..].trim_start_matches('0').to_string();
    (digits.len(), digits)
}
/// The variables and counts of a derivative; `ValueError` for a symbolic
/// order.
fn counts_of(d: &Basic) -> PolyResult<Vec<(Basic, u64)>> {
    if crate::core::function::has_symbolic_order(d) {
        return Err(PolyError::Value(format!("{} has a symbolic order", d)));
    }
    Ok(crate::core::function::derivative_counts(d))
}

/// The side of a limit at a finite point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// `'+'`, from the right.
    Right,
    /// `'-'`, from the left.
    Left,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Side::Right => "+",
            Side::Left => "-",
        }
    }
}

/// The condition `y^(order)(point) = value` on the solution of an ordinary
/// differential equation (`point` may be `oo` or `-oo`: a condition on the
/// limit there). Where the solution is not defined at `point`, the condition
/// is on its limit from the side `side` (`Condition`).
#[derive(Clone, Debug, PartialEq)]
pub struct Condition {
    pub point: Basic,
    pub order: usize,
    pub value: Basic,
    pub side: Side,
}

impl Condition {
    /// (`Condition.__init__`)
    pub fn new(point: Basic, order: usize, value: Basic, side: Side) -> Condition {
        Condition {
            point,
            order,
            value,
            side,
        }
    }

    /// (`__repr__`)
    pub fn repr(&self) -> String {
        let side: &str = match self.side {
            Side::Left => ", side='-'",
            Side::Right => "",
        };
        format!(
            "Condition(point={}, order={}, value={}{})",
            self.point, self.order, self.value, side
        )
    }

    /// The condition with the symbols of `rule` replaced (`replaced`).
    fn replaced(&self, rule: &Rule) -> PolyResult<Condition> {
        Ok(Condition::new(
            put(&self.point, rule)?,
            self.order,
            put(&self.value, rule)?,
            self.side,
        ))
    }

    /// The same condition on the limit from `side` (`on_side`).
    fn on_side(&self, side: Side) -> Condition {
        Condition { side, ..self.clone() }
    }

    /// The free symbols of the point and of the value.
    fn free_symbols(&self) -> BTreeSet<Basic> {
        let mut found: BTreeSet<Basic> = self.point.free_symbols();
        found.extend(self.value.free_symbols());
        found
    }
}

/// The conditions at finite real points which all the other points of the
/// conditions are left of, on the limit from the left (the solution is sought
/// on the interval of the points); the others unchanged (`_with_sides`).
fn with_sides(conditions: &[Condition]) -> Vec<Condition> {
    let real: Vec<Option<f64>> = conditions
        .iter()
        .map(|c| {
            if !crate::core::assumptions::is_number(&c.point) || at_infinity(&c.point) {
                return None;
            }
            crate::numeric::reliable_complex(&c.point, DIGITS, &[])
                .filter(|v| v.1.abs() < TOLERANCE)
                .map(|v| v.0)
        })
        .collect();
    let mut found: Vec<Condition> = Vec::new();
    for (i, c) in conditions.iter().enumerate() {
        let others: Vec<Option<f64>> = (0..conditions.len())
            .filter(|j| conditions[*j].point != c.point)
            .map(|j| real[j])
            .collect();
        let left_of_it: bool =
            real[i].is_some_and(|here| !others.is_empty() && others.iter().all(|o| o.is_some_and(|o| o < here)));
        found.push(if left_of_it { c.on_side(Side::Left) } else { c.clone() });
    }
    found
}

/// (`_variable`)
fn variable(y: &Basic) -> R {
    if y.args().len() != 1 || !y.args()[0].is_symbol() {
        return Err(PolyError::Value(format!(
            "the unknown function must be a function of one variable, got {}",
            y
        )));
    }
    Ok(y.args()[0].clone())
}

/// Whether `e` is an application of the undefined function of `y`.
fn same_function(e: &Basic, y: &Basic) -> bool {
    match (e.head(), y.head()) {
        (Head::Undefined(f), Head::Undefined(g)) => f == g,
        _ => false,
    }
}

/// The conditions of `ics`, written as SymPy's `dsolve` takes them: `y(x0)`
/// for the value at `x0`, `y(x).diff(x, n).subs(x, x0)` (a `Subs` of a
/// derivative; at a symbol `k` the substitution gives `Derivative(y(k), (k,
/// n))`, taken too) for the `n`-th derivative there. The points and the values
/// must be free of the variable; `ValueError` otherwise
/// (`initial_conditions`).
pub fn initial_conditions(ics: &Conditions, y: &Basic) -> PolyResult<Vec<Condition>> {
    let x: Basic = variable(y)?;
    let mut found: Vec<Condition> = Vec::new();
    for (key, value) in ics {
        let substituted_derivative: bool = matches!(key.head(), Head::Subs)
            && key.args()[1].args().len() == 1
            && matches!(key.args()[0].head(), Head::Derivative);
        let (point, order): (Basic, usize) = if same_function(key, y) && key.args().len() == 1 {
            (as_expr(key.args()[0].clone())?, 0)
        } else if substituted_derivative {
            let derivative: &Basic = &key.args()[0];
            let v: &Basic = &key.args()[1].args()[0];
            let counts: Vec<(Basic, u64)> = counts_of(derivative)?;
            let inner: &Basic = &derivative.args()[0];
            let fits: bool = same_function(inner, y)
                && inner.args() == std::slice::from_ref(v)
                && counts.len() == 1
                && counts[0].0 == *v;
            if !fits {
                return Err(PolyError::Value(format!(
                    "{} is not a derivative of {} at a point",
                    key, y
                )));
            }
            (key.args()[2].args()[0].clone(), counts[0].1 as usize)
        } else if let Some(found) = derivative_at_symbol(key, y, &x)? {
            // (y(x).diff(x).subs(x, k) at a symbol k is Derivative(y(k), k), as in SymPy: the bug, a ValueError
            // for the condition y'(k) = 1)
            found
        } else {
            return Err(PolyError::Value(format!(
                "{} is not a condition on {}: give y(x0) or y(x).diff(x, n).subs(x, x0)",
                key, y
            )));
        };
        if point.has(&x) || value.has(&x) || has_function(value, y) {
            return Err(PolyError::Value(format!(
                "the condition {} = {} depends on the variable {}",
                key, value, x
            )));
        }
        found.push(Condition::new(point, order, value.clone(), Side::Right));
    }
    Ok(found)
}

/// The point and the order of a key `Derivative(y(k), (k, n))` at a symbol `k`
/// other than the variable; `None` for another key.
fn derivative_at_symbol(key: &Basic, y: &Basic, x: &Basic) -> PolyResult<Option<(Basic, usize)>> {
    if !matches!(key.head(), Head::Derivative) {
        return Ok(None);
    }
    let inner: &Basic = &key.args()[0];
    if !same_function(inner, y) || inner.args().len() != 1 || !inner.args()[0].is_symbol() || inner.args()[0] == *x {
        return Ok(None);
    }
    let point: &Basic = &inner.args()[0];
    Ok(match counts_of(key)?.as_slice() {
        [(v, n)] if v == point => Some((point.clone(), *n as usize)),
        _ => None,
    })
}

// ---------------------------------------------------------------------------
// small helpers

/// `e` in lowest terms (`e` when `cancel` cannot take it) (`_normal`).
fn normal(e: &Basic) -> R {
    match crate::polys::polytools::cancel(e, &[]) {
        Err(err) if gives_up(&err) => Ok(e.clone()),
        found => found,
    }
}

/// Whether `e` is proved to vanish identically (`_is_zero`).
fn is_zero(e: &Basic) -> PolyResult<bool> {
    if *e == Basic::zero() {
        return Ok(true);
    }
    if at_infinity(e) || has_head(e, |h| matches!(h, Head::NaN)) {
        return Ok(false);
    }
    proved_identically_zero(e, ZERO_SECONDS)
}

/// Whether `e` has the unknown function, at any argument (`_has_function`).
fn has_function(e: &Basic, y: &Basic) -> bool {
    e.preorder().iter().any(|a| same_function(a, y))
}

/// (`_size`)
fn size(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

/// (`_undefined`)
fn undefined(e: &Basic) -> bool {
    has_head(e, |h| {
        matches!(
            h,
            Head::NaN
                | Head::ComplexInfinity
                | Head::Infinity
                | Head::NegativeInfinity
                | Head::Limit
                | Head::AccumBounds
                | Head::Subs
                | Head::Derivative
        )
    })
}

/// Whether `e` has a logarithm, or a negative power, of a number which is
/// zero but not written `0` (`log(GoldenRatio - 1/2 - sqrt(5)/2)`)
/// (`_hidden_singularity`).
fn hidden_singularity(e: &Basic) -> bool {
    e.preorder().iter().any(|node| {
        let singular: bool = node.is_function(Function::Log)
            || (node.is_pow() && crate::core::expr::is_true(&node.args()[1], Predicate::negative));
        if !singular {
            return false;
        }
        let base: &Basic = &node.args()[0];
        base.free_symbols().is_empty() && crate::core::assumptions::is_number(base) && crate::numeric::proved_zero(base)
    })
}

/// The constants `C1, C2, ...` of a solution (not the symbols of the equation
/// and of the conditions), in the order of their indices (`_constants`).
fn constants_of(solution: &Basic, given: &BTreeSet<Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = solution
        .free_symbols()
        .into_iter()
        .filter(|s| s.is_symbol() && !is_dummy(s) && is_constant_name(name_of(s)) && !given.contains(s))
        .collect();
    found.sort_by_key(constant_index);
    found
}

/// (`_derivative`)
fn derivative(e: &Basic, x: &Basic, n: usize) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n as u64)])
}

/// `e` at `x = point` when it is defined there (`None` at a point at infinity
/// or where it is undefined) (`_at`).
fn at_point(e: &Basic, x: &Basic, point: &Basic) -> PolyResult<Option<Basic>> {
    if at_infinity(point) {
        return Ok(None);
    }
    let there: Vec<(Basic, Basic)> = vec![(x.clone(), point.clone())];
    if undefined_at(e, &there)? {
        return Ok(None);
    }
    let value: Basic = integrals_at(&replaced_at_point(e, &there)?)?;
    // (0**k is 0, 1 or undefined, by the sign of re(k): no value)
    let power_of_zero = |n: &Basic| {
        n.is_pow() && n.args()[0] == Basic::zero() && !crate::core::assumptions::is_number(&n.args()[1])
    };
    if value.preorder().iter().any(power_of_zero) {
        return Ok(None);
    }
    Ok(if undefined(&value) { None } else { Some(value) })
}

/// `e` with its definite integrals over a point `0` (the others stay: their
/// numerical values are quadratures) (`_integrals_at`).
fn integrals_at(e: &Basic) -> R {
    let mut rule: Rule = HashMap::new();
    for node in e.preorder() {
        if !matches!(node.head(), Head::Integral) || rule.contains_key(&node) {
            continue;
        }
        if let (_, _, Some((a, b))) = crate::integrals::integral::parts(&node) {
            if is_zero(&sub(b, a)?)? {
                rule.insert(node.clone(), Basic::zero());
            }
        }
    }
    if rule.is_empty() {
        Ok(e.clone())
    } else {
        put(e, &rule)
    }
}

/// The limit of `e` at `point` (from `side` at a finite point), `None` when
/// it is not found (`_limit`).
fn limit_at(e: &Basic, x: &Basic, point: &Basic, side: Side) -> PolyResult<Option<Basic>> {
    let direction: &str = if has_infinity(point) { "+" } else { side.name() };
    let found: Option<Basic> = attempt(None, || crate::core::limits::limit(e, x, point, direction))?;
    Ok(found.filter(|f| crate::core::expr::is_expr(f) && !has_head(f, |h| matches!(h, Head::Limit | Head::NaN))))
}

/// Whether the equation is linear (affine) in the function and its
/// derivatives (`_linear_equation`).
fn linear_equation(ode: &Basic, y: &Basic) -> PolyResult<bool> {
    let x: Basic = variable(y)?;
    let order: usize = ode_order(ode, y);
    let names: Vec<Basic> = (0..=order).map(|j| dummy(&format!("Y{}", j))).collect();
    let mut rule: Rule = HashMap::new();
    for (j, name) in names.iter().enumerate().skip(1) {
        rule.insert(derivative(y, &x, j)?, name.clone());
    }
    let written: Basic = put(&put(ode, &rule)?, &one_rule(y, &names[0]))?;
    if has_function(&written, y) {
        return Ok(false);
    }
    for v in &names {
        let coefficient: Basic = diff(&written, v)?;
        if names.iter().any(|w| coefficient.has(w)) {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// the values of the parameters of a case

/// A periodic part of an entry: the node, its argument and the number of
/// periods of the node in a period of the family (`None` when it is not
/// rational).
struct PeriodicPart {
    node: Basic,
    argument: Basic,
    ratio: Option<Rat>,
}

/// The values of a parameter in a case: the point `parameter = value`, or,
/// with a `period`, the family `parameter = value + period*n` of the integers
/// `n`; `guard` is a condition on the other parameters under which the values
/// are the zeros found (`_Restriction`).
#[derive(Clone, Debug)]
struct Restriction {
    parameter: Basic,
    value: Basic,
    period: Option<Basic>,
    guard: Basic,
}

impl Restriction {
    fn point(parameter: &Basic, value: &Basic) -> Restriction {
        Restriction {
            parameter: parameter.clone(),
            value: value.clone(),
            period: None,
            guard: true_(),
        }
    }

    fn family(parameter: &Basic, value: Basic, period: Basic, guard: Basic) -> Restriction {
        Restriction {
            parameter: parameter.clone(),
            value,
            period: Some(period),
            guard,
        }
    }

    /// (`condition`)
    fn condition(&self) -> R {
        let Some(period) = &self.period else {
            let point: Basic = crate::core::relational::eq(&self.parameter, &self.value)?;
            return Ok(and_(&[self.guard.clone(), point]));
        };
        let mut member: Basic = normal(&div(&sub(&self.parameter, &self.value)?, period)?)?;
        if crate::core::printing::could_extract_minus_sign(&member) {
            // (-n runs over the integers as n does)
            member = normal(&neg(&member)?)?;
        }
        let belongs: Basic = crate::assumptions::facts::element(&member, &Basic::atom(Head::Integers))?;
        Ok(and_(&[self.guard.clone(), belongs]))
    }

    /// (`same`)
    fn same(&self, other: &Restriction) -> PolyResult<bool> {
        if self.parameter != other.parameter {
            return Ok(false);
        }
        match (&self.period, &other.period) {
            (None, None) => is_zero(&sub(&self.value, &other.value)?),
            (Some(p), Some(q)) => {
                if !is_zero(&sub(p, q)?)? {
                    return Ok(false);
                }
                Ok(is_integer(&normal(&div(&sub(&self.value, &other.value)?, p)?)?))
            }
            _ => Ok(false),
        }
    }

    /// Whether the point `point` is one of these values (`holds_at`).
    fn holds_at(&self, point: &Restriction) -> PolyResult<Option<bool>> {
        if point.parameter != self.parameter || point.period.is_some() {
            return Ok(Some(false));
        }
        let Some(period) = &self.period else {
            return Ok(Some(is_zero(&sub(&self.value, &point.value)?)?));
        };
        let n: Basic = normal(&div(&sub(&point.value, &self.value)?, period)?)?;
        Ok(rational_value(&n).map(|_| is_integer(&n)))
    }

    /// The exponentials, sines and cosines of the parameter in `e` whose
    /// argument is affine in it (`_periodic_parts`).
    fn periodic_parts(&self, e: &Basic) -> PolyResult<Vec<PeriodicPart>> {
        let Some(period) = &self.period else {
            return Ok(Vec::new());
        };
        let k: &Basic = &self.parameter;
        let two_pi: Basic = mul(&[Basic::int(2), Basic::pi()])?;
        let i: Basic = Basic::imaginary_unit();
        let mut found: Vec<PeriodicPart> = Vec::new();
        for node in e.preorder() {
            if !crate::core::expr::is_expr(&node) || !node.has(k) {
                continue;
            }
            let (argument, turn): (Basic, Basic) = if node.is_function(Function::Exp) {
                (node.args()[0].clone(), mul(&[two_pi.clone(), i.clone()])?)
            } else if node.is_function(Function::Sin) || node.is_function(Function::Cos) {
                (node.args()[0].clone(), two_pi.clone())
            } else if node.is_pow() && node.args()[0] == Basic::negative_one() {
                (
                    mul(&[i.clone(), Basic::pi(), node.args()[1].clone()])?,
                    mul(&[two_pi.clone(), i.clone()])?,
                )
            } else {
                continue;
            };
            let slope: Basic = diff(&argument, k)?;
            if slope.has(k) || slope == Basic::zero() {
                continue;
            }
            let ratio: Basic = normal(&div(&mul(&[slope, period.clone()])?, &turn)?)?;
            found.push(PeriodicPart {
                node,
                argument,
                ratio: rational_value(&ratio),
            });
        }
        Ok(found)
    }

    /// The number of residue classes into which the family is split so that
    /// each of its periodic parts is constant on each class (`split_factor`).
    fn split_factor(&self, entries: &[Basic]) -> PolyResult<Int> {
        let mut factor: Int = Int::ONE;
        for e in entries {
            for part in self.periodic_parts(e)? {
                if let Some(ratio) = part.ratio {
                    factor = crate::numbers::lcm(&factor, &crate::numbers::denom(&ratio));
                }
            }
        }
        Ok(factor)
    }

    /// The family split into `factor` residue classes (`classes`).
    fn classes(&self, factor: &Int) -> PolyResult<Vec<Restriction>> {
        let Some(period) = &self.period else {
            return Ok(vec![self.clone()]);
        };
        if *factor == Int::ONE {
            return Ok(vec![self.clone()]);
        }
        let whole: Basic = normal(&mul(&[Basic::integer(factor.clone()), period.clone()])?)?;
        let mut found: Vec<Restriction> = Vec::new();
        let mut j: Int = Int::ZERO;
        while j < *factor {
            crate::timeout::check()?;
            let shift: Basic = mul(&[Basic::integer(j.clone()), period.clone()])?;
            found.push(Restriction::family(
                &self.parameter,
                normal(&add(&[self.value.clone(), shift])?)?,
                whole.clone(),
                self.guard.clone(),
            ));
            j += Int::ONE;
        }
        Ok(found)
    }

    /// `e` at the point, or on the family with its periodic parts whose period
    /// divides that of the family replaced by their constant values
    /// (`apply`).
    fn apply(&self, e: &Basic) -> R {
        if self.period.is_none() {
            return replaced_at_point(e, &vec![(self.parameter.clone(), self.value.clone())]);
        }
        let there: Rule = one_rule(&self.parameter, &self.value);
        let mut rule: Rule = HashMap::new();
        for part in self.periodic_parts(e)? {
            if !part.ratio.as_ref().is_some_and(crate::numbers::rat_is_integer) {
                continue;
            }
            let at: Basic = put(&part.argument, &there)?;
            let value: Basic = if part.node.is_function(Function::Sin) {
                crate::functions::elementary::trigonometric::sin(&at)?
            } else if part.node.is_function(Function::Cos) {
                crate::functions::elementary::trigonometric::cos(&at)?
            } else {
                crate::functions::elementary::exponential::exp(&at)?
            };
            rule.insert(part.node, value);
        }
        if rule.is_empty() {
            return Ok(e.clone());
        }
        put(e, &rule)
    }
}

/// Families of one period whose offsets are all the residues modulo a
/// fraction of it joined into one: `2*n` and `2*n + 1` are the integers
/// (`_merged`).
fn merged(families: &[Restriction]) -> PolyResult<Vec<Restriction>> {
    let mut groups: Vec<Vec<Restriction>> = Vec::new();
    for f in families {
        let mut place: Option<usize> = None;
        for (i, group) in groups.iter().enumerate() {
            let g: &Restriction = &group[0];
            if let (Some(p), Some(q)) = (&g.period, &f.period) {
                if g.parameter == f.parameter && is_zero(&sub(p, q)?)? && g.guard == f.guard {
                    place = Some(i);
                    break;
                }
            }
        }
        match place {
            Some(i) => groups[i].push(f.clone()),
            None => groups.push(vec![f.clone()]),
        }
    }
    let mut out: Vec<Restriction> = Vec::new();
    for group in groups {
        let first: Restriction = group[0].clone();
        let period: Basic = match &first.period {
            Some(p) if group.len() > 1 => p.clone(),
            _ => {
                out.extend(group);
                continue;
            }
        };
        let r: i64 = group.len() as i64;
        let mut shifts: BTreeSet<Rat> = BTreeSet::new();
        for f in &group {
            let s: Basic = normal(&div(&sub(&f.value, &first.value)?, &period)?)?;
            let Some(s) = rational_value(&s) else {
                shifts.clear();
                break;
            };
            let whole: Rat = Rat::from(crate::numbers::rat_floor(&s));
            shifts.insert(s - whole);
        }
        let residues: BTreeSet<Rat> = (0..r).map(|j| crate::numbers::rat(j, r)).collect();
        if shifts == residues {
            out.push(Restriction::family(
                &first.parameter,
                first.value.clone(),
                normal(&div(&period, &Basic::int(r))?)?,
                first.guard.clone(),
            ));
        } else {
            out.extend(group);
        }
    }
    out.iter().map(normalized).collect()
}

/// A family with its period of positive sign (`-n` runs over the integers as
/// `n` does) and its offset reduced modulo it (`_normalized`).
fn normalized(f: &Restriction) -> PolyResult<Restriction> {
    let Some(given) = &f.period else {
        return Ok(f.clone());
    };
    let period: Basic = if crate::core::printing::could_extract_minus_sign(given) {
        normal(&neg(given)?)?
    } else {
        given.clone()
    };
    let s: Basic = normal(&div(&f.value, &period)?)?;
    let value: Basic = match rational_value(&s) {
        Some(s) => {
            let whole: Rat = Rat::from(crate::numbers::rat_floor(&s));
            normal(&mul(&[Basic::from_rational(s - whole), period.clone()])?)?
        }
        None => f.value.clone(),
    };
    Ok(Restriction::family(&f.parameter, value, period, f.guard.clone()))
}

/// The points and the families of the solution set of an equation in `k`;
/// `None` for a set of another form (`_restrictions_of`).
fn restrictions_of(found: &Basic, k: &Basic) -> PolyResult<Option<Vec<Restriction>>> {
    match found.head() {
        Head::EmptySet => Ok(Some(Vec::new())),
        Head::FiniteSet => Ok(Some(found.args().iter().map(|v| Restriction::point(k, v)).collect())),
        Head::Union => {
            let mut out: Vec<Restriction> = Vec::new();
            for part in found.args() {
                let Some(more) = restrictions_of(part, k)? else {
                    return Ok(None);
                };
                out.extend(more);
            }
            let (mut points, families): (Vec<Restriction>, Vec<Restriction>) =
                out.into_iter().partition(|r| r.period.is_none());
            points.extend(merged(&families)?);
            Ok(Some(points))
        }
        Head::Integers => Ok(Some(vec![Restriction::family(k, Basic::zero(), Basic::one(), true_())])),
        Head::ImageSet => {
            let (variables, image, bases) = (&found.args()[0], &found.args()[1], &found.args()[2..]);
            if variables.args().len() != 1
                || bases.len() != 1
                || !matches!(bases[0].head(), Head::Integers)
                || !crate::core::expr::is_expr(image)
            {
                return Ok(None);
            }
            let n: &Basic = &variables.args()[0];
            let period: Basic = diff(image, n)?;
            if period.has(n) || period == Basic::zero() {
                return Ok(None);
            }
            let start: Basic = normal(&put(image, &one_rule(n, &Basic::zero()))?)?;
            Ok(Some(vec![normalized(&Restriction::family(
                k,
                start,
                normal(&period)?,
                true_(),
            ))?]))
        }
        Head::ConditionSet => {
            let (condition, base) = (&found.args()[1], &found.args()[2]);
            if is_eq(condition) && matches!(base.head(), Head::Complexes) {
                // every value of k where another parameter takes a value
                let (lhs, rhs) = (&condition.args()[0], &condition.args()[1]);
                if lhs.is_symbol() && lhs != k && !rhs.has(k) {
                    return Ok(Some(vec![Restriction::point(lhs, rhs)]));
                }
                return Ok(None);
            }
            Ok(restrictions_of(base, k)?.map(|inner| {
                inner
                    .into_iter()
                    .map(|r| Restriction {
                        guard: and_(&[r.guard.clone(), condition.clone()]),
                        ..r
                    })
                    .collect()
            }))
        }
        _ => Ok(None),
    }
}

/// The factors of the numerator of `e` (by the native `factor`, the
/// exponentials as generators), each once (`_factors`).
fn factors(e: &Basic, seconds: Timeout) -> PolyResult<Vec<Basic>> {
    let (numerator, _) = crate::simplify::radsimp::fraction(&normal(e)?)?;
    let whole: Basic = attempt(seconds, || {
        crate::polys::polytools::factor(&numerator, &[], false, true)
    })?
    .unwrap_or(numerator);
    let parts: Vec<Basic> = if whole.is_mul() {
        whole.args().to_vec()
    } else {
        vec![whole]
    };
    let mut out: Vec<Basic> = Vec::new();
    for f in parts {
        let positive_power: bool =
            f.is_pow() && is_integer(&f.args()[1]) && f.args()[1].as_rational().is_some_and(|n| *n > Rat::ZERO);
        let f: Basic = if positive_power { f.args()[0].clone() } else { f };
        if !out.contains(&f) {
            out.push(f);
        }
    }
    Ok(out)
}

/// The values of the parameters at which `e` vanishes, as points and families
/// of one parameter (the first one solved for, factor by factor); `None` when
/// they are not found (`_zeros`).
fn zeros(e: &Basic, parameters: &[Basic], seconds: Timeout) -> PolyResult<Option<Vec<Restriction>>> {
    let parts: Vec<Basic> = factors(e, seconds)?;
    for k in parameters {
        if !e.has(k) {
            continue;
        }
        let mut restrictions: Option<Vec<Restriction>> = Some(Vec::new());
        for f in &parts {
            let known: &mut Vec<Restriction> = match &mut restrictions {
                Some(known) if f.has(k) => known,
                _ => {
                    if parameters.iter().any(|q| q != k && f.has(q)) {
                        // (a factor in the other parameters only: its zeros are those of another parameter)
                        restrictions = None;
                    }
                    continue;
                }
            };
            let relation: Basic = equation(f, &Basic::zero());
            let found: Option<Basic> = attempt(seconds, || {
                crate::solvers::solveset::solveset(&relation, k, &Basic::atom(Head::Complexes))
            })?;
            let these: Option<Vec<Restriction>> = match &found {
                Some(found) => restrictions_of(found, k)?,
                None => None,
            };
            match these {
                Some(these) => known.extend(these),
                None => restrictions = None,
            }
        }
        let Some(restrictions) = restrictions else {
            continue;
        };
        let mut points: Vec<Restriction> = Vec::new();
        for r in restrictions.iter().filter(|r| r.period.is_none()) {
            if crate::core::assumptions::check_against(&r.value, &r.parameter) == Some(false) {
                continue;
            }
            let mut known: bool = false;
            for q in &points {
                if r.same(q)? {
                    known = true;
                    break;
                }
            }
            if !known {
                points.push(r.clone());
            }
        }
        let families: Vec<Restriction> = restrictions.into_iter().filter(|r| r.period.is_some()).collect();
        points.extend(merged(&families)?);
        return Ok(Some(points));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// parametric linear systems

/// Gauss-Jordan elimination of `A c = b` (the rows `[A | b]`) with the cases
/// of the parameters at which a pivot vanishes (`_Eliminator`).
struct Eliminator<'a> {
    unknowns: &'a [Basic],
    parameters: &'a [Basic],
    cases: bool,
    seconds: Timeout,
}

impl Eliminator<'_> {
    /// (`solve`)
    fn solve(&self, rows: Matrix) -> PolyResult<Vec<LinearCase>> {
        self.eliminate(rows, 0, 0, &[], &[], 0)
    }

    /// (`_parametric`)
    fn parametric(&self, e: &Basic) -> bool {
        self.parameters.iter().any(|p| e.has(p))
    }

    /// The cases at the zeros of `e` (a pivot, or the right-hand side of an
    /// equation `0 = e`): the system solved again there; `None` when the zeros
    /// are not found (`_split`).
    fn split(
        &self,
        e: &Basic,
        rows: &Matrix,
        row: usize,
        col: usize,
        pivots: &[usize],
        context: &[Restriction],
        depth: usize,
    ) -> PolyResult<Option<Vec<LinearCase>>> {
        if !self.cases || depth >= DEEPEST || !self.parametric(e) {
            return Ok(None);
        }
        let Some(found) = zeros(e, self.parameters, self.seconds)? else {
            return Ok(None);
        };
        let mut out: Vec<LinearCase> = Vec::new();
        for r in &found {
            let families: Vec<&Restriction> = context
                .iter()
                .filter(|c| c.parameter == r.parameter && c.period.is_some())
                .collect();
            if r.period.is_some() {
                if !families.is_empty() {
                    // (the family of the case itself, or another one inside it: not split further)
                    continue;
                }
            } else {
                let mut outside: bool = false;
                for c in &families {
                    if c.holds_at(r)? == Some(false) {
                        outside = true;
                        break;
                    }
                }
                if outside {
                    // a point outside the family of the case
                    continue;
                }
            }
            out.extend(self.restricted(r, rows, row, col, pivots, context, depth)?);
        }
        Ok(Some(out))
    }

    /// The cases of the system with the values of `r` substituted
    /// (`_restricted`).
    fn restricted(
        &self,
        r: &Restriction,
        rows: &Matrix,
        row: usize,
        col: usize,
        pivots: &[usize],
        context: &[Restriction],
        depth: usize,
    ) -> PolyResult<Vec<LinearCase>> {
        if r.period.is_some() {
            let entries: Vec<Basic> = rows.iter().flatten().cloned().collect();
            let factor: Int = r.split_factor(&entries)?;
            if factor > Int::ONE {
                let classes: Vec<Restriction> = r.classes(&factor)?;
                let mut per_class: Vec<Vec<LinearCase>> = Vec::new();
                for c in &classes {
                    per_class.push(self.restricted(c, rows, row, col, pivots, context, depth)?);
                }
                let mut same: bool = true;
                for found in &per_class[1..] {
                    if !same_cases(found, &per_class[0])? {
                        same = false;
                        break;
                    }
                }
                if !same {
                    return Ok(per_class.into_iter().flatten().collect());
                }
                // the same answer on every class: the family
                let conditions: Vec<Basic> = classes.iter().map(Restriction::condition).collect::<PolyResult<_>>()?;
                let whole: Basic = r.condition()?;
                return Ok(per_class
                    .remove(0)
                    .into_iter()
                    .map(|(v, cond)| (v, and_(&[whole.clone(), without(&cond, &conditions)])))
                    .collect());
            }
        }
        let mut substituted: Matrix = Vec::new();
        for line in rows {
            let mut new_line: Row = Vec::new();
            for e in line {
                let value: Basic = r.apply(e)?;
                if r.period.is_none() && undefined(&value) && !undefined(e) {
                    // the system is not defined there: no case
                    return Ok(Vec::new());
                }
                new_line.push(value);
            }
            substituted.push(new_line);
        }
        let mut inside: Vec<Restriction> = context.to_vec();
        inside.push(r.clone());
        let inner: Vec<LinearCase> = self.eliminate(substituted, row, col, pivots, &inside, depth + 1)?;
        let here: Basic = r.condition()?;
        Ok(inner
            .into_iter()
            .map(|(v, cond)| (v, and_(&[here.clone(), cond])))
            .collect())
    }

    /// (`_from`)
    fn eliminate(
        &self,
        mut rows: Matrix,
        row: usize,
        mut col: usize,
        pivots: &[usize],
        context: &[Restriction],
        depth: usize,
    ) -> PolyResult<Vec<LinearCase>> {
        let m: usize = self.unknowns.len();
        while col < m {
            let mut best: Option<((bool, i64), usize, Basic)> = None;
            for (i, line) in rows.iter_mut().enumerate().skip(row) {
                let entry: Basic = normal(&line[col])?;
                if is_zero(&entry)? {
                    line[col] = Basic::zero();
                    continue;
                }
                line[col] = entry.clone();
                let score: (bool, i64) = (self.parametric(&entry), size(&entry)?);
                if best.as_ref().map_or(true, |(known, _, _)| score < *known) {
                    best = Some((score, i, entry));
                }
            }
            let Some((_, i, p)) = best else {
                col += 1;
                continue;
            };
            rows.swap(row, i);
            let special: Option<Vec<LinearCase>> = if self.parametric(&p) {
                self.split(&p, &rows, row, col, pivots, context, depth)?
            } else {
                None
            };
            pivot_step(&mut rows, row, col, &p)?;
            let mut more: Vec<usize> = pivots.to_vec();
            more.push(col);
            let generic: Vec<LinearCase> = self.eliminate(rows, row + 1, col + 1, &more, context, depth)?;
            let mut found: Vec<LinearCase> = special.unwrap_or_default();
            found.extend(generic);
            return Ok(found);
        }
        // the equations 0 = b left
        for i in row..rows.len() {
            let b: Basic = normal(&rows[i][m])?;
            if is_zero(&b)? {
                continue;
            }
            let mut found: Vec<LinearCase> = self
                .split(&b, &rows, row, m, pivots, context, depth)?
                .unwrap_or_default();
            found.push((None, true_()));
            return Ok(found);
        }
        let free: Vec<usize> = (0..m).filter(|j| !pivots.contains(j)).collect();
        let mut assignment: Assignment = Vec::new();
        for (r_index, c) in pivots.iter().enumerate() {
            let mut value: Basic = rows[r_index][m].clone();
            for j in &free {
                value = sub(&value, &mul(&[rows[r_index][*j].clone(), self.unknowns[*j].clone()])?)?;
            }
            assignment.push((self.unknowns[*c].clone(), normal(&value)?));
        }
        Ok(vec![(Some(assignment), true_())])
    }
}

/// The row `row` divided by its pivot `p` in the column `col`, and the column
/// cleared in the other rows (`_pivot_step`).
fn pivot_step(rows: &mut Matrix, row: usize, col: usize, p: &Basic) -> PolyResult<()> {
    let mut lead: Row = rows[row]
        .iter()
        .map(|e| normal(&div(e, p)?))
        .collect::<PolyResult<_>>()?;
    lead[col] = Basic::one();
    for (i, line) in rows.iter_mut().enumerate() {
        if i == row {
            continue;
        }
        let factor: Basic = line[col].clone();
        if factor == Basic::zero() {
            continue;
        }
        let mut cleared: Row = Vec::new();
        for (e, l) in line.iter().zip(&lead) {
            cleared.push(normal(&sub(e, &mul(&[factor.clone(), l.clone()])?)?)?);
        }
        cleared[col] = Basic::zero();
        *line = cleared;
    }
    rows[row] = lead;
    Ok(())
}

/// (`_same_cases`)
fn same_cases(a: &[LinearCase], b: &[LinearCase]) -> PolyResult<bool> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for ((va, _), (vb, _)) in a.iter().zip(b) {
        match (va, vb) {
            (None, None) => {}
            (Some(va), Some(vb)) => {
                if va.len() != vb.len() {
                    return Ok(false);
                }
                for (s, value) in va {
                    let Some((_, other)) = vb.iter().find(|(t, _)| t == s) else {
                        return Ok(false);
                    };
                    if !is_zero(&sub(value, other)?)? {
                        return Ok(false);
                    }
                }
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// `condition` with the conjuncts `parts` dropped (`_without`).
fn without(condition: &Basic, parts: &[Basic]) -> Basic {
    if matches!(condition.head(), Head::And) {
        let kept: Vec<Basic> = condition
            .args()
            .iter()
            .filter(|a| !parts.contains(a))
            .cloned()
            .collect();
        return and_(&kept);
    }
    if parts.contains(condition) {
        return true_();
    }
    condition.clone()
}

// ---------------------------------------------------------------------------
// the conditions as equations in the constants

/// `[u_0, u_1, ..., u_m]` with `u = u_0 + C1*u_1 + ... + Cm*u_m`; `None` when
/// `u` is not affine in the constants (`_affine_parts`).
fn affine_parts(u: &Basic, constants: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let mut parts: Vec<Basic> = Vec::new();
    for c in constants {
        let coefficient: Basic = diff(u, c)?;
        if constants.iter().any(|d| coefficient.has(d)) {
            return Ok(None);
        }
        parts.push(coefficient);
    }
    let rule: Rule = constants.iter().map(|c| (c.clone(), Basic::zero())).collect();
    parts.insert(0, put(u, &rule)?);
    Ok(Some(parts))
}

/// The equations in the constants of one condition, for the solution
/// `parts[0] + C1*parts[1] + ...`: the values at the point, or the conditions
/// of the limit there ([`limit_rows`]) (`_condition_rows`).
fn condition_rows(parts: &[Basic], condition: &Condition, x: &Basic) -> PolyResult<Option<Vec<Row>>> {
    let derivatives: Vec<Basic> = parts
        .iter()
        .map(|p| derivative(p, x, condition.order))
        .collect::<PolyResult<_>>()?;
    let mut values: Vec<Basic> = Vec::new();
    for g in &derivatives {
        match at_point(g, x, &condition.point)? {
            Some(v) => values.push(v),
            None => return limit_rows(&derivatives, condition, x),
        }
    }
    let mut row: Row = values[1..].to_vec();
    row.push(sub(&condition.value, &values[0])?);
    Ok(Some(vec![row]))
}

/// The kinds of the limits (the strings of `_classify`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Unknown,
    Unbounded,
    Oscillating,
    Infinite,
    Finite,
}

/// (`_classify`)
fn classify(value: Option<&Basic>) -> Kind {
    let Some(value) = value else {
        return Kind::Unknown;
    };
    if matches!(value.head(), Head::AccumBounds) {
        return if has_infinity(value) {
            Kind::Unbounded
        } else {
            Kind::Oscillating
        };
    }
    if at_infinity(value) {
        return Kind::Infinite;
    }
    if has_head(value, |h| matches!(h, Head::NaN | Head::Limit | Head::AccumBounds)) {
        return Kind::Unknown;
    }
    Kind::Finite
}

/// The equations in the constants under which `functions[0] + C1*functions[1]
/// + ...` tends to `condition.value` at the point: the divergent parts reduced
/// by one another until they have pairwise different orders of growth, their
/// coefficients zero, and the limit of the rest the value. `None` when a limit
/// is not found (`_limit_rows`).
fn limit_rows(functions: &[Basic], condition: &Condition, x: &Basic) -> PolyResult<Option<Vec<Row>>> {
    let m: usize = functions.len() - 1;
    let (point, side) = (&condition.point, condition.side);
    // each part, its coefficient in the solution as a row [a_1, ..., a_m, a_0] of a_0 + sum a_i C_i
    let mut work: Vec<Basic> = functions.to_vec();
    let mut coefficients: Vec<Row> = Vec::new();
    for j in 0..=m {
        let mut row: Row = vec![Basic::zero(); m + 1];
        row[if j == 0 { m } else { j - 1 }] = Basic::one();
        coefficients.push(row);
    }
    let mut limits: Vec<Option<Basic>> = work
        .iter()
        .map(|w| limit_at(w, x, point, side))
        .collect::<PolyResult<_>>()?;
    let mut kinds: Vec<Kind> = limits.iter().map(|v| classify(v.as_ref())).collect();
    let mut steps: usize = 0;
    loop {
        if kinds.iter().any(|k| matches!(k, Kind::Unknown | Kind::Unbounded)) {
            return Ok(None);
        }
        let divergent: Vec<usize> = (0..=m).filter(|j| kinds[*j] == Kind::Infinite).collect();
        let mut reduced: bool = false;
        'pairs: for &a in &divergent {
            for &b in &divergent {
                if a == b {
                    continue;
                }
                let ratio: Option<Basic> = limit_at(&normal(&div(&work[a], &work[b])?)?, x, point, side)?;
                let kind: Kind = classify(ratio.as_ref());
                let Some(ratio) = ratio else {
                    return Ok(None);
                };
                if matches!(kind, Kind::Unknown | Kind::Oscillating | Kind::Unbounded) {
                    return Ok(None);
                }
                if kind == Kind::Infinite || ratio == Basic::zero() {
                    continue;
                }
                // the same order of growth: u_a - r*u_b, and the coefficient of u_b takes r times that of u_a
                work[a] = normal(&sub(&work[a], &mul(&[ratio.clone(), work[b].clone()])?)?)?;
                let mut taken: Row = Vec::new();
                for (cb, ca) in coefficients[b].iter().zip(&coefficients[a]) {
                    taken.push(normal(&add(&[cb.clone(), mul(&[ratio.clone(), ca.clone()])?])?)?);
                }
                coefficients[b] = taken;
                limits[a] = limit_at(&work[a], x, point, side)?;
                kinds[a] = classify(limits[a].as_ref());
                reduced = true;
                break 'pairs;
            }
        }
        if !reduced {
            break;
        }
        steps += 1;
        if steps > MOST_REDUCTIONS {
            return Ok(None);
        }
    }
    let oscillating: Vec<Basic> = (0..=m)
        .filter(|j| kinds[*j] == Kind::Oscillating)
        .map(|j| work[j].clone())
        .collect();
    if oscillating.len() > 1 && !periodic_and_independent(&oscillating, x, point)? {
        return Ok(None);
    }
    let mut rows: Vec<Row> = Vec::new();
    for j in 0..=m {
        if matches!(kinds[j], Kind::Infinite | Kind::Oscillating) {
            let mut row: Row = coefficients[j][..m].to_vec();
            row.push(neg(&coefficients[j][m])?);
            rows.push(row);
        }
    }
    let mut total: Row = vec![Basic::zero(); m + 1];
    for j in 0..=m {
        let Some(v) = limits[j].as_ref().filter(|_| kinds[j] == Kind::Finite) else {
            continue;
        };
        for (t, c) in total.iter_mut().zip(&coefficients[j]) {
            *t = normal(&add(&[t.clone(), mul(&[v.clone(), c.clone()])?])?)?;
        }
    }
    let rest: Basic = normal(&sub(&condition.value, &total[m])?)?;
    total[m] = rest;
    rows.push(total);
    Ok(Some(rows))
}

/// Whether `functions` have a common period and are linearly independent
/// together with `1` (at a point at infinity): then a combination of them is
/// periodic, and has a limit only when it is constant, which only the
/// combination `0` is (`_periodic_and_independent`).
fn periodic_and_independent(functions: &[Basic], x: &Basic, point: &Basic) -> PolyResult<bool> {
    if !has_infinity(point) {
        return Ok(false);
    }
    let mut rng: PyRandom = PyRandom::from_int(&Int::from(7));
    let mut weighted: Basic = Basic::zero();
    for w in functions {
        let p: i64 = rng.randint(2, 50);
        let q: i64 = rng.randint(51, 97);
        weighted = add(&[weighted, mul(&[rational(p, q)?, w.clone()])?])?;
    }
    let period: Option<Basic> = attempt(Some(ZERO_SECONDS), || {
        crate::calculus::util::periodicity(&weighted, x, true)
    })?
    .flatten();
    let Some(period) = period.filter(|p| *p != Basic::zero() && p.free_symbols().is_empty()) else {
        return Ok(false);
    };
    let shifted: Rule = one_rule(x, &add(&[x.clone(), period])?);
    for w in functions {
        if !is_zero(&sub(&put(w, &shifted)?, w)?)? {
            return Ok(false);
        }
    }
    let mut samples: Vec<Basic> = Vec::new();
    for _ in 0..=functions.len() {
        samples.push(rational(rng.randint(1, 400), 97)?);
    }
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for t in &samples {
        let there: Rule = one_rule(x, t);
        let mut row: Vec<Basic> = vec![Basic::one()];
        for w in functions {
            row.push(put(w, &there)?);
        }
        rows.push(row);
    }
    let value: Option<(f64, f64)> = attempt(Some(ZERO_SECONDS), || {
        Ok(crate::numeric::reliable_complex(&determinant(&rows)?, DIGITS, &[]))
    })?
    .flatten();
    Ok(value.is_some_and(|v| v.0.hypot(v.1) > 1e-10))
}

// ---------------------------------------------------------------------------
// the solutions

/// The cases of the parameters of a solution (a `Piecewise` whose conditions
/// are free of the variable and of the constants), or the solution alone
/// (`_parameter_branches`).
fn parameter_branches(u: &Basic, x: &Basic, constants: &[Basic]) -> Vec<(Basic, Basic)> {
    if is_piecewise(u)
        && u.args()
            .iter()
            .all(|p| !p.args()[1].has(x) && !constants.iter().any(|k| p.args()[1].has(k)))
    {
        return u
            .args()
            .iter()
            .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
            .collect();
    }
    vec![(u.clone(), true_())]
}

/// Values of the symbols for a numerical check: rationals in the ranges of
/// their assumptions (`_sample`).
fn sample(symbols: &[Basic], seed: i64) -> PolyResult<Rule> {
    let mut rng: PyRandom = PyRandom::from_int(&Int::from(seed));
    let mut values: Rule = HashMap::new();
    for s in symbols {
        let p: i64 = rng.randint(5, 40);
        let q: i64 = rng.randint(3, 11);
        let mut v: Basic = rational(p, q)?;
        if crate::core::expr::is_true(s, Predicate::integer) {
            v = Basic::int(rng.randint(2, 6));
        }
        if crate::core::expr::is_true(s, Predicate::negative) {
            v = neg(&v)?;
        }
        values.insert(s.clone(), v);
    }
    Ok(values)
}

/// `u^(n)` at the point of the condition (its limit there) less the value;
/// `None` when it is not found (`_condition_residual`).
fn condition_residual(u: &Basic, condition: &Condition, x: &Basic) -> PolyResult<Option<Basic>> {
    let g: Basic = derivative(u, x, condition.order)?;
    let at: Basic = match at_point(&g, x, &condition.point)? {
        Some(at) => at,
        None => match limit_at(&g, x, &condition.point, condition.side)? {
            Some(at) if classify(Some(&at)) == Kind::Finite => at,
            _ => return Ok(None),
        },
    };
    Ok(Some(sub(&at, &condition.value)?))
}

/// Whether the solution `u` satisfies the condition at the values of the
/// parameters and constants `values`: exactly, or at [`DIGITS`] digits.
/// `None` when it is not decided (`_holds`).
fn holds(u: &Basic, condition: &Condition, x: &Basic, values: &Rule) -> PolyResult<Option<bool>> {
    let ux: Basic = put(u, values)?;
    let c: Condition = condition.replaced(values)?;
    if undefined(&ux) {
        return Ok(None);
    }
    let Some(residual) = condition_residual(&ux, &c, x)? else {
        return Ok(None);
    };
    if is_zero(&residual)? {
        return Ok(Some(true));
    }
    if !residual.free_symbols().is_empty() {
        return Ok(None);
    }
    let z: Option<(f64, f64)> = attempt(Some(10.0), || {
        Ok(crate::numeric::reliable_complex(&residual, DIGITS, &[]))
    })?
    .flatten();
    Ok(z.map(|z| z.0.hypot(z.1) < TOLERANCE))
}

/// The conjuncts of a condition.
fn conjuncts(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    }
}

/// Values of the parameters inside a case: the points of its equations, a
/// member of a family; random values for the others (`None` when the
/// condition is not of these forms) (`_point_of_case`).
fn point_of_case(condition: &Basic) -> PolyResult<Option<Rule>> {
    let value_of = |e: &Basic| -> Option<(Basic, Basic)> {
        if is_eq(e) && e.args()[0].is_symbol() {
            Some((e.args()[0].clone(), e.args()[1].clone()))
        } else {
            None
        }
    };
    let mut values: Rule = HashMap::new();
    for part in conjuncts(condition) {
        if is_true(&part) {
            continue;
        }
        if let Some((s, v)) = value_of(&part) {
            values.insert(s, v);
            continue;
        }
        match part.head() {
            Head::Or => {
                let Some((s, v)) = value_of(&part.args()[0]) else {
                    return Ok(None);
                };
                values.insert(s, v);
            }
            Head::Contains => {
                let member: &Basic = &part.args()[0];
                if !crate::core::expr::is_expr(member) {
                    return Ok(None);
                }
                let member: Basic = put(member, &values)?;
                let mut unknown: Vec<Basic> = by_name(member.free_symbols());
                let Some(k) = unknown.pop() else {
                    return Ok(None);
                };
                // random values of all the parameters but one, and the member 3 (or -3) of the integers solved
                // for it
                values.extend(sample(&unknown, 11)?);
                let member: Basic = put(&member, &values)?;
                let mut chosen: Option<Basic> = None;
                for n in [3i64, -3] {
                    let shifted: Basic = sub(&member, &Basic::int(n))?;
                    let found: Option<Vec<Basic>> = attempt(Some(5.0), || {
                        crate::solvers::solvers::solve_equation_cases(&shifted, &k, false)
                    })?
                    .flatten();
                    if let Some([only]) = found.as_deref() {
                        chosen = Some(only.clone());
                        break;
                    }
                }
                let Some(chosen) = chosen else {
                    return Ok(None);
                };
                values.insert(k, chosen);
            }
            // (a guard Ne(L, 0): random values satisfy it)
            Head::Relational(RelOp::Ne) => {}
            _ => return Ok(None),
        }
    }
    Ok(Some(values))
}

/// Whether every case of `result` satisfies the conditions at a value of the
/// parameters inside it; `false` only when one is shown not to
/// (`_check_cases`).
fn check_cases(
    result: &Basic,
    conditions: &[Condition],
    x: &Basic,
    parameters: &[Basic],
    constants: &[Basic],
) -> PolyResult<bool> {
    for (seed, (value, condition)) in parameter_branches(result, x, constants).iter().enumerate() {
        if is_nan(value) {
            continue;
        }
        let Some(point) = point_of_case(condition)? else {
            continue;
        };
        let others: Vec<Basic> = parameters
            .iter()
            .chain(constants)
            .filter(|s| !point.contains_key(*s))
            .cloned()
            .collect();
        let mut values: Rule = sample(&others, 17 + seed as i64)?;
        values.extend(point);
        for c in conditions {
            if holds(value, c, x, &values)? == Some(false) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The members of the family `u` (not affine in its constants) which satisfy
/// the conditions, by the native `solve_system`; `None` when the equations are
/// not solved (`_nonlinear_solutions`).
fn nonlinear_solutions(
    u: &Basic,
    constants: &[Basic],
    conditions: &[Condition],
    x: &Basic,
    seconds: Timeout,
) -> PolyResult<Option<Vec<Basic>>> {
    let mut equations: Vec<Basic> = Vec::new();
    for c in conditions {
        let g: Basic = derivative(u, x, c.order)?;
        let Some(at) = at_point(&g, x, &c.point)? else {
            return Ok(None);
        };
        equations.push(sub(&at, &c.value)?);
    }
    if constants.is_empty() {
        return Ok(Some(if all_zero(&equations)? {
            vec![u.clone()]
        } else {
            Vec::new()
        }));
    }
    let Some(found) = solved_constants(&equations, constants, seconds)? else {
        return Ok(None);
    };
    let mut out: Vec<Basic> = Vec::new();
    for solution in found {
        if solution.iter().any(|(_, v)| undefined(v) || has_piecewise(v)) {
            continue;
        }
        let value: Basic = reciprocals_tidied(&put(u, &mapping(&solution))?)?;
        if undefined(&value) {
            continue;
        }
        // (each solution checked: a branch -sqrt(...) takes no positive value, and solve_system may give it one; with
        // data in symbols, the branch satisfies the conditions for some values of the data only: the bug, y' = x/y
        // with y(0) = c gave sqrt(c**2 + x**2), checked at a positive value of c, for every c)
        let mut parameters: BTreeSet<Basic> = value.free_symbols();
        parameters.remove(x);
        for c in conditions {
            parameters.extend(c.free_symbols());
        }
        let Some(condition) = where_conditions_hold(&value, conditions, x, &by_name(parameters))? else {
            return Ok(None);
        };
        if is_false(&condition) {
            continue;
        }
        let member: Basic = if is_true(&condition) {
            value
        } else {
            crate::functions::elementary::piecewise::piecewise_node(vec![
                crate::functions::elementary::piecewise::expr_cond_pair(&value, &condition),
                crate::functions::elementary::piecewise::expr_cond_pair(&Basic::nan(), &true_()),
            ])
        };
        if !out.contains(&member) {
            out.push(member);
        }
    }
    Ok(Some(out))
}

/// The condition on the parameters (the data of the conditions) under which
/// the member `value` of a family satisfies the conditions: `true` when every
/// residual vanishes identically (or cannot be computed: the member is kept, as
/// it was), `false` when one is a nonzero number or vanishes at none of a set
/// of sample values, the condition of [`vanishing_condition`] for a residual
/// with a radical of the data; `None` when the residual vanishes at some sample
/// values and not at others and its condition is not found
/// (`_where_conditions_hold`).
fn where_conditions_hold(
    value: &Basic,
    conditions: &[Condition],
    x: &Basic,
    parameters: &[Basic],
) -> PolyResult<Option<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for c in conditions {
        let Some(residual) = condition_residual(value, c, x)? else {
            continue;
        };
        if is_zero(&residual)? {
            continue;
        }
        if residual.free_symbols().is_empty() {
            if holds(value, c, x, &HashMap::new())? == Some(false) {
                return Ok(Some(false_()));
            }
            continue;
        }
        if let Some(found) = vanishing_condition(&residual)? {
            parts.push(found);
            continue;
        }
        let mut verdicts: Vec<Option<bool>> = Vec::new();
        for values in signed_samples(parameters)? {
            verdicts.push(holds(value, c, x, &values)?);
        }
        if verdicts.iter().all(|v| *v == Some(false)) {
            return Ok(Some(false_()));
        }
        if verdicts.contains(&Some(false)) {
            return Ok(None);
        }
    }
    Ok(Some(and_(&parts)))
}

/// Values of the symbols for a numerical check: those of [`sample`], and the
/// same with the sign of each changed which its assumptions allow
/// (`_signed_samples`).
fn signed_samples(symbols: &[Basic]) -> PolyResult<Vec<Rule>> {
    let mut out: Vec<Rule> = Vec::new();
    for seed in [5, 6, 7] {
        let values: Rule = sample(symbols, seed)?;
        let mut flipped: Rule = HashMap::new();
        for (s, v) in &values {
            let fixed: bool = crate::core::expr::is_true(s, Predicate::positive)
                || crate::core::expr::is_true(s, Predicate::nonnegative);
            flipped.insert(s.clone(), if fixed { v.clone() } else { neg(v)? });
        }
        out.push(values);
        out.push(flipped);
    }
    Ok(out)
}

/// The condition on the parameters under which `residual` vanishes, for a
/// residual whose parameters are under one radical `A**(1/q)` (in its powers
/// `A**(p/q)`): `residual` is a function `R(s)` of `s = A**(1/q)`, the
/// solutions `W` of `R(W) = 0` with `W**q = A` are the values the branch must
/// take, and `A**(1/q) = W` holds where `W` is the principal root of `W**q`
/// ([`principal_root_condition`]); `None` when the residual is not of this
/// form. `sqrt(c**2) - c` vanishes for `re(c) > 0` (and on the imaginary axis
/// for `im(c) >= 0`) (`_vanishing_condition`).
fn vanishing_condition(residual: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::relational::{ge, le};
    use crate::solvers::solvers::solve_equation_cases;
    let seconds: Timeout = Some(ZERO_SECONDS * 5.0);
    let mut radicals: Vec<(Basic, Rat)> = Vec::new();
    let mut absolute: Vec<Basic> = Vec::new();
    for n in residual.preorder() {
        if n.is_pow() && !n.args()[0].free_symbols().is_empty() {
            if let Some(exponent) = fractional(&n.args()[1]) {
                radicals.push((n, exponent));
            }
        } else if n.is_function(Function::Abs) && !n.free_symbols().is_empty() {
            absolute.push(n);
        }
    }
    if !absolute.is_empty() && radicals.is_empty() {
        // (a real datum: sqrt(c**2) is Abs(c), and Abs(c) - c vanishes for c >= 0)
        let inner: Basic = as_expr(absolute[0].args()[0].clone())?;
        if absolute.iter().any(|n| n.args()[0] != inner) {
            return Ok(None);
        }
        let t: Basic = dummy("t");
        let in_t: Basic = put(residual, &absolute.iter().map(|n| (n.clone(), t.clone())).collect())?;
        if has_head(&in_t, |h| matches!(h, Head::Function(Function::Abs))) {
            return Ok(None);
        }
        let Some(found) = attempt(seconds, || solve_equation_cases(&in_t, &t, false))?.flatten() else {
            return Ok(None);
        };
        let zero: Basic = Basic::zero();
        let mut options: Vec<Basic> = Vec::new();
        for w in &found {
            if is_zero(&sub(w, &inner)?)? {
                options.push(ge(&inner, &zero)?);
            } else if is_zero(&add(&[w.clone(), inner.clone()])?)? {
                options.push(le(&inner, &zero)?);
            }
        }
        return Ok(if options.is_empty() { None } else { Some(or_(&options)) });
    }
    let Some((first, exponent)) = radicals.first() else {
        return Ok(None);
    };
    let base: Basic = first.args()[0].clone();
    let q: Int = crate::numbers::denom(exponent);
    if radicals
        .iter()
        .any(|(n, e)| n.args()[0] != base || crate::numbers::denom(e) != q)
    {
        return Ok(None);
    }
    let s: Basic = dummy("s");
    let mut rule: Rule = HashMap::new();
    for (n, e) in &radicals {
        rule.insert(n.clone(), pow(&s, &Basic::integer(crate::numbers::numer(e)))?);
    }
    let in_s: Basic = put(residual, &rule)?;
    if in_s
        .preorder()
        .iter()
        .any(|n| n.is_pow() && n.args()[0] == base && !is_integer(&n.args()[1]))
    {
        return Ok(None);
    }
    let Some(candidates) = attempt(seconds, || solve_equation_cases(&in_s, &s, false))?.flatten() else {
        return Ok(None);
    };
    let index: Basic = Basic::integer(q.clone());
    let mut options: Vec<Basic> = Vec::new();
    for w in &candidates {
        if !w.has(&s) && !undefined(w) && is_zero(&normal(&sub(&pow(w, &index)?, &base)?)?)? {
            options.push(principal_root_condition(w, &index)?);
        }
    }
    Ok(if options.is_empty() { None } else { Some(or_(&options)) })
}

/// The value of an exponent which is a rational number and not an integer.
fn fractional(exponent: &Basic) -> Option<Rat> {
    rational_value(exponent).filter(|v| !crate::numbers::rat_is_integer(v))
}

/// The condition under which `w` is the principal `q`-th root of `w**q`:
/// `-pi/q < arg(w) <= pi/q` or `w = 0`; for `q = 2`, `re(w) > 0`, or `re(w) =
/// 0` and `im(w) >= 0` (with `w = N/D` written `N*conjugate(D)`, which has the
/// argument of `w`). For real parameters (symbols declared real) this is `w >=
/// 0` (`_principal_root_condition`).
fn principal_root_condition(w: &Basic, q: &Basic) -> R {
    use crate::core::relational::{eq, ge, gt, le, lt};
    use crate::functions::elementary::complexes::{conjugate, im, re};
    let (numerator, denominator) = crate::simplify::radsimp::fraction(&normal(w)?)?;
    let z: Basic = if denominator != Basic::one() {
        normal(&mul(&[numerator, conjugate(&denominator)?])?)?
    } else {
        numerator
    };
    let zero: Basic = Basic::zero();
    if *q == Basic::int(2) {
        let (real, imaginary) = (re(&z)?, im(&z)?);
        return Ok(or_(&[
            gt(&real, &zero)?,
            and_(&[eq(&real, &zero)?, ge(&imaginary, &zero)?]),
        ]));
    }
    let angle: Basic = crate::functions::elementary::argument::arg(&z)?;
    let sector: Basic = div(&Basic::pi(), q)?;
    Ok(or_(&[
        eq(&z, &zero)?,
        and_(&[lt(&neg(&sector)?, &angle)?, le(&angle, &sector)?]),
    ]))
}

fn all_zero(equations: &[Basic]) -> PolyResult<bool> {
    for e in equations {
        if !is_zero(e)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The solutions of the equations for the unknowns: by the native
/// `solve_system`, else one equation solved for one unknown by
/// `solve_equation` (its candidates, the radicals of the solutions of a
/// nonlinear equation) and the value substituted in the others; `None` when
/// they are not solved (`_solved_constants`).
fn solved_constants(equations: &[Basic], unknowns: &[Basic], seconds: Timeout) -> PolyResult<Option<Vec<Assignment>>> {
    let found: Option<Vec<Assignment>> = solved_constants_as_given(equations, unknowns, seconds)?;
    if found.as_ref().is_some_and(|f| !f.is_empty()) {
        return Ok(found);
    }
    // (the bug: y' = y**2 - 1 with y(0) = 0, whose family is 1/tanh(C1 - x), had no solution: the solvers return []
    // for 1/tanh(C1) = 0, which cosh(C1)/sinh(C1) = 0 solves at C1 = I*pi/2)
    let rewritten: Vec<Basic> = equations.iter().map(in_sines_and_cosines).collect::<PolyResult<_>>()?;
    if rewritten == equations {
        return Ok(found);
    }
    let again: Option<Vec<Assignment>> = solved_constants_as_given(&rewritten, unknowns, seconds)?;
    let solved: bool = again.as_ref().is_some_and(|a| !a.is_empty());
    Ok(if solved || found.is_none() { again } else { found })
}

/// (`_solved_constants_as_given`)
fn solved_constants_as_given(
    equations: &[Basic],
    unknowns: &[Basic],
    seconds: Timeout,
) -> PolyResult<Option<Vec<Assignment>>> {
    use crate::solvers::solvers::{solve_equation_cases, solve_system};
    let found: Option<Vec<Assignment>> = attempt(seconds, || solve_system(equations, unknowns))?.flatten();
    if found.is_some() {
        return Ok(found);
    }
    let (left, known): (Vec<&Basic>, Vec<&Basic>) = equations.iter().partition(|e| unknowns.iter().any(|u| e.has(u)));
    for e in known {
        if !is_zero(e)? {
            return Ok(Some(Vec::new()));
        }
    }
    if left.is_empty() {
        return Ok(Some(vec![Vec::new()]));
    }
    // (a route whose other equations are not solved is incomplete, not a proof that there is no solution: y'' + y'**2 =
    // 0 with y(0) = 0, y(1) = log(2) gave [], C1 = -exp(-C2) leaving an equation in C2 unsolved, where C2 = -log(-C1)
    // leaves log(1 - C1) - log(-C1) = log(2), C1 = -1; the first complete route, else the first members)
    let mut partial: Option<Vec<Assignment>> = None;
    for e in &left {
        for u in unknowns {
            if !e.has(u) {
                continue;
            }
            let Some(mut values) = attempt(seconds, || solve_equation_cases(e, u, false))?.flatten() else {
                continue;
            };
            if values.is_empty() {
                // (the generic solution of -sqrt(2*C1) = c is none, the root taking the values of a half-plane: the
                // candidates of the cases, whose members are checked against the conditions with the condition on
                // the data where they hold, by where_conditions_hold)
                if let Some(cased) = attempt(seconds, || solve_equation_cases(e, u, true))?.flatten() {
                    values = case_candidates(&cased);
                }
            }
            let mut complete: bool = true;
            let mut out: Vec<Assignment> = Vec::new();
            let others: Vec<Basic> = unknowns.iter().filter(|w| *w != u).cloned().collect();
            for v in &values {
                if undefined(v) {
                    continue;
                }
                let there: Rule = one_rule(u, v);
                let mut rest: Vec<Basic> = Vec::new();
                for g in &left {
                    if !g.ptr_eq(e) {
                        rest.push(normal(&put(g, &there)?)?);
                    }
                }
                let inner: Option<Vec<Assignment>> = if rest.is_empty() {
                    Some(vec![Vec::new()])
                } else {
                    solved_constants(&rest, &others, seconds)?
                };
                let Some(inner) = inner else {
                    complete = false;
                    continue;
                };
                for solution in inner {
                    let value: Basic = put(v, &mapping(&solution))?;
                    let mut assignment: Assignment = solution;
                    assignment.push((u.clone(), value));
                    out.push(assignment);
                }
            }
            if complete {
                return Ok(Some(out));
            }
            if !out.is_empty() && partial.is_none() {
                partial = Some(out);
            }
        }
    }
    Ok(partial)
}

/// The values of the cases of the solutions of an equation (the expressions of
/// the branches of their `Piecewise`, not `nan`) (`_case_candidates`).
fn case_candidates(values: &[Basic]) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    for v in values {
        let branches: Vec<Basic> = if is_piecewise(v) {
            v.args().iter().map(|p| p.args()[0].clone()).collect()
        } else {
            vec![v.clone()]
        };
        for b in branches {
            if crate::core::expr::is_expr(&b) && !has_head(&b, |h| matches!(h, Head::NaN)) && !out.contains(&b) {
                out.push(b);
            }
        }
    }
    out
}

/// `e` with `tan`, `cot`, `tanh` and `coth` written as quotients of sines and
/// cosines, in lowest terms: the zeros of `1/tan(u)` are the poles of `tan`,
/// which the solvers do not see, and those of `cos(u)/sin(u)` they find
/// (`_in_sines_and_cosines`).
fn in_sines_and_cosines(e: &Basic) -> R {
    use crate::functions::elementary::hyperbolic::{cosh, sinh};
    use crate::functions::elementary::trigonometric::{cos, sin};
    let mut rule: Rule = HashMap::new();
    for node in e.preorder() {
        let Head::Function(f) = node.head() else {
            continue;
        };
        let value: Basic = match f {
            Function::Tan => div(&sin(&node.args()[0])?, &cos(&node.args()[0])?)?,
            Function::Cot => div(&cos(&node.args()[0])?, &sin(&node.args()[0])?)?,
            Function::Tanh => div(&sinh(&node.args()[0])?, &cosh(&node.args()[0])?)?,
            Function::Coth => div(&cosh(&node.args()[0])?, &sinh(&node.args()[0])?)?,
            _ => continue,
        };
        rule.insert(node.clone(), value);
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    normal(&put(e, &rule)?)
}

/// `e` with the negative powers of `tan`, `cot`, `tanh` and `coth` written as
/// positive powers of their reciprocals (`1/cot(x)` is `tan(x)`)
/// (`_reciprocals_tidied`).
fn reciprocals_tidied(e: &Basic) -> R {
    use crate::functions::elementary::hyperbolic::{coth, tanh};
    use crate::functions::elementary::trigonometric::{cot, tan};
    let mut rule: Rule = HashMap::new();
    for node in e.preorder() {
        if !node.is_pow() || !is_integer(&node.args()[1]) {
            continue;
        }
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if !exponent.as_rational().is_some_and(|n| *n < Rat::ZERO) {
            continue;
        }
        let Head::Function(f) = base.head() else {
            continue;
        };
        let inverse: Basic = match f {
            Function::Tan => cot(&base.args()[0])?,
            Function::Cot => tan(&base.args()[0])?,
            Function::Tanh => coth(&base.args()[0])?,
            Function::Coth => tanh(&base.args()[0])?,
            _ => continue,
        };
        let value: Basic = pow(&inverse, &neg(exponent)?)?;
        rule.insert(node.clone(), value);
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    put(e, &rule)
}

/// The relations `F = 0` of the implicit solution `relation = 0` whose
/// constants satisfy the conditions: the relation and its derivatives at each
/// point, the values given substituted, the others unknowns; `None` when this
/// is not solved (`_implicit_solutions`).
fn implicit_solutions(
    relation: &Basic,
    y: &Basic,
    constants: &[Basic],
    conditions: &[Condition],
    seconds: Timeout,
) -> PolyResult<Option<Vec<Basic>>> {
    let x: Basic = variable(y)?;
    if constants.is_empty() {
        return Ok(None);
    }
    let highest: usize = conditions.iter().map(|c| c.order).max().unwrap_or(0);
    let mut derivatives: Vec<Basic> = vec![relation.clone()];
    for k in 0..highest {
        derivatives.push(diff(&derivatives[k], &x)?);
    }
    let mut equations: Vec<Basic> = Vec::new();
    let mut unknowns: Vec<Basic> = constants.to_vec();
    let mut points: Vec<Basic> = Vec::new();
    for c in conditions {
        if at_infinity(&c.point) {
            return Ok(None);
        }
        if !points.contains(&c.point) {
            points.push(c.point.clone());
        }
    }
    for (index, point) in points.iter().enumerate() {
        let given: HashMap<usize, Basic> = conditions
            .iter()
            .filter(|c| c.point == *point)
            .map(|c| (c.order, c.value.clone()))
            .collect();
        let top: usize = given.keys().copied().max().unwrap_or(0);
        let mut values: Vec<Basic> = Vec::new();
        for j in 0..=top {
            match given.get(&j) {
                Some(v) => values.push(v.clone()),
                None => {
                    let v: Basic = dummy(&format!("Y{}_{}", index, j));
                    unknowns.push(v.clone());
                    values.push(v);
                }
            }
        }
        let mut rule: Rule = HashMap::new();
        for (order, value) in values.iter().enumerate().skip(1) {
            rule.insert(derivative(y, &x, order)?, value.clone());
        }
        let at_value: Rule = one_rule(y, &values[0]);
        for d in &derivatives[..=top] {
            let e: Basic = put(&put(d, &rule)?, &at_value)?;
            // (sympy/sympy#32046 DD18: the relation of y' = y**2 - y - 1 at y(0) = GoldenRatio has
            // log(GoldenRatio - 1/2 - sqrt(5)/2), a logarithm of 0 which was not seen, and the relation with
            // its constant fixed by it was returned)
            match at_point(&e, &x, point)? {
                Some(at) if !has_function(&at, y) && !hidden_singularity(&at) => equations.push(at),
                _ => return Ok(None),
            }
        }
    }
    let Some(found) = solved_constants(&equations, &unknowns, seconds)? else {
        return Ok(None);
    };
    let mut out: Vec<Basic> = Vec::new();
    for solution in found {
        if solution.iter().any(|(_, v)| undefined(v) || has_piecewise(v)) {
            continue;
        }
        let rule: Rule = solution.into_iter().filter(|(c, _)| constants.contains(c)).collect();
        let value: Basic = put(relation, &rule)?;
        if undefined(&value) || out.contains(&value) {
            continue;
        }
        out.push(value);
    }
    Ok(Some(out))
}

/// Solutions of a nonlinear equation outside its families which satisfy the
/// conditions: the limits of a family of one constant as the constant grows,
/// and the constant solutions; each checked against the equation and the
/// conditions (`_rescued`).
fn rescued(
    ode: &Basic,
    y: &Basic,
    families: &[Basic],
    conditions: &[Condition],
    constant_sets: &[Vec<Basic>],
    seconds: Timeout,
) -> PolyResult<Vec<Basic>> {
    let x: Basic = variable(y)?;
    let mut candidates: Vec<Basic> = Vec::new();
    for (u, constants) in families.iter().zip(constant_sets) {
        let [c] = constants.as_slice() else {
            continue;
        };
        for direction in [Basic::oo(), Basic::negative_oo()] {
            let w: Option<Basic> = attempt(seconds, || crate::core::limits::limit(u, c, &direction, "+"))?;
            if let Some(w) = w.filter(|w| crate::core::expr::is_expr(w) && !undefined(w) && !w.has(c)) {
                if !candidates.contains(&w) {
                    candidates.push(w);
                }
            }
        }
    }
    let mut values: Vec<&Basic> = Vec::new();
    for c in conditions.iter().filter(|c| c.order == 0) {
        if !values.contains(&&c.value) {
            values.push(&c.value);
        }
    }
    let flat: bool = conditions
        .iter()
        .filter(|c| c.order > 0)
        .all(|c| c.value == Basic::zero());
    if let ([v], true) = (values.as_slice(), flat) {
        if !candidates.contains(*v) {
            candidates.push((*v).clone());
        }
    }
    for w in translates(ode, y, families, conditions, constant_sets, seconds)? {
        if !candidates.contains(&w) {
            candidates.push(w);
        }
    }
    let nothing: Rule = HashMap::new();
    let mut found: Vec<Basic> = Vec::new();
    for w in candidates {
        let mut satisfied: bool = true;
        for c in conditions {
            if holds(&w, c, &x, &nothing)? != Some(true) {
                satisfied = false;
                break;
            }
        }
        if satisfied && crate::solvers::ode::check_ode_solution(ode, &equation(y, &w), y, seconds, true)? == Some(true)
        {
            found.push(w);
        }
    }
    Ok(found)
}

/// The equation with `y, y', ..., y^(n)` replaced by symbols, and the symbols;
/// `None` when `y` is left (at another argument) (`_jets`).
fn jets_of(ode: &Basic, y: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let x: Basic = variable(y)?;
    let n: usize = ode_order(ode, y);
    let symbols: Vec<Basic> = (0..=n).map(|k| dummy(&format!("Y{}", k))).collect();
    let mut rule: Rule = HashMap::new();
    for d in ode.preorder() {
        if !matches!(d.head(), Head::Derivative) || d.args()[0] != *y || rule.contains_key(&d) {
            continue;
        }
        let counts: Vec<(Basic, u64)> = counts_of(&d)?;
        if counts.iter().all(|(v, _)| *v == x) {
            let order: u64 = counts.iter().map(|(_, c)| *c).sum();
            rule.insert(d, symbols[order as usize].clone());
        }
    }
    let e: Basic = put(&put(ode, &rule)?, &one_rule(y, &symbols[0]))?;
    if has_function(&e, y) || has_head(&e, |h| matches!(h, Head::Derivative)) {
        return Ok(None);
    }
    Ok(Some((e, symbols)))
}

/// Python's `round` of a float to an integer: a tie goes to the even one.
fn rounded(v: f64) -> i64 {
    let below: f64 = v.floor();
    let rest: f64 = v - below;
    let up: bool = rest > 0.5 || (rest == 0.5 && below % 2.0 != 0.0);
    below as i64 + i64::from(up)
}

/// The members of the families translated by a period `P` of the equation in
/// `y` (`y' = cos(y)**2` is the same for `y + pi`): the member `u` with `u(x0)
/// = v - k*P`, plus `k*P`, for the integers `k` near `v/P`. (The bug,
/// sympy/sympy#32046 DD17: `y' = cos(y)**2` with `y(0) = pi` had no solution,
/// its family `atan(C1 + x)` taking the values of `(-pi/2, pi/2)` only, and
/// `pi + atan(x)` was lost.) (`_translates`)
fn translates(
    ode: &Basic,
    y: &Basic,
    families: &[Basic],
    conditions: &[Condition],
    constant_sets: &[Vec<Basic>],
    seconds: Timeout,
) -> PolyResult<Vec<Basic>> {
    let x: Basic = variable(y)?;
    let given: Vec<&Condition> = conditions.iter().filter(|c| c.order == 0).collect();
    if given.len() != 1 || families.is_empty() {
        return Ok(Vec::new());
    }
    let Some((e, symbols)) = jets_of(ode, y)? else {
        return Ok(Vec::new());
    };
    let period: Option<Basic> =
        attempt(seconds, || crate::calculus::util::periodicity(&e, &symbols[0], false))?.flatten();
    let Some(period) = period.filter(|p| *p != Basic::zero() && p.free_symbols().is_empty() && !undefined(p)) else {
        return Ok(Vec::new());
    };
    let v: &Basic = &given[0].value;
    if !crate::core::assumptions::is_number(v) || !v.free_symbols().is_empty() {
        return Ok(Vec::new());
    }
    let ratio: Option<(f64, f64)> = crate::numeric::reliable_complex(&div(v, &period)?, DIGITS, &[]);
    let Some(ratio) = ratio.filter(|r| r.1.abs() <= TOLERANCE) else {
        return Ok(Vec::new());
    };
    let k0: i64 = rounded(ratio.0);
    let mut found: Vec<Basic> = Vec::new();
    for k in [k0, k0 - 1, k0 + 1] {
        if k == 0 {
            continue;
        }
        let shift: Basic = mul(&[Basic::int(k), period.clone()])?;
        let mut shifted: Vec<Condition> = Vec::new();
        for c in conditions {
            shifted.push(if c.order == 0 {
                Condition {
                    value: normal(&sub(&c.value, &shift)?)?,
                    ..c.clone()
                }
            } else {
                c.clone()
            });
        }
        for (u, constants) in families.iter().zip(constant_sets) {
            if constants.is_empty() {
                continue;
            }
            for m in nonlinear_solutions(u, constants, &shifted, &x, seconds)?.unwrap_or_default() {
                let w: Basic = add(&[m, shift.clone()])?;
                if !found.contains(&w) {
                    found.push(w);
                }
            }
        }
    }
    Ok(found)
}

/// Whether the node is of a class analytic wherever it is finite (the branch
/// cuts of the logarithms and roots are looked at apart) (`_ANALYTIC`).
fn is_analytic(node: &Basic) -> bool {
    matches!(
        node.head(),
        Head::Add
            | Head::Mul
            | Head::Pow
            | Head::Function(
                Function::Exp
                    | Function::Log
                    | Function::Sin
                    | Function::Cos
                    | Function::Tan
                    | Function::Sinh
                    | Function::Cosh
                    | Function::Tanh
            )
    )
}

/// Whether the initial value problem has one solution at most, by the theorem
/// of Picard and Lindelöf: the conditions give `y, ..., y^(n-1)` at one point
/// `x0`, the equation is `a*y^(n) = b` with `a` not zero there and `R = b/a`
/// analytic at the point (made of the elementary functions analytic where
/// they are finite, finite with its derivatives in `y, ..., y^(n-1)`, no
/// logarithm or root on its cut) (`_unique_solution`).
fn unique_solution(ode: &Basic, y: &Basic, conditions: &[Condition]) -> PolyResult<bool> {
    let x: Basic = variable(y)?;
    let n: usize = ode_order(ode, y);
    let mut orders: Vec<usize> = conditions.iter().map(|c| c.order).collect();
    orders.sort_unstable();
    if n < 1 || orders != (0..n).collect::<Vec<usize>>() || conditions.iter().any(|c| c.point != conditions[0].point) {
        return Ok(false);
    }
    let known = |e: &Basic| crate::core::assumptions::is_number(e) && e.free_symbols().is_empty();
    let x0: &Basic = &conditions[0].point;
    if !known(x0) || at_infinity(x0) {
        return Ok(false);
    }
    let Some((e, symbols)) = jets_of(ode, y)? else {
        return Ok(false);
    };
    let top: &Basic = &symbols[n];
    let a: Basic = diff(&e, top)?;
    if a.has(top) {
        return Ok(false);
    }
    let rhs: Basic = normal(&div(&neg(&put(&e, &one_rule(top, &Basic::zero()))?)?, &a)?)?;
    let mut at: Vec<(Basic, Basic)> = vec![(x, x0.clone())];
    for c in conditions {
        if !known(&c.value) {
            return Ok(false);
        }
        at.push((symbols[c.order].clone(), c.value.clone()));
    }
    for node in rhs.preorder() {
        if node.args().is_empty() {
            continue;
        }
        if !is_analytic(&node) {
            return Ok(false);
        }
        let cut: bool = node.is_function(Function::Log)
            || (node.is_pow() && !crate::core::expr::is_true(&node.args()[1], Predicate::integer));
        if cut {
            match crate::numeric::reliable_complex(&node.args()[0], DIGITS, &at) {
                Some(z) if z.1.abs() > TOLERANCE || z.0 > TOLERANCE => {}
                _ => return Ok(false),
            }
        }
    }
    let mut finite: Vec<Basic> = vec![a.clone(), rhs.clone()];
    for s in &symbols[..n] {
        finite.push(diff(&rhs, s)?);
    }
    for g in &finite {
        let z: Option<(f64, f64)> = attempt(Some(ZERO_SECONDS), || {
            Ok(crate::numeric::reliable_complex(g, DIGITS, &at))
        })?
        .flatten();
        if z.is_none() {
            return Ok(false);
        }
    }
    Ok(crate::numeric::reliable_complex(&a, DIGITS, &at).is_some_and(|z| z.0.hypot(z.1) > TOLERANCE))
}

/// The constants of the solutions named `C1, C2, ...` in the order of their
/// indices, skipping the names of the problem; in each case of the parameters
/// on its own (the constants of two cases are unrelated) (`_renumbered`).
fn renumbered(solutions: &[Basic], taken: &BTreeSet<String>) -> PolyResult<Vec<Basic>> {
    let mut out: Vec<Basic> = Vec::new();
    for s in solutions {
        let (lhs, rhs) = (&s.args()[0], &s.args()[1]);
        let by_case: bool = matches!(lhs.head(), Head::Undefined(_))
            && is_piecewise(rhs)
            && rhs.args().iter().all(|p| constants_in(&p.args()[1], taken).is_empty());
        if !by_case {
            out.push(as_equation(xreplace_evaluated(s, &renaming(s, taken))?)?);
            continue;
        }
        let mut pairs: Vec<Basic> = Vec::new();
        for p in rhs.args() {
            let (value, condition) = (&p.args()[0], &p.args()[1]);
            pairs.push(crate::functions::elementary::piecewise::expr_cond_pair(
                &put(value, &renaming(value, taken))?,
                condition,
            ));
        }
        out.push(equation(
            lhs,
            &crate::functions::elementary::piecewise::piecewise_node(pairs),
        ));
    }
    Ok(out)
}

/// (`_constants_in`)
fn constants_in(e: &Basic, taken: &BTreeSet<String>) -> Vec<Basic> {
    let mut found: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|c| c.is_symbol() && !is_dummy(c) && is_constant_name(name_of(c)) && !taken.contains(name_of(c)))
        .collect();
    found.sort_by_key(constant_index);
    found
}

/// The rule naming `constants` `C1, C2, ...`, the names `taken` skipped.
fn numbering(constants: Vec<Basic>, taken: &BTreeSet<String>) -> Rule {
    let mut rule: Rule = HashMap::new();
    let mut index: usize = 1;
    for c in constants {
        while taken.contains(&format!("C{}", index)) {
            index += 1;
        }
        rule.insert(c, crate::core::symbol::Symbol::new(&format!("C{}", index), &[]).0);
        index += 1;
    }
    rule
}

/// (`_renaming`)
fn renaming(e: &Basic, taken: &BTreeSet<String>) -> Rule {
    numbering(constants_in(e, taken), taken)
}

/// The cases as one expression (`None` when none has a solution)
/// (`_combined`).
fn combined(pairs: Vec<(Basic, Basic)>) -> PolyResult<Option<Basic>> {
    let mut kept: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in pairs {
        if is_false(&condition) {
            continue;
        }
        let last: bool = is_true(&condition);
        kept.push((value, condition));
        if last {
            break;
        }
    }
    if kept.iter().all(|(v, _)| is_nan(v)) {
        return Ok(None);
    }
    if kept.len() == 1 && is_true(&kept[0].1) {
        return Ok(Some(kept.remove(0).0));
    }
    // equal neighbouring values joined
    let mut joined: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in kept {
        match joined.last_mut() {
            Some(last) if !is_true(&condition) && last.0 == value => {
                last.1 = or_(&[last.1.clone(), condition]);
            }
            _ => joined.push((value, condition)),
        }
    }
    Ok(Some(crate::functions::elementary::piecewise::piecewise(&joined)?))
}

/// Whether a case with a condition `Eq(k, v)` is a case of an earlier branch
/// (`_shadowed`).
fn shadowed(condition: &Basic, earlier: &[Basic]) -> bool {
    let equations: Vec<Basic> = conjuncts(condition).into_iter().filter(is_eq).collect();
    earlier.iter().any(|c| {
        if matches!(c.head(), Head::Or) {
            c.args().iter().any(|p| equations.contains(p))
        } else {
            equations.contains(c)
        }
    })
}

/// The solutions of the family `u` (a `Piecewise` of cases of the parameters
/// or not) which satisfy the conditions: one expression with the cases of the
/// parameters when `u` is affine in its constants, several otherwise; `None`
/// when the conditions are not applied (`_explicit_cases`).
fn explicit_cases(
    u: &Basic,
    constants: &[Basic],
    conditions: &[Condition],
    x: &Basic,
    parameters: &[Basic],
    cases: bool,
    seconds: Timeout,
) -> PolyResult<Option<Vec<Basic>>> {
    let branches: Vec<(Basic, Basic)> = parameter_branches(u, x, constants);
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let mut earlier: Vec<Basic> = Vec::new();
    for (expr, branch_condition) in &branches {
        let Some(parts) = affine_parts(expr, constants)? else {
            if branches.len() > 1 {
                return Ok(None);
            }
            return nonlinear_solutions(expr, constants, conditions, x, seconds);
        };
        let on_parts: Vec<(&[Basic], &Condition)> = conditions.iter().map(|c| (parts.as_slice(), c)).collect();
        let Some(alternatives) = condition_alternatives(&on_parts, x, cases)? else {
            return Ok(None);
        };
        for (index, (exponent_case, rows)) in alternatives.iter().enumerate() {
            // (the cases of the exponents partition the parameters: the last is what the others leave)
            let last: bool = index + 1 == alternatives.len();
            for (assignment, condition) in linear_cases(rows, constants, parameters, cases, seconds)? {
                if shadowed(&condition, &earlier) {
                    continue;
                }
                let here: Basic = case_condition(branch_condition, exponent_case, condition, last);
                if is_false(&here) || impossible(&here)? {
                    continue;
                }
                let Some(assignment) = assignment else {
                    pairs.push((Basic::nan(), here));
                    continue;
                };
                let mut value: Basic = normal_solution(&put(expr, &mapping(&assignment))?, constants)?;
                if !last {
                    // (the value at the points of the case: x**k/k is x where k = 1)
                    value = at_points_of(&value, exponent_case)?;
                }
                pairs.push((value, here));
            }
        }
        earlier.push(branch_condition.clone());
    }
    let mut written: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in pairs {
        written.push(imaginary_root_case(value, condition, constants)?);
    }
    Ok(Some(combined(written)?.into_iter().collect()))
}

/// The condition of a case: that of the branch, of the exponents (left out in
/// the last case, which is what the others leave) and of the linear system.
fn case_condition(branch: &Basic, exponents: &Basic, condition: Basic, last: bool) -> Basic {
    if last {
        and_(&[branch.clone(), condition])
    } else {
        and_(&[branch.clone(), exponents.clone(), condition])
    }
}

/// The equations of the constants in a case of the exponents.
type Alternative = (Basic, Vec<Row>);

/// The rows of the conditions, each on the affine parts of a solution (or of a
/// component), for each case of the symbolic exponents of the parts
/// ([`exponent_split`], with `cases`), the last case being what the others
/// leave; `None` when a condition is not applied (`_condition_alternatives`).
fn condition_alternatives(
    applied: &[(&[Basic], &Condition)],
    x: &Basic,
    cases: bool,
) -> PolyResult<Option<Vec<Alternative>>> {
    // (the conditions at a point where a part is a power (x - x0)**e with a symbolic exponent split on the sign of
    // re(e): the bug, x*y' = k*y with y(0) = 0 gave 0, its part x**k taken for the number 0**k)
    let mut alternatives: Vec<Alternative> = vec![(true_(), Vec::new())];
    for (parts, c) in applied {
        let split: Option<Vec<Alternative>> = if cases { exponent_split(parts, c, x)? } else { None };
        let Some(split) = split else {
            let Some(found) = condition_rows(parts, c, x)? else {
                return Ok(None);
            };
            for (_, rows) in &mut alternatives {
                rows.extend(found.iter().cloned());
            }
            continue;
        };
        let mut joined: Vec<Alternative> = Vec::new();
        for (k, rows) in &alternatives {
            for (k2, rows2) in &split {
                let both: Basic = and_(&[k.clone(), k2.clone()]);
                if !is_false(&both) && !impossible(&both)? {
                    joined.push((both, rows.iter().chain(rows2).cloned().collect()));
                }
            }
        }
        alternatives = joined;
    }
    Ok(Some(alternatives))
}

/// `Contains(member, Integers)`: the member.
fn integer_member(part: &Basic) -> Option<&Basic> {
    let fits: bool = matches!(part.head(), Head::Contains)
        && matches!(part.args()[1].head(), Head::Integers)
        && crate::core::expr::is_expr(&part.args()[0]);
    if fits {
        Some(&part.args()[0])
    } else {
        None
    }
}

/// A case `Contains(r*I*sqrt(B) + c, Integers)` (`r` and `c` real numbers, `r`
/// not zero), in which `sqrt(B)` is imaginary and `B` real and negative,
/// written with `sqrt(-B)`: `sqrt(B) = I*sqrt(-B)` there, so that the
/// eigenfunctions of `y'' + lam*y = 0` with `y(0) = y(pi) = 0`,
/// `C1*sinh(x*sqrt(-lam))` where `I*sqrt(-lam)` is an integer, are
/// `C1*sin(sqrt(lam)*x)` where `sqrt(lam)` is one (the numeric factor of a free
/// constant dropped) (`_imaginary_root_case`).
fn imaginary_root_case(value: Basic, condition: Basic, constants: &[Basic]) -> PolyResult<(Basic, Basic)> {
    let parts: Vec<Basic> = conjuncts(&condition);
    let i: Basic = Basic::imaginary_unit();
    let real = |e: &Basic| crate::core::expr::is_true(e, Predicate::real);
    let mut rule: Rule = HashMap::new();
    for part in &parts {
        let Some(member) = integer_member(part) else {
            continue;
        };
        let roots: Vec<Basic> = member
            .preorder()
            .into_iter()
            .filter(|n| n.is_pow() && n.args()[1] == Basic::half() && !n.args()[0].free_symbols().is_empty())
            .collect();
        let [root] = roots.as_slice() else {
            continue;
        };
        let u: Basic = dummy("u");
        let in_u: Basic = put(member, &one_rule(root, &u))?;
        let r: Basic = diff(&in_u, &u)?;
        let c: Basic = put(&in_u, &one_rule(&u, &Basic::zero()))?;
        if !r.free_symbols().is_empty() || !c.free_symbols().is_empty() || r == Basic::zero() {
            continue;
        }
        if !real(&div(&r, &i)?) || !real(&c) {
            continue;
        }
        let other: Basic = sqrt(&normal(&neg(&root.args()[0])?)?)?;
        rule.insert(root.clone(), mul(&[i.clone(), other])?);
    }
    if rule.is_empty() {
        return Ok((value, condition));
    }
    let mut new_parts: Vec<Basic> = Vec::new();
    for part in &parts {
        let mut changed: Basic = xreplace_evaluated(part, &rule)?;
        if !is_boolean(&changed) {
            return Ok((value, condition));
        }
        if let Some(member) = integer_member(&changed) {
            if crate::core::printing::could_extract_minus_sign(member) {
                // (the integers are symmetric)
                let opposite: Basic = normal(&neg(member)?)?;
                changed = Basic::new(Head::Contains, vec![opposite, changed.args()[1].clone()]);
            }
        }
        new_parts.push(changed);
    }
    let new_value: Basic = if is_nan(&value) {
        value
    } else {
        normal_solution(&put(&value, &rule)?, constants)?
    };
    Ok((new_value, and_(&new_parts)))
}

/// `(p, v)` for an equation `lhs = rhs` which is `a*p + b = 0` with numbers `a`
/// (not zero) and `b`; `None` otherwise (`_solved_equation`).
fn solved_equation(lhs: &Basic, rhs: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let known = |e: &Basic| crate::core::assumptions::is_number(e) && e.free_symbols().is_empty();
    let difference: Basic = normal(&sub(lhs, rhs)?)?;
    let symbols: Vec<Basic> = difference.free_symbols().into_iter().collect();
    let [p] = symbols.as_slice() else {
        return Ok(None);
    };
    let slope: Basic = diff(&difference, p)?;
    if slope == Basic::zero() || !known(&slope) {
        return Ok(None);
    }
    let offset: Basic = put(&difference, &one_rule(p, &Basic::zero()))?;
    if !known(&offset) {
        return Ok(None);
    }
    Ok(Some((p.clone(), normal(&div(&neg(&offset)?, &slope)?)?)))
}

/// `Eq(lhs, rhs)`, written `Eq(p, v)` when it is linear in one symbol `p`
/// (`Eq(k - 1, 0)` is `Eq(k, 1)`) (`_equation_condition`).
fn equation_condition(lhs: &Basic, rhs: &Basic) -> R {
    match solved_equation(lhs, rhs)? {
        Some((p, v)) => crate::core::relational::eq(&p, &v),
        None => crate::core::relational::eq(lhs, rhs),
    }
}

/// The values `Eq(p, v)` (`v` a number) of a conjunction, the last one for each
/// symbol (`_equations_of`).
fn equations_of(condition: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for part in conjuncts(condition) {
        if !is_eq(&part) || !part.args().iter().all(crate::core::expr::is_expr) {
            continue;
        }
        if let Some((p, v)) = solved_equation(&part.args()[0], &part.args()[1])? {
            match values.iter_mut().find(|(q, _)| *q == p) {
                Some(known) => known.1 = v,
                None => values.push((p, v)),
            }
        }
    }
    Ok(values)
}

/// `value` at the values `Eq(p, v)` of the condition (`_at_points_of`).
fn at_points_of(value: &Basic, condition: &Basic) -> R {
    let values: Vec<(Basic, Basic)> = equations_of(condition)?;
    if values.is_empty() {
        return Ok(value.clone());
    }
    let at: Basic = replaced_at_point(value, &values)?;
    Ok(if undefined(&at) { value.clone() } else { at })
}

/// Whether an equation between numbers is false (`_impossible_equation`).
fn impossible_equation(e: &Basic) -> PolyResult<bool> {
    let (lhs, rhs) = (&e.args()[0], &e.args()[1]);
    let number = |e: &Basic| crate::core::expr::is_expr(e) && e.free_symbols().is_empty();
    if !number(lhs) || !number(rhs) {
        return Ok(false);
    }
    Ok(!is_zero(&normal(&sub(lhs, rhs)?)?)? && is_false(&crate::core::relational::eq(lhs, rhs)?))
}

/// Whether a conjunction is shown impossible: a part false at the values `Eq(p,
/// v)` of the others, or two relations of one expression with `0` which exclude
/// each other (`re(k) > 0` and `re(k) < 0`) (`_impossible`).
fn impossible(condition: &Basic) -> PolyResult<bool> {
    let rule: Rule = mapping(&equations_of(condition)?);
    let mut signs: Vec<(Basic, RelOp)> = Vec::new();
    for part in conjuncts(condition) {
        if !rule.is_empty() {
            let at: Basic = xreplace_evaluated(&part, &rule)?;
            if is_false(&at) || (is_eq(&at) && impossible_equation(&at)?) {
                return Ok(true);
            }
        }
        let Head::Relational(op) = part.head() else {
            continue;
        };
        if !part.args().iter().all(crate::core::expr::is_expr) {
            continue;
        }
        let difference: Basic = normal(&sub(&part.args()[0], &part.args()[1])?)?;
        signs.push(match op {
            RelOp::Lt => (neg(&difference)?, RelOp::Gt),
            RelOp::Le => (neg(&difference)?, RelOp::Ge),
            other => (difference, *other),
        });
    }
    for (i, (a, op_a)) in signs.iter().enumerate() {
        for (b, op_b) in &signs[i + 1..] {
            let opposite: bool = is_zero(&normal(&add(&[a.clone(), b.clone()])?)?)?;
            let same: bool = is_zero(&normal(&sub(a, b)?)?)?;
            let pair = (*op_a, *op_b);
            let positive_and_zero: bool = matches!(pair, (RelOp::Gt, RelOp::Eq) | (RelOp::Eq, RelOp::Gt));
            let both_signs: bool = matches!(
                pair,
                (RelOp::Gt, RelOp::Gt) | (RelOp::Gt, RelOp::Ge) | (RelOp::Ge, RelOp::Gt)
            );
            if (same && positive_and_zero) || (opposite && (positive_and_zero || both_signs)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The factors of a product (`Mul.make_args`).
fn factors_of(g: &Basic) -> Vec<Basic> {
    if g.is_mul() {
        g.args().to_vec()
    } else {
        vec![g.clone()]
    }
}

/// `(e, h)` with `g = (x - x0)**e*h`, the powers of `x - x0` in `g` (a product)
/// collected in `e` and `h` free of them (`_power_form`).
fn power_form(g: &Basic, x: &Basic, x0: &Basic) -> PolyResult<(Basic, Basic)> {
    let shift: Basic = sub(x, x0)?;
    let mut exponent: Basic = Basic::zero();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in factors_of(g) {
        if factor.is_pow() && is_zero(&normal(&sub(&factor.args()[0], &shift)?)?)? {
            exponent = add(&[exponent, factor.args()[1].clone()])?;
        } else if is_zero(&normal(&sub(&factor, &shift)?)?)? {
            exponent = add(&[exponent, Basic::one()])?;
        } else {
            rest.push(factor);
        }
    }
    Ok((exponent, mul(&rest)?))
}

/// Whether `e` is a polynomial in `x` of positive degree
/// (`_is_polynomial_in`).
fn is_polynomial_in(e: &Basic, x: &Basic) -> PolyResult<bool> {
    match crate::polys::polytools::degree(e, x) {
        Ok(n) => Ok(n > 0),
        Err(err) if gives_up(&err) => Ok(false),
        Err(err) => Err(err),
    }
}

/// `(e, h)` with `g = exp(e*x)*h`, the exponentials of `g` (a product) whose
/// arguments are linear in `x` collected in `e` (their parts free of `x` going
/// to `h`); `None` when `g` is not a product of this form
/// (`_exponential_form`).
fn exponential_form(g: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let mut rate: Basic = Basic::zero();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in factors_of(g) {
        let (base, power): (Basic, Basic) = if factor.is_pow() && is_integer(&factor.args()[1]) {
            (factor.args()[0].clone(), factor.args()[1].clone())
        } else {
            (factor.clone(), Basic::one())
        };
        if !base.is_function(Function::Exp) {
            rest.push(factor);
            continue;
        }
        let argument: &Basic = &base.args()[0];
        let slope: Basic = diff(argument, x)?;
        if slope.has(x) {
            return Ok(None);
        }
        rate = add(&[rate, mul(&[power.clone(), slope])?])?;
        let constant: Basic = put(argument, &one_rule(x, &Basic::zero()))?;
        rest.push(crate::functions::elementary::exponential::exp(&mul(&[
            power, constant,
        ])?)?);
    }
    Ok(Some((rate, mul(&rest)?)))
}

/// Whether `e` has a symbol other than `x`.
fn has_parameter(e: &Basic, x: &Basic) -> bool {
    e.free_symbols().iter().any(|s| s != x)
}

/// Whether `g` has a power of an expression in `x` whose exponent has a
/// parameter (an exponential `exp(e*x)` whose rate has one, when `infinite`)
/// (`_symbolic_exponent`).
fn symbolic_exponent(g: &Basic, x: &Basic, infinite: bool) -> bool {
    g.preorder().iter().any(|n| {
        if infinite {
            n.is_function(Function::Exp) && n.has(x) && has_parameter(n, x)
        } else {
            n.is_pow() && n.args()[0].has(x) && has_parameter(&n.args()[1], x)
        }
    })
}

/// What a part of a solution does at a point in a case of its exponent.
#[derive(Clone, Debug)]
enum Behaviour {
    /// It tends to a value.
    Value(Basic),
    /// It has no limit.
    Diverges,
}

/// The equations of a condition at a point `x0` for the solution `parts[0] +
/// C1*parts[1] + ...` whose parts (their derivatives of the order of the
/// condition) are powers `(x - x0)**e*h` with symbolic exponents `e` at a
/// finite point (the solutions of Euler's equation, `x*y' = k*y`), or
/// exponentials `exp(e*x)*h` at `oo` or `-oo` (`y'' = k**2*y`), with `h`
/// tending to a finite number `L`, one set for each case of the exponents. The
/// part tends to `L` where `e = 0`, to `0` where it decays (`re(e) > 0` for a
/// power, `re(e) < 0` at `oo` and `re(e) > 0` at `-oo` for an exponential,
/// which takes a factor `h` growing as a polynomial too) and has no limit
/// otherwise (it diverges, or oscillates on the imaginary axis), where its
/// coefficient must vanish. The parts with different exponents have different
/// orders of growth (the parameters where two exponents meet are cases of the
/// general solution). The cases, for each exponent `e = 0`, decay and the rest,
/// partition the values of the parameters; `None` when no part has a symbolic
/// exponent or a part is of another form (`_exponent_split`).
fn exponent_split(parts: &[Basic], condition: &Condition, x: &Basic) -> PolyResult<Option<Vec<Alternative>>> {
    let point: &Basic = &condition.point;
    let infinite: bool = matches!(point.head(), Head::Infinity | Head::NegativeInfinity);
    if !infinite && (at_infinity(point) || !point.free_symbols().is_empty()) {
        return Ok(None);
    }
    if !parts.iter().any(|p| symbolic_exponent(p, x, infinite)) {
        // (the forms below cost a zero test for each factor)
        return Ok(None);
    }
    let derivatives: Vec<Basic> = parts
        .iter()
        .map(|p| derivative(p, x, condition.order))
        .collect::<PolyResult<_>>()?;
    let mut forms: Vec<Option<(Basic, Basic)>> = Vec::new();
    let mut symbolic: bool = false;
    for g in &derivatives {
        if *g == Basic::zero() {
            forms.push(None);
            continue;
        }
        let form: Option<(Basic, Basic)> = if infinite {
            exponential_form(g, x)?
        } else {
            Some(power_form(g, x, point)?)
        };
        let Some((e, h)) = form else {
            return Ok(None);
        };
        if has_parameter(&e, x) {
            let mixed = |n: &Basic| (n.is_pow() || n.is_function(Function::Exp)) && n.has(x) && has_parameter(n, x);
            if h.has(x) && h.preorder().iter().any(mixed) {
                return Ok(None);
            }
            symbolic = true;
        }
        forms.push(Some((e, h)));
    }
    if !symbolic {
        return Ok(None);
    }
    let finite_limit = |g: &Basic| -> PolyResult<Option<Basic>> {
        Ok(limit_at(g, x, point, condition.side)?.filter(|v| classify(Some(v)) == Kind::Finite))
    };
    let value_at = |g: &Basic| -> PolyResult<Option<Basic>> {
        if infinite {
            Ok(None)
        } else {
            at_point(g, x, point)
        }
    };
    // the constant parts: their values (a part without a symbolic exponent must have a finite value)
    let mut fixed: Vec<Option<Basic>> = Vec::new();
    for (g, form) in derivatives.iter().zip(&forms) {
        let Some((e, _)) = form else {
            fixed.push(Some(Basic::zero()));
            continue;
        };
        if has_parameter(e, x) {
            fixed.push(None);
            continue;
        }
        let found: Option<Basic> = match value_at(g)? {
            Some(v) => Some(v),
            None => finite_limit(g)?,
        };
        if found.is_none() {
            return Ok(None);
        }
        fixed.push(found);
    }
    let zero: Basic = Basic::zero();
    let mut states: Vec<Vec<(Basic, Behaviour)>> = Vec::new();
    for (form, v) in forms.iter().zip(fixed) {
        let (e, h) = match (form, v) {
            (_, Some(v)) => {
                states.push(vec![(true_(), Behaviour::Value(v))]);
                continue;
            }
            (None, None) => {
                states.push(vec![(true_(), Behaviour::Value(zero.clone()))]);
                continue;
            }
            (Some((e, h)), None) => (e, h),
        };
        let mut polynomial: bool = false;
        let found: Option<Basic> = match value_at(h)? {
            Some(v) => Some(v),
            None => finite_limit(h)?,
        };
        let lim: Basic = match found {
            Some(v) => v,
            None => {
                // (a polynomial factor of an exponential at infinity: x*exp(-k*x))
                if !infinite || !is_polynomial_in(h, x)? {
                    return Ok(None);
                }
                polynomial = true;
                zero.clone()
            }
        };
        let decay: Basic = if matches!(point.head(), Head::Infinity) {
            neg(e)?
        } else {
            e.clone()
        };
        let mut options: Vec<(Basic, Behaviour)> = Vec::new();
        if !lim.free_symbols().is_empty() {
            // (k*x**(k - 1), the derivative of x**k, is 0 at k = 0)
            options.push((equation_condition(&lim, &zero)?, Behaviour::Value(zero.clone())));
        }
        options.push((
            equation_condition(e, &zero)?,
            if polynomial {
                Behaviour::Diverges
            } else {
                Behaviour::Value(lim)
            },
        ));
        let decays: Basic = crate::core::relational::gt(&crate::functions::elementary::complexes::re(&decay)?, &zero)?;
        options.push((decays, Behaviour::Value(zero.clone())));
        options.push((true_(), Behaviour::Diverges));
        options.retain(|(k, _)| !is_false(k));
        states.push(options);
    }
    let mut out: Vec<Alternative> = Vec::new();
    walk_states(&states, true_(), &mut Vec::new(), &condition.value, &mut out)?;
    Ok(Some(out))
}

/// The rows for every choice of a state for each part, the impossible
/// conjunctions left out (`walk` in `_exponent_split`).
fn walk_states(
    states: &[Vec<(Basic, Behaviour)>],
    condition: Basic,
    chosen: &mut Vec<Behaviour>,
    given: &Basic,
    out: &mut Vec<Alternative>,
) -> PolyResult<()> {
    if is_false(&condition) || impossible(&condition)? {
        return Ok(());
    }
    if chosen.len() < states.len() {
        for (k, behaviour) in &states[chosen.len()] {
            chosen.push(behaviour.clone());
            walk_states(states, and_(&[condition.clone(), k.clone()]), chosen, given, out)?;
            chosen.pop();
        }
        return Ok(());
    }
    let m: usize = states.len() - 1;
    let mut rows: Vec<Row> = Vec::new();
    let mut total: Row = vec![Basic::zero(); m + 1];
    for (i, behaviour) in chosen.iter().enumerate() {
        // (the coefficient of the part, as a row [a_1, ..., a_m, a_0])
        let place: usize = if i == 0 { m } else { i - 1 };
        match behaviour {
            Behaviour::Diverges => {
                let mut row: Row = vec![Basic::zero(); m + 1];
                row[place] = if i == 0 { Basic::negative_one() } else { Basic::one() };
                rows.push(row);
            }
            Behaviour::Value(value) => {
                total[place] = normal(&add(&[total[place].clone(), value.clone()])?)?;
            }
        }
    }
    total[m] = normal(&sub(given, &total[m])?)?;
    rows.push(total);
    out.push((condition, rows));
    Ok(())
}

/// The solutions of the linear equations `rows` in the constants, with the
/// cases of the parameters (`_linear_cases`).
fn linear_cases(
    rows: &[Row],
    constants: &[Basic],
    parameters: &[Basic],
    cases: bool,
    seconds: Timeout,
) -> PolyResult<Vec<LinearCase>> {
    let Some(kernel) = radical_kernel(rows, parameters)? else {
        let eliminator = Eliminator {
            unknowns: constants,
            parameters,
            cases,
            seconds,
        };
        return eliminator.solve(rows.to_vec());
    };
    // the system in the square root s = sqrt(a*p + b) of a parameter p: its exponentials are
    // periodic in s (the eigenvalues of y'' + lam*y = 0 are those of s = sqrt(-lam))
    let mut in_kernel: Matrix = Vec::new();
    for line in rows {
        in_kernel.push(
            line.iter()
                .map(|e| put(e, &kernel.forward))
                .collect::<PolyResult<_>>()?,
        );
    }
    let eliminator = Eliminator {
        unknowns: constants,
        parameters: &kernel.renamed,
        cases,
        seconds,
    };
    let back: Rule = one_rule(&kernel.symbol, &kernel.root);
    let mut found: Vec<LinearCase> = Vec::new();
    for (assignment, condition) in eliminator.solve(in_kernel)? {
        let assignment: Option<Assignment> = match assignment {
            None => None,
            Some(a) => Some(
                a.into_iter()
                    .map(|(c, v)| Ok((c, put(&v, &back)?)))
                    .collect::<PolyResult<Assignment>>()?,
            ),
        };
        found.push((assignment, kernel_condition(&condition, &kernel, &back)?));
    }
    Ok(found)
}

/// The substitution of a radical kernel: the parameter `parameter` is
/// `value` in the symbol `symbol` for the square root `root`; `renamed` are
/// the parameters with the parameter replaced by the kernel (`Kernel`).
struct Kernel {
    forward: Rule,
    symbol: Basic,
    root: Basic,
    parameter: Basic,
    value: Basic,
    renamed: Vec<Basic>,
}

/// A parameter `p` which the system has only in powers of one square root
/// `sqrt(a*p + b)` (and polynomially): the substitution of `s` for the root
/// and `(s**2 - b)/a` for `p`, its inverse and the parameters with `s` for
/// `p`; `None` when there is none (`_radical_kernel`).
fn radical_kernel(rows: &[Row], parameters: &[Basic]) -> PolyResult<Option<Kernel>> {
    let entries: Vec<&Basic> = rows.iter().flatten().collect();
    let two: Int = Int::from(2);
    for p in parameters {
        let mut bases: Vec<Basic> = Vec::new();
        let mut powers: Vec<(Basic, Rat)> = Vec::new();
        for e in &entries {
            for node in e.preorder() {
                if !node.is_pow() || !node.args()[0].has(p) {
                    continue;
                }
                let Some(exponent) = rational_value(&node.args()[1]) else {
                    continue;
                };
                if crate::numbers::denom(&exponent) != two {
                    continue;
                }
                let base: Basic = node.args()[0].clone();
                powers.push((node, exponent));
                if !bases.contains(&base) {
                    bases.push(base);
                }
            }
        }
        let [base] = bases.as_slice() else {
            continue;
        };
        let slope: Basic = diff(base, p)?;
        if slope == Basic::zero() || slope.has(p) {
            continue;
        }
        let offset: Basic = put(base, &one_rule(p, &Basic::zero()))?;
        let s: Basic = dummy("s");
        let mut forward: Rule = HashMap::new();
        for (node, exponent) in powers {
            let doubled: Basic = Basic::from_rational(exponent * Rat::from(two.clone()));
            forward.insert(node, pow(&s, &doubled)?);
        }
        let square: Basic = pow(&s, &Basic::int(2))?;
        let value: Basic = normal(&div(&sub(&square, &offset)?, &slope)?)?;
        let there: Rule = one_rule(p, &value);
        let mut left: bool = false;
        for e in &entries {
            if put(&put(e, &forward)?, &there)?.has(p) {
                left = true;
                break;
            }
        }
        if left {
            continue;
        }
        // (the powers of the root are replaced whole, before p inside them)
        forward.insert(p.clone(), value.clone());
        return Ok(Some(Kernel {
            forward,
            root: sqrt(base)?,
            parameter: p.clone(),
            value,
            renamed: parameters
                .iter()
                .map(|q| if q == p { s.clone() } else { q.clone() })
                .collect(),
            symbol: s,
        }));
    }
    Ok(None)
}

/// A condition on the root `s = sqrt(a*p + b)` written for `p`: `Eq(s, v)` is
/// `Eq(p, (v**2 - b)/a)` when `v` is the principal root of `v**2` (and no case
/// otherwise: there the root is `-v`), the other conditions with `sqrt(a*p +
/// b)` for `s` (`_kernel_condition`).
fn kernel_condition(condition: &Basic, kernel: &Kernel, back: &Rule) -> R {
    let s: &Basic = &kernel.symbol;
    let mut out: Vec<Basic> = Vec::new();
    for part in conjuncts(condition) {
        if is_eq(&part) && part.args()[0] == *s && !part.args()[1].has(s) {
            let v: &Basic = &part.args()[1];
            if !is_zero(&sub(&sqrt(&pow(v, &Basic::int(2))?)?, v)?)? {
                return Ok(false_());
            }
            let there: Basic = normal(&put(&kernel.value, &one_rule(s, v))?)?;
            out.push(crate::core::relational::eq(&kernel.parameter, &there)?);
            continue;
        }
        let written: Basic = xreplace_evaluated(&part, back)?;
        if !is_boolean(&written) {
            return Err(PolyError::Type(format!("a condition is expected, got {}", written)));
        }
        out.push(written);
    }
    Ok(and_(&out))
}

/// The solution with the coefficient of each constant in lowest terms
/// (`_normal_solution`).
fn normal_solution(u: &Basic, constants: &[Basic]) -> R {
    let Some(parts) = affine_parts(u, constants)? else {
        return Ok(u.clone());
    };
    let mut total: Basic = Basic::zero();
    for (j, p) in parts.iter().enumerate() {
        if *p == Basic::zero() {
            continue;
        }
        let shorter: Option<Basic> = if has_integral(p) {
            None
        } else {
            attempt(Some(SIMPLIFY_SECONDS), || {
                crate::simplify::simplify::simplify(p, &crate::simplify::simplify::Options::default())
            })?
        };
        let mut q: Basic = match shorter {
            Some(shorter) if size(&shorter)? <= size(p)? => shorter,
            _ => normal(p)?,
        };
        if j > 0 && q.is_mul() {
            // the factors which are numbers (2*I) are absorbed in the free constant
            let kept: Vec<Basic> = q
                .args()
                .iter()
                .filter(|f| !f.free_symbols().is_empty())
                .cloned()
                .collect();
            if !kept.is_empty() && kept.len() < q.args().len() {
                q = mul(&kept)?;
            }
        }
        let term: Basic = if j == 0 {
            q
        } else {
            mul(&[constants[j - 1].clone(), q])?
        };
        total = add(&[total, term])?;
    }
    Ok(total)
}

/// The solutions of the ordinary differential equation `ode` which satisfy
/// the conditions `ics` (SymPy's format, as pairs: `(y(0), 1)`,
/// `(y(x).diff(x).subs(x, 0), 0)`), from its general `solutions` (those of
/// [`crate::solvers::ode::solve_ode`]); see the module.
///
/// A solution affine in its constants gives one solution, with the cases of
/// the parameters in a `Piecewise` (`nan` where the conditions cannot hold;
/// the constants which the conditions leave free are kept, renamed `C1, C2,
/// ...`); another gives each of the members of its family which satisfy the
/// conditions. An implicit solution gives the relation with its constants.
/// With `cases` false the parameters are generic. `[]` when no solution
/// satisfies the conditions (for a nonlinear equation: no member of its
/// families, no limit of a family of one constant, no constant solution, no
/// member translated by a period of the equation in `y`);
/// `NotImplementedError` when the conditions cannot be applied (as SymPy's
/// `dsolve`) or a solution fails the final check, unless the solution of the
/// initial value problem is unique and one of these was found (see the
/// module) (`apply_conditions`).
pub fn apply_conditions(
    solutions: &[Basic],
    ode: &Basic,
    y: &Basic,
    ics: &Conditions,
    timeout: Timeout,
    cases: bool,
) -> PolyResult<Vec<Basic>> {
    apply(solutions, ode, y, &initial_conditions(ics, y)?, timeout, cases)
}

/// The symbols of the conditions which the equations do not have and which
/// are named as constants, each with a dummy: a symbol of the conditions named
/// as a constant of the solutions, `C1`, is kept apart while the constants are
/// solved for, and put back.
fn kept_aside(in_conditions: &BTreeSet<Basic>, in_equations: &BTreeSet<Basic>) -> Vec<(Basic, Basic)> {
    by_name(in_conditions.difference(in_equations).cloned())
        .into_iter()
        .filter(|s| !is_dummy(s) && is_constant_name(name_of(s)))
        .map(|s| {
            let new: Basic = dummy(name_of(&s));
            (s, new)
        })
        .collect()
}

fn swapped(pairs: &[(Basic, Basic)]) -> Rule {
    pairs.iter().map(|(k, v)| (v.clone(), k.clone())).collect()
}

/// The names of the symbols of a problem and of its variable.
fn names_of(given: &BTreeSet<Basic>, x: &Basic) -> BTreeSet<String> {
    given
        .iter()
        .chain(std::iter::once(x))
        .map(|s| name_of(s).to_string())
        .collect()
}

/// (`_apply`)
fn apply(
    solutions: &[Basic],
    ode: &Basic,
    y: &Basic,
    conditions: &[Condition],
    timeout: Timeout,
    cases: bool,
) -> PolyResult<Vec<Basic>> {
    let x: Basic = variable(y)?;
    let zero: Basic = as_zero(ode)?;
    if conditions.is_empty() {
        return Ok(solutions.to_vec());
    }
    let conditions: Vec<Condition> = with_sides(conditions);
    if solutions.is_empty() {
        return Err(not_applied(format!(
            "no solution of {} was found to apply the conditions to",
            ode
        )));
    }
    let mut in_equation: BTreeSet<Basic> = zero.free_symbols();
    in_equation.remove(&x);
    let in_conditions: BTreeSet<Basic> = conditions.iter().flat_map(Condition::free_symbols).collect();
    let aside: Vec<(Basic, Basic)> = kept_aside(&in_conditions, &in_equation);
    if !aside.is_empty() {
        let (out, back): (Rule, Rule) = (mapping(&aside), swapped(&aside));
        let renamed: Vec<Condition> = conditions.iter().map(|c| c.replaced(&out)).collect::<PolyResult<_>>()?;
        return apply(solutions, ode, y, &renamed, timeout, cases)?
            .iter()
            .map(|s| as_equation(xreplace_evaluated(s, &back)?))
            .collect();
    }
    let given: BTreeSet<Basic> = in_equation.union(&in_conditions).cloned().collect();
    let taken: BTreeSet<String> = names_of(&given, &x);
    let linear: bool = linear_equation(&zero, y)?;
    let parameters: Vec<Basic> = by_name(given.iter().cloned());
    let mut found: Vec<Basic> = Vec::new();
    let mut families: Vec<Basic> = Vec::new();
    let mut constant_sets: Vec<Vec<Basic>> = Vec::new();
    let mut failed: bool = false;
    for solution in solutions {
        let constants: Vec<Basic> = constants_of(solution, &given);
        let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
        if lhs == y && !has_function(rhs, y) {
            let Some(u) = definite_integrals(rhs, &x, &conditions)? else {
                failed = true;
                continue;
            };
            let Some(values) = explicit_cases(&u, &constants, &conditions, &x, &parameters, cases, timeout)? else {
                failed = true;
                continue;
            };
            for v in &values {
                if !check_cases(v, &conditions, &x, &parameters, &constants)? {
                    return Err(not_applied(format!(
                        "a solution of the conditions failed the check: {}",
                        shown(&values)
                    )));
                }
            }
            families.push(u);
            constant_sets.push(constants);
            for v in &values {
                let candidate: Basic = equation(y, v);
                if !found.contains(&candidate) {
                    found.push(candidate);
                }
            }
            continue;
        }
        let relation: Basic = sub(lhs, rhs)?;
        let Some(relations) = implicit_solutions(&relation, y, &constants, &conditions, timeout)? else {
            failed = true;
            continue;
        };
        for r in &relations {
            let candidate: Basic = relation_equation(r, solution)?;
            if !found.contains(&candidate) {
                found.push(candidate);
            }
        }
    }
    if failed {
        // (sympy/sympy#32046 DD18: y' = y**2 - y - 1 with y(0) = (1 + sqrt(5))/2, where the implicit general
        // solution is not defined, raised; its solution is the constant one) a solution which satisfies the
        // conditions of an initial value problem whose solution is unique is the solution
        if !linear && unique_solution(&zero, y, &conditions)? {
            let mut explicit: Vec<Basic> = found
                .iter()
                .filter(|s| s.args()[0] == *y && !has_function(&s.args()[1], y))
                .cloned()
                .collect();
            if explicit.is_empty() {
                explicit = rescued(&zero, y, &families, &conditions, &constant_sets, timeout)?
                    .iter()
                    .map(|w| equation(y, w))
                    .collect();
            }
            if !explicit.is_empty() {
                return renumbered(&explicit[..1], &taken);
            }
        }
        // (a part of the solutions not looked into: what was found need not be all)
        return Err(not_applied(format!(
            "the conditions {} could not be applied to {}",
            shown_conditions(&conditions),
            shown(solutions)
        )));
    }
    if !linear {
        found = analytic_branches(found, &zero, y, &conditions, timeout)?;
        found = data_cases(found, solutions, ode, &zero, y, &conditions, timeout, cases)?;
        let complete: bool = !found.is_empty()
            && (!initial_value_problem(&zero, y, &conditions) || unique_solution(&zero, y, &conditions)?);
        if !complete {
            // (where the solution of an initial value problem is not unique, y' = 3*y**(2/3) with y(0) = 0, the
            // constant solutions and the limits of the families are solutions besides the members found: the bug,
            // x**3 only, 0 lost)
            for w in rescued(&zero, y, &families, &conditions, &constant_sets, timeout)? {
                let candidate: Basic = equation(y, &w);
                if !known_solution(&candidate, &found)? {
                    found.push(candidate);
                }
            }
            // (the bug: y'' = 2*y*y' with y(0) = 0, y'(0) = 1 gave [], the equations of the constants of its family
            // -C1/tan(C1*(C2 + x)) not being solved; the theorem of Cauchy (Picard and Lindelöf) gives the problem a
            // solution, so that no solution found is no proof of none)
            if found.is_empty() && unique_solution(&zero, y, &conditions)? {
                return Err(not_applied(format!(
                    "the initial value problem {}, {} has a solution (its equation is analytic at the point), which was \
                     not found in {}",
                    ode,
                    shown_conditions(&conditions),
                    shown(solutions)
                )));
            }
        }
    }
    let mut result: Vec<Basic> = renumbered(&found, &taken)?;
    result.sort_by_cached_key(crate::core::sorting::sort_key);
    Ok(result)
}

/// Whether two explicit solutions are the same function (proved)
/// (`_same_solution`).
fn same_solution(a: &Basic, b: &Basic) -> PolyResult<bool> {
    if a == b {
        return Ok(true);
    }
    let (u, v) = (&a.args()[1], &b.args()[1]);
    if !crate::core::expr::is_expr(u) || !crate::core::expr::is_expr(v) || a.args()[0] != b.args()[0] {
        return Ok(false);
    }
    is_zero(&sub(u, v)?)
}

/// Whether `candidate` is one of the solutions `known` ([`same_solution`]).
fn known_solution(candidate: &Basic, known: &[Basic]) -> PolyResult<bool> {
    for s in known {
        if same_solution(candidate, s)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the conditions give `y, ..., y^(n-1)` at one finite point
/// (`_initial_value_problem`).
fn initial_value_problem(ode: &Basic, y: &Basic, conditions: &[Condition]) -> bool {
    let n: usize = ode_order(ode, y);
    let mut orders: Vec<usize> = conditions.iter().map(|c| c.order).collect();
    orders.sort_unstable();
    n >= 1
        && orders == (0..n).collect::<Vec<usize>>()
        && conditions.iter().all(|c| c.point == conditions[0].point)
        && !at_infinity(&conditions[0].point)
}

/// The powers of `e` with a fractional exponent of a base in `x`, each with its
/// exponent (`_radicals`).
fn radicals_of(e: &Basic, x: &Basic) -> Vec<(Basic, Rat)> {
    let mut found: Vec<(Basic, Rat)> = Vec::new();
    for n in e.preorder() {
        if !n.is_pow() || !n.args()[0].has(x) {
            continue;
        }
        if let Some(exponent) = fractional(&n.args()[1]) {
            found.push((n, exponent));
        }
    }
    found
}

/// The solutions with a radical `B**(p/q)` whose radicand vanishes at the point
/// `x0` of a condition to an order `m` which `q` divides replaced by the
/// analytic branches there: `B = (x - x0)**m*B1` with `B1(x0)` not zero,
/// `B**(p/q)` is `w*(x - x0)**(p*m/q)*B1**(p/q)` with `w**q = 1` near `x0`, each
/// checked against the equation and the conditions (the bug: `y*y' = x` with
/// `y(0) = 0` gave `+-sqrt(x**2)`, which is `+-Abs(x)` and not differentiable at
/// `0`; the solutions are `x` and `-x`). Rational radicands only
/// (`_analytic_branches`).
fn analytic_branches(
    found: Vec<Basic>,
    ode: &Basic,
    y: &Basic,
    conditions: &[Condition],
    seconds: Timeout,
) -> PolyResult<Vec<Basic>> {
    let x: Basic = variable(y)?;
    let points: Vec<&Basic> = conditions
        .iter()
        .map(|c| &c.point)
        .filter(|p| !at_infinity(p) && p.free_symbols().is_empty())
        .collect();
    if points.is_empty() {
        return Ok(found);
    }
    let nothing: Rule = HashMap::new();
    let mut out: Vec<Basic> = Vec::new();
    for s in found {
        let rhs: &Basic = &s.args()[1];
        let plain: bool = s.args()[0] == *y
            && crate::core::expr::is_expr(rhs)
            && !is_piecewise(rhs)
            && !has_parameter(rhs, &x);
        let branches: Option<Vec<Basic>> = if plain { branches_at(rhs, &x, &points)? } else { None };
        let Some(branches) = branches else {
            out.push(s);
            continue;
        };
        let mut checked: bool = false;
        for w in &branches {
            let candidate: Basic = equation(y, w);
            let mut satisfied: bool = true;
            for c in conditions {
                if holds(w, c, &x, &nothing)? != Some(true) {
                    satisfied = false;
                    break;
                }
            }
            if !satisfied
                || crate::solvers::ode::check_ode_solution(ode, &candidate, y, seconds, true)? != Some(true)
            {
                continue;
            }
            checked = true;
            if !known_solution(&candidate, &out)? {
                out.push(candidate);
            }
        }
        if !checked && !known_solution(&s, &out)? {
            out.push(s);
        }
    }
    Ok(out)
}

/// The analytic branches of [`analytic_branches`] of `u` (one radical vanishing
/// at a point), `None` when there is no such radical (`_branches_at`).
fn branches_at(u: &Basic, x: &Basic, points: &[&Basic]) -> PolyResult<Option<Vec<Basic>>> {
    for (node, exponent) in radicals_of(u, x) {
        let (p, q) = (crate::numbers::numer(&exponent), crate::numbers::denom(&exponent));
        let base: Basic = normal(&node.args()[0])?;
        for x0 in points {
            match at_point(&base, x, x0)? {
                Some(at) if is_zero(&at)? => {}
                _ => continue,
            }
            let (mut numerator, denominator) = crate::simplify::radsimp::fraction(&base)?;
            match at_point(&denominator, x, x0)? {
                Some(at) if !is_zero(&at)? => {}
                _ => return Ok(None),
            }
            let shift: Basic = sub(x, x0)?;
            let mut order: i64 = 0;
            while order < 24 {
                match at_point(&numerator, x, x0)? {
                    Some(value) if is_zero(&value)? => {}
                    _ => break,
                }
                numerator = normal(&div(&numerator, &shift)?)?;
                order += 1;
            }
            let order: Int = Int::from(order);
            if order == Int::ZERO || &order % &q != Int::ZERO {
                return Ok(None);
            }
            let rest: Basic = pow(&normal(&div(&numerator, &denominator)?)?, &node.args()[1])?;
            let power: Basic = pow(&shift, &Basic::integer(&p * (&order / &q)))?;
            let mut out: Vec<Basic> = Vec::new();
            let mut j: Int = Int::ZERO;
            while j < q {
                crate::timeout::check()?;
                // (exp(2*pi*I*j*p/q), 1 for j = 0)
                let turn: Basic = Basic::from_rational(exponent.clone() * Rat::from(Int::from(2) * &j));
                let unit: Basic = crate::functions::elementary::exponential::exp(&mul(&[
                    turn,
                    Basic::pi(),
                    Basic::imaginary_unit(),
                ])?)?;
                let branch: Basic = mul(&[unit, power.clone(), rest.clone()])?;
                let w: Basic = put(u, &one_rule(&node, &branch))?;
                if !out.contains(&w) {
                    out.push(w);
                }
                j += Int::ONE;
            }
            return Ok(Some(out));
        }
    }
    Ok(None)
}

/// The members of a family which share one `Piecewise` ([`data_cases`]).
struct Group {
    pairs: Vec<(Basic, Basic)>,
    /// The residual of the first member, when there is one condition.
    residual: Option<Basic>,
}

/// The member and the condition of `Piecewise((member, condition), (nan,
/// True))`, the condition free of `x` ([`where_conditions_hold`]).
fn conditional_member<'a>(rhs: &'a Basic, x: &Basic) -> Option<(&'a Basic, &'a Basic)> {
    let [first, second] = rhs.args() else {
        return None;
    };
    let fits: bool = is_piecewise(rhs)
        && is_nan(&second.args()[0])
        && is_true(&second.args()[1])
        && !first.args()[1].has(x)
        && crate::core::expr::is_expr(&first.args()[0]);
    if fits {
        Some((&first.args()[0], &first.args()[1]))
    } else {
        None
    }
}

/// The members which satisfy the conditions for some values of the data only
/// (`Piecewise((u, K), (nan, True))` of [`where_conditions_hold`]) put together:
/// two members whose residuals have a product which vanishes identically
/// (`sqrt(c**2) - c` and `-sqrt(c**2) - c`) share one `Piecewise`, the second
/// where the first fails; the isolated values of the data (symbols of the
/// conditions which are not in the equation) where a radicand of a member
/// vanishes at the point of a condition (the branch point: `c = 0` for
/// `sqrt(c**2 + x**2)`) or where a member is undefined get cases of their own,
/// first, with the problem solved again there (`_data_cases`).
fn data_cases(
    found: Vec<Basic>,
    solutions: &[Basic],
    ode: &Basic,
    zero: &Basic,
    y: &Basic,
    conditions: &[Condition],
    timeout: Timeout,
    cases: bool,
) -> PolyResult<Vec<Basic>> {
    use crate::functions::elementary::piecewise::piecewise;
    let x: Basic = variable(y)?;
    let mut groups: Vec<Group> = Vec::new();
    let mut plain: Vec<Basic> = Vec::new();
    for s in &found {
        let conditional: Option<(&Basic, &Basic)> = if s.args()[0] == *y {
            conditional_member(&s.args()[1], &x)
        } else {
            None
        };
        let Some((member, condition)) = conditional else {
            plain.push(s.clone());
            continue;
        };
        let residual: Option<Basic> = match conditions {
            [only] => condition_residual(member, only, &x)?,
            _ => None,
        };
        let mut joined: bool = false;
        for group in &mut groups {
            let open: bool = group.pairs.len() == 2 && is_false(&group.pairs[1].1);
            if let (true, Some(other), Some(residual)) = (open, &group.residual, &residual) {
                if is_zero(&normal(&mul(&[other.clone(), residual.clone()])?)?)? {
                    group.pairs[1] = (member.clone(), true_());
                    joined = true;
                    break;
                }
            }
        }
        if !joined {
            groups.push(Group {
                pairs: vec![(member.clone(), condition.clone()), (Basic::nan(), false_())],
                residual,
            });
        }
    }
    let in_equation: BTreeSet<Basic> = zero.free_symbols();
    let in_conditions: BTreeSet<Basic> = conditions.iter().flat_map(Condition::free_symbols).collect();
    let data: Vec<Basic> = by_name(in_conditions.difference(&in_equation).cloned());
    // (a member for every value of the data gets the cases where it is undefined: y' = y**2 with y(0) = c is
    // 1/(1/c - x), and 0 at c = 0)
    let (with_data, plain): (Vec<Basic>, Vec<Basic>) = plain.into_iter().partition(|s| {
        let rhs: &Basic = &s.args()[1];
        s.args()[0] == *y
            && crate::core::expr::is_expr(rhs)
            && !is_piecewise(rhs)
            && data.iter().any(|d| rhs.has(d))
    });
    groups.extend(with_data.iter().map(|s| Group {
        pairs: vec![(s.args()[1].clone(), true_())],
        residual: None,
    }));
    if groups.is_empty() {
        return Ok(found);
    }
    let points: Vec<Vec<(Basic, Basic)>> = data_points(&groups, &data, conditions, &x)?;
    let mut front: Vec<Vec<(Basic, Basic)>> = vec![Vec::new(); groups.len()];
    let mut extra: Vec<Vec<(Basic, Basic)>> = Vec::new();
    for point in &points {
        let rule: Rule = mapping(point);
        let there: Vec<Condition> = conditions
            .iter()
            .map(|c| c.replaced(&rule))
            .collect::<PolyResult<_>>()?;
        let solved: Vec<Basic> = apply(solutions, ode, y, &there, timeout, cases)?;
        if solved
            .iter()
            .any(|s| s.args()[0] != *y || !crate::core::expr::is_expr(&s.args()[1]))
        {
            return Err(not_applied(format!(
                "the conditions at {} give implicit solutions {}",
                shown_point(point),
                shown(&solved)
            )));
        }
        let condition: Basic = crate::special_values::point_condition(point)?;
        for j in 0..solved.len().max(groups.len()) {
            let value: Basic = solved.get(j).map_or_else(Basic::nan, |s| s.args()[1].clone());
            match front.get_mut(j) {
                Some(pairs) => pairs.push((value, condition.clone())),
                None => extra.push(vec![(value, condition.clone()), (Basic::nan(), true_())]),
            }
        }
    }
    let mut out: Vec<Basic> = plain;
    for (mut pairs, group) in front.into_iter().zip(groups) {
        pairs.extend(group.pairs.into_iter().filter(|(_, k)| !is_false(k)));
        if !pairs.last().is_some_and(|(_, k)| is_true(k)) {
            pairs.push((Basic::nan(), true_()));
        }
        out.push(equation(y, &piecewise(&pairs)?));
    }
    for pairs in extra {
        out.push(equation(y, &piecewise(&pairs)?));
    }
    Ok(out)
}

/// A point as Python prints its dictionary.
fn shown_point(point: &[(Basic, Basic)]) -> String {
    let texts: Vec<String> = point.iter().map(|(k, v)| format!("{}: {}", k, v)).collect();
    format!("{{{}}}", texts.join(", "))
}

/// The isolated values of the data which get cases of their own in
/// [`data_cases`]: the branch points of the members at the points of the
/// conditions and the points where a member is undefined.
fn data_points(
    groups: &[Group],
    data: &[Basic],
    conditions: &[Condition],
    x: &Basic,
) -> PolyResult<Vec<Vec<(Basic, Basic)>>> {
    let seconds: Timeout = Some(ZERO_SECONDS * 5.0);
    let mut points: Vec<Vec<(Basic, Basic)>> = Vec::new();
    let known = |points: &[Vec<(Basic, Basic)>], point: &[(Basic, Basic)]| {
        let wanted: Rule = mapping(point);
        points.iter().any(|p| mapping(p) == wanted)
    };
    for (member, _) in groups.iter().flat_map(|g| &g.pairs).filter(|(e, _)| !is_nan(e)) {
        let not_found = || {
            not_applied(format!(
                "the branch points of {} in the data {} are not found",
                member,
                shown(data)
            ))
        };
        for (node, _) in radicals_of(member, x) {
            for c in conditions.iter().filter(|c| !at_infinity(&c.point)) {
                let Some(at) = at_point(&node.args()[0], x, &c.point)? else {
                    return Err(not_applied(format!(
                        "the radicand of {} at {} is not found",
                        member, c.point
                    )));
                };
                let inside: Vec<&Basic> = data.iter().filter(|s| at.has(s)).collect();
                let Some(datum) = inside.first() else {
                    continue;
                };
                if inside.len() > 1 || at.free_symbols().iter().any(|s| !data.contains(s)) {
                    return Err(not_found());
                }
                let Some(zeros) = attempt(seconds, || {
                    crate::solvers::solvers::solve_equation_cases(&at, datum, false)
                })?
                .flatten() else {
                    return Err(not_found());
                };
                for v in zeros {
                    let point: Vec<(Basic, Basic)> = vec![((*datum).clone(), v)];
                    if !point[0].1.has(x) && !known(&points, &point) {
                        points.push(point);
                    }
                }
            }
        }
        for point in crate::special_values::special_points(member, data, &[], seconds)? {
            if point.iter().any(|(_, v)| v.has(x)) || known(&points, &point) {
                continue;
            }
            if undefined_at(member, &point)? {
                points.push(point);
            }
        }
    }
    Ok(points)
}

/// `u` with its indefinite integrals `Integral(f(x), x)` (left by the solver)
/// written `Integral(f(t), (t, x0, x))` from the first point `x0` of the
/// conditions where `f` is defined: the two differ by a constant, which the
/// constants of the solution take up, and the definite integral is the same
/// function wherever it is evaluated (the indefinite one is a function up to
/// a constant only). The integral is evaluated when it has a closed form;
/// `None` when no point fits (`_definite_integrals`).
fn definite_integrals(u: &Basic, x: &Basic, conditions: &[Condition]) -> PolyResult<Option<Basic>> {
    match definite_rule(u, x, conditions)? {
        None => Ok(None),
        Some(rule) if rule.is_empty() => Ok(Some(u.clone())),
        Some(rule) => Ok(Some(put(u, &rule)?)),
    }
}

/// The indefinite integrals of `u` with their definite integrals of
/// [`definite_integrals`] (the same for the same integral in every component
/// of the solution of a system); `None` when no point fits
/// (`_definite_rule`).
fn definite_rule(u: &Basic, x: &Basic, conditions: &[Condition]) -> PolyResult<Option<Rule>> {
    use crate::integrals::integral::{doit, integral, parts};
    let mut rule: Rule = HashMap::new();
    for node in u.preorder() {
        if !matches!(node.head(), Head::Integral) || rule.contains_key(&node) {
            continue;
        }
        let (function, variable, bounds) = parts(&node);
        if bounds.is_some() || variable != x {
            continue;
        }
        let mut base: Option<&Basic> = None;
        for c in conditions {
            if at_infinity(&c.point) || undefined_at(function, &vec![(x.clone(), c.point.clone())])? {
                continue;
            }
            base = Some(&c.point);
            break;
        }
        let Some(base) = base else {
            return Ok(None);
        };
        let t: Basic = dummy("t");
        let definite: Basic = integral(&put(function, &one_rule(x, &t))?, &t, Some((base, x)))?;
        let done: Option<Basic> = attempt(Some(ZERO_SECONDS), || doit(&definite))?;
        let value: Basic = done.filter(|d| !has_integral(d) && !undefined(d)).unwrap_or(definite);
        rule.insert(node.clone(), value);
    }
    Ok(Some(rule))
}

/// (`_equation`)
fn as_equation(b: Basic) -> R {
    if is_eq(&b) {
        return Ok(b);
    }
    Err(PolyError::Type(format!("an equation is expected, got {}", b)))
}

/// The relation `relation = 0` written as the solution it comes from (`Eq(F,
/// G)` with the constants substituted) (`_relation_equation`).
fn relation_equation(relation: &Basic, solution: &Basic) -> R {
    let lhs: &Basic = &solution.args()[0];
    Ok(equation(lhs, &normal(&sub(lhs, relation)?)?))
}

// ---------------------------------------------------------------------------
// systems

/// The conditions of `ics` on the functions of a system, written as SymPy's
/// `dsolve` takes them (`x(0)`, `y(t).diff(t).subs(t, 0)`), with the index of
/// their function; `ValueError` for a condition on none of them
/// (`system_conditions`).
pub fn system_conditions(ics: &Conditions, functions: &[Basic]) -> PolyResult<Vec<(usize, Condition)>> {
    let mut found: Vec<(usize, Condition)> = Vec::new();
    for pair in ics {
        let Some(i) = functions.iter().position(|f| has_function(&pair.0, f)) else {
            return Err(PolyError::Value(format!(
                "{} is not a condition on {}",
                pair.0,
                shown(functions)
            )));
        };
        found.push((
            i,
            initial_conditions(std::slice::from_ref(pair), &functions[i])?.remove(0),
        ));
    }
    Ok(found)
}

/// The solutions of a system of ordinary differential equations which satisfy
/// the conditions `ics` (SymPy's format, [`system_conditions`]), from its
/// families of solutions (those of `solve_ode_system`, an `Eq(f(x), ...)` for
/// each function): the constants of the families are solved for as in
/// [`apply_conditions`], by linear algebra with the cases of the parameters
/// for a family affine in its constants (the solutions of a linear system), by
/// the native `solve_system` otherwise. The indefinite integrals become
/// definite integrals from the point of the first condition where they are
/// defined, the same in every component. The constants which the conditions
/// leave free are kept, renamed `C1, C2, ...`.
///
/// `[]` when no family satisfies the conditions (for a linear system a
/// proof); `NotImplementedError` when they cannot be applied (a family given
/// by relations, a limit not found) or a result fails the check of the
/// conditions (`apply_system_conditions`).
pub fn apply_system_conditions(
    families: &[Vec<Basic>],
    equations: &[Basic],
    functions: &[Basic],
    ics: &Conditions,
    timeout: Timeout,
    cases: bool,
) -> PolyResult<Vec<Vec<Basic>>> {
    let x: Basic = variable(&functions[0])?;
    let indexed: Vec<(usize, Condition)> = system_conditions(ics, functions)?;
    if indexed.is_empty() {
        return Ok(families.to_vec());
    }
    let unsided: Vec<Condition> = indexed.iter().map(|(_, c)| c.clone()).collect();
    let conditions: Vec<Condition> = with_sides(&unsided);
    let indexed: Vec<(usize, Condition)> = indexed
        .iter()
        .map(|(i, _)| *i)
        .zip(conditions.iter().cloned())
        .collect();
    if families.is_empty() {
        return Err(not_applied(
            "no solution of the system was found to apply the conditions to".to_string(),
        ));
    }
    let mut in_equations: BTreeSet<Basic> = equations.iter().flat_map(|e| e.free_symbols()).collect();
    in_equations.remove(&x);
    let in_conditions: BTreeSet<Basic> = conditions.iter().flat_map(Condition::free_symbols).collect();
    let aside: Vec<(Basic, Basic)> = kept_aside(&in_conditions, &in_equations);
    if !aside.is_empty() {
        let (out, back): (Rule, Rule) = (mapping(&aside), swapped(&aside));
        let mut renamed: Vec<(Basic, Basic)> = Vec::new();
        for (key, value) in ics {
            renamed.push((xreplace_evaluated(key, &out)?, put(value, &out)?));
        }
        let kept: Vec<Vec<Basic>> = apply_system_conditions(families, equations, functions, &renamed, timeout, cases)?;
        return kept
            .iter()
            .map(|family| {
                family
                    .iter()
                    .map(|s| as_equation(xreplace_evaluated(s, &back)?))
                    .collect()
            })
            .collect();
    }
    let given: BTreeSet<Basic> = in_equations.union(&in_conditions).cloned().collect();
    let taken: BTreeSet<String> = names_of(&given, &x);
    let parameters: Vec<Basic> = by_name(given.iter().cloned());
    let mut found: Vec<Vec<Basic>> = Vec::new();
    for family in families {
        let explicit: bool = family.len() == functions.len()
            && family
                .iter()
                .zip(functions)
                .all(|(s, f)| s.args()[0] == *f && !functions.iter().any(|g| has_function(&s.args()[1], g)));
        if !explicit {
            return Err(not_applied(format!(
                "the conditions cannot be applied to the relations {}",
                shown(family)
            )));
        }
        let components: Vec<Basic> = family.iter().map(|s| s.args()[1].clone()).collect();
        let mut constants: Vec<Basic> = Vec::new();
        for u in &components {
            for c in constants_of(u, &given) {
                if !constants.contains(&c) {
                    constants.push(c);
                }
            }
        }
        constants.sort_by_key(constant_index);
        let mut rule: Rule = HashMap::new();
        for u in &components {
            let Some(more) = definite_rule(u, &x, &conditions)? else {
                return Err(not_applied(format!(
                    "the conditions {} could not be applied to {}",
                    shown_conditions(&conditions),
                    shown(family)
                )));
            };
            rule.extend(more);
        }
        let components: Vec<Basic> = components.iter().map(|u| put(u, &rule)).collect::<PolyResult<_>>()?;
        for values in system_cases(&components, &constants, &indexed, &x, &parameters, cases, timeout)? {
            let members: Vec<Basic> = functions.iter().zip(&values).map(|(f, v)| equation(f, v)).collect();
            for (i, c) in &indexed {
                if !check_cases(&values[*i], std::slice::from_ref(c), &x, &parameters, &constants)? {
                    return Err(not_applied(format!(
                        "a solution of the conditions failed the check: {}",
                        shown(&members)
                    )));
                }
            }
            if !found.contains(&members) {
                found.push(members);
            }
        }
    }
    found.iter().map(|family| renumbered_family(family, &taken)).collect()
}

/// The members of the family `components` which satisfy the conditions: one
/// family with the cases of the parameters (the same in every component) when
/// it is affine in the constants, several otherwise; `NotImplementedError`
/// when the conditions are not applied (`_system_cases`).
fn system_cases(
    components: &[Basic],
    constants: &[Basic],
    indexed: &[(usize, Condition)],
    x: &Basic,
    parameters: &[Basic],
    cases: bool,
    seconds: Timeout,
) -> PolyResult<Vec<Vec<Basic>>> {
    // (the linear systems write the cases of the parameters in the factors of the fundamental matrix)
    let mut branch_lists: Vec<Vec<(Basic, Basic)>> = Vec::new();
    for u in components {
        branch_lists.push(parameter_branches(&folded(u)?, x, constants));
    }
    // (the cases of the parameters are those of the components which have them, the same in each)
    let mut signature: Option<Vec<Basic>> = None;
    for branches in branch_lists.iter().filter(|b| b.len() > 1) {
        let conditions: Vec<Basic> = branches.iter().map(|(_, c)| c.clone()).collect();
        if signature.as_ref().is_some_and(|known| *known != conditions) {
            return Err(not_applied(
                "the components of the family have different cases of the parameters".to_string(),
            ));
        }
        signature = Some(conditions);
    }
    let signature: Vec<Basic> = signature.unwrap_or_else(|| vec![true_()]);
    let mut pairs: Vec<Vec<(Basic, Basic)>> = vec![Vec::new(); components.len()];
    let mut earlier: Vec<Basic> = Vec::new();
    for (k, branch_condition) in signature.iter().enumerate() {
        let values: Vec<Basic> = branch_lists
            .iter()
            .map(|b| b[if b.len() > 1 { k } else { 0 }].0.clone())
            .collect();
        let parts: Vec<Option<Vec<Basic>>> = values
            .iter()
            .map(|v| affine_parts(v, constants))
            .collect::<PolyResult<_>>()?;
        let Some(parts) = parts.into_iter().collect::<Option<Vec<Vec<Basic>>>>() else {
            if signature.len() > 1 {
                return Err(not_applied(
                    "a family with cases which is not affine in its constants".to_string(),
                ));
            }
            return system_members(&values, constants, indexed, x, seconds);
        };
        let on_parts: Vec<(&[Basic], &Condition)> = indexed.iter().map(|(i, c)| (parts[*i].as_slice(), c)).collect();
        // (with the cases of symbolic exponents and rates: X' = -a*X with X(oo) = 0 raised)
        let Some(alternatives) = condition_alternatives(&on_parts, x, cases)? else {
            for (i, c) in indexed {
                if condition_rows(&parts[*i], c, x)?.is_none() {
                    return Err(not_applied(format!(
                        "the condition {} could not be applied to {}",
                        c.repr(),
                        values[*i]
                    )));
                }
            }
            let all: Vec<Condition> = indexed.iter().map(|(_, c)| c.clone()).collect();
            return Err(not_applied(format!(
                "the conditions {} could not be applied to {}",
                shown_conditions(&all),
                shown(&values)
            )));
        };
        for (index, (exponent_case, rows)) in alternatives.iter().enumerate() {
            let last: bool = index + 1 == alternatives.len();
            for (assignment, condition) in linear_cases(rows, constants, parameters, cases, seconds)? {
                if shadowed(&condition, &earlier) {
                    continue;
                }
                let here: Basic = case_condition(branch_condition, exponent_case, condition, last);
                if is_false(&here) || impossible(&here)? {
                    continue;
                }
                let substituted: Option<Rule> = assignment.map(|a| mapping(&a));
                for (i, v) in values.iter().enumerate() {
                    let mut value: Basic = match &substituted {
                        None => Basic::nan(),
                        Some(rule) => normal_component(&put(v, rule)?, constants)?,
                    };
                    if !last && substituted.is_some() {
                        value = at_points_of(&value, exponent_case)?;
                    }
                    pairs[i].push((value, here.clone()));
                }
            }
        }
        earlier.push(branch_condition.clone());
    }
    let joined: Vec<Option<Basic>> = pairs.into_iter().map(combined).collect::<PolyResult<_>>()?;
    Ok(joined.into_iter().collect::<Option<Vec<Basic>>>().into_iter().collect())
}

/// `u` with its `Piecewise` factors made one `Piecewise` (`_folded`).
fn folded(u: &Basic) -> R {
    if !has_piecewise(u) {
        return Ok(u.clone());
    }
    let found: Option<Basic> = attempt(Some(SIMPLIFY_SECONDS), || {
        crate::functions::elementary::piecewise::piecewise_fold(u, None)
    })?;
    Ok(found.filter(crate::core::expr::is_expr).unwrap_or_else(|| u.clone()))
}

/// The members of a family not affine in its constants which satisfy the
/// conditions, by the native `solve_system` (`_system_members`).
fn system_members(
    values: &[Basic],
    constants: &[Basic],
    indexed: &[(usize, Condition)],
    x: &Basic,
    seconds: Timeout,
) -> PolyResult<Vec<Vec<Basic>>> {
    let mut equations: Vec<Basic> = Vec::new();
    for (i, c) in indexed {
        let Some(at) = at_point(&derivative(&values[*i], x, c.order)?, x, &c.point)? else {
            return Err(not_applied(format!(
                "the condition {} could not be applied to {}",
                c.repr(),
                values[*i]
            )));
        };
        equations.push(sub(&at, &c.value)?);
    }
    if constants.is_empty() {
        return Ok(if all_zero(&equations)? {
            vec![values.to_vec()]
        } else {
            Vec::new()
        });
    }
    let Some(solved) = solved_constants(&equations, constants, seconds)? else {
        return Err(not_applied(format!(
            "the conditions could not be solved for the constants of {}",
            shown(values)
        )));
    };
    let mut out: Vec<Vec<Basic>> = Vec::new();
    for assignment in solved {
        if assignment.iter().any(|(_, v)| undefined(v) || has_piecewise(v)) {
            continue;
        }
        let rule: Rule = mapping(&assignment);
        let member: Vec<Basic> = values.iter().map(|v| put(v, &rule)).collect::<PolyResult<_>>()?;
        if member.iter().any(undefined) {
            continue;
        }
        let mut symbols: BTreeSet<Basic> = member.iter().flat_map(|m| m.free_symbols()).collect();
        symbols.remove(x);
        let there: Rule = sample(&by_name(symbols), 5)?;
        let mut refuted: bool = false;
        for (i, c) in indexed {
            if holds(&member[*i], c, x, &there)? == Some(false) {
                refuted = true;
                break;
            }
        }
        if !refuted && !out.contains(&member) {
            out.push(member);
        }
    }
    Ok(out)
}

/// A component of the solution of a system with the coefficient of each
/// constant in lowest terms (no factor dropped: the constants are shared by
/// the components) (`_normal_component`).
fn normal_component(u: &Basic, constants: &[Basic]) -> R {
    let Some(parts) = affine_parts(u, constants)? else {
        return Ok(u.clone());
    };
    let mut total: Basic = Basic::zero();
    for (j, p) in parts.iter().enumerate() {
        if *p == Basic::zero() {
            continue;
        }
        let q: Basic = normal(p)?;
        let term: Basic = if j == 0 {
            q
        } else {
            mul(&[constants[j - 1].clone(), q])?
        };
        total = add(&[total, term])?;
    }
    Ok(total)
}

/// The constants of a family named `C1, C2, ...` in the order of their
/// indices, skipping the names of the problem, the same in every component
/// (`_renumbered_family`).
fn renumbered_family(family: &[Basic], taken: &BTreeSet<String>) -> PolyResult<Vec<Basic>> {
    let mut constants: Vec<Basic> = Vec::new();
    for s in family {
        for c in constants_in(s, taken) {
            if !constants.contains(&c) {
                constants.push(c);
            }
        }
    }
    constants.sort_by_key(constant_index);
    let rule: Rule = numbering(constants, taken);
    family
        .iter()
        .map(|s| as_equation(xreplace_evaluated(s, &rule)?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::basic::UndefinedFunction;
    use std::sync::Arc;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    fn at(name: &str, argument: &Basic) -> Basic {
        Arc::new(UndefinedFunction::new(name, None, &[]))
            .apply(vec![argument.clone()])
            .unwrap()
    }

    #[test]
    fn rounding_as_python() {
        assert_eq!(
            [0.5, 1.5, 2.5, -0.5, -1.5, 2.6, -2.6].map(rounded),
            [0, 2, 2, 0, -2, 3, -3]
        );
    }

    #[test]
    fn conditions_are_parsed() {
        let x: Basic = symbol("x");
        let y: Basic = at("y", &x);
        let slope: Basic =
            crate::core::function::subs_node(&derivative(&y, &x, 2).unwrap(), vec![x.clone()], vec![Basic::pi()]);
        let ics: Vec<(Basic, Basic)> = vec![
            (at("y", &Basic::zero()), Basic::one()),
            (slope, Basic::int(3)),
            (at("y", &Basic::oo()), Basic::zero()),
        ];
        let found: Vec<Condition> = initial_conditions(&ics, &y).unwrap();
        assert_eq!(
            shown_conditions(&found),
            "[Condition(point=0, order=0, value=1), Condition(point=pi, order=2, value=3), \
             Condition(point=oo, order=0, value=0)]"
        );
        assert!(matches!(
            initial_conditions(&[(y.clone(), Basic::one())], &y),
            Err(PolyError::Value(_))
        ));
        assert!(matches!(
            initial_conditions(&[(at("z", &Basic::zero()), Basic::one())], &y),
            Err(PolyError::Value(_))
        ));
    }

    #[test]
    fn families_are_joined() {
        // 2*n and 2*n + 1 are the integers
        let k: Basic = symbol("k");
        let of = |v: i64| Restriction::family(&k, Basic::int(v), Basic::int(2), true_());
        let found: Vec<Restriction> = merged(&[of(0), of(1)]).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].condition().unwrap().to_string(), "Contains(k, Integers)");
        // exp(I*pi*k) on the even and on the odd integers
        let whole: Restriction = found[0].clone();
        let i_pi_k: Basic = mul(&[Basic::imaginary_unit(), Basic::pi(), k.clone()]).unwrap();
        let e: Basic = crate::functions::elementary::exponential::exp(&i_pi_k).unwrap();
        assert_eq!(whole.split_factor(std::slice::from_ref(&e)).unwrap(), Int::from(2));
        let values: Vec<String> = whole
            .classes(&Int::from(2))
            .unwrap()
            .iter()
            .map(|c| c.apply(&e).unwrap().to_string())
            .collect();
        assert_eq!(values, ["1", "-1"]);
    }

    fn parsed_function() -> (Basic, Basic) {
        let x: Basic = symbol("x");
        let y: Basic = at("y", &x);
        (x, y)
    }

    fn applied(u: &Basic, ode: &Basic, ics: &Conditions) -> PolyResult<Vec<String>> {
        let (_, y) = parsed_function();
        let found: Vec<Basic> = apply_conditions(&[equation(&y, u)], ode, &y, ics, Some(10.0), true)?;
        Ok(found.iter().map(|s| s.args()[1].to_string()).collect())
    }

    #[test]
    fn eigenvalues_are_a_family_of_integers() {
        // y'' + k**2*y = 0 with y(0) = y(pi) = 0
        let (x, y) = parsed_function();
        let k: Basic = symbol("k");
        let (c1, c2): (Basic, Basic) = (symbol("C1"), symbol("C2"));
        let kx: Basic = mul(&[k.clone(), x.clone()]).unwrap();
        let sin: Basic = crate::functions::elementary::trigonometric::sin(&kx).unwrap();
        let cos: Basic = crate::functions::elementary::trigonometric::cos(&kx).unwrap();
        let u: Basic = add(&[mul(&[c1, sin]).unwrap(), mul(&[c2, cos]).unwrap()]).unwrap();
        let square: Basic = pow(&k, &Basic::int(2)).unwrap();
        let ode: Basic = add(&[derivative(&y, &x, 2).unwrap(), mul(&[square, y.clone()]).unwrap()]).unwrap();
        let ics: Vec<(Basic, Basic)> = vec![
            (at("y", &Basic::zero()), Basic::zero()),
            (at("y", &Basic::pi()), Basic::zero()),
        ];
        assert_eq!(
            applied(&u, &ode, &ics).unwrap(),
            ["Piecewise((C1*sin(k*x), Contains(k, Integers)), (0, True))"]
        );
    }

    #[test]
    fn conditions_at_singular_points_and_outside_the_family() {
        let (x, y) = parsed_function();
        let (c1, c2): (Basic, Basic) = (symbol("C1"), symbol("C2"));
        let slope: Basic = derivative(&y, &x, 1).unwrap();
        // C1/x + C2*x with y(0) = 0 and y(1) = 1: C1 = 0 by the limit at 0
        let u: Basic = add(&[div(&c1, &x).unwrap(), mul(&[c2, x.clone()]).unwrap()]).unwrap();
        let ode: Basic = add(&[
            mul(&[pow(&x, &Basic::int(2)).unwrap(), derivative(&y, &x, 2).unwrap()]).unwrap(),
            mul(&[x.clone(), slope.clone()]).unwrap(),
            neg(&y).unwrap(),
        ])
        .unwrap();
        let ics: Vec<(Basic, Basic)> = vec![
            (at("y", &Basic::zero()), Basic::zero()),
            (at("y", &Basic::one()), Basic::one()),
        ];
        assert_eq!(applied(&u, &ode, &ics).unwrap(), ["x"]);
        // y' = y**2 with y(0) = 0: the limit of 1/(-C1 - x) as C1 grows
        let u: Basic = div(&Basic::one(), &neg(&add(&[c1, x]).unwrap()).unwrap()).unwrap();
        let ode: Basic = sub(&slope, &pow(&y, &Basic::int(2)).unwrap()).unwrap();
        let zero: Vec<(Basic, Basic)> = vec![(at("y", &Basic::zero()), Basic::zero())];
        assert_eq!(applied(&u, &ode, &zero).unwrap(), ["0"]);
        // no solution to apply the conditions to
        assert!(matches!(
            apply_conditions(&[], &ode, &y, &zero, Some(10.0), true),
            Err(PolyError::NotImplemented(_))
        ));
    }
}
