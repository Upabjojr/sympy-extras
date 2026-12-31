//! Port of `sympy_extras/integrals/elliptic.py`: definite integrals of
//! `R(x) * P(x)**(+-1/2)` with `P` of degree three or four, reduced to
//! Legendre's normal form `R(s) / sqrt(s (1 - s) (1 - m s))` on `(0, 1)`
//! by the substitution of the cell between the real roots, the cosine
//! map of a complex pair, or the tangent map of two pairs, then
//! integrated in `K`, `E`, `F`, `Pi` and elementary terms.
//!
//! The even-odd split of the cosine map mirrors a pole of `R` at `t_p` to
//! `-t_p`: both parts have the pole `s_p = 1 - t_p^2`, on both sides of `t
//! = 0`. On a range which holds the mirror image `-t_p` and not the pole,
//! the integrals of the two parts diverge and their sum does not: the
//! value is the sum of their finite parts, in which the boundary terms
//! `sqrt(W)/D^(k-1)` of the reduction of a multiple pole are the same
//! functions on both sides of `s_p` and the simple pole left is Cauchy's
//! principal value, for the third kind (DLMF 19.7.8 with the principal
//! value of `R_C`, 19.2.20, for `n sin^2(phi) > 1`, `n > 1 > m > 0`)
//!
//! ```text
//! Pi(n; phi | m) = F(phi | m) - Pi(m/n; phi | m)
//!     + sqrt(n/((n - 1)(n - m))) log((sqrt(n (1 - u)(1 - m u)) + sqrt((n - 1)(n - m) u))
//!                                    /sqrt((n u - 1)(n - m u))),    u = sin^2(phi),
//! ```
//!
//! (`Pi(n | m) = K(m) - Pi(m/n | m)` for the complete integral) and for the
//! elementary odd part the logarithm of the absolute value. The singular
//! terms cancel in the sum, an antiderivative of a function which is
//! regular at `-t_p`, and the rest is the same function on both sides.
//! The same real forms are used at two points beyond a pole which lies
//! below the range.

#![allow(clippy::too_many_arguments, clippy::type_complexity, clippy::mutable_key_type)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::evalf::{numeric_value, parts, real_rat, Complex, Real};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::ellipticfractions::{
    coefficients, constant_field, constant_signature, factor_list_, fresh, get, gives_up, sign_on_interval, top,
    zeros_on_interval, AlgebraicRoot, ConstantSignature, Fractions, Mirror, Placeholders, VARIES,
};
use crate::numbers::{denom, numer, Int, Rat};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn half() -> Basic {
    Basic::from_rational(crate::numbers::rat(1, 2))
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn pwi(a: &Basic, k: i64) -> R {
    pw(a, &int(k))
}
fn sqrt(a: &Basic) -> R {
    pw(a, &half())
}
/// A product built from the left as Python's `a * b * c` (`Mul` of two
/// factors distributes a number over a sum).
fn chain(v: &[Basic]) -> R {
    let mut result: Basic = v[0].clone();
    for factor in &v[1..] {
        result = m2(&result, factor)?;
    }
    Ok(result)
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn func(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}
fn apply(f: Function, args: &[Basic]) -> R {
    crate::core::function::rebuild_evaluated(&Basic::new(Head::Function(f), args.to_vec()), args.to_vec())
}
fn asin(a: &Basic) -> R {
    apply(Function::Asin, std::slice::from_ref(a))
}
fn abs_(a: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(a)
}
fn log(a: &Basic) -> R {
    crate::functions::elementary::exponential::log(a)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::derivative(e, x)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}
fn replaced_plain(e: &Basic, rule: &[(Basic, Basic)]) -> Basic {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    e.xreplace(&map)
}
fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
fn is_neg_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}
fn pi() -> Basic {
    Basic::pi()
}
fn is_dummy(e: &Basic) -> bool {
    matches!(e.head(), Head::Dummy(_, _))
}
fn free(e: &Basic) -> Vec<Basic> {
    let mut v: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    v.sort_by_cached_key(crate::core::sorting::sort_key);
    v
}
fn is_polynomial(e: &Basic, s: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(s),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true)
}
fn is_rational_function(e: &Basic, s: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(s), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}
fn rel(op: RelOp, a: &Basic, b: &Basic) -> R {
    use crate::core::relational as r;
    match op {
        RelOp::Gt => r::gt(a, b),
        RelOp::Ge => r::ge(a, b),
        RelOp::Lt => r::lt(a, b),
        RelOp::Le => r::le(a, b),
        RelOp::Eq => r::eq(a, b),
        RelOp::Ne => r::ne(a, b),
    }
}
fn relop(e: &Basic) -> Option<RelOp> {
    match e.head() {
        Head::Relational(op) => Some(*op),
        _ => None,
    }
}
fn positive_dummy(name: &str) -> Basic {
    fresh(name, &[(Predicate::positive, true)])
}
fn real_dummy(name: &str) -> Basic {
    fresh(name, &[(Predicate::real, true)])
}

fn budget() -> Option<f64> {
    crate::settings::settings().timeout.map(|t| t / 4.0)
}

/// `ask` with the numeric values of the dummies decided numerically and the
/// symbols with assumptions answered on plain symbols (`_ask`). A query on
/// one parameter restricted to an interval with rational ends, and on the
/// radicals `A` with a fact `Eq(A**2, N)`, is decided by the real roots of
/// polynomials in the parameter ([`decide_on_interval`]), which costs
/// nothing next to the CAD in the parameter and the radicals.
fn ask_(query: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    if matches!(query.head(), Head::BooleanTrue) {
        return Ok(Some(true));
    }
    if matches!(query.head(), Head::BooleanFalse) {
        return Ok(Some(false));
    }
    if EXCEPTIONAL.with(|stack| stack.borrow().is_empty()) {
        return asked(query, assumptions);
    }
    // the answers of a call of elliptic_integral, which asks the place of
    // a pole against a range for both ends, and again for every power of
    // a multiple pole (a hundred questions, a dozen different ones)
    let key: AnswerKey = AnswerKey {
        query: query.clone(),
        under: assumptions.to_vec(),
    };
    let known: Option<Option<bool>> =
        EXCEPTIONAL.with(|stack| stack.borrow().last().and_then(|frame| frame.answers.get(&key).cloned()));
    if let Some(answer) = known {
        return Ok(answer);
    }
    let answer: Option<bool> = asked(query, assumptions)?;
    EXCEPTIONAL.with(|stack| {
        if let Some(frame) = stack.borrow_mut().last_mut() {
            frame.answers.insert(key, answer);
        }
    });
    Ok(answer)
}

/// [`ask_`], computed (`_asked`).
fn asked(query: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    let (values, rest) = numeric_values(assumptions);
    let symbols: Vec<Basic> = free(query);
    if !values.is_empty() && !symbols.is_empty() && symbols.iter().all(|s| values.iter().any(|(k, _)| k == s)) {
        return decide_numerically(query, &values);
    }
    if let Some(decided) = decide_on_interval(query, &rest)? {
        return Ok(decided.answer);
    }
    let plain: Vec<(Basic, Basic)> = crate::integrals::conditions::plain_symbols(&symbols);
    if plain.is_empty() {
        let found = crate::timeout::attempt_within(budget(), || crate::assumptions::ask::ask(query, &rest, None))?;
        return Ok(found.flatten());
    }
    let on_plain: Basic = replaced(query, &plain)?;
    let facts: Vec<Basic> = crate::integrals::conditions::with_symbol_facts(&rest, &symbols, &plain)?;
    let found = crate::timeout::attempt_within(budget(), || crate::assumptions::ask::ask(&on_plain, &facts, None))?;
    Ok(found.flatten())
}

/// A question of [`ask_`] under its assumptions, the key of the answers
/// of a call of [`elliptic_integral`].
#[derive(PartialEq, Eq, Hash)]
struct AnswerKey {
    query: Basic,
    under: Vec<Basic>,
}

/// The points of the parameter which the decisions of a call of
/// [`elliptic_integral`] left out: the value holds off them. And the
/// `answers` of [`ask_`] in that call, by the question and the
/// assumptions; and whether the points at which the value is not defined
/// are all among them (`settled`) (`_Exceptional`).
struct ExceptionalFrame {
    settled: bool,
    conditions: Vec<Basic>,
    answers: HashMap<AnswerKey, Option<bool>>,
}

thread_local! {
    /// the collectors of the calls of [`elliptic_integral`] under way
    /// (`_EXCEPTIONAL`, the `_Exceptional` collectors)
    static EXCEPTIONAL: RefCell<Vec<ExceptionalFrame>> = const { RefCell::new(Vec::new()) };
}

/// The collector of a call of [`elliptic_integral`], taken off the stack
/// when the call is left (by an error too).
struct Exceptional;

impl Exceptional {
    fn open() -> Exceptional {
        EXCEPTIONAL.with(|stack| {
            stack.borrow_mut().push(ExceptionalFrame {
                settled: true,
                conditions: Vec::new(),
                answers: HashMap::new(),
            })
        });
        Exceptional
    }

    fn conditions(&self) -> Vec<Basic> {
        EXCEPTIONAL.with(|stack| {
            stack
                .borrow()
                .last()
                .map(|frame| frame.conditions.clone())
                .unwrap_or_default()
        })
    }

    fn settled(&self) -> bool {
        EXCEPTIONAL.with(|stack| stack.borrow().last().is_some_and(|frame| frame.settled))
    }
}

/// Whether a call of [`elliptic_integral`] is under way.
fn collecting() -> bool {
    EXCEPTIONAL.with(|stack| !stack.borrow().is_empty())
}

/// Sets `settled` in the collector of the call under way, when there is
/// one.
fn set_settled(settled: bool) {
    EXCEPTIONAL.with(|stack| {
        if let Some(frame) = stack.borrow_mut().last_mut() {
            frame.settled = settled;
        }
    });
}

/// Leaves the `points` of the parameter out of the value of the call under
/// way.
fn leave_out(parameter: &Basic, points: &[Basic]) -> PolyResult<()> {
    for point in points {
        let condition: Basic = rel(RelOp::Ne, parameter, point)?;
        EXCEPTIONAL.with(|stack| {
            if let Some(frame) = stack.borrow_mut().last_mut() {
                if !frame.conditions.contains(&condition) {
                    frame.conditions.push(condition);
                }
            }
        });
    }
    Ok(())
}

impl Drop for Exceptional {
    fn drop(&mut self) {
        EXCEPTIONAL.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

/// The statements with the conjunctions among them opened (`_flat`).
fn flat(statements: &[Basic]) -> Vec<Basic> {
    let mut result: Vec<Basic> = Vec::new();
    for statement in statements {
        if matches!(statement.head(), Head::And) {
            result.extend(flat(statement.args()));
        } else {
            result.push(statement.clone());
        }
    }
    result
}

/// An answer of [`decide_on_interval`]: `True`, `False`, or `None` for a
/// statement which holds on a part of the interval only (`_Decided`).
struct Decided {
    answer: Option<bool>,
}

/// The one real parameter of an expression, the open interval with
/// rational ends (`None` for an infinite one) which is all that the
/// assumptions say of it, and the radicals `(A, N)` of their facts `Eq(A**2,
/// N)` in the expression ([`interval_of`]).
pub(crate) struct Interval {
    parameter: Basic,
    pub(crate) lower: Option<Rat>,
    pub(crate) upper: Option<Rat>,
    pub(crate) squares: Vec<(Basic, Basic)>,
}

impl Interval {
    /// The points of the interval at which `e` vanishes or is not defined
    /// ([`zeros_on_interval`]).
    fn zeros(&self, e: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        zeros_on_interval(
            e,
            &self.parameter,
            self.lower.as_ref(),
            self.upper.as_ref(),
            &self.squares,
        )
    }
}

/// The [`Interval`] of the one real parameter of `difference`; `None` when
/// the expression or the assumptions are not of this kind (`_interval_of`).
pub(crate) fn interval_of(difference: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Interval>> {
    let statements: Vec<Basic> = flat(assumptions);
    let mut squares: Vec<(Basic, Basic)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for statement in statements {
        let lhs: Option<&Basic> = if relop(&statement) == Some(RelOp::Eq) {
            Some(&statement.args()[0])
        } else {
            None
        };
        match lhs {
            Some(lhs) if lhs.is_pow() && lhs.args()[1] == int(2) && is_dummy(&lhs.args()[0]) => {
                squares.push((lhs.args()[0].clone(), statement.args()[1].clone()));
            }
            _ => others.push(statement),
        }
    }
    let radicals: Vec<Basic> = squares.iter().map(|(symbol, _)| symbol.clone()).collect();
    let mut needed: std::collections::BTreeSet<Basic> = difference.free_symbols();
    for (symbol, square) in squares.iter().rev() {
        if needed.contains(symbol) {
            needed.extend(square.free_symbols());
        }
    }
    let parameters: Vec<Basic> = needed
        .iter()
        .filter(|symbol| !radicals.contains(symbol))
        .cloned()
        .collect();
    if parameters.len() != 1 {
        return Ok(None);
    }
    let parameter: Basic = parameters[0].clone();
    if !parameter.is_symbol() {
        return Ok(None);
    }
    let used: Vec<(Basic, Basic)> = squares
        .iter()
        .filter(|(symbol, _)| needed.contains(symbol))
        .cloned()
        .collect();
    let mut lower: Option<Rat> = None;
    let mut upper: Option<Rat> = None;
    if is(&parameter, Predicate::positive) == Some(true) {
        lower = Some(Rat::ZERO);
    } else if is(&parameter, Predicate::negative) == Some(true) {
        upper = Some(Rat::ZERO);
    } else if is(&parameter, Predicate::nonnegative) == Some(true)
        || is(&parameter, Predicate::nonpositive) == Some(true)
        || is(&parameter, Predicate::nonzero) == Some(true)
    {
        return Ok(None);
    }
    let mut later: Vec<Basic> = Vec::new();
    let mut real: bool = is(&parameter, Predicate::extended_real) == Some(true);
    let in_reals: Basic = crate::assumptions::facts::element(&parameter, &crate::sets::sets::reals())?;
    for statement in others {
        if statement == in_reals {
            real = true;
            continue;
        }
        if !statement.free_symbols().contains(&parameter) {
            continue;
        }
        let mut bound: Option<Rat> = None;
        let mut above: bool = false;
        let op: Option<RelOp> = relop(&statement);
        if matches!(op, Some(RelOp::Gt | RelOp::Lt)) {
            let (lhs, rhs) = (&statement.args()[0], &statement.args()[1]);
            if *lhs == parameter && rhs.is_rational_class() {
                bound = rhs.as_rational().cloned();
                above = op == Some(RelOp::Gt);
            } else if *rhs == parameter && lhs.is_rational_class() {
                bound = lhs.as_rational().cloned();
                above = op == Some(RelOp::Lt);
            }
        }
        let Some(value) = bound else {
            later.push(statement);
            continue;
        };
        if above {
            lower = Some(match lower {
                Some(l) if l > value => l,
                _ => value,
            });
        } else {
            upper = Some(match upper {
                Some(u) if u < value => u,
                _ => value,
            });
        }
    }
    if lower.is_none() && upper.is_none() && !real {
        // (nothing says that the parameter is real)
        return Ok(None);
    }
    // the other statements must follow from the interval (the facts on
    // the radicals do): the interval is then all that is assumed
    for statement in &later {
        let op: Option<RelOp> = relop(statement);
        if !matches!(op, Some(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le))
            || !statement.free_symbols().iter().all(|symbol| needed.contains(symbol))
        {
            return Ok(None);
        }
        let implied: Option<i64> = sign_on_interval(
            &s2(&statement.args()[0], &statement.args()[1])?,
            &parameter,
            lower.as_ref(),
            upper.as_ref(),
            &used,
            None,
        )?;
        let expected: i64 = if matches!(op, Some(RelOp::Gt | RelOp::Ge)) {
            1
        } else {
            -1
        };
        if implied != Some(expected) {
            return Ok(None);
        }
    }
    Ok(Some(Interval {
        parameter,
        lower,
        upper,
        squares: used,
    }))
}

/// The inequality `query` between rational functions of one real parameter
/// and of radicals `A` (dummies with `Eq(A**2, N)` among the assumptions,
/// `A` the positive root) under assumptions which put the parameter in an
/// open interval with rational ends: decided by [`sign_on_interval`].
/// `None` when the query or the assumptions are not of this kind or that
/// function does not tell: the caller asks the general procedure. A sign
/// which holds on the interval but for isolated points, where the function
/// is not defined or vanishes, is an answer when a call of
/// [`elliptic_integral`] collects these points for its condition. (The
/// bug: with the parameter, the positions of the poles of `sqrt(t**3 -
/// a)/(t + 2)**3` against the range took the cylindrical decomposition in
/// the parameter and the radical minutes each.) (`_decide_on_interval`)
fn decide_on_interval(query: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Decided>> {
    let Some(op) = relop(query) else { return Ok(None) };
    if !matches!(op, RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le) {
        return Ok(None);
    }
    let difference: Basic = s2(&query.args()[0], &query.args()[1])?;
    let Some(interval) = interval_of(&difference, assumptions)? else {
        return Ok(None);
    };
    let mut points: Vec<Basic> = Vec::new();
    let sign: Option<i64> = sign_on_interval(
        &difference,
        &interval.parameter,
        interval.lower.as_ref(),
        interval.upper.as_ref(),
        &interval.squares,
        if collecting() { Some(&mut points) } else { None },
    )?;
    let Some(sign) = sign else { return Ok(None) };
    if sign == VARIES {
        return Ok(Some(Decided { answer: None }));
    }
    leave_out(&interval.parameter, &points)?;
    let answer: bool = match op {
        RelOp::Gt => sign == 1,
        RelOp::Ge => sign >= 0,
        RelOp::Lt => sign == -1,
        _ => sign <= 0,
    };
    Ok(Some(Decided { answer: Some(answer) }))
}

fn ask_rel(op: RelOp, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    ask_(&rel(op, a, b)?, assumptions)
}

fn numeric_values(assumptions: &[Basic]) -> (Vec<(Basic, Basic)>, Vec<Basic>) {
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for item in assumptions {
        if relop(item) == Some(RelOp::Eq) && is_dummy(&item.args()[0]) {
            values.push((item.args()[0].clone(), item.args()[1].clone()));
        } else {
            rest.push(item.clone());
        }
    }
    (values, rest)
}

fn numeric(e: &Basic, values: &[(Basic, Basic)], evaluated: bool) -> R {
    let mut result: Basic = e.clone();
    for _ in 0..8 {
        if !values.iter().any(|(k, _)| result.has(k)) {
            break;
        }
        result = if evaluated {
            replaced(&result, values)?
        } else {
            replaced_plain(&result, values)
        };
    }
    Ok(result)
}

fn decide_numerically(query: &Basic, values: &[(Basic, Basic)]) -> PolyResult<Option<bool>> {
    let Some(op) = relop(query) else { return Ok(None) };
    let difference: Basic = numeric(&s2(&query.args()[0], &query.args()[1])?, values, true)?;
    if op == RelOp::Eq {
        return Ok(if difference == int(0) { Some(true) } else { None });
    }
    if !matches!(op, RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le) || !free(&difference).is_empty() {
        return Ok(None);
    }
    let Some(approximation) = crate::numeric::reliable_value(&difference, 60, &[]) else {
        return Ok(None);
    };
    let (re, im) = parts(&approximation);
    if im != Real::ZERO {
        return Ok(None);
    }
    if re.to_f64().value().abs() < 1e-40 {
        return Ok(None);
    }
    let positive: bool = re > Real::ZERO;
    Ok(Some(if matches!(op, RelOp::Gt | RelOp::Ge) {
        positive
    } else {
        !positive
    }))
}

fn with_facts(assumptions: &[Basic], facts: &[Basic]) -> Vec<Basic> {
    if facts.is_empty() {
        return assumptions.to_vec();
    }
    let mut combined: Vec<Basic> = facts.to_vec();
    combined.extend(assumptions.iter().cloned());
    combined
}

const MAX_DEPTH: usize = 4;

/// The degree of the polynomial `e` in `s` (`-1` for zero), `None` when it
/// is not a polynomial (`_degree`).
fn degree(e: &Basic, s: &Basic) -> PolyResult<Option<i64>> {
    Ok(coefficients(e, s)?.map(|c| top(&c)))
}

fn rational_coefficients(e: &Basic, s: &Basic) -> PolyResult<Option<Vec<Rat>>> {
    let Some(c) = coefficients(e, s)? else { return Ok(None) };
    if c.is_empty() {
        return Ok(None);
    }
    let mut dense: Vec<Rat> = Vec::new();
    for d in (0..=top(&c)).rev() {
        match get(&c, d).as_rational() {
            Some(r) => dense.push(r.clone()),
            None => return Ok(None),
        }
    }
    Ok(Some(dense))
}

fn low_degree_roots(e: &Basic, s: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut hidden: Placeholders = Placeholders::new(Some(s));
    let hid: Basic = hidden.hide(&expand(e)?)?;
    let found: Vec<Basic> = match crate::polys::polyroots::roots_list(&hid, std::slice::from_ref(s), true, true, None) {
        Ok(found) => found,
        Err(err) if gives_up(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let mut result: Vec<Basic> = Vec::new();
    for r in found {
        let restored: Basic = hidden.restore(&r)?;
        if !result.contains(&restored) {
            result.push(restored);
        }
    }
    Ok(Some(result))
}

fn real_roots_rational(e: &Basic, s: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(dense) = rational_coefficients(e, s)? else {
        return Ok(None);
    };
    let count: i64 = crate::polys::rootisolation::dup_count_real_roots(&dense, None, None);
    let mut found: Vec<Basic> = Vec::new();
    for i in 0..count.max(0) as usize {
        found.push(crate::polys::cad::indexedroot::indexed_root(e, s, i)?);
    }
    Ok(Some(found))
}

/// The integral `int_lower^upper Q(s) / sqrt(s (1 - s) (1 - m s)) ds` of
/// Legendre's normal form (`Reduction`).
#[derive(Debug, Clone)]
pub struct Reduction {
    pub q: Basic,
    pub m: Basic,
    pub s: Basic,
    pub lower: Basic,
    pub upper: Basic,
}

/// `(R, P, e)` with `f = R(x) * P(x)**e`, `e = +-1/2`, `P` of degree three
/// or four (`radicand`).
pub fn radicand(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let mut halves: Vec<(Basic, Basic)> = Vec::new();
    let mut rest: Basic = int(1);
    let factors: Vec<Basic> = if f.is_mul() { f.args().to_vec() } else { vec![f.clone()] };
    for factor in factors {
        let half_power: bool = factor.is_pow()
            && factor.has(x)
            && factor.args()[1].as_rational().is_some_and(|r| denom(r) == Int::from(2));
        if half_power {
            let base: Basic = factor.args()[0].clone();
            if !is_polynomial(&base, x) {
                return Ok(None);
            }
            halves.push((base, factor.args()[1].clone()));
        } else {
            rest = m2(&rest, &factor)?;
        }
    }
    if halves.is_empty() {
        return Ok(None);
    }
    let mut exponent: Basic = neg(&half())?;
    let mut best: i64 = -1;
    for (base, q) in &halves {
        let Some(d) = degree(base, x)? else { return Ok(None) };
        let absolute: bool = q
            .as_rational()
            .is_some_and(|r| *r == crate::numbers::rat(1, 2) || *r == crate::numbers::rat(-1, 2));
        if absolute && d > best {
            best = d;
            exponent = q.clone();
        }
    }
    let mut p: Basic = int(1);
    for (base, q) in &halves {
        p = m2(&p, base)?;
        rest = m2(&rest, &pw(base, &s2(q, &exponent)?)?)?;
    }
    let Some(d) = degree(&p, x)? else { return Ok(None) };
    let rest: Basic = cancel(&rest)?;
    if !(d == 3 || d == 4) || !is_rational_function(&rest, x) {
        return Ok(None);
    }
    Ok(Some((rest, p, exponent)))
}

/// The real roots of `P` in increasing order when all of them are real and
/// simple, or `None` (`real_roots`).
pub fn real_roots(p: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let Some(d) = degree(p, x)? else { return Ok(None) };
    if d < 1 {
        return Ok(None);
    }
    let mut found: Vec<Basic> = Vec::new();
    if free(p).iter().all(|s| s == x) {
        if rational_coefficients(p, x)?.is_none() {
            return Ok(None);
        }
        let Some(reals) = real_roots_rational(p, x)? else {
            return Ok(None);
        };
        if reals.len() as i64 != d {
            return Ok(None);
        }
        found = reals;
    } else {
        let Some((_, factors)) = factor_list_(p, x)? else {
            return Ok(None);
        };
        for (factor, multiplicity) in factors {
            if multiplicity != 1 || !factor.has(x) {
                if factor.has(x) {
                    return Ok(None);
                }
                continue;
            }
            match degree(&factor, x)? {
                Some(fd) if fd <= 2 => {}
                _ => return Ok(None),
            }
            let Some(solutions) = low_degree_roots(&factor, x)? else {
                return Ok(None);
            };
            for r in solutions {
                if is(&r, Predicate::extended_real) == Some(false) {
                    return Ok(None);
                }
                let imaginary: Basic = crate::functions::elementary::complexes::im(&r)?;
                let symbolic: bool = imaginary
                    .preorder()
                    .iter()
                    .any(|n| matches!(func(n), Some(Function::Im | Function::Re)));
                if imaginary != int(0)
                    && !symbolic
                    && ask_rel(RelOp::Eq, &imaginary, &int(0), assumptions)? != Some(true)
                {
                    return Ok(None);
                }
                found.push(r);
            }
        }
    }
    if found.len() as i64 != d {
        return Ok(None);
    }
    let mut ordered: Vec<Basic> = Vec::new();
    for r in found {
        let mut position: usize = 0;
        for q in &ordered {
            match less(q, &r, assumptions)? {
                None => return Ok(None),
                Some(true) => position += 1,
                Some(false) => {}
            }
        }
        ordered.insert(position, r);
    }
    Ok(Some(ordered))
}

fn less(a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    if a == b {
        return Ok(None);
    }
    if matches!(a.head(), Head::IndexedRoot) || matches!(b.head(), Head::IndexedRoot) {
        let Some(difference) = numeric_value(&s2(b, a)?, 100) else {
            return Ok(None);
        };
        let (re, im) = parts(&difference);
        if im != Real::ZERO || re == Real::ZERO {
            return Ok(None);
        }
        return Ok(Some(re > Real::ZERO));
    }
    let (numerator, denominator) = numer_denom(&cancel(&s2(b, a)?)?)?;
    let query: Basic = match rel(RelOp::Gt, &m2(&numerator, &denominator)?, &int(0)) {
        Ok(q) => q,
        Err(PolyError::Type(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    ask_(&query, assumptions)
}

fn position(point: &Basic, roots: &[Basic], assumptions: &[Basic]) -> PolyResult<Option<i64>> {
    let n: i64 = roots.len() as i64;
    if is_neg_oo(point) {
        return Ok(Some(-1));
    }
    if is_oo(point) {
        return Ok(Some(2 * n - 1));
    }
    for (i, r) in roots.iter().enumerate() {
        let i: i64 = i as i64;
        if point == r {
            return Ok(Some(2 * i));
        }
        let difference: Basic = s2(point, r)?;
        if ask_rel(RelOp::Ge, &difference, &int(0), assumptions)? == Some(true)
            && ask_rel(RelOp::Le, &difference, &int(0), assumptions)? == Some(true)
        {
            return Ok(Some(2 * i));
        }
        match less(point, r, assumptions)? {
            None => return Ok(None),
            Some(true) => return Ok(Some(2 * i - 1)),
            Some(false) => {}
        }
    }
    Ok(Some(2 * n - 1))
}

struct Substitution {
    x: Basic,
    m: Basic,
}

fn cell_substitution(roots: &[Basic], cell: i64, s: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Substitution>> {
    let n: i64 = roots.len() as i64;
    if cell < -1 || cell > 2 * n - 1 || cell.rem_euclid(2) == 0 {
        return Ok(None);
    }
    let one_minus_s: Basic = s2(&int(1), s)?;
    if cell == -1 || cell == 2 * n - 1 {
        if n != 3 {
            return Ok(None);
        }
        let (r1, r2, r3) = (&roots[0], &roots[1], &roots[2]);
        if cell == 2 * n - 1 {
            let x: Basic = a2(r3, &d2(&m2(&s2(r3, r2)?, s)?, &one_minus_s)?)?;
            return Ok(Some(Substitution {
                x,
                m: d2(&s2(r2, r1)?, &s2(r3, r1)?)?,
            }));
        }
        let x: Basic = s2(r1, &d2(&m2(&s2(r2, r1)?, s)?, &one_minus_s)?)?;
        return Ok(Some(Substitution {
            x,
            m: d2(&s2(r3, r2)?, &s2(r3, r1)?)?,
        }));
    }
    let i: usize = ((cell - 1) / 2) as usize;
    let (lo, hi) = (&roots[i], &roots[i + 1]);
    let others: Vec<Basic> = roots
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i && *j != i + 1)
        .map(|(_, r)| r.clone())
        .collect();
    if n == 3 {
        let r: &Basic = &others[0];
        let width: Basic = s2(hi, lo)?;
        if less(hi, r, assumptions)? == Some(true) {
            return Ok(Some(Substitution {
                x: a2(lo, &m2(&width, s)?)?,
                m: d2(&width, &s2(r, lo)?)?,
            }));
        }
        return Ok(Some(Substitution {
            x: s2(hi, &m2(&width, s)?)?,
            m: d2(&width, &s2(hi, r)?)?,
        }));
    }
    for (pole, other) in [(&others[0], &others[1]), (&others[1], &others[0])] {
        for (start, end) in [(lo, hi), (hi, lo)] {
            let gamma: Basic = d2(&s2(pole, end)?, &s2(end, start)?)?;
            let x: Basic = d2(&a2(&m2(pole, s)?, &m2(start, &gamma)?)?, &a2(s, &gamma)?)?;
            let Some(image) = preimage(&x, s, other)? else { continue };
            if image == int(0) {
                continue;
            }
            let m: Basic = cancel(&d2(&int(1), &image)?)?;
            if ask_rel(RelOp::Gt, &m, &int(0), assumptions)? == Some(true)
                && ask_rel(RelOp::Lt, &m, &int(1), assumptions)? == Some(true)
            {
                return Ok(Some(Substitution { x, m }));
            }
        }
    }
    Ok(None)
}

fn preimage(x: &Basic, s: &Basic, point: &Basic) -> OptR {
    if is_oo(point) || is_neg_oo(point) {
        return Ok(Some(int(1)));
    }
    let (numerator, denominator) = numer_denom(&cancel(&s2(x, point)?)?)?;
    let Some(c) = coefficients(&numerator, s)? else {
        return Ok(None);
    };
    if c.keys().any(|k| *k != 0 && *k != 1) || !c.contains_key(&1) {
        return Ok(None);
    }
    let solution: Basic = cancel(&d2(&neg(&get(&c, 0))?, &c[&1])?)?;
    if cancel(&subs(&denominator, s, &solution)?)? == int(0) {
        return Ok(None);
    }
    Ok(Some(solution))
}

fn reduce_on_cell(
    r: &Basic,
    p: &Basic,
    e: &Basic,
    x: &Basic,
    roots: &[Basic],
    lo: &Basic,
    hi: &Basic,
    cell: i64,
    assumptions: &[Basic],
) -> PolyResult<Option<Reduction>> {
    let s: Basic = positive_dummy("s");
    let Some(substitution) = cell_substitution(roots, cell, &s, assumptions)? else {
        return Ok(None);
    };
    let (big_x, m) = (substitution.x, substitution.m);
    let (Some(mut s_lo), Some(mut s_hi)) = (preimage(&big_x, &s, lo)?, preimage(&big_x, &s, hi)?) else {
        return Ok(None);
    };
    let mut sign: Basic = int(1);
    if ask_rel(RelOp::Lt, &s_lo, &s_hi, assumptions)? == Some(false) {
        std::mem::swap(&mut s_lo, &mut s_hi);
        sign = int(-1);
    }
    for bound in [&s_lo, &s_hi] {
        if ask_rel(RelOp::Ge, bound, &int(0), assumptions)? != Some(true)
            || ask_rel(RelOp::Le, bound, &int(1), assumptions)? != Some(true)
        {
            return Ok(None);
        }
    }
    let Some((c, part)) = split_radicand(&subs(p, x, &big_x)?, &s, &m, assumptions)? else {
        return Ok(None);
    };
    let xp: Basic = diff(&big_x, &s)?;
    let r_x: Basic = subs(r, x, &big_x)?;
    let q: Basic = if *e == neg(&half())? {
        d2(&m2(&r_x, &xp)?, &m2(&sqrt(&c)?, &part)?)?
    } else {
        chain(&[
            r_x,
            xp,
            sqrt(&c)?,
            part,
            s.clone(),
            s2(&int(1), &s)?,
            s2(&int(1), &m2(&m, &s)?)?,
        ])?
    };
    let q: Basic = cancel(&m2(&sign, &q)?)?;
    if !is_rational_function(&q, &s) {
        return Ok(None);
    }
    Ok(Some(Reduction {
        q,
        m,
        s,
        lower: s_lo,
        upper: s_hi,
    }))
}

fn split_radicand(p_s: &Basic, s: &Basic, m: &Basic, assumptions: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    let (numerator, denominator) = numer_denom(&cancel(p_s)?)?;
    let mut c: Basic = int(1);
    let forms: [Basic; 3] = [s.clone(), s2(&int(1), s)?, s2(&int(1), &m2(m, s)?)?];
    let mut exponents: [i64; 3] = [0, 0, 0];
    let mut others: Vec<(Basic, i64)> = Vec::new();
    for (polynomial, orientation) in [(&numerator, 1i64), (&denominator, -1)] {
        let Some((coefficient, factors)) = factor_list_(polynomial, s)? else {
            return Ok(None);
        };
        c = m2(&c, &pwi(&coefficient, orientation)?)?;
        for (factor, multiplicity) in factors {
            let exponent: i64 = orientation * multiplicity;
            if !factor.has(s) {
                c = m2(&c, &pwi(&factor, exponent)?)?;
                continue;
            }
            let mut matched: bool = false;
            for (k, form) in forms.iter().enumerate() {
                let ratio: Basic = cancel(&d2(&factor, form)?)?;
                if !ratio.has(s) {
                    c = m2(&c, &pwi(&ratio, exponent)?)?;
                    exponents[k] += exponent;
                    matched = true;
                    break;
                }
            }
            if !matched {
                others.push((factor, exponent));
            }
        }
    }
    if exponents.iter().any(|v| v.rem_euclid(2) == 0) {
        return Ok(None);
    }
    if others.iter().any(|(_, k)| k.rem_euclid(2) != 0) {
        return Ok(None);
    }
    if ask_rel(RelOp::Gt, &c, &int(0), assumptions)? != Some(true) {
        return Ok(None);
    }
    let mut part: Basic = int(1);
    for (k, form) in forms.iter().enumerate() {
        part = m2(&part, &pwi(form, (exponents[k] - 1).div_euclid(2))?)?;
    }
    for (factor, exponent) in others {
        let half_: i64 = exponent.div_euclid(2);
        let mut factor: Basic = factor;
        if half_.rem_euclid(2) != 0 {
            let at_half: Basic = subs(&factor, s, &half())?;
            if ask_rel(RelOp::Lt, &at_half, &int(0), assumptions)? == Some(true) {
                factor = neg(&factor)?;
            } else if ask_rel(RelOp::Gt, &at_half, &int(0), assumptions)? != Some(true) {
                return Ok(None);
            }
        }
        part = m2(&part, &pwi(&factor, half_)?)?;
    }
    Ok(Some((c, part)))
}

thread_local! {
    static FUNCTION_DUMMIES: RefCell<HashMap<(Function, Vec<Basic>), Basic>> = RefCell::new(HashMap::new());
    static FUNCTION_VALUES: RefCell<Vec<(Basic, Basic)>> = const { RefCell::new(Vec::new()) };
}

const ELLIPTIC: [Function; 4] = [
    Function::EllipticK,
    Function::EllipticE,
    Function::EllipticF,
    Function::EllipticPi,
];

fn function_name(f: Function, n: usize) -> &'static str {
    match (f, n) {
        (Function::EllipticK, _) => "elliptic_k",
        (Function::EllipticF, _) => "elliptic_f",
        (Function::EllipticE, _) => "elliptic_e",
        _ => "elliptic_pi",
    }
}

/// An elliptic function of constant arguments as a dummy, the same one
/// for the same arguments (`_cached`).
fn cached(f: Function, args: &[Basic]) -> R {
    let key: (Function, Vec<Basic>) = (f, args.to_vec());
    if let Some(found) = FUNCTION_DUMMIES.with(|d| d.borrow().get(&key).cloned()) {
        return Ok(found);
    }
    let value: Basic = apply(f, args)?;
    if !matches!(func(&value), Some(g) if ELLIPTIC.contains(&g)) || !free(&value).is_empty() {
        return Ok(value);
    }
    let symbol: Basic = fresh(function_name(f, args.len()), &[]);
    // the value first: a dummy without a value would stay in the answers
    FUNCTION_VALUES.with(|v| v.borrow_mut().push((symbol.clone(), value)));
    FUNCTION_DUMMIES.with(|d| d.borrow_mut().insert(key, symbol.clone()));
    Ok(symbol)
}

fn reveal(e: &Basic) -> R {
    let rule: Vec<(Basic, Basic)> =
        FUNCTION_VALUES.with(|v| v.borrow().iter().filter(|(d, _)| e.has(d)).cloned().collect());
    if rule.is_empty() {
        return Ok(e.clone());
    }
    replaced(e, &rule)
}

fn forget_functions() {
    if FUNCTION_VALUES.with(|v| v.borrow().len()) > 4096 {
        FUNCTION_DUMMIES.with(|d| d.borrow_mut().clear());
        FUNCTION_VALUES.with(|v| v.borrow_mut().clear());
    }
}

/// The radical `sqrt(W(s))` of a normal form (`_Legendre`,
/// `_LegendreCosine`, `_Elementary`).
#[derive(Clone)]
enum Radical {
    /// `W = s (1 - s)(1 - m s)`: `ds/sqrt(W) = 2 dtheta/sqrt(1 - m
    /// sin(theta)**2)` with `s = sin(theta)**2` (`_Legendre`).
    Legendre(Basic),
    /// The antiderivatives of `Legendre` at the point `s = 1 - tau**2` of
    /// the cosine map as functions of `theta = acos(tau)` in `(0, pi)`: the
    /// amplitude is `acos(tau)` on both sides of `tau = 0`, where Legendre's
    /// integrals continue (`F(phi | m) = 2 K(m) - F(pi - phi | m)` beyond
    /// `pi/2`), and the boundary terms
    /// `sin(theta)**(2k-1) cos(theta) sqrt(1 - m sin(theta)**2)` carry the
    /// sign of `cos(theta) = tau`: `sqrt(W(s))` is `tau sqrt(s (1 - m s))`.
    /// One form for an end whose side of `tau = 0` is not known
    /// (`_LegendreCosine`).
    LegendreCosine { m: Basic, tau: Basic },
    /// `W = s (1 - m s)`, the radicand left by the odd part of the cosine
    /// map: the integrals are elementary (`_Elementary`).
    Elementary(Basic),
}

impl Radical {
    fn m(&self) -> &Basic {
        match self {
            Radical::Legendre(m) | Radical::LegendreCosine { m, .. } | Radical::Elementary(m) => m,
        }
    }

    fn w(&self, s: &Basic) -> R {
        match self {
            Radical::Legendre(m) | Radical::LegendreCosine { m, .. } => {
                chain(&[s.clone(), s2(&int(1), s)?, s2(&int(1), &m2(m, s)?)?])
            }
            Radical::Elementary(m) => m2(s, &s2(&int(1), &m2(m, s)?)?),
        }
    }

    /// `sqrt(W(s))` at a point of the range.
    fn root(&self, s: &Basic) -> R {
        match self {
            Radical::LegendreCosine { m, tau } => m2(tau, &sqrt(&m2(s, &s2(&int(1), &m2(m, s)?)?)?)?),
            _ => sqrt(&self.w(s)?),
        }
    }

    /// The amplitude `phi` in `(0, pi/2)` with `sin(phi)**2 == s`; `None`
    /// for the complete integrals (`s = 1`); `acos(tau)` for the cosine
    /// form.
    fn amplitude(&self, s: &Basic) -> OptR {
        match self {
            Radical::LegendreCosine { tau, .. } => Ok(Some(apply(Function::Acos, std::slice::from_ref(tau))?)),
            _ if *s == int(1) => Ok(None),
            _ => Ok(Some(asin(&sqrt(s)?)?)),
        }
    }

    /// `int_0^upper s**j / sqrt(W(s)) ds`.
    fn power(&self, j: i64, upper: &Basic) -> R {
        let m: &Basic = self.m();
        let mut values: HashMap<i64, Basic> = HashMap::new();
        match self {
            Radical::Legendre(_) | Radical::LegendreCosine { .. } => {
                let (f, e) = match self.amplitude(upper)? {
                    None => (
                        cached(Function::EllipticK, std::slice::from_ref(m))?,
                        cached(Function::EllipticE, std::slice::from_ref(m))?,
                    ),
                    Some(phi) => (
                        cached(Function::EllipticF, &[phi.clone(), m.clone()])?,
                        cached(Function::EllipticE, &[phi, m.clone()])?,
                    ),
                };
                // sin(phi)**(2k-1) cos(phi) sqrt(1 - m sin(phi)**2) = s**(k-1) sqrt(W(s))
                let boundary: Basic = self.root(upper)?;
                values.insert(0, f.clone());
                values.insert(1, d2(&s2(&f, &e)?, m)?);
                let one_plus_m: Basic = a2(&int(1), m)?;
                for k in 1..j {
                    let value: Basic = d2(
                        &add_all(&[
                            chain(&[int(2 * k), one_plus_m.clone(), values[&k].clone()])?,
                            neg(&m2(&int(2 * k - 1), &values[&(k - 1)])?)?,
                            m2(&pwi(upper, k - 1)?, &boundary)?,
                        ])?,
                        &m2(&int(2 * k + 1), m)?,
                    )?;
                    values.insert(k + 1, value);
                }
                let mut k: i64 = 0;
                while k > j {
                    let value: Basic = d2(
                        &add_all(&[
                            chain(&[int(2 * k), one_plus_m.clone(), values[&k].clone()])?,
                            neg(&chain(&[int(2 * k + 1), m.clone(), values[&(k + 1)].clone()])?)?,
                            m2(&pwi(upper, k - 1)?, &boundary)?,
                        ])?,
                        &int(2 * k - 1),
                    )?;
                    values.insert(k - 1, value);
                    k -= 1;
                }
                m2(&int(2), &values[&j])
            }
            Radical::Elementary(_) => {
                let boundary: Basic = sqrt(&self.w(upper)?)?;
                values.insert(0, d2(&m2(&int(2), &asin(&sqrt(&m2(m, upper)?)?)?)?, &sqrt(m)?)?);
                let k_half = |k: i64| Basic::from_rational(crate::numbers::rat(2 * k + 1, 2));
                for k in 0..j {
                    let value: Basic = d2(
                        &s2(&m2(&k_half(k), &values[&k])?, &m2(&pwi(upper, k)?, &boundary)?)?,
                        &m2(&int(k + 1), m)?,
                    )?;
                    values.insert(k + 1, value);
                }
                let mut k: i64 = -1;
                while k > j - 1 {
                    let value: Basic = d2(
                        &a2(
                            &chain(&[int(k + 1), m.clone(), values[&(k + 1)].clone()])?,
                            &m2(&pwi(upper, k)?, &boundary)?,
                        )?,
                        &k_half(k),
                    )?;
                    values.insert(k, value);
                    k -= 1;
                }
                Ok(values[&j].clone())
            }
        }
    }

    /// `int_0^upper c / ((alpha s + beta) sqrt(W(s))) ds`.
    fn simple_pole(
        &self,
        c: &Basic,
        alpha: &Basic,
        beta: &Basic,
        upper: &Basic,
        assumptions: &[Basic],
        field: &dyn Fractions,
    ) -> OptR {
        match self {
            Radical::Legendre(m) | Radical::LegendreCosine { m, .. } => {
                // c/(alpha s + beta) = (c/beta)/(1 - n s) with n = -alpha/beta:
                // the third kind, 2 (c/beta) Pi(n; phi | m)
                let n: Basic = field.normal(&d2(&neg(alpha)?, beta)?)?;
                let factor: Basic = d2(&m2(&int(2), c)?, beta)?;
                match self.amplitude(upper)? {
                    None => Ok(Some(m2(&factor, &cached(Function::EllipticPi, &[n, m.clone()])?)?)),
                    Some(phi) => Ok(Some(m2(&factor, &cached(Function::EllipticPi, &[n, phi, m.clone()])?)?)),
                }
            }
            Radical::Elementary(m) => {
                let p: Basic = field.normal(&d2(&neg(beta)?, alpha)?)?;
                let big_a: Basic = field.normal(&self.w(&p)?)?;
                let big_b: Basic = field.normal(&s2(&int(1), &chain(&[int(2), m.clone(), p.clone()])?)?)?;
                // sign(s - p) at the point
                let Some(far) = ask_rel(RelOp::Gt, upper, &p, assumptions)? else {
                    return Ok(None);
                };
                let sigma: Basic = int(if far { 1 } else { -1 });
                let w_upper: Basic = field.normal(&self.w(upper)?)?;
                let radical: Basic = if w_upper == int(0) { int(0) } else { sqrt(&w_upper)? };
                let distance: Basic = s2(upper, &p)?;
                let linear: Basic = field.normal(&a2(&m2(&int(2), &big_a)?, &m2(&big_b, &distance)?)?)?;
                let (at_upper, at_zero) = if ask_rel(RelOp::Gt, &big_a, &int(0), assumptions)? == Some(true) {
                    let inside: Basic = d2(
                        &a2(
                            &linear,
                            &chain(&[int(2), sigma.clone(), sqrt(&big_a)?, radical.clone()])?,
                        )?,
                        &field.normal(&m2(&sigma, &distance)?)?,
                    )?;
                    (d2(&log(&inside)?, &sqrt(&big_a)?)?, int(0))
                } else if ask_rel(RelOp::Lt, &big_a, &int(0), assumptions)? == Some(true) {
                    let root: Basic = sqrt(&field.normal(&neg(&big_a)?)?)?;
                    (
                        d2(&neg(&asin(&field.normal(&d2(&linear, &distance)?)?)?)?, &root)?,
                        d2(&pi(), &m2(&int(2), &root)?)?,
                    )
                } else {
                    return Ok(None);
                };
                Ok(Some(m2(
                    &d2(&m2(&neg(&sigma)?, c)?, alpha)?,
                    &s2(&at_upper, &at_zero)?,
                )?))
            }
        }
    }

    /// [`Radical::simple_pole`] at a point beyond the pole, which lies
    /// between `0` and `upper`: Cauchy's principal value of the integral
    /// from `0`, a real number (`principal_pole`).
    ///
    /// For [`Radical::Legendre`]: Cauchy's principal value of `2 (c/beta)
    /// Pi(n; phi | m)` for `n sin(phi)**2 > 1`, `n = -alpha/beta > 1 > m >
    /// 0`, by the change of the parameter of DLMF 19.7.8,
    ///
    /// ```text
    /// Pi(n; phi | m) + Pi(m/n; phi | m) = F(phi | m) + sqrt(c) R_C((c - 1)(c - m), (c - n)(c - m/n)),
    /// ```
    ///
    /// `c = 1/sin(phi)**2`, in which `m/n < 1` and `R_C(x, y)` with `y < 0
    /// < x` is its principal value `log((sqrt(x) + sqrt(x -
    /// y))/sqrt(-y))/sqrt(x - y)` (DLMF 19.2.20); `x - y = c (n - 1)(n -
    /// m)/n`, so that with `u = sin(phi)**2`
    ///
    /// ```text
    /// Pi(n; phi | m) = F(phi | m) - Pi(m/n; phi | m)
    ///     + sqrt(n/((n - 1)(n - m))) log((sqrt(n (1 - u)(1 - m u)) + sqrt((n - 1)(n - m) u))
    ///                                    /sqrt((n u - 1)(n - m u)))
    /// ```
    ///
    /// (the logarithm vanishes for the complete integral, `u = 1`: `Pi(n |
    /// m) = K(m) - Pi(m/n | m)`). The elliptic function of the core at such
    /// arguments is this value less an imaginary constant (the continuation
    /// around the pole); `None` when `n > 1 > m > 0` is not known. Only this
    /// class: the amplitude is that of `upper` in `(0, pi/2]`.
    fn principal_pole(
        &self,
        c: &Basic,
        alpha: &Basic,
        beta: &Basic,
        upper: &Basic,
        assumptions: &[Basic],
        field: &dyn Fractions,
    ) -> OptR {
        match self {
            Radical::Legendre(m) => {
                let n: Basic = field.normal(&d2(&neg(alpha)?, beta)?)?;
                if ask_rel(RelOp::Gt, &n, &int(1), assumptions)? != Some(true)
                    || ask_rel(RelOp::Gt, m, &int(0), assumptions)? != Some(true)
                    || ask_rel(RelOp::Lt, m, &int(1), assumptions)? != Some(true)
                {
                    return Ok(None);
                }
                let dual: Basic = field.normal(&d2(m, &n)?)?;
                let factor: Basic = d2(&m2(&int(2), c)?, beta)?;
                let Some(phi) = self.amplitude(upper)? else {
                    return Ok(Some(m2(
                        &factor,
                        &s2(
                            &cached(Function::EllipticK, std::slice::from_ref(m))?,
                            &cached(Function::EllipticPi, &[dual, m.clone()])?,
                        )?,
                    )?));
                };
                let constant: Basic = field.normal(&m2(&s2(&n, &int(1))?, &s2(&n, m)?)?)?;
                let first: Basic =
                    field.normal(&chain(&[n.clone(), s2(&int(1), upper)?, s2(&int(1), &m2(m, upper)?)?])?)?;
                let second: Basic = field.normal(&m2(&constant, upper)?)?;
                let below: Basic = field.normal(&m2(&s2(&m2(&n, upper)?, &int(1))?, &s2(&n, &m2(m, upper)?)?)?)?;
                let logarithm: Basic = log(&d2(&a2(&sqrt(&first)?, &sqrt(&second)?)?, &sqrt(&below)?)?)?;
                Ok(Some(m2(
                    &factor,
                    &add_all(&[
                        cached(Function::EllipticF, &[phi.clone(), m.clone()])?,
                        neg(&cached(Function::EllipticPi, &[dual, phi, m.clone()])?)?,
                        m2(&sqrt(&d2(&n, &constant)?)?, &logarithm)?,
                    ])?,
                )?))
            }
            // (the form of the principal value is that of an amplitude in (0, pi/2])
            Radical::LegendreCosine { .. } => Ok(None),
            Radical::Elementary(_) => self.simple_pole(c, alpha, beta, upper, assumptions, field),
        }
    }

    /// The one form of [`Radical::simple_pole`] before the pole `0 < p < 1`
    /// and of [`Radical::principal_pole`] beyond it, for a point whose side
    /// of the pole is not known; `None` when there is none. With `at` the
    /// point is the pole, and the value is what is left of the form there
    /// without its term in `log(Abs(s - p))` (`either_side`).
    ///
    /// For [`Radical::Legendre`] the form of the principal value with the
    /// absolute value under the logarithm: DLMF 19.7.8 holds on both sides
    /// of `n u = 1`, `R_C(x, y)` being `log((sqrt(x) + sqrt(x -
    /// y))/sqrt(y))/sqrt(x - y)` for `0 < y < x` (19.2.18) and its principal
    /// value for `y < 0` the same with `-y`; here `x - y = c (n - 1)(n -
    /// m)/n > 0` on both sides, for `n > 1 > m > 0`. (`n u - 1 = n (u - p)`:
    /// at the pole `n (n - m u)` is left under the root.) For
    /// [`Radical::LegendreCosine`] the numerator may vanish at the pole, and
    /// what is left of the logarithm is another number on each side of `tau
    /// = 0`: no value there.
    ///
    /// For [`Radical::Elementary`] the logarithm of the simple pole for `A =
    /// W(p) > 0`: with `d = s - p` and `L = 2 A + B d` it is `L**2 - 4 A W(s)
    /// = d**2`, `L > 0` off the pole, and the two forms are `-log((L + 2
    /// sqrt(A W(s)))/Abs(d))/sqrt(A)`, 0 at `s = 0`.
    fn either_side(
        &self,
        c: &Basic,
        alpha: &Basic,
        beta: &Basic,
        upper: &Basic,
        assumptions: &[Basic],
        field: &dyn Fractions,
        at: bool,
    ) -> OptR {
        match self {
            Radical::LegendreCosine { .. } if at => Ok(None),
            Radical::Legendre(m) | Radical::LegendreCosine { m, .. } => {
                let n: Basic = field.normal(&d2(&neg(alpha)?, beta)?)?;
                if ask_rel(RelOp::Gt, &n, &int(1), assumptions)? != Some(true)
                    || ask_rel(RelOp::Gt, m, &int(0), assumptions)? != Some(true)
                    || ask_rel(RelOp::Lt, m, &int(1), assumptions)? != Some(true)
                {
                    return Ok(None);
                }
                let dual: Basic = field.normal(&d2(m, &n)?)?;
                let factor: Basic = d2(&m2(&int(2), c)?, beta)?;
                let Some(phi) = self.amplitude(upper)? else {
                    return Ok(Some(m2(
                        &factor,
                        &s2(
                            &cached(Function::EllipticK, std::slice::from_ref(m))?,
                            &cached(Function::EllipticPi, &[dual, m.clone()])?,
                        )?,
                    )?));
                };
                let constant: Basic = field.normal(&m2(&s2(&n, &int(1))?, &s2(&n, m)?)?)?;
                let distance: Basic = if at { n.clone() } else { s2(&m2(&n, upper)?, &int(1))? };
                let below: Basic = field.normal(&m2(&distance, &s2(&n, &m2(m, upper)?)?)?)?;
                let logarithm: Basic = log(&d2(
                    &self.numerator(&n, &constant, upper, field)?,
                    &sqrt(&abs_(&below)?)?,
                )?)?;
                Ok(Some(m2(
                    &factor,
                    &add_all(&[
                        cached(Function::EllipticF, &[phi.clone(), m.clone()])?,
                        neg(&cached(Function::EllipticPi, &[dual, phi, m.clone()])?)?,
                        m2(&sqrt(&d2(&n, &constant)?)?, &logarithm)?,
                    ])?,
                )?))
            }
            Radical::Elementary(m) => {
                let p: Basic = field.normal(&d2(&neg(beta)?, alpha)?)?;
                let big_a: Basic = field.normal(&self.w(&p)?)?;
                if ask_rel(RelOp::Gt, &big_a, &int(0), assumptions)? != Some(true) {
                    return Ok(None);
                }
                let distance: Basic = if at { int(1) } else { field.normal(&s2(upper, &p)?)? };
                let w_upper: Basic = field.normal(&self.w(upper)?)?;
                let radical: Basic = if w_upper == int(0) { int(0) } else { sqrt(&w_upper)? };
                let slope: Basic = s2(&int(1), &chain(&[int(2), m.clone(), p.clone()])?)?;
                let linear: Basic = field.normal(&a2(&m2(&int(2), &big_a)?, &m2(&slope, &s2(upper, &p)?)?)?)?;
                let inside: Basic = d2(
                    &a2(&linear, &chain(&[int(2), sqrt(&big_a)?, radical])?)?,
                    &abs_(&distance)?,
                )?;
                Ok(Some(d2(&m2(&d2(&neg(c)?, alpha)?, &log(&inside)?)?, &sqrt(&big_a)?)?))
            }
        }
    }

    /// `sqrt(n (1 - u)(1 - m u)) + sqrt((n - 1)(n - m) u)`, the numerator
    /// under the logarithm of [`Radical::either_side`]. For
    /// [`Radical::LegendreCosine`] with `sqrt(1 - u)` written `tau`: beyond
    /// `pi/2` the integrals are twice the complete ones, without a
    /// logarithm, less those at `pi - phi`, so that the logarithm changes
    /// its sign with `tau`, and the product of the sum and the difference of
    /// the two roots is `(n u - 1)(n - m u)` up to its sign, the square of
    /// the denominator (`numerator`).
    fn numerator(&self, n: &Basic, constant: &Basic, upper: &Basic, field: &dyn Fractions) -> R {
        let second: Basic = sqrt(&field.normal(&m2(constant, upper)?)?)?;
        let beside: Basic = s2(&int(1), &m2(self.m(), upper)?)?;
        if let Radical::LegendreCosine { tau, .. } = self {
            let first: Basic = m2(tau, &sqrt(&field.normal(&m2(n, &beside)?)?)?)?;
            return abs_(&a2(&first, &second)?);
        }
        let first: Basic = sqrt(&field.normal(&chain(&[n.clone(), s2(&int(1), upper)?, beside])?)?)?;
        a2(&first, &second)
    }

    /// The coefficient of `(s - u)**k` in the expansion of `sqrt(W(s))` at
    /// the point `u`: with `W = w_0 + w_1 d + ...` that of the square root
    /// `v` is read off `v**2 = W`, `2 v_0 v_k = w_k - sum(v_i v_(k - i))`
    /// (`boundary`).
    fn boundary(&self, upper: &Basic, k: i64, field: &dyn Fractions) -> R {
        let s: Basic = fresh("s", &[]);
        let mut found: Vec<Basic> = vec![self.root(upper)?];
        let mut derivative: Basic = self.w(&s)?;
        let mut factorial: i64 = 1;
        for j in 1..=k as usize {
            derivative = diff(&derivative, &s)?;
            factorial *= j as i64;
            let mut w_j: Basic = d2(&subs(&derivative, &s, upper)?, &int(factorial))?;
            for i in 1..j {
                w_j = s2(&w_j, &m2(&found[i], &found[j - i])?)?;
            }
            found.push(d2(&field.normal(&expand(&w_j)?)?, &m2(&int(2), &found[0])?)?);
        }
        Ok(found.swap_remove(k as usize))
    }
}

/// The value of a reduction to Legendre's normal form (`legendre_reduction`).
pub fn legendre_reduction(reduction: &Reduction, assumptions: &[Basic]) -> OptR {
    let (q, m, s) = (&reduction.q, &reduction.m, &reduction.s);
    let (lower, upper) = (&reduction.lower, &reduction.upper);
    let field: Box<dyn Fractions> = constant_field(
        &[q.clone(), m.clone(), lower.clone(), upper.clone()],
        std::slice::from_ref(s),
        &[],
        None,
        false,
    )?;
    if *lower == int(0) && pole_at_zero(q, s, field.as_ref())? {
        return Ok(None);
    }
    let mut total: Basic = int(0);
    let radical: Radical = Radical::Legendre(m.clone());
    for (bound, sign) in [(upper, 1i64), (lower, -1)] {
        let Some(value) = from_zero(
            q,
            s,
            bound,
            &radical,
            assumptions,
            lower,
            upper,
            field.as_ref(),
            &[],
            true,
            false,
        )?
        else {
            return Ok(None);
        };
        total = a2(&total, &m2(&int(sign), &value)?)?;
    }
    Ok(Some(reveal(&total)?))
}

fn pole_at_zero(q: &Basic, s: &Basic, field: &dyn Fractions) -> PolyResult<bool> {
    if let Some(found) = field.has_pole(q, &int(0))? {
        return Ok(found);
    }
    let (_, denominator) = numer_denom(&cancel(q)?)?;
    Ok(subs(&denominator, s, &int(0))? == int(0))
}

/// The antiderivative of `Q(s)/sqrt(W(s))` at `s = point`, normalised to
/// vanish at `s = 0`: the integral from `0` when it converges, and with a
/// pole of `Q` at `0` the regularised value of [`Radical::power`]. The
/// value is used in the difference of two points, `lower` and `upper`:
/// `None` when a pole of `Q` other than `0` may lie between them (a
/// divergent integral); a pole between `0` and `lower` is allowed, the
/// antiderivatives continue through it with the same constant on the far
/// side. The partial fractions of `Q` are those of the `field` of the
/// constants.
///
/// `mirrors` are poles of `Q` which may lie strictly between `lower` and
/// `upper`, the `point` being one of the two: the poles of a part of the
/// cosine map which are not poles of the integrand on this range
/// ([`CosineParts`]). The value is then the finite part of the integral
/// from `0`, in which a multiple pole is reduced by the same boundary
/// terms on both sides and the simple pole left is Cauchy's principal
/// value ([`Radical::principal_pole`]): the singular terms of the two
/// parts cancel in their sum, an antiderivative of a function which is
/// regular there, and what is left is the same function on both sides of
/// the pole.
///
/// `regular`: the function whose parts are integrated has no pole on the
/// range at all. A pole of `Q` which the assumptions do not place is then
/// outside the range or a mirror, and the finite part in the one form which
/// holds in both cases ([`Radical::either_side`]) is used, off the values of
/// the parameter at which the pole is the `point` itself
/// ([`off_the_pole`]). When it is the `point`, the value is the constant
/// term of the expansion of the antiderivative at the pole `p` in powers and
/// the logarithm of `s - p`: the other terms cancel between the parts, whose
/// sum is regular (`_from_zero`).
fn from_zero(
    q: &Basic,
    s: &Basic,
    point: &Basic,
    radical: &Radical,
    assumptions: &[Basic],
    lower: &Basic,
    upper: &Basic,
    field: &dyn Fractions,
    mirrors: &[Basic],
    collected: bool,
    regular: bool,
) -> OptR {
    if *point == int(0) {
        return Ok(Some(int(0)));
    }
    let Some(parts_) = field.partial_fractions(q)? else {
        return Ok(None);
    };
    let mut places: Vec<Place> = Vec::new();
    for pole in &parts_.poles {
        // (every pole against the range before any of them is reduced:
        // a range with the mirror image of a pole is given up at once)
        let mut place: Place = Place::Outside;
        if pole.beta != int(0) && !outside(&pole.alpha, &pole.beta, lower, upper, assumptions)? {
            let at_point = || a2(&m2(&pole.alpha, point)?, &pole.beta);
            if mirror_inside(
                &pole.alpha,
                &pole.beta,
                point,
                lower,
                upper,
                assumptions,
                field,
                mirrors,
            )? {
                place = Place::Mirrored;
            } else if regular && *point != int(1) && field.is_zero(&at_point()?)? == Some(true) {
                place = Place::At;
            } else if regular && off_the_pole(&field.normal(&at_point()?)?, assumptions)? {
                place = Place::Either;
            } else {
                return Ok(None);
            }
        }
        places.push(place);
    }
    let mut total: Basic = int(0);
    for (j, c) in &parts_.polynomial {
        total = a2(&total, &m2(c, &radical.power(*j, point)?)?)?;
    }
    for (pole, place) in parts_.poles.iter().zip(&places) {
        for (k, c) in &pole.powers {
            let Some(value) = pole_from_zero(
                c,
                &pole.alpha,
                &pole.beta,
                *k,
                s,
                point,
                radical,
                assumptions,
                lower,
                upper,
                field,
                mirrors,
                *place,
                regular,
            )?
            else {
                return Ok(None);
            };
            total = a2(&total, &value)?;
        }
    }
    // (the lower orders of a multiple pole are collected with the sum
    // they go into, once)
    if collected {
        Ok(Some(field.collect(&total)?))
    } else {
        Ok(Some(total))
    }
}

/// Where a pole of a part lies against the range ([`from_zero`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// outside it (`_OUTSIDE`)
    Outside,
    /// strictly inside it as the mirror image of a pole of the integrand
    /// (`_MIRRORED`)
    Mirrored,
    /// one or the other with the value of the parameter (`_EITHER`)
    Either,
    /// the mirror image at the point itself (`_AT`)
    At,
}

/// Whether the points of the parameter at which `difference` (a point less
/// a pole) vanishes are found, isolated: they are left out of the value of
/// the call of [`elliptic_integral`] under way ([`ExceptionalFrame`])
/// (`_off_the_pole`).
fn off_the_pole(difference: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if ask_rel(RelOp::Gt, difference, &int(0), assumptions)?.is_some() {
        return Ok(true);
    }
    if !collecting() {
        return Ok(false);
    }
    let Some(interval) = interval_of(difference, &numeric_values(assumptions).1)? else {
        return Ok(false);
    };
    let Some(points) = interval.zeros(difference)? else {
        return Ok(false);
    };
    leave_out(&interval.parameter, &points)?;
    Ok(true)
}

/// Whether `D = alpha s + beta` has no zero on `[lower, upper]`: `D(lower)
/// D(upper) > 0`, a question without division (alpha may vanish for
/// symbolic parameters, when the pole is at infinity).
fn outside(alpha: &Basic, beta: &Basic, lower: &Basic, upper: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let at = |t: &Basic| a2(&m2(alpha, t)?, beta);
    Ok(ask_rel(RelOp::Gt, &m2(&at(lower)?, &at(upper)?)?, &int(0), assumptions)? == Some(true))
}

/// Whether the root of `alpha s + beta` is one of the `mirrors` and lies
/// strictly between `lower` and `upper`, of which the `point` is one
/// (`_mirror_inside`).
fn mirror_inside(
    alpha: &Basic,
    beta: &Basic,
    point: &Basic,
    lower: &Basic,
    upper: &Basic,
    assumptions: &[Basic],
    field: &dyn Fractions,
    mirrors: &[Basic],
) -> PolyResult<bool> {
    if point != lower && point != upper {
        return Ok(false);
    }
    let mut known: bool = false;
    for mirror in mirrors {
        if field.is_zero(&a2(&m2(alpha, mirror)?, beta)?)? == Some(true) {
            known = true;
            break;
        }
    }
    if !known {
        return Ok(false);
    }
    let at = |t: &Basic| a2(&m2(alpha, t)?, beta);
    Ok(ask_rel(RelOp::Lt, &m2(&at(lower)?, &at(upper)?)?, &int(0), assumptions)? == Some(true))
}

/// `c/(alpha s + beta)**k` from [`from_zero`], which has placed the pole
/// against the range (`place`: outside it, strictly inside it, one of the
/// `mirrors`, or one of the two): a multiple pole reduced to lower ones by integrating `d/ds
/// (sqrt(W)/D**(k-1))`, `D = alpha s + beta`: `Integral(N/(D**k sqrt(W)),
/// (s, 0, u)) = 2 sqrt(W(u))/D(u)**(k-1)` with `N = W' D - 2 (k - 1) alpha
/// W`, whose leading partial fraction is `N(p)/D**k` at the pole `p`
/// (`_pole_from_zero`).
fn pole_from_zero(
    c: &Basic,
    alpha: &Basic,
    beta: &Basic,
    k: i64,
    s: &Basic,
    upper: &Basic,
    radical: &Radical,
    assumptions: &[Basic],
    range_lower: &Basic,
    range_upper: &Basic,
    field: &dyn Fractions,
    mirrors: &[Basic],
    place: Place,
    regular: bool,
) -> OptR {
    if *beta == int(0) {
        // c/(alpha s)**k: the negative powers, regularised at s = 0
        return Ok(Some(m2(&d2(c, &pwi(alpha, k)?)?, &radical.power(-k, upper)?)?));
    }
    if k == 1 {
        if matches!(place, Place::Either | Place::At) {
            return radical.either_side(c, alpha, beta, upper, assumptions, field, place == Place::At);
        }
        let mirrored: bool = place == Place::Mirrored;
        let beyond: bool = if mirrored {
            upper == range_upper
        } else {
            // a pole between 0 and the range: both ends are beyond it
            *range_lower != int(0)
                && ask_rel(
                    RelOp::Lt,
                    &m2(beta, &a2(&m2(alpha, range_lower)?, beta)?)?,
                    &int(0),
                    assumptions,
                )? == Some(true)
        };
        if beyond {
            // the principal value: real, where the elliptic integral of
            // the third kind beyond its pole is the principal value less
            // an imaginary constant, which the difference of two points
            // beyond the pole loses only up to the rounding (and the
            // numbers of such a value cost the working precision twice)
            let principal: Option<Basic> = radical.principal_pole(c, alpha, beta, upper, assumptions, field)?;
            if principal.is_some() || mirrored {
                return Ok(principal);
            }
        }
        return radical.simple_pole(c, alpha, beta, upper, assumptions, field);
    }
    let Some(reduced) = field.pole_reduction(&radical.w(s)?, alpha, beta, k)? else {
        return Ok(None);
    };
    let (mut leading, mut rest) = (reduced.leading, reduced.rest);
    let mut order: i64 = k - 1;
    if leading == int(0) {
        // the pole is a root of W (the image of a pole of the integrand at t = 0, s = 1): D**(-k) is the leading
        // term of the derivative of sqrt(W)/D**k, not of sqrt(W)/D**(k - 1) (the bug: sqrt(t**3 + t - 68)/(t +
        // 3)**4 over (0, oo) had no value)
        let at_root = field.root_reduction(&radical.w(s)?, alpha, beta, k)?;
        let Some(at_root) = at_root.filter(|found| found.leading != int(0)) else {
            return Ok(None);
        };
        (leading, rest) = (at_root.leading, at_root.rest);
        order = k;
    }
    let Some(lower_orders) = from_zero(
        &rest,
        s,
        upper,
        radical,
        assumptions,
        range_lower,
        range_upper,
        field,
        mirrors,
        false,
        regular,
    )?
    else {
        return Ok(None);
    };
    let boundary: Basic = if place == Place::At {
        d2(
            &m2(&int(2), &radical.boundary(upper, order, field)?)?,
            &pwi(alpha, order)?,
        )?
    } else {
        d2(
            &m2(&int(2), &radical.root(upper)?)?,
            &pwi(&field.normal(&a2(&m2(alpha, upper)?, beta)?)?, order)?,
        )?
    };
    Ok(Some(m2(&d2(c, &leading)?, &s2(&boundary, &lower_orders)?)?))
}

const TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];

/// The definite integral of an elliptic integrand, or `None` when the
/// integral is not of this kind, the roots cannot be ordered, the range
/// crosses a root of `P` (cut it there first), or the integral diverges at
/// a pole of `R`. (A range which holds the mirror image of a pole of `R`
/// under the even-odd split of the complex cases, without the pole itself,
/// has its value by the finite parts of the two.) (`elliptic_integral`).
pub fn elliptic_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    forget_functions();
    if f.preorder()
        .iter()
        .any(|n| matches!(func(n), Some(g) if TRIGONOMETRIC.contains(&g)))
    {
        return trigonometric(f, x, a, b, assumptions);
    }
    let scaled: Option<ScaledBinomial> = scaled_binomial(f, x, a, b)?;
    let (f, x, a, b): (&Basic, &Basic, &Basic, &Basic) = match &scaled {
        Some(s) => (&s.integrand, &s.variable, &s.lower, &s.upper),
        None => (f, x, a, b),
    };
    let collector: Exceptional = Exceptional::open();
    let mut found: Option<ConditionalValue> = reduce(f, x, a, b, assumptions, 0)?;
    if found.is_none() {
        // (nothing of the first attempt is in the value)
        set_settled(true);
        found = by_signs(f, x, a, b, assumptions)?;
    }
    let conditions: Vec<Basic> = collector.conditions();
    let settled: bool = collector.settled();
    drop(collector);
    let Some(found) = found else {
        let rooted: Option<ConditionalValue> = by_a_quadratic_root(f, x, a, b, assumptions)?;
        // (Legendre's normal forms whose roots the reductions cannot order,
        // a modulus with parameters, by x = sin(theta))
        return if rooted.is_some() {
            Ok(rooted)
        } else {
            sine_substitution(f, x, a, b, assumptions)
        };
    };
    // the isolated values of the parameter at which a quantity of the
    // reduction is not defined (a pole of the integrand sent to infinity by
    // the substitution): the value holds off them
    let mut all: Vec<Basic> = vec![found.condition.clone()];
    all.extend(conditions);
    let mut value: ConditionalValue = ConditionalValue::new(found.value, crate::core::logic::and_(&all));
    value.settled = settled;
    Ok(Some(value))
}

/// `Integral(f, (x, a, b))` with one parameter `r` in an interval on which a
/// factor `A(x) + r*B(x)` of the radicand, quadratic in `x`, has two real
/// roots: in the one `rho` of them as the parameter, `r = -A(rho)/B(rho)`,
/// the other root and the coefficients are rational functions, where the
/// roots in `r` have a square root which the reductions do not compare (the
/// bugs: `sqrt(x*(x**2 - r))` over `(1, 2)` and `x/(sqrt((x - 1)*(x**2 + r*x
/// + 1))*(x + 2))` over `(0, 2)` for `r < -2` had no value). `r` is a
/// monotone function of `rho` there (two values of `rho` of one `r` are the
/// two roots), so that the interval of `rho` has the images of the ends,
/// which must be rational or infinite (`_by_a_quadratic_root`).
fn by_a_quadratic_root(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    if !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        return Ok(None);
    }
    let parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|symbol| symbol != x).collect();
    if parameters.len() != 1 {
        return Ok(None);
    }
    let r: &Basic = &parameters[0];
    if !r.is_symbol() || is_function_dummy(r) {
        return Ok(None);
    }
    let Some(interval) = interval_of(r, assumptions)? else {
        return Ok(None);
    };
    let Some((_, p, _)) = radicand(&crate::core::expr::as_independent(f, x, false)?.1, x)? else {
        return Ok(None);
    };
    let Some((_, factors)) = factor_list_(&p, x)? else {
        return Ok(None);
    };
    for (factor_, _) in &factors {
        if degree(factor_, x)? != Some(2) || !factor_.has(r) {
            continue;
        }
        let big_a: Basic = subs(factor_, r, &int(0))?;
        let big_b: Basic = expand(&s2(&subs(factor_, r, &int(1))?, &big_a)?)?;
        if big_b == int(0) || expand(&s2(&s2(factor_, &big_a)?, &m2(r, &big_b)?)?)? != int(0) {
            continue;
        }
        let Some(solutions) = low_degree_roots(factor_, x)? else {
            continue;
        };
        let coefficients_: Vec<Basic> =
            crate::polys::polytools::Poly::new(factor_, std::slice::from_ref(x))?.all_coeffs()?;
        let discriminant: Basic = expand(&s2(
            &pwi(&coefficients_[1], 2)?,
            &chain(&[int(4), coefficients_[0].clone(), coefficients_[2].clone()])?,
        )?)?;
        let leading: &Basic = &coefficients_[0];
        if solutions.len() != 2
            || ask_rel(RelOp::Gt, &discriminant, &int(0), assumptions)? != Some(true)
            || (leading.has(r) && ask_rel(RelOp::Gt, leading, &int(0), assumptions)?.is_none())
        {
            continue;
        }
        for root in &solutions {
            let first: Option<Basic> = rational_limit(root, r, interval.lower.as_ref(), "+")?;
            let second: Option<Basic> = rational_limit(root, r, interval.upper.as_ref(), "-")?;
            let (Some(mut lower), Some(mut upper)) = (first, second) else {
                continue;
            };
            if lower == upper {
                continue;
            }
            let reversed: bool = match (lower.as_rational(), upper.as_rational()) {
                (Some(l), Some(u)) => l > u,
                _ => false,
            };
            if is_oo(&lower) || is_neg_oo(&upper) || reversed {
                (lower, upper) = (upper, lower);
            }
            let rho: Basic = if lower.as_rational().is_some_and(|l| *l >= Rat::ZERO) {
                positive_dummy("rho")
            } else if upper.as_rational().is_some_and(|u| *u <= Rat::ZERO) {
                fresh("rho", &[(Predicate::negative, true)])
            } else {
                real_dummy("rho")
            };
            let image: Basic = cancel(&d2(&neg(&subs(&big_a, x, &rho)?)?, &subs(&big_b, x, &rho)?)?)?;
            let g: Basic = with_factored_radicands(f, x, r, &image)?;
            let mut facts: Vec<Basic> = Vec::new();
            if !is_neg_oo(&lower) {
                facts.push(rel(RelOp::Gt, &rho, &lower)?);
            }
            if !is_oo(&upper) {
                facts.push(rel(RelOp::Lt, &rho, &upper)?);
            }
            let Some(value) = elliptic_integral(&g, x, a, b, &facts)? else {
                continue;
            };
            let parts_: Vec<Basic> = if matches!(value.condition.head(), Head::And) {
                value.condition.args().to_vec()
            } else {
                vec![value.condition.clone()]
            };
            let mut conditions: Vec<Basic> = Vec::new();
            for part in &parts_ {
                if *part == crate::core::logic::true_() {
                    continue;
                }
                if relop(part) != Some(RelOp::Ne) || part.args()[0] != rho || !part.args()[1].free_symbols().is_empty()
                {
                    return Ok(None);
                }
                let at: Basic = expand(&subs(&image, &rho, &part.args()[1])?)?;
                conditions.push(rel(RelOp::Ne, r, &crate::simplify::radsimp::radsimp(&at, true, 4)?)?);
            }
            return Ok(Some(ConditionalValue::new(
                replaced(&value.value, &[(rho, root.clone())])?,
                crate::core::logic::and_(&conditions),
            )));
        }
    }
    Ok(None)
}

/// The limit of a root at an end of the interval of the parameter (`None`:
/// an infinite one, the lower one from the `direction` `"+"`), when it is
/// rational or infinite (`_rational_limit`).
fn rational_limit(root: &Basic, r: &Basic, end: Option<&Rat>, direction: &str) -> OptR {
    let point: Basic = match end {
        Some(value) => Basic::from_rational(value.clone()),
        None if direction == "+" => neg(&oo())?,
        None => oo(),
    };
    let value: Option<Basic> = crate::timeout::attempt_within(budget(), || {
        crate::integrals::antiderivative::one_sided_limit(root, r, &point, direction, &[])
    })?
    .flatten();
    Ok(value.filter(|v| v.is_rational_class() || is_oo(v) || is_neg_oo(v)))
}

/// `f` with the parameter `r` replaced by `image`, the polynomials under its
/// square roots written as products (equal ones: no root changes)
/// (`_with_factored_radicands`).
fn with_factored_radicands(f: &Basic, x: &Basic, r: &Basic, image: &Basic) -> R {
    let factors: Vec<Basic> = if f.is_mul() { f.args().to_vec() } else { vec![f.clone()] };
    let mut result: Basic = int(1);
    for factor_ in &factors {
        let half_power: bool = factor_.is_pow()
            && factor_.has(x)
            && factor_.args()[1].is_rational_class()
            && factor_.args()[1]
                .as_rational()
                .is_some_and(|value| denom(value) == Int::from(2));
        let part: Basic = if half_power {
            let base: Basic = cancel(&subs(&factor_.args()[0], r, image)?)?;
            pw(
                &crate::polys::polytools::factor(&base, &[], false, true)?,
                &factor_.args()[1],
            )?
        } else {
            subs(factor_, r, image)?
        };
        result = m2(&result, &part)?;
    }
    Ok(result)
}

/// Whether a symbol stands for an elliptic function of constant arguments
/// ([`cached`]).
fn is_function_dummy(symbol: &Basic) -> bool {
    FUNCTION_VALUES.with(|values| values.borrow().iter().any(|(known, _)| known == symbol))
}

/// A rational number as it is written (`isinstance(e, Rational)`).
fn rational_number(e: &Basic) -> Option<Rat> {
    e.as_rational().filter(|_| e.is_number_node()).cloned()
}

/// The real cube root `u + v*sqrt(d)` of `value = p + q*sqrt(d)` with
/// rational `p`, `q` (not zero), `u`, `v` and a positive integer `d`; `None`
/// when `value` is not of this form or has no such root. The norm gives
/// `u**2 - d*v**2 = n` with `n**3 = p**2 - d*q**2`, the rational part of the
/// cube `4*u**3 - 3*n*u = p`, a cubic whose rational roots are tried, and
/// its irrational part `v = q/(4*u**2 - n)`; the root found is checked by
/// its cube (`quadratic_cube_root`): `1 - sqrt(3)` for `10 - 6*sqrt(3)`.
pub fn quadratic_cube_root(value: &Basic) -> OptR {
    let mut rational: Rat = Rat::ZERO;
    let mut irrational: Option<(Rat, Int)> = None;
    for term in crate::core::expr::terms_of(&expand(value)?) {
        if let Some(number) = rational_number(&term) {
            rational = number;
            continue;
        }
        let (coefficient, radical) = crate::core::expr::as_coeff_mul(&term);
        let Some(coefficient) = rational_number(&coefficient) else {
            return Ok(None);
        };
        if irrational.is_some() || !radical.is_pow() || radical.args()[1] != half() {
            return Ok(None);
        }
        match rational_number(&radical.args()[0]) {
            Some(base) if base.is_int() && base > Rat::ZERO => irrational = Some((coefficient, numer(&base))),
            _ => return Ok(None),
        }
    }
    let Some((q, d)) = irrational.filter(|(q, _)| *q != Rat::ZERO) else {
        return Ok(None);
    };
    let d_rat: Rat = Rat::from(d.clone());
    let Some(n) = rational_cube_root(&(&rational * &rational - &d_rat * &(&q * &q)))? else {
        return Ok(None);
    };
    let (three, four): (Rat, Rat) = (Rat::from(Int::from(3)), Rat::from(Int::from(4)));
    let cubic: Vec<Rat> = vec![four.clone(), Rat::ZERO, -(&three * &n), -rational.clone()];
    for u in rational_roots(&cubic)? {
        let denominator: Rat = &four * &(&u * &u) - &n;
        if denominator == Rat::ZERO {
            continue;
        }
        let v: Basic = Basic::from_rational(&q / &denominator);
        let found: Basic = a2(
            &Basic::from_rational(u),
            &m2(&v, &sqrt(&Basic::from_rational(d_rat.clone()))?)?,
        )?;
        if expand(&s2(&pwi(&found, 3)?, value)?)? == int(0) {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// The rational roots of a polynomial with rational coefficients, the
/// leading one first (`roots(..., filter='Q')`).
fn rational_roots(dense: &[Rat]) -> PolyResult<Vec<Rat>> {
    let unknown: Basic = fresh("u", &[]);
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in dense.iter().rev().enumerate() {
        terms.push(m2(&Basic::from_rational(c.clone()), &pwi(&unknown, k as i64)?)?);
    }
    let polynomial: Basic = add_all(&terms)?;
    let found: Vec<Basic> =
        match crate::polys::polyroots::roots_list(&polynomial, std::slice::from_ref(&unknown), true, true, None) {
            Ok(found) => found,
            Err(err) if gives_up(&err) => return Ok(Vec::new()),
            Err(err) => return Err(err),
        };
    Ok(found.iter().filter_map(rational_number).collect())
}

/// The rational cube root of a rational number, when it has one
/// (`_rational_cube_root`).
fn rational_cube_root(q: &Rat) -> PolyResult<Option<Rat>> {
    let negative: bool = *q < Rat::ZERO;
    let size: Rat = if negative { -q.clone() } else { q.clone() };
    let three: Int = Int::from(3);
    let (numerator, exact) = crate::core::intfunc::integer_nthroot(&numer(&size), &three)?;
    let (denominator, exact_) = crate::core::intfunc::integer_nthroot(&denom(&size), &three)?;
    if !exact || !exact_ {
        return Ok(None);
    }
    let root: Rat = Rat::from(numerator) / Rat::from(denominator);
    Ok(Some(if negative { -root } else { root }))
}

/// An integral in another variable (the result of `_scaled_binomial`).
struct ScaledBinomial {
    integrand: Basic,
    variable: Basic,
    lower: Basic,
    upper: Basic,
}

/// `Integral(f, (x, a, b))` without parameters, for an `f` with the half
/// powers of one binomial cubic `alpha*x**3 + beta` whose real root `rho` is
/// `u + v*sqrt(d)` ([`quadratic_cube_root`] of `-beta/alpha`, which is not
/// rational), in the variable `y = x/|rho|`: the cubic is `|rho|**3 *
/// alpha*(y**3 - sign(rho))`, with rational roots and factors, and `sqrt(d)`
/// is a constant of the rational part alone; `None` for any other integral.
/// (The bug: the values of `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` at `a =
/// 10 - 6*sqrt(3)` and `a = 10 + 6*sqrt(3)`, where the reduction in the
/// parameter sends the pole to infinity, were not found: the cubic has no
/// factor over the rational numbers, and its coefficients are not
/// rational.) (`_scaled_binomial`).
fn scaled_binomial(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<ScaledBinomial>> {
    if f.free_symbols().iter().any(|s| s != x) || !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        return Ok(None);
    }
    let mut nodes: Vec<(Basic, Rat)> = Vec::new();
    for node in f.atoms(Some(&|n: &Basic| n.is_pow())) {
        let exponent: Option<Rat> = rational_number(&node.args()[1]).filter(|e| denom(e) == Int::from(2));
        if let (Some(exponent), true) = (exponent, node.args()[0].has(x)) {
            nodes.push((node, exponent));
        }
    }
    let Some(base) = nodes.first().map(|(node, _)| node.args()[0].clone()) else {
        return Ok(None);
    };
    if nodes.iter().any(|(node, _)| node.args()[0] != base) {
        return Ok(None);
    }
    let Some(by_degree) = coefficients(&expand(&base)?, x)? else {
        return Ok(None);
    };
    if by_degree.keys().copied().collect::<Vec<i64>>() != [0, 3] {
        return Ok(None);
    }
    let (alpha, beta) = (get(&by_degree, 3), get(&by_degree, 0));
    let radsimp = |e: &Basic| -> R { crate::simplify::radsimp::radsimp(e, true, 4) };
    let cube: Basic = radsimp(&d2(&neg(&beta)?, &alpha)?)?;
    if rational_number(&cube).is_some() {
        return Ok(None);
    }
    let Some(rho) = quadratic_cube_root(&cube)? else {
        return Ok(None);
    };
    let Some(sign) = sign_of(&rho, &[])? else {
        return Ok(None);
    };
    let size: Basic = if sign > 0 { rho } else { neg(&rho)? };
    let y: Basic = fresh("y", &[]);
    let monic: Basic = m2(&alpha, &s2(&pwi(&y, 3)?, &int(sign))?)?;
    let three: Rat = Rat::from(Int::from(3));
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (node, exponent) in &nodes {
        let scale: Basic = pw(&size, &Basic::from_rational(&three * exponent))?;
        rule.push((node.clone(), m2(&scale, &pw(&monic, &node.args()[1])?)?));
    }
    rule.push((x.clone(), m2(&size, &y)?));
    let integrand: Basic = m2(&replaced_plain(f, &rule), &size)?;
    let end = |e: &Basic| -> R {
        if is_oo(e) || is_neg_oo(e) {
            Ok(e.clone())
        } else {
            radsimp(&d2(e, &size)?)
        }
    };
    let (lower, upper) = (end(a)?, end(b)?);
    Ok(Some(ScaledBinomial {
        integrand,
        variable: y,
        lower,
        upper,
    }))
}

/// The sign of a real number which is not zero: of a number by its value
/// at sixty digits with a margin, of an expression in the parameters by
/// the assumptions; `None` when it is not decided (`_sign_of`).
fn sign_of(value: &Basic, assumptions: &[Basic]) -> PolyResult<Option<i64>> {
    if free(value).is_empty() {
        let Some(approximation) = crate::numeric::reliable_value(value, 60, &[]) else {
            return Ok(None);
        };
        let (re, im) = parts(&approximation);
        if im != Real::ZERO || re.to_f64().value().abs() < 1e-40 {
            return Ok(None);
        }
        return Ok(Some(if re > Real::ZERO { 1 } else { -1 }));
    }
    let (positive, negative) = match (rel(RelOp::Gt, value, &int(0)), rel(RelOp::Lt, value, &int(0))) {
        (Ok(p), Ok(n)) => (p, n),
        (Err(PolyError::Type(_)), _) | (_, Err(PolyError::Type(_))) => return Ok(None),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    if ask_(&positive, assumptions)? == Some(true) {
        return Ok(Some(1));
    }
    if ask_(&negative, assumptions)? == Some(true) {
        return Ok(Some(-1));
    }
    Ok(None)
}

/// `Integral(f, (x, a, b))` for `f = R(x) * prod(B_i(x)**(n_i/2))` over a
/// range on which the polynomials `B_i` under the square roots change their
/// signs or are negative: the range is cut at the real roots of their
/// product inside it, and on each piece every root of a negative number is
/// the principal one, `(-u)**(n/2) = I**n * u**(n/2)` for `u > 0`, so that
/// the piece is `I**n` times an integral with a positive radicand
/// ([`reduce`]). `1/sqrt(x**3 - 8)` over `(0, 3)` is `-I` times the
/// integral of `1/sqrt(8 - x**3)` over `(0, 2)` plus the integral over `(2,
/// 3)`. `None` when the real roots are not found or not ordered against
/// the range by the assumptions, a sign is not decided, or a piece has no
/// reduction (the integral diverges at a pole of `R`) (`_by_signs`).
fn by_signs(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<ConditionalValue>> {
    let (constant, rest) = crate::core::expr::as_independent(f, x, false)?;
    let Some((_, p, _)) = radicand(&rest, x)? else {
        return Ok(None);
    };
    let roots_: Vec<Basic> = match real_roots(&p, x, assumptions)? {
        Some(found) => found,
        None => {
            let Some(factors) = complex_factors(&p, x, assumptions)? else {
                return Ok(None);
            };
            if !factors.facts.is_empty() {
                return Ok(None);
            }
            factors.roots
        }
    };
    let (Some(lower), Some(upper)) = (position(a, &roots_, assumptions)?, position(b, &roots_, assumptions)?) else {
        return Ok(None);
    };
    if lower > upper || (lower == upper && lower % 2 == 0) {
        return Ok(None);
    }
    let mut points: Vec<Basic> = vec![a.clone()];
    for (i, r) in roots_.iter().enumerate() {
        let twice: i64 = 2 * i as i64;
        if lower < twice && twice < upper {
            points.push(r.clone());
        }
    }
    points.push(b.clone());
    let first: i64 = if lower % 2 != 0 { lower } else { lower + 1 };
    let n: i64 = roots_.len() as i64;
    let factors: Vec<Basic> = if rest.is_mul() {
        rest.args().to_vec()
    } else {
        vec![rest.clone()]
    };
    let mut total: Basic = int(0);
    for (k, window) in points.windows(2).enumerate() {
        let (lo, hi) = (&window[0], &window[1]);
        let cell: i64 = first + 2 * k as i64;
        // a point inside the cell of the roots which holds the piece
        let inside: Basic = if cell == -1 {
            s2(&roots_[0], &int(1))?
        } else if cell == 2 * n - 1 {
            a2(&roots_[roots_.len() - 1], &int(1))?
        } else {
            d2(
                &a2(&roots_[((cell - 1) / 2) as usize], &roots_[((cell + 1) / 2) as usize])?,
                &int(2),
            )?
        };
        let mut phase: Basic = int(1);
        let mut piece: Basic = int(1);
        for factor_ in &factors {
            let exponent: Option<Rat> = if factor_.is_pow() && factor_.has(x) && factor_.args()[1].is_number_node() {
                factor_.args()[1]
                    .as_rational()
                    .filter(|r| denom(r) == Int::from(2))
                    .cloned()
            } else {
                None
            };
            if let Some(exponent) = exponent {
                let base: &Basic = &factor_.args()[0];
                let Some(sign) = sign_of(&cancel(&subs(base, x, &inside)?)?, assumptions)? else {
                    return Ok(None);
                };
                if sign < 0 {
                    let numerator: Basic = Basic::from_rational(Rat::from(numer(&exponent)));
                    phase = m2(&phase, &pw(&Basic::imaginary_unit(), &numerator)?)?;
                    piece = m2(&piece, &pw(&neg(base)?, &factor_.args()[1])?)?;
                    continue;
                }
            }
            piece = m2(&piece, factor_)?;
        }
        let Some(value) = reduce(&piece, x, lo, hi, assumptions, 0)? else {
            return Ok(None);
        };
        if value.condition != crate::core::logic::true_() {
            return Ok(None);
        }
        total = a2(&total, &m2(&phase, &value.value)?)?;
    }
    Ok(Some(plain_value(m2(&constant, &total)?)))
}

fn plain_value(value: Basic) -> ConditionalValue {
    ConditionalValue::new(value, crate::core::logic::true_())
}

fn reduce(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    depth: usize,
) -> PolyResult<Option<ConditionalValue>> {
    if depth > MAX_DEPTH {
        return Ok(None);
    }
    let (constant, rest) = crate::core::expr::as_independent(f, x, false)?;
    let Some((r, p, e)) = radicand(&rest, x)? else {
        return Ok(None);
    };
    if let Some(even) = even_reduction(&r, &p, &e, x, a, b, assumptions, depth)? {
        return Ok(Some(even.scaled(&constant)?));
    }
    let Some(roots) = real_roots(&p, x, assumptions)? else {
        let mut found = complex_reduction(&r, &p, &e, x, a, b, assumptions, depth, None)?;
        if found.is_none() {
            set_settled(false);
            found = two_pairs_reduction(&r, &p, &e, x, a, b, assumptions)?;
        }
        return match found {
            Some(v) => Ok(Some(v.scaled(&constant)?)),
            None => Ok(None),
        };
    };
    // (the points at which the values of the other reductions are not
    // defined are not looked for here)
    set_settled(false);
    let (Some(lo_cell), Some(hi_cell)) = (position(a, &roots, assumptions)?, position(b, &roots, assumptions)?) else {
        return Ok(None);
    };
    let cell: i64 = if lo_cell.rem_euclid(2) != 0 {
        lo_cell
    } else {
        lo_cell + 1
    };
    if hi_cell != cell && hi_cell != cell + 1 {
        return Ok(None);
    }
    let n: i64 = roots.len() as i64;
    if n == 4 && (cell == -1 || cell == 2 * n - 1) {
        return match inverted_reduction(&r, &p, &e, x, &roots, a, b, cell, assumptions, depth, None)? {
            Some(v) => Ok(Some(v.scaled(&constant)?)),
            None => Ok(None),
        };
    }
    let Some(reduction) = reduce_on_cell(&r, &p, &e, x, &roots, a, b, cell, assumptions)? else {
        return Ok(None);
    };
    let Some(value) = legendre_reduction(&reduction, assumptions)? else {
        return Ok(None);
    };
    Ok(Some(plain_value(m2(&constant, &value)?)))
}

fn even_reduction(
    r: &Basic,
    p: &Basic,
    e: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    depth: usize,
) -> PolyResult<Option<ConditionalValue>> {
    let minus_x: Basic = neg(x)?;
    if subs(p, x, &minus_x)? != *p || subs(r, x, &minus_x)? != *r {
        return Ok(None);
    }
    if is_neg_oo(a) || ask_rel(RelOp::Ge, a, &int(0), assumptions)? != Some(true) {
        return Ok(None);
    }
    let y: Basic = positive_dummy("y");
    let root: Basic = sqrt(&y)?;
    let r_y: Basic = cancel(&subs(r, x, &root)?)?;
    let p_y: Basic = cancel(&subs(p, x, &root)?)?;
    if !is_rational_function(&r_y, &y) || !is_polynomial(&p_y, &y) {
        return Ok(None);
    }
    let radical: Basic = pw(&m2(&y, &p_y)?, e)?;
    let g: Basic = if *e == neg(&half())? {
        d2(&m2(&r_y, &radical)?, &int(2))?
    } else {
        d2(&m2(&r_y, &radical)?, &m2(&int(2), &y)?)?
    };
    let upper: Basic = if is_oo(b) { oo() } else { pwi(b, 2)? };
    reduce(&g, &y, &pwi(a, 2)?, &upper, assumptions, depth + 1)
}

/// The factors of a radicand with one complex pair: `lam`, the real
/// roots, and `(x - p)**2 + q2` (`_ComplexFactors`).
#[derive(Clone)]
struct ComplexFactors {
    lam: Basic,
    roots: Vec<Basic>,
    p: Basic,
    q2: Basic,
    facts: Vec<Basic>,
    /// the dummy of the real root of an irreducible numeric cubic with its
    /// minimal polynomial (monic, dense): `p` and `q2` are polynomials in
    /// it, and the constants of the reduction elements of its number field
    algebraic: Option<AlgebraicRoot>,
}

fn inverted_reduction(
    r: &Basic,
    p: &Basic,
    e: &Basic,
    x: &Basic,
    roots: &[Basic],
    a: &Basic,
    b: &Basic,
    cell: i64,
    assumptions: &[Basic],
    depth: usize,
    factors: Option<&ComplexFactors>,
) -> PolyResult<Option<ConditionalValue>> {
    let u: Basic = positive_dummy("u");
    let upper_cell: bool = cell == 2 * roots.len() as i64 - 1;
    let root: Basic = if upper_cell {
        roots[roots.len() - 1].clone()
    } else {
        roots[0].clone()
    };
    let inverse: Basic = d2(&int(1), &u)?;
    let big_x: Basic = if upper_cell {
        a2(&root, &inverse)?
    } else {
        s2(&root, &inverse)?
    };
    let mut factors_u: Option<ComplexFactors> = None;
    let p_u: Basic = match factors {
        None => cancel(&m2(&subs(p, x, &big_x)?, &pwi(&u, 4)?)?)?,
        Some(f) => {
            let other: Basic = if upper_cell {
                f.roots[0].clone()
            } else {
                f.roots[1].clone()
            };
            let shift: Basic = s2(&root, &f.p)?;
            let c: Basic = a2(&pwi(&shift, 2)?, &f.q2)?;
            let p_u_: Basic = if upper_cell {
                d2(&neg(&shift)?, &c)?
            } else {
                d2(&shift, &c)?
            };
            let q2_u: Basic = d2(&f.q2, &pwi(&c, 2)?)?;
            let root_u: Basic = d2(&int(-1), &s2(&root, &other)?)?;
            let lam_u: Basic = chain(&[f.lam.clone(), s2(&root, &other)?, c.clone()])?;
            let value: Basic = chain(&[lam_u.clone(), s2(&u, &root_u)?, a2(&pwi(&s2(&u, &p_u_)?, 2)?, &q2_u)?])?;
            factors_u = Some(ComplexFactors {
                lam: lam_u,
                roots: vec![root_u],
                p: p_u_,
                q2: q2_u,
                facts: f.facts.clone(),
                algebraic: None,
            });
            value
        }
    };
    let r_u: Basic = cancel(&subs(r, x, &big_x)?)?;
    let weight: Basic = pw(&u, &s2(&m2(&int(-4), e)?, &int(2))?)?;
    let g: Basic = chain(&[r_u.clone(), pw(&p_u, e)?, weight.clone()])?;
    let (lower, upper) = if upper_cell {
        (
            if is_oo(b) { int(0) } else { d2(&int(1), &s2(b, &root)?)? },
            if *a == root { oo() } else { d2(&int(1), &s2(a, &root)?)? },
        )
    } else {
        (
            if is_neg_oo(a) {
                int(0)
            } else {
                d2(&int(1), &s2(&root, a)?)?
            },
            if *b == root { oo() } else { d2(&int(1), &s2(&root, b)?)? },
        )
    };
    if !is_polynomial(&p_u, &u) {
        return Ok(None);
    }
    if let Some(fu) = factors_u {
        return complex_reduction(
            &m2(&r_u, &weight)?,
            &p_u,
            e,
            &u,
            &lower,
            &upper,
            assumptions,
            depth + 1,
            Some(fu),
        );
    }
    reduce(&g, &u, &lower, &upper, assumptions, depth + 1)
}

const ROOTOF_SIZE: usize = 2500;

fn printed_size(e: &Basic) -> usize {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for n in e.preorder() {
        if let Head::Dummy(data, _) = n.head() {
            if !rule.iter().any(|(k, _)| *k == n) {
                let stripped: &str = data.name.trim_end_matches(|c: char| c.is_ascii_digit());
                rule.push((n.clone(), crate::core::symbol::Dummy::new(stripped, &[]).0));
            }
        }
    }
    replaced_plain(e, &rule).to_string().len()
}

fn restore(value: &Basic, radicals: &[(Basic, Basic)], facts: &[Basic]) -> OptR {
    let (values, _) = numeric_values(facts);
    if values
        .iter()
        .any(|(_, v)| v.preorder().iter().any(|n| matches!(n.head(), Head::IndexedRoot)))
    {
        let mut value: Basic = value.clone();
        let timeout: Option<f64> = crate::settings::settings().timeout;
        let compact = crate::timeout::attempt_within(timeout.map(|t| t / 8.0), || {
            crate::simplify::radsimp::radsimp(&value, true, 4)
        })?;
        if let Some(compact) = compact {
            if printed_size(&compact) < printed_size(&value) {
                value = compact;
            }
        }
        if printed_size(&value) > ROOTOF_SIZE {
            return Ok(None);
        }
        return Ok(Some(numeric(&replaced_plain(&value, radicals), &values, false)?));
    }
    Ok(Some(numeric(&replaced(value, radicals)?, &values, true)?))
}

fn complex_factors(p: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<ComplexFactors>> {
    let Some((coefficient, factors)) = factor_list_(p, x)? else {
        return Ok(None);
    };
    let mut lam: Basic = coefficient;
    let mut roots: Vec<Basic> = Vec::new();
    let mut quadratic: Option<(Basic, Basic)> = None;
    let mut pair: Option<(Basic, Basic)> = None;
    let mut facts: Vec<Basic> = Vec::new();
    let mut algebraic: Option<AlgebraicRoot> = None;
    for (factor, multiplicity) in factors {
        if !factor.has(x) {
            lam = m2(&lam, &pwi(&factor, multiplicity)?)?;
            continue;
        }
        if multiplicity != 1 {
            return Ok(None);
        }
        let Some(c) = coefficients(&factor, x)? else {
            return Ok(None);
        };
        let d: i64 = top(&c);
        let lead: Basic = c[&d].clone();
        if d == 1 {
            roots.push(cancel(&d2(&neg(&get(&c, 0))?, &lead)?)?);
        } else if d == 2 && quadratic.is_none() {
            quadratic = Some((cancel(&d2(&get(&c, 1), &lead)?)?, cancel(&d2(&get(&c, 0), &lead)?)?));
        } else if d == 3
            && quadratic.is_none()
            && pair.is_none()
            && roots.is_empty()
            && free(&factor).iter().all(|s| s == x)
        {
            // an irreducible numeric cubic x**3 + c2 x**2 + c1 x + c0 with
            // one real root r: its quadratic cofactor is
            // x**2 + (c2 + r) x + c1 + r (c2 + r), so that the centre and
            // the height of the conjugate pair are polynomials in r, and
            // every constant of the reduction is an element of QQ(r)
            let monic_: Basic = cancel(&d2(&factor, &lead)?)?;
            let dense = rational_coefficients(&monic_, x)?;
            let reals = real_roots_rational(&monic_, x)?;
            let (Some(dense), Some(reals)) = (dense, reals) else {
                return Ok(None);
            };
            if reals.len() != 1 {
                return Ok(None);
            }
            let r: Basic = real_dummy("r");
            facts = vec![rel(RelOp::Eq, &r, &reals[0])?];
            let b: Basic = a2(&Basic::from_rational(dense[1].clone()), &r)?;
            let p_: Basic = d2(&neg(&b)?, &int(2))?;
            let q2: Basic = expand(&s2(
                &a2(&Basic::from_rational(dense[2].clone()), &m2(&r, &b)?)?,
                &pwi(&p_, 2)?,
            )?)?;
            pair = Some((p_, q2));
            roots.push(r.clone());
            algebraic = Some(AlgebraicRoot {
                symbol: r,
                minimal: dense,
            });
        } else if (d == 3 || d == 4)
            && quadratic.is_none()
            && pair.is_none()
            && roots.is_empty()
            && free(&factor).iter().all(|s| s == x)
        {
            let Some(numeric_) = numeric_factors(&cancel(&d2(&factor, &lead)?)?, x)? else {
                return Ok(None);
            };
            if numeric_.pairs.len() != 1 {
                return Ok(None);
            }
            roots.extend(numeric_.reals);
            pair = Some(numeric_.pairs[0].clone());
            facts = numeric_.facts;
        } else {
            return Ok(None);
        }
        lam = m2(&lam, &lead)?;
    }
    if let Some((c1, c0)) = quadratic {
        let p_: Basic = d2(&neg(&c1)?, &int(2))?;
        let q2: Basic = cancel(&s2(&c0, &pwi(&p_, 2)?)?)?;
        pair = Some((p_, q2));
    }
    let Some((p_, q2)) = pair else { return Ok(None) };
    if roots.len() != 1 && roots.len() != 2 {
        return Ok(None);
    }
    let combined: Vec<Basic> = with_facts(assumptions, &facts);
    if ask_rel(RelOp::Gt, &q2, &int(0), &combined)? != Some(true) {
        return Ok(None);
    }
    if roots.len() == 2 {
        match less(&roots[0], &roots[1], &combined)? {
            None => return Ok(None),
            Some(false) => roots.reverse(),
            Some(true) => {}
        }
    }
    Ok(Some(ComplexFactors {
        lam: cancel(&lam)?,
        roots,
        p: p_,
        q2,
        facts,
        algebraic,
    }))
}

/// The map `t -> x` of a cell with a complex pair (`_CosineMap`).
struct CosineMap {
    x: Basic,
    m: Basic,
    g2: Basic,
    sigma: Basic,
    preimage: Basic,
    infinite: Option<Basic>,
    radicals: Vec<(Basic, Basic)>,
    facts: Vec<Basic>,
    /// the squares of the symbols of the radicals, `{A: (a - p)**2 + q**2}`
    squares: Vec<(Basic, Basic)>,
}

impl CosineMap {
    fn preimage(&self, y: &Basic, x: &Basic) -> R {
        if Some(y) == self.infinite.as_ref() {
            return Ok(int(-1));
        }
        cancel(&subs(&self.preimage, x, y)?)
    }
}

/// `sqrt(square)`: a positive symbol recorded in `radicals` when the square
/// has symbols, its value among the `facts` (for the numeric decisions of
/// [`ask_`]) and its square in `squares` (`_radical`).
fn radical(
    square: &Basic,
    radicals: &mut Vec<(Basic, Basic)>,
    facts: &mut Vec<Basic>,
    squares: Option<&mut Vec<(Basic, Basic)>>,
) -> R {
    if free(square).is_empty() {
        return sqrt(square);
    }
    let symbol: Basic = positive_dummy("A");
    let root: Basic = sqrt(square)?;
    radicals.push((symbol.clone(), root.clone()));
    facts.push(rel(RelOp::Eq, &symbol, &root)?);
    if let Some(squares) = squares {
        squares.push((symbol.clone(), square.clone()));
        // the polynomial relation, which the decision procedure can use
        // (the value above is only read for the numeric decisions)
        facts.push(rel(RelOp::Eq, &pwi(&symbol, 2)?, square)?);
    }
    Ok(symbol)
}

fn cosine_map(factors: &ComplexFactors, cell: i64, t: &Basic, x: &Basic) -> PolyResult<Option<CosineMap>> {
    let (p, q2) = (&factors.p, &factors.q2);
    let mut radicals: Vec<(Basic, Basic)> = Vec::new();
    let mut facts: Vec<Basic> = Vec::new();
    let mut squares: Vec<(Basic, Basic)> = Vec::new();
    let square = |r: &Basic| a2(&pwi(&s2(r, p)?, 2)?, q2);
    if factors.roots.len() == 2 {
        if cell != 1 {
            return Ok(None);
        }
        let (b, a) = (&factors.roots[0], &factors.roots[1]);
        let big_a: Basic = radical(&square(a)?, &mut radicals, &mut facts, Some(&mut squares))?;
        let big_b: Basic = radical(&square(b)?, &mut radicals, &mut facts, Some(&mut squares))?;
        let gap: Basic = pwi(&s2(a, b)?, 2)?;
        if !radicals.is_empty() {
            facts.push(rel(RelOp::Gt, &gap, &pwi(&s2(&big_a, &big_b)?, 2)?)?);
            facts.push(rel(RelOp::Lt, &gap, &pwi(&a2(&big_a, &big_b)?, 2)?)?);
        }
        let ab: Basic = m2(a, &big_b)?;
        let ba: Basic = m2(b, &big_a)?;
        let big_x: Basic = d2(
            &s2(&a2(&ab, &ba)?, &m2(t, &s2(&ab, &ba)?)?)?,
            &a2(&a2(&big_a, &big_b)?, &m2(t, &s2(&big_a, &big_b)?)?)?,
        )?;
        let m: Basic = cancel(&d2(
            &s2(&gap, &pwi(&s2(&big_a, &big_b)?, 2)?)?,
            &chain(&[int(4), big_a.clone(), big_b.clone()])?,
        )?)?;
        let preimage: Basic = d2(
            &s2(&a2(&ab, &ba)?, &m2(x, &a2(&big_a, &big_b)?)?)?,
            &a2(&s2(&ab, &ba)?, &m2(x, &s2(&big_a, &big_b)?)?)?,
        )?;
        let g2: Basic = d2(&int(1), &m2(&big_a, &big_b)?)?;
        return Ok(Some(CosineMap {
            x: big_x,
            m,
            g2,
            sigma: int(-1),
            preimage,
            infinite: None,
            radicals,
            facts,
            squares,
        }));
    }
    let a: &Basic = &factors.roots[0];
    let big_a: Basic = radical(&square(a)?, &mut radicals, &mut facts, Some(&mut squares))?;
    let shift: Basic = s2(a, p)?;
    if !radicals.is_empty() {
        facts.push(rel(RelOp::Gt, &pwi(&big_a, 2)?, &pwi(&shift, 2)?)?);
    }
    if cell == 1 {
        let r: Basic = d2(&s2(x, a)?, &big_a)?;
        let big_x: Basic = a2(a, &d2(&m2(&big_a, &s2(&int(1), t)?)?, &a2(&int(1), t)?)?)?;
        let m: Basic = cancel(&d2(&s2(&big_a, &shift)?, &m2(&int(2), &big_a)?)?)?;
        let preimage: Basic = d2(&s2(&int(1), &r)?, &a2(&int(1), &r)?)?;
        return Ok(Some(CosineMap {
            x: big_x,
            m,
            g2: d2(&int(1), &big_a)?,
            sigma: int(-1),
            preimage,
            infinite: Some(oo()),
            radicals,
            facts,
            squares,
        }));
    }
    if cell == -1 {
        let r: Basic = d2(&s2(a, x)?, &big_a)?;
        let big_x: Basic = s2(a, &d2(&m2(&big_a, &s2(&int(1), t)?)?, &a2(&int(1), t)?)?)?;
        let m: Basic = cancel(&d2(&a2(&big_a, &shift)?, &m2(&int(2), &big_a)?)?)?;
        let preimage: Basic = d2(&s2(&int(1), &r)?, &a2(&int(1), &r)?)?;
        return Ok(Some(CosineMap {
            x: big_x,
            m,
            g2: d2(&int(1), &big_a)?,
            sigma: int(1),
            preimage,
            infinite: Some(neg(&oo())?),
            radicals,
            facts,
            squares,
        }));
    }
    Ok(None)
}

fn parity_parts(g: &Basic, t: &Basic, w: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (numerator, denominator) = numer_denom(&cancel(g)?)?;
    if !is_polynomial(&numerator, t) || !is_polynomial(&denominator, t) {
        return Ok(None);
    }
    let minus_t: Basic = neg(t)?;
    let mirrored: Basic = subs(&denominator, t, &minus_t)?;
    let numerator: Basic = expand(&m2(&numerator, &mirrored)?)?;
    let denominator: Basic = expand(&m2(&denominator, &mirrored)?)?;
    let reflected: Basic = subs(&numerator, t, &minus_t)?;
    let even: Basic = expand(&d2(&a2(&numerator, &reflected)?, &int(2))?)?;
    let odd: Basic = cancel(&d2(&s2(&numerator, &reflected)?, &m2(&int(2), t)?)?)?;
    let mut converted_parts: Vec<Basic> = Vec::new();
    for polynomial in [&even, &odd, &denominator] {
        let Some(c) = coefficients(polynomial, t)? else {
            return Ok(None);
        };
        let mut converted: Basic = int(0);
        for (k, value) in &c {
            if k.rem_euclid(2) != 0 {
                return Ok(None);
            }
            converted = a2(&converted, &m2(value, &pwi(w, k / 2)?)?)?;
        }
        converted_parts.push(converted);
    }
    Ok(Some((
        cancel(&d2(&converted_parts[0], &converted_parts[2])?)?,
        cancel(&d2(&converted_parts[1], &converted_parts[2])?)?,
    )))
}

fn complex_reduction(
    r: &Basic,
    p: &Basic,
    e: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    depth: usize,
    factors: Option<ComplexFactors>,
) -> PolyResult<Option<ConditionalValue>> {
    let factors: ComplexFactors = match factors {
        Some(f) => f,
        None => match complex_factors(p, x, assumptions)? {
            Some(f) => f,
            None => return Ok(None),
        },
    };
    let roots: &[Basic] = &factors.roots;
    let assumptions: Vec<Basic> = with_facts(assumptions, &factors.facts);
    let (Some(lo_cell), Some(hi_cell)) = (position(a, roots, &assumptions)?, position(b, roots, &assumptions)?) else {
        return Ok(None);
    };
    let cell: i64 = if lo_cell.rem_euclid(2) != 0 {
        lo_cell
    } else {
        lo_cell + 1
    };
    if hi_cell != cell && hi_cell != cell + 1 {
        return Ok(None);
    }
    if roots.len() == 2 && (cell == -1 || cell == 3) {
        let numeric_: Option<&ComplexFactors> = if factors.facts.is_empty() { None } else { Some(&factors) };
        return inverted_reduction(r, p, e, x, roots, a, b, cell, &assumptions, depth, numeric_);
    }
    let lam: Basic = if cell == 2 * roots.len() as i64 - 1 {
        factors.lam.clone()
    } else {
        neg(&factors.lam)?
    };
    if ask_rel(RelOp::Gt, &lam, &int(0), &assumptions)? != Some(true) {
        return Ok(None);
    }
    // the map, the integrand in its variable and the fields of the
    // constants with what they computed are those of the same integrand
    // reduced before under other relations of its parameter (the cells
    // of the line of a real cube root): the dummies are the same ones
    let mut key: Vec<Basic> = vec![
        r.clone(),
        p.clone(),
        e.clone(),
        x.clone(),
        int(cell),
        factors.lam.clone(),
        factors.p.clone(),
        factors.q2.clone(),
    ];
    key.extend(factors.roots.iter().cloned());
    let known: Option<Rc<SharedReduction>> = if factors.facts.is_empty() {
        SHARED.with(|shared| shared.borrow().get(&key).cloned())
    } else {
        None
    };
    let shared: Rc<SharedReduction> = match known {
        Some(shared) => shared,
        None => {
            let variable: Basic = fresh("t", &[]);
            let Some(mapped) = cosine_map(&factors, cell, &variable, x)? else {
                return Ok(None);
            };
            let shared: Rc<SharedReduction> = Rc::new(SharedReduction {
                t: variable,
                s: positive_dummy("s"),
                mapping: mapped,
                fields: RefCell::new(HashMap::new()),
            });
            if factors.facts.is_empty() {
                SHARED.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    if cache.len() >= SHARED_SIZE {
                        cache.clear();
                    }
                    cache.insert(key, Rc::clone(&shared));
                });
            }
            shared
        }
    };
    let (t, mapping): (&Basic, &CosineMap) = (&shared.t, &shared.mapping);
    let (big_x, m) = (&mapping.x, &mapping.m);
    let assumptions: Vec<Basic> = with_facts(&assumptions, &mapping.facts);
    let (t0, t1) = (mapping.preimage(a, x)?, mapping.preimage(b, x)?);
    // P(X)^e = (lam/g2)^e (sigma X')^(2e) ((1 - t^2)(1 - m + m t^2))^e, the
    // rest of the integrand is R(X) X' dt
    // the constant sqrt(lam/g2) stays outside: G is a rational function of
    // t over the field of the roots and of the radicals of the map alone
    let xp: Basic = diff(big_x, t)?;
    let root: Basic = sqrt(&d2(&lam, &mapping.g2)?)?;
    let r_x: Basic = subs(r, x, big_x)?;
    let (g, scale): (Basic, Basic) = if *e == neg(&half())? {
        (m2(&r_x, &mapping.sigma)?, d2(&int(1), &root)?)
    } else {
        (
            chain(&[
                r_x.clone(),
                xp.clone(),
                mapping.sigma.clone(),
                xp.clone(),
                s2(&int(1), &pwi(t, 2)?)?,
                a2(&s2(&int(1), m)?, &m2(m, &pwi(t, 2)?)?)?,
            ])?,
            root.clone(),
        )
    };
    let s: &Basic = &shared.s;
    let mut exprs: Vec<Basic> = vec![g.clone(), m.clone()];
    exprs.extend(
        [&t0, &t1]
            .into_iter()
            .filter(|end| !is_oo(end) && !is_neg_oo(end))
            .cloned(),
    );
    let variables: [Basic; 2] = [t.clone(), s.clone()];
    let mut value: Option<Basic> = None;
    // the field of the constants: with the relations of the root and of
    // the radicals of the map, and when a computation fails there (the
    // square of a radical is a square in the field), with all of them
    // independent symbols
    for related in [true, false] {
        // (the ends of another range of the same integrand give the same
        // field when they bring no constant of their own)
        let signature: FieldSignature = FieldSignature {
            related,
            signature: constant_signature(&exprs, &variables, if related { &mapping.squares } else { &[] })?,
        };
        let known: Option<SharedField> = shared.fields.borrow().get(&signature).cloned();
        let (field, images): (Rc<dyn Fractions>, Vec<Basic>) = match known {
            Some(known) => (known.field, known.images),
            None => {
                let field: Rc<dyn Fractions> = Rc::from(if related {
                    constant_field(&exprs, &variables, &mapping.squares, factors.algebraic.as_ref(), false)?
                } else {
                    constant_field(&exprs, &variables, &[], None, false)?
                });
                // the poles of G: the images of those of R, and t = -1 (x infinite)
                let mut images: Vec<Basic> = vec![int(-1), int(1)];
                for pole in field.poles_of(r, x)?.unwrap_or_default() {
                    let image: Basic = mapping.preimage(&pole, x)?;
                    if is(&image, Predicate::finite) != Some(false) {
                        images.push(image);
                    }
                }
                shared.fields.borrow_mut().insert(
                    signature,
                    SharedField {
                        field: Rc::clone(&field),
                        images: images.clone(),
                    },
                );
                (field, images)
            }
        };
        let whole: Whole = Whole {
            r: r.clone(),
            x: x.clone(),
            a: a.clone(),
            b: b.clone(),
        };
        let parts_: CosineParts = CosineParts::new(&g, t, s, m, &assumptions, field, &images, whole)?;
        value = parts_.between(&t0, &t1)?;
        if value.is_some() || !parts_.field.failed() || (mapping.squares.is_empty() && factors.algebraic.is_none()) {
            break;
        }
    }
    let Some(value) = value else {
        return Ok(None);
    };
    leave_out_undefined(&m2(&scale, &value)?, &assumptions)?;
    let mut all_facts: Vec<Basic> = factors.facts.clone();
    all_facts.extend(mapping.facts.iter().cloned());
    Ok(restore(&m2(&scale, &reveal(&value)?)?, &mapping.radicals, &all_facts)?.map(plain_value))
}

/// The isolated values of the parameter at which a part of `value` (a
/// denominator, the argument of a logarithm) vanishes or is not defined,
/// left out of the value of the call of [`elliptic_integral`] under way;
/// the call is not `settled` when they are not found for a part
/// (`_leave_out_undefined`).
fn leave_out_undefined(value: &Basic, assumptions: &[Basic]) -> PolyResult<()> {
    if !collecting() {
        return Ok(());
    }
    let symbols: std::collections::BTreeSet<Basic> = value
        .free_symbols()
        .into_iter()
        .filter(|symbol| symbol.is_symbol() && !is_function_dummy(symbol))
        .collect();
    if symbols.is_empty() {
        return Ok(());
    }
    let total: Basic = add_all(&symbols.iter().cloned().collect::<Vec<Basic>>())?;
    let Some(interval) = interval_of(&total, &numeric_values(assumptions).1)? else {
        set_settled(false);
        return Ok(());
    };
    for part in crate::special_values::undefined_parts(value, &symbols)? {
        match zeros_of_part(&part, &interval)? {
            None => set_settled(false),
            Some(points) => leave_out(&interval.parameter, &points)?,
        }
    }
    Ok(())
}

/// The points of the interval at which a `part` of a value of the reduction
/// vanishes: factor by factor, a square root and an absolute value where
/// their arguments do, and a sum `u + v` of two products of square roots
/// (the numerators of the logarithms) among the zeros of `u**2 - v**2`;
/// `None` for another one (`_zeros_of_part`).
fn zeros_of_part(part: &Basic, interval: &Interval) -> PolyResult<Option<Vec<Basic>>> {
    let factors: Vec<Basic> = if part.is_mul() {
        part.args().to_vec()
    } else {
        vec![part.clone()]
    };
    let mut found: Vec<Basic> = Vec::new();
    for factor_ in &factors {
        let mut inner: Basic = factor_.clone();
        while (inner.is_pow() && inner.args()[1].is_rational_class()) || inner.is_function(Function::Abs) {
            inner = inner.args()[0].clone();
        }
        let points: Option<Vec<Basic>> = if inner.is_mul() {
            zeros_of_part(&inner, interval)?
        } else if inner.free_symbols().is_empty() {
            Some(Vec::new())
        } else {
            match interval.zeros(&inner)? {
                None if inner.is_add() => zeros_of_roots(&inner, interval)?,
                points => points,
            }
        };
        let Some(points) = points else {
            return Ok(None);
        };
        for point in points {
            if !found.contains(&point) {
                found.push(point);
            }
        }
    }
    Ok(Some(found))
}

/// The points of the interval at which a sum of two products of square
/// roots vanishes (`_zeros_of_roots`).
fn zeros_of_roots(e: &Basic, interval: &Interval) -> PolyResult<Option<Vec<Basic>>> {
    let mut rational: Basic = int(0);
    let mut groups: Vec<Basic> = Vec::new();
    for term in e.args() {
        let irrational: bool = term
            .preorder()
            .iter()
            .any(|node| node.is_pow() && !node.args()[1].is_integer_value() && !node.free_symbols().is_empty());
        if irrational {
            groups.push(term.clone());
        } else {
            rational = a2(&rational, term)?;
        }
    }
    if rational != int(0) {
        groups.push(rational);
    }
    if groups.len() != 2 {
        return Ok(None);
    }
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    let squared = |u: &Basic| crate::core::function::expand_with(&pwi(u, 2)?, true, hints);
    let norm: Basic = s2(&squared(&groups[0])?, &squared(&groups[1])?)?;
    let Some(points) = interval.zeros(&norm)? else {
        return Ok(None);
    };
    let mut found: Vec<Basic> = Vec::new();
    for point in points {
        let mut rule: Vec<(Basic, Basic)> = vec![(interval.parameter.clone(), point.clone())];
        for (symbol, square) in &interval.squares {
            let value: Basic = sqrt(&replaced(square, &rule)?)?;
            rule.push((symbol.clone(), value));
        }
        let at = crate::numeric::reliable_value(&replaced(e, &rule)?, 20, &[]);
        let away: bool = at.is_some_and(|at| {
            let (re, im) = parts(&at);
            re.to_f64().value().hypot(im.to_f64().value()) > 1e-12
        });
        if !away {
            found.push(point);
        }
    }
    Ok(Some(found))
}

/// The rational function `R(x)` of an integrand and its range `(a, b)`.
struct Whole {
    r: Basic,
    x: Basic,
    a: Basic,
    b: Basic,
}

impl Whole {
    /// Whether `R(x)` has all its poles in the `field` and none of them in
    /// `[a, b]` (`_regular_on`).
    fn regular_on(&self, field: &dyn Fractions, assumptions: &[Basic]) -> PolyResult<bool> {
        let Some(poles) = field.every_pole_of(&self.r, &self.x)? else {
            return Ok(false);
        };
        for pole in &poles {
            let below: bool = !is_neg_oo(&self.a) && ask_rel(RelOp::Lt, pole, &self.a, assumptions)? == Some(true);
            if !below && (is_oo(&self.b) || ask_rel(RelOp::Gt, pole, &self.b, assumptions)? != Some(true)) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// What the reduction of an integrand through the cosine map computes
/// whatever the relations of its parameters are: the variable `t` of the
/// map and the map, the variable `s` of the parts, and the fields of the
/// constants (with the relations of the radicals, and without them) with
/// the candidates for the poles of the integrand in `t`; a field keeps its
/// partial fractions and its reductions of the multiple poles
/// (`_SharedReduction`).
struct SharedReduction {
    t: Basic,
    s: Basic,
    mapping: CosineMap,
    fields: RefCell<HashMap<FieldSignature, SharedField>>,
}

/// The key of a field of [`SharedReduction`]: with the relations of the
/// radicals or without them, and the [`ConstantSignature`] of the
/// expressions.
#[derive(PartialEq, Eq, Hash)]
struct FieldSignature {
    related: bool,
    signature: ConstantSignature,
}

/// A field of the constants of [`SharedReduction`] with the candidates for
/// the poles of the integrand in `t`.
#[derive(Clone)]
struct SharedField {
    field: Rc<dyn Fractions>,
    images: Vec<Basic>,
}

thread_local! {
    /// the reductions of [`complex_reduction`] by the integrand, its
    /// range and the factors of its radicand (a few: the cells of one
    /// line) (`_SHARED`)
    static SHARED: RefCell<HashMap<Vec<Basic>, Rc<SharedReduction>>> = RefCell::new(HashMap::new());
}

/// (`_SHARED_SIZE`)
const SHARED_SIZE: usize = 8;

/// The integral over `t` from `t0` to `t1` of the even and odd parts of the
/// integrand after the cosine map, `G(t) = 2 Q_e(s) + 2 t Q_o(s)` with `s
/// = 1 - t**2` (`_CosineParts`): on a range of one sign `sigma`, with `u =
/// |t|`, the even part is a Legendre form and the odd part elementary in
/// `s`; a range of both signs is cut at `t = 0`. At the end where `G`
/// itself has the pole the integral diverges.
///
/// A pole of `G` at `tau` inside the cell is a pole `s = 1 - tau**2` of
/// both parts, on both sides of `t = 0`: a range on the side of `-tau`
/// which holds `-tau`, where `G` is regular, holds a pole of each part
/// (the mirror image of the pole of `G`), and the integrals of the parts
/// diverge there while that of `G` does not. The value is then the sum of
/// the finite parts of the two ([`from_zero`] with these poles as
/// `mirrors`), in which the singular terms cancel (the bug:
/// `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` had no value for `a < -8`,
/// where the pole `-2` lies beyond the real root and its image mirrors
/// into the range).
///
/// Where the assumptions do not tell whether the mirror image lies on the
/// range, and `G` is `regular` on it, the finite parts are taken in the one
/// form which holds in both cases (the bug: `sqrt(t**3 + t + a)/(t + 3)**3`
/// over `(0, oo)` had no value for `a < 0`, where the image of the pole `-3`
/// enters the range `(0, r)` of the negative radicand for a real root `1/2 <
/// r < 1` alone).
struct CosineParts {
    m: Basic,
    assumptions: Vec<Basic>,
    s: Basic,
    /// the field of the constants, in which the parts of `G` and their
    /// partial fractions are computed
    field: Rc<dyn Fractions>,
    valid: bool,
    q_e: Basic,
    q_o: Basic,
    /// the ends of the cell where G has a pole, and the integral diverges
    poles: Vec<Basic>,
    /// the poles `(1 - tau**2, tau)` of the parts which `G` has at `tau`
    /// and not at `-tau`, and the signs of these `tau`
    mirrors: Vec<Mirror>,
    sides: RefCell<HashMap<Basic, Option<i64>>>,
    /// the integrand and its range, and whether it has no pole there, once
    /// it was asked
    whole: Whole,
    known: Cell<Option<bool>>,
}

impl CosineParts {
    /// The parts of `G` in the `field` (`images`: values of `t` among which
    /// the poles of `G` are).
    fn new(
        g: &Basic,
        t: &Basic,
        s: &Basic,
        m: &Basic,
        assumptions: &[Basic],
        field: Rc<dyn Fractions>,
        images: &[Basic],
        whole: Whole,
    ) -> PolyResult<CosineParts> {
        let found = field.cosine_parts(g, t, images)?;
        let (q_e, q_o, poles, mirrors) = match &found {
            Some(parts_) => (
                parts_.even.clone(),
                parts_.odd.clone(),
                parts_.poles.clone(),
                parts_.mirrors.clone(),
            ),
            None => (int(0), int(0), Vec::new(), Vec::new()),
        };
        Ok(CosineParts {
            m: m.clone(),
            assumptions: assumptions.to_vec(),
            s: s.clone(),
            field,
            valid: found.is_some(),
            q_e,
            q_o,
            poles,
            mirrors,
            sides: RefCell::new(HashMap::new()),
            whole,
            known: Cell::new(None),
        })
    }

    /// Whether `G` has no pole on the range (asked once, when a pole of a
    /// part is not placed) (`regular`).
    fn regular(&self) -> PolyResult<bool> {
        if let Some(known) = self.known.get() {
            return Ok(known);
        }
        let found: bool = self.whole.regular_on(self.field.as_ref(), &self.assumptions)?;
        self.known.set(Some(found));
        Ok(found)
    }

    /// The poles of the parts which are not poles of `G` on the side
    /// `sigma` of `t = 0`: those of a `tau` of the other sign (`_mirrors`).
    fn mirrors_(&self, sigma: &Basic) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        for mirror in &self.mirrors {
            let known: Option<Option<i64>> = self.sides.borrow().get(&mirror.tau).cloned();
            let side: Option<i64> = match known {
                Some(side) => side,
                None => {
                    let side: Option<i64> = self.sign(&mirror.tau)?;
                    self.sides.borrow_mut().insert(mirror.tau.clone(), side);
                    side
                }
            };
            if let Some(side) = side {
                if side != 0 && int(side) == neg(sigma)? {
                    found.push(mirror.point.clone());
                }
            }
        }
        Ok(found)
    }

    fn between(&self, t0: &Basic, t1: &Basic) -> OptR {
        if !self.valid || self.poles.contains(t0) || self.poles.contains(t1) {
            return Ok(None);
        }
        let ends: bool = (*t0 == int(1) && *t1 == int(-1)) || (*t0 == int(-1) && *t1 == int(1));
        if ends {
            // the whole cell: twice the complete integral of the even part
            let Some(value) = self.piece(&int(0), &int(1), &int(1), true)? else {
                return Ok(None);
            };
            return Ok(Some(chain(&[int(2), t1.clone(), value])?));
        }
        let (Some(first_sign), Some(second_sign)) = (self.sign(t0)?, self.sign(t1)?) else {
            let value: Option<Basic> = self.first_kind(t0, t1)?;
            return match value {
                None => self.one_form(t0, t1),
                found => Ok(found),
            };
        };
        if first_sign == 0 || second_sign == 0 || first_sign == second_sign {
            let sigma: i64 = if first_sign == 1 || second_sign == 1 { 1 } else { -1 };
            return self.piece(&m2(&int(sigma), t0)?, &m2(&int(sigma), t1)?, &int(sigma), false);
        }
        // a range of both signs, cut at t = 0 (a piece which holds a
        // pole of the parts, the mirror image of one of the integrand,
        // is found before the other one is computed)
        let (start, end) = (m2(&int(first_sign), t0)?, m2(&int(second_sign), t1)?);
        if self.blocked(&start, &int(0), &int(first_sign))? || self.blocked(&int(0), &end, &int(second_sign))? {
            return Ok(None);
        }
        let Some(first) = self.piece(&start, &int(0), &int(first_sign), false)? else {
            return Ok(None);
        };
        let Some(second) = self.piece(&int(0), &end, &int(second_sign), false)? else {
            return Ok(None);
        };
        Ok(Some(a2(&first, &second)?))
    }

    /// Whether [`CosineParts::piece`] has no value on this range for a
    /// pole of a part which is not known to lie outside it, nor to be the
    /// mirror image of a pole of `G` inside it (what [`from_zero`] asks of
    /// every pole, asked before the work) (`_blocked`).
    fn blocked(&self, u0: &Basic, u1: &Basic, sigma: &Basic) -> PolyResult<bool> {
        let s0: Basic = self.field.normal(&cancel(&s2(&int(1), &pwi(u0, 2)?)?)?)?;
        let s1: Basic = self.field.normal(&cancel(&s2(&int(1), &pwi(u1, 2)?)?)?)?;
        if s0 == s1 {
            return Ok(false);
        }
        let Some(increasing) = ask_rel(RelOp::Lt, &s0, &s1, &self.assumptions)? else {
            return Ok(true);
        };
        let (lower, upper) = if increasing { (&s0, &s1) } else { (&s1, &s0) };
        let mirrors: Vec<Basic> = self.mirrors_(sigma)?;
        for q in [&self.q_e, &self.q_o] {
            if *q == int(0) {
                continue;
            }
            let Some(parts_) = self.field.partial_fractions(q)? else {
                return Ok(true);
            };
            for pole in &parts_.poles {
                if pole.beta != int(0)
                    && !outside(&pole.alpha, &pole.beta, lower, upper, &self.assumptions)?
                    && !mirror_inside(
                        &pole.alpha,
                        &pole.beta,
                        lower,
                        lower,
                        upper,
                        &self.assumptions,
                        self.field.as_ref(),
                        &mirrors,
                    )?
                    && !self.regular()?
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The integral of a constant `G` in the one form which holds on both
    /// sides of `t = 0`, `G (F(acos(t0) | m) - F(acos(t1) | m))` with the
    /// amplitude in `(0, pi)` (Byrd–Friedman 240.00, 241.00, where
    /// `cos(phi)` is the image of the end): for the ends whose side of `t =
    /// 0` the assumptions do not settle (a symbolic end, a root in a
    /// parameter), where the forms in `s = 1 - t**2` need the sign of each
    /// (the bug: `1/sqrt(x**3 - 1)` over `(c, oo)` with `c > 1` and
    /// `1/sqrt(x**3 - r**3)` over `(2, 3)` with `r < 1` had no value).
    /// `None` when `G` is not a constant (`_first_kind`).
    fn first_kind(&self, t0: &Basic, t1: &Basic) -> OptR {
        if self.q_o != int(0) || self.q_e.has(&self.s) {
            return Ok(None);
        }
        let at = |tau: &Basic| -> R {
            if *tau == int(1) {
                return Ok(int(0));
            }
            if *tau == int(-1) {
                return m2(&int(2), &cached(Function::EllipticK, std::slice::from_ref(&self.m))?);
            }
            let angle: Basic = apply(Function::Acos, std::slice::from_ref(tau))?;
            cached(Function::EllipticF, &[angle, self.m.clone()])
        };
        Ok(Some(chain(&[int(2), self.q_e.clone(), s2(&at(t0)?, &at(t1)?)?])?))
    }

    /// The integral in the one form which holds on both sides of `t = 0`,
    /// for the ends whose side the assumptions do not settle (the bug:
    /// `t/sqrt((t - r)*(t**2 + r*t + r**2 + 1))` over `(0, 1)` had no value
    /// for `-1 < r < 0`, the image of the end `1` changing its sign
    /// inside): with `theta = acos(t)` in `(0, pi)` the even part is
    /// `Phi(t0) - Phi(t1)` for the antiderivative `Phi` in `theta`
    /// normalised at `theta = 0` ([`Radical::LegendreCosine`]; twice the
    /// complete integral at `t = -1`), and the odd part is a function of `s
    /// = 1 - t**2` as it is. On the way from `theta = 0` the point `s`
    /// leaves `0` and may pass through `1` and come back: no pole of a part
    /// may lie in `(0, 1]` unless `G` is regular on the range (the finite
    /// parts then, on either side of the pole). At `s = 0` there may be one,
    /// where `G` has a pole at the one of `1` and `-1` which is not an end
    /// (the bug: `sqrt(x**3 - r**3)/(x + 1)` over `(r, 1)` had no value for
    /// `0 < r < 1`) (`_one_form`).
    fn one_form(&self, t0: &Basic, t1: &Basic) -> OptR {
        let field: &dyn Fractions = self.field.as_ref();
        let regular: bool = self.regular()?;
        let mut total: Basic = int(0);
        for (tau, weight) in [(t0, 1i64), (t1, -1)] {
            let at_end: bool = *tau == int(-1);
            if *tau == int(1) {
                // (with a pole of the parts at s = 0, the mirror image of
                // one of G at the other end t = -1, the regularised
                // antiderivatives, odd in theta, whose singular terms
                // cancel: 0 too)
                continue;
            }
            let point: Basic = if at_end {
                int(0)
            } else {
                field.normal(&cancel(&s2(&int(1), &pwi(tau, 2)?)?)?)?
            };
            if self.q_e != int(0) {
                let even: Option<Basic> = if at_end {
                    let complete: Option<Basic> = from_zero(
                        &self.q_e,
                        &self.s,
                        &int(1),
                        &Radical::Legendre(self.m.clone()),
                        &self.assumptions,
                        &int(0),
                        &int(1),
                        field,
                        &[],
                        true,
                        regular,
                    )?;
                    match complete {
                        None => None,
                        Some(complete) => Some(m2(&int(2), &complete)?),
                    }
                } else {
                    from_zero(
                        &self.q_e,
                        &self.s,
                        &point,
                        &Radical::LegendreCosine {
                            m: self.m.clone(),
                            tau: tau.clone(),
                        },
                        &self.assumptions,
                        &int(0),
                        &int(1),
                        field,
                        &[],
                        true,
                        regular,
                    )?
                };
                let Some(even) = even else {
                    return Ok(None);
                };
                total = a2(&total, &m2(&int(weight), &even)?)?;
            }
            if self.q_o != int(0) && !at_end {
                let Some(odd) = from_zero(
                    &self.q_o,
                    &self.s,
                    &point,
                    &Radical::Elementary(self.m.clone()),
                    &self.assumptions,
                    &int(0),
                    &int(1),
                    field,
                    &[],
                    true,
                    regular,
                )?
                else {
                    return Ok(None);
                };
                total = a2(&total, &m2(&int(weight), &odd)?)?;
            }
        }
        Ok(Some(total))
    }

    fn sign(&self, tau: &Basic) -> PolyResult<Option<i64>> {
        if *tau == int(0) {
            return Ok(Some(0));
        }
        if ask_rel(RelOp::Gt, tau, &int(0), &self.assumptions)? == Some(true) {
            return Ok(Some(1));
        }
        if ask_rel(RelOp::Lt, tau, &int(0), &self.assumptions)? == Some(true) {
            return Ok(Some(-1));
        }
        Ok(None)
    }

    /// The integral over `t` from `sigma u0` to `sigma u1`, with `u0, u1`
    /// in `[0, 1]` (of the even part alone when asked) (`_piece`).
    fn piece(&self, u0: &Basic, u1: &Basic, sigma: &Basic, even_only: bool) -> OptR {
        let s0: Basic = self.field.normal(&cancel(&s2(&int(1), &pwi(u0, 2)?)?)?)?;
        let s1: Basic = self.field.normal(&cancel(&s2(&int(1), &pwi(u1, 2)?)?)?)?;
        if s0 == s1 {
            return Ok(Some(int(0)));
        }
        let Some(increasing) = ask_rel(RelOp::Lt, &s0, &s1, &self.assumptions)? else {
            return Ok(None);
        };
        let (lower, upper) = if increasing { (&s0, &s1) } else { (&s1, &s0) };
        let mut total: Basic = int(0);
        let pieces: [(&Basic, Radical, Basic, bool); 2] = [
            (&self.q_e, Radical::Legendre(self.m.clone()), sigma.clone(), true),
            (&self.q_o, Radical::Elementary(self.m.clone()), int(1), false),
        ];
        // (the whole cell holds the poles themselves: no mirror image there)
        let mirrors: Vec<Basic> = if even_only { Vec::new() } else { self.mirrors_(sigma)? };
        for (q, radical_, weight, legendre) in pieces {
            if *q == int(0) || (even_only && !legendre) {
                continue;
            }
            let field: &dyn Fractions = self.field.as_ref();
            let at = |point: &Basic, regular: bool| -> OptR {
                from_zero(
                    q,
                    &self.s,
                    point,
                    &radical_,
                    &self.assumptions,
                    lower,
                    upper,
                    field,
                    &mirrors,
                    true,
                    regular,
                )
            };
            let mut at_s0: Option<Basic> = at(&s0, false)?;
            let mut at_s1: Option<Basic> = if at_s0.is_none() { None } else { at(&s1, false)? };
            if at_s1.is_none() && !even_only && self.regular()? {
                at_s0 = at(&s0, true)?;
                at_s1 = if at_s0.is_none() { None } else { at(&s1, true)? };
            }
            let (Some(at_s0), Some(at_s1)) = (at_s0, at_s1) else {
                return Ok(None);
            };
            total = a2(&total, &m2(&weight, &s2(&at_s0, &at_s1)?)?)?;
        }
        Ok(Some(total))
    }
}

/// The numerical factorisation of a radicand with rational coefficients:
/// its real roots and its complex pairs as dummies with numeric values
/// (`_Numeric`).
struct Numeric {
    reals: Vec<Basic>,
    pairs: Vec<(Basic, Basic)>,
    facts: Vec<Basic>,
}

const PRECISION: usize = 200;

fn numeric_factors(p: &Basic, x: &Basic) -> PolyResult<Option<Numeric>> {
    let Some(dense) = rational_coefficients(p, x)? else {
        return Ok(None);
    };
    let Some(exact_reals) = real_roots_rational(p, x)? else {
        return Ok(None);
    };
    let degree_: usize = dense.len() - 1;
    let mut common: Int = Int::from(1);
    for c in &dense {
        let d: Int = denom(c);
        common = crate::numbers::lcm(&common, &d);
    }
    let integers: Vec<Int> = dense
        .iter()
        .map(|c| numer(&(c.clone() * Rat::from(common.clone()))))
        .collect();
    let Some(numerical) = crate::identification::polyroots(&integers, PRECISION, 200, 2 * PRECISION) else {
        return Ok(None);
    };
    let mut upper: Vec<Complex> = numerical.into_iter().filter(|r| parts(r).1 > Real::ZERO).collect();
    upper.sort_by(|a, b| {
        parts(a)
            .0
            .to_f64()
            .value()
            .partial_cmp(&parts(b).0.to_f64().value())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if exact_reals.len() + 2 * upper.len() != degree_ {
        return Ok(None);
    }
    let mut reals: Vec<Basic> = Vec::new();
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let mut facts: Vec<Basic> = Vec::new();
    for r in exact_reals {
        if r.is_rational_class() {
            reals.push(r);
            continue;
        }
        let c: Basic = real_dummy("r");
        facts.push(rel(RelOp::Eq, &c, &r)?);
        reals.push(c);
    }
    for z in &upper {
        let Some((real_part, modulus2)) = algebraic_parts(p, x, z)? else {
            return Ok(None);
        };
        let (pp, q2) = (real_dummy("p"), positive_dummy("q2"));
        facts.push(rel(RelOp::Eq, &pp, &real_part)?);
        facts.push(rel(RelOp::Eq, &q2, &s2(&modulus2, &pwi(&real_part, 2)?)?)?);
        pairs.push((pp, q2));
    }
    Ok(Some(Numeric { reals, pairs, facts }))
}

fn algebraic_parts(p: &Basic, x: &Basic, r: &Complex) -> PolyResult<Option<(Basic, Basic)>> {
    let (y, z) = (fresh("y", &[]), fresh("z", &[]));
    let Some(n) = degree(p, x)? else { return Ok(None) };
    let p_y: Basic = subs(p, x, &y)?;
    let images: [Basic; 2] = [
        subs(p, x, &s2(&m2(&int(2), &z)?, &y)?)?,
        expand(&m2(&pwi(&y, n)?, &subs(p, x, &d2(&z, &y)?)?)?)?,
    ];
    let (re, im) = parts(r);
    let targets: [Real; 2] = [re.clone(), &(&re * &re) + &(&im * &im)];
    let tiny = |k: i64| {
        let mut ten: Int = Int::from(1);
        for _ in 0..2 * k {
            ten *= Int::from(10);
        }
        real_rat(&(Rat::from(Int::from(1)) / Rat::from(ten)), PRECISION)
    };
    let mut found: Vec<Basic> = Vec::new();
    for (image, target) in images.iter().zip(targets.iter()) {
        let squarefree = (|| -> PolyResult<Vec<(Basic, Basic)>> {
            let combined: Basic = crate::polys::polytools::resultant_expr(&p_y, image, std::slice::from_ref(&y))?;
            Ok(crate::polys::polytools::sqf_list(&combined, std::slice::from_ref(&z))?.1)
        })();
        let squarefree = match squarefree {
            Ok(v) => v,
            Err(err) if gives_up(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        let mut part: Basic = int(1);
        for (base, _) in &squarefree {
            part = m2(&part, base)?;
        }
        let candidates: Vec<Basic> = match real_roots_rational(&expand(&part)?, &z)? {
            Some(c) if !c.is_empty() => c,
            _ => return Ok(None),
        };
        // squared distances, compared with the squares of the tolerances
        let mut distances: Vec<(Real, usize)> = Vec::new();
        for (i, c) in candidates.iter().enumerate() {
            let Some(value) = numeric_value(c, PRECISION) else {
                return Ok(None);
            };
            let (vr, vi) = parts(&value);
            let dr: Real = &vr - target;
            distances.push((&(&dr * &dr) + &(&vi * &vi), i));
        }
        distances.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        if distances.len() > 1 && distances[1].0 < tiny(20) {
            return Ok(None);
        }
        if distances[0].0 > tiny(30) {
            return Ok(None);
        }
        found.push(candidates[distances[0].1].clone());
    }
    Ok(Some((found[0].clone(), found[1].clone())))
}

struct TwoPairs {
    lam: Basic,
    pairs: Vec<(Basic, Basic)>,
    facts: Vec<Basic>,
}

fn two_pairs(p: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<TwoPairs>> {
    let Some((coefficient, factors)) = factor_list_(p, x)? else {
        return Ok(None);
    };
    let mut lam: Basic = coefficient;
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let mut facts: Vec<Basic> = Vec::new();
    for (factor, multiplicity) in factors {
        if !factor.has(x) {
            lam = m2(&lam, &pwi(&factor, multiplicity)?)?;
            continue;
        }
        if multiplicity != 1 {
            return Ok(None);
        }
        let Some(c) = coefficients(&factor, x)? else {
            return Ok(None);
        };
        let d: i64 = top(&c);
        let lead: Basic = c[&d].clone();
        lam = m2(&lam, &lead)?;
        if d == 2 {
            let c1: Basic = cancel(&d2(&get(&c, 1), &lead)?)?;
            let c0: Basic = cancel(&d2(&get(&c, 0), &lead)?)?;
            let p_: Basic = d2(&neg(&c1)?, &int(2))?;
            pairs.push((p_.clone(), cancel(&s2(&c0, &pwi(&p_, 2)?)?)?));
        } else if d == 4 && free(&factor).iter().all(|s| s == x) {
            let Some(numeric_) = numeric_factors(&cancel(&d2(&factor, &lead)?)?, x)? else {
                return Ok(None);
            };
            if !numeric_.reals.is_empty() {
                return Ok(None);
            }
            pairs.extend(numeric_.pairs);
            facts.extend(numeric_.facts);
        } else {
            return Ok(None);
        }
    }
    if pairs.len() != 2 {
        return Ok(None);
    }
    let combined: Vec<Basic> = with_facts(assumptions, &facts);
    for (_, q2) in &pairs {
        if ask_rel(RelOp::Gt, q2, &int(0), &combined)? != Some(true) {
            return Ok(None);
        }
    }
    Ok(Some(TwoPairs {
        lam: cancel(&lam)?,
        pairs,
        facts,
    }))
}

/// The map `t -> x` of two complex pairs (`_TangentMap`).
struct TangentMap {
    x: Basic,
    xp: Basic,
    preimage: Basic,
    pole: Option<Basic>,
    infinite: Basic,
    lam_: Basic,
    m: Basic,
    b1b2: Basic,
    bilinear: bool,
    radicals: Vec<(Basic, Basic)>,
    facts: Vec<Basic>,
}

impl TangentMap {
    fn preimage(&self, y: &Basic, x: &Basic) -> R {
        if is_oo(y) || is_neg_oo(y) {
            return Ok(if self.bilinear {
                self.infinite.clone()
            } else {
                y.clone()
            });
        }
        cancel(&subs(&self.preimage, x, y)?)
    }
}

fn named(value: &Basic, facts: &mut Vec<Basic>, numeric_: bool) -> R {
    if !numeric_ || free(value).is_empty() {
        return Ok(value.clone());
    }
    let symbol: Basic = positive_dummy("c");
    facts.push(rel(RelOp::Eq, &symbol, value)?);
    Ok(symbol)
}

fn tangent_map(
    pairs: &[(Basic, Basic)],
    t: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    numeric_: bool,
) -> PolyResult<Option<TangentMap>> {
    let ((p1, q1), (p2, q2)) = (&pairs[0], &pairs[1]);
    let mut radicals: Vec<(Basic, Basic)> = Vec::new();
    let mut facts: Vec<Basic> = Vec::new();
    let (big_x, mut big_a, mut big_b, preimage_, xp, pole, infinite, bilinear);
    if cancel(&s2(p1, p2)?)? == int(0) {
        big_x = a2(p1, t)?;
        big_a = vec![int(1), int(1)];
        big_b = vec![q1.clone(), q2.clone()];
        preimage_ = s2(x, p1)?;
        xp = int(1);
        pole = None;
        infinite = oo();
        bilinear = false;
    } else {
        let c1: Basic = a2(&pwi(p1, 2)?, q1)?;
        let c2: Basic = a2(&pwi(p2, 2)?, q2)?;
        let u: Basic = cancel(&d2(&s2(&c1, &c2)?, &s2(p1, p2)?)?)?;
        let v: Basic = cancel(&s2(&m2(p1, &u)?, &c1)?)?;
        let d: Basic = radical(
            &cancel(&s2(&pwi(&u, 2)?, &m2(&int(4), &v)?)?)?,
            &mut radicals,
            &mut facts,
            None,
        )?;
        if !radicals.is_empty() {
            facts.push(rel(RelOp::Gt, &pwi(&d, 2)?, &pwi(&s2(&u, &m2(&int(2), p1)?)?, 2)?)?);
        }
        let mut alpha: Basic = d2(&a2(&u, &d)?, &int(2))?;
        let mut beta: Basic = d2(&s2(&u, &d)?, &int(2))?;
        if numeric_ {
            let (alpha_, beta_) = (real_dummy("alpha"), real_dummy("beta"));
            facts.push(rel(RelOp::Eq, &alpha_, &alpha)?);
            facts.push(rel(RelOp::Eq, &beta_, &beta)?);
            alpha = alpha_;
            beta = beta_;
        }
        big_x = d2(&a2(&beta, &m2(&alpha, t)?)?, &a2(&int(1), t)?)?;
        let at = |point: &Basic, pp: &Basic, qq: &Basic| a2(&pwi(&s2(point, pp)?, 2)?, qq);
        let a1: Basic = at(&alpha, p1, q1)?;
        let a2_: Basic = at(&alpha, p2, q2)?;
        let b1: Basic = at(&beta, p1, q1)?;
        let b2: Basic = at(&beta, p2, q2)?;
        big_a = vec![named(&a1, &mut facts, numeric_)?, named(&a2_, &mut facts, numeric_)?];
        big_b = vec![named(&b1, &mut facts, numeric_)?, named(&b2, &mut facts, numeric_)?];
        preimage_ = d2(&s2(x, &beta)?, &s2(&alpha, x)?)?;
        xp = d2(&s2(&alpha, &beta)?, &pwi(&a2(&int(1), t)?, 2)?)?;
        pole = Some(alpha);
        infinite = int(-1);
        bilinear = true;
    }
    let assumptions: Vec<Basic> = with_facts(assumptions, &facts);
    let order = |aa: &[Basic], bb: &[Basic]| -> PolyResult<Option<bool>> {
        ask_rel(RelOp::Lt, &m2(&aa[1], &bb[0])?, &m2(&aa[0], &bb[1])?, &assumptions)
    };
    let Some(ordered) = order(&big_a, &big_b)? else {
        return Ok(None);
    };
    if !ordered {
        big_a.reverse();
        big_b.reverse();
        if order(&big_a, &big_b)? != Some(true) {
            return Ok(None);
        }
    }
    let lam_: Basic = radical(&cancel(&d2(&big_b[0], &big_a[0])?)?, &mut radicals, &mut facts, None)?;
    let m: Basic = cancel(&s2(
        &int(1),
        &d2(&m2(&big_a[1], &big_b[0])?, &m2(&big_a[0], &big_b[1])?)?,
    )?)?;
    Ok(Some(TangentMap {
        x: big_x,
        xp,
        preimage: preimage_,
        pole,
        infinite,
        lam_,
        m,
        b1b2: m2(&big_b[0], &big_b[1])?,
        bilinear,
        radicals,
        facts,
    }))
}

fn two_pairs_reduction(
    r: &Basic,
    p: &Basic,
    e: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    let Some(factors) = two_pairs(p, x, assumptions)? else {
        return Ok(None);
    };
    let assumptions: Vec<Basic> = with_facts(assumptions, &factors.facts);
    if ask_rel(RelOp::Gt, &factors.lam, &int(0), &assumptions)? != Some(true) {
        return Ok(None);
    }
    if ask_rel(RelOp::Lt, a, b, &assumptions)? != Some(true) {
        return Ok(None);
    }
    let t: Basic = fresh("t", &[]);
    let Some(mut mapping) = tangent_map(&factors.pairs, &t, x, &assumptions, !factors.facts.is_empty())? else {
        return Ok(None);
    };
    let assumptions: Vec<Basic> = with_facts(&assumptions, &mapping.facts);
    let mut pieces: Vec<(Basic, Basic)> = vec![(a.clone(), b.clone())];
    let pole: Option<Basic> = mapping.pole.clone();
    if let Some(pole) = &pole {
        let Some(inside) = position_of(pole, a, b, &assumptions)? else {
            return Ok(None);
        };
        if inside {
            pieces = vec![(a.clone(), pole.clone()), (pole.clone(), b.clone())];
        }
    }
    let (lam_, m) = (mapping.lam_.clone(), mapping.m.clone());
    let product: Basic = cancel(&m2(&factors.lam, &mapping.b1b2)?)?;
    let root: Basic = radical(&product, &mut mapping.radicals, &mut mapping.facts, None)?;
    let assumptions: Vec<Basic> = with_facts(&assumptions, &mapping.facts);
    let mut g: Basic = m2(&subs(r, x, &mapping.x)?, &mapping.xp)?;
    if mapping.bilinear {
        g = m2(&g, &pw(&pwi(&a2(&int(1), &t)?, 2)?, &m2(&int(-2), e)?)?)?;
    }
    let g: Basic = cancel(&g)?;
    if !is_rational_function(&g, &t) {
        return Ok(None);
    }
    let w: Basic = positive_dummy("w");
    let Some((even, odd)) = parity_parts(&g, &t, &w)? else {
        return Ok(None);
    };
    let s: Basic = positive_dummy("s");
    let one_minus_s: Basic = s2(&int(1), &s)?;
    let value_w: Basic = d2(&m2(&pwi(&lam_, 2)?, &s)?, &one_minus_s)?;
    let g_e: Basic = subs(&even, &w, &value_w)?;
    let g_o: Basic = subs(&odd, &w, &value_w)?;
    let (q, h) = if *e == neg(&half())? {
        let c0: Basic = d2(&lam_, &root)?;
        (
            cancel(&d2(&m2(&c0, &g_e)?, &int(2))?)?,
            cancel(&d2(
                &chain(&[c0.clone(), lam_.clone(), g_o.clone()])?,
                &m2(&int(2), &one_minus_s)?,
            )?)?,
        )
    } else {
        let c0: Basic = m2(&lam_, &root)?;
        let one_minus_ms: Basic = s2(&int(1), &m2(&m, &s)?)?;
        (
            cancel(&d2(
                &chain(&[c0.clone(), g_e.clone(), one_minus_ms.clone()])?,
                &m2(&int(2), &pwi(&one_minus_s, 2)?)?,
            )?)?,
            cancel(&d2(
                &chain(&[c0.clone(), lam_.clone(), g_o.clone(), one_minus_ms])?,
                &m2(&int(2), &pwi(&one_minus_s, 3)?)?,
            )?)?,
        )
    };
    let field: Box<dyn Fractions> = constant_field(
        &[q.clone(), m.clone(), lam_.clone()],
        std::slice::from_ref(&s),
        &[],
        None,
        false,
    )?;
    let parts_ = TangentParts {
        field,
        q,
        h,
        s,
        m,
        lam_,
        assumptions: assumptions.clone(),
    };
    let mut total: Basic = int(0);
    for (lo, hi) in pieces {
        let t0: Basic = if Some(&lo) == pole.as_ref() {
            neg(&oo())?
        } else {
            mapping.preimage(&lo, x)?
        };
        let t1: Basic = if Some(&hi) == pole.as_ref() {
            oo()
        } else {
            mapping.preimage(&hi, x)?
        };
        let Some(value) = parts_.between(&t0, &t1)? else {
            return Ok(None);
        };
        total = a2(&total, &value)?;
    }
    let mut all_facts: Vec<Basic> = factors.facts.clone();
    all_facts.extend(mapping.facts.iter().cloned());
    Ok(restore(&reveal(&total)?, &mapping.radicals, &all_facts)?.map(plain_value))
}

fn position_of(point: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    let below: Option<bool> = if is_neg_oo(a) {
        Some(true)
    } else {
        let mut below = ask_rel(RelOp::Lt, a, point, assumptions)?;
        if below.is_none() && ask_rel(RelOp::Ge, a, point, assumptions)? == Some(true) {
            below = Some(false);
        }
        below
    };
    let above: Option<bool> = if is_oo(b) {
        Some(true)
    } else {
        let mut above = ask_rel(RelOp::Lt, point, b, assumptions)?;
        if above.is_none() && ask_rel(RelOp::Ge, point, b, assumptions)? == Some(true) {
            above = Some(false);
        }
        above
    };
    match (below, above) {
        (Some(x), Some(y)) => Ok(Some(x && y)),
        _ => Ok(None),
    }
}

/// The parts of the integrand after the tangent map (`_TangentParts`).
struct TangentParts {
    field: Box<dyn Fractions>,
    q: Basic,
    h: Basic,
    s: Basic,
    m: Basic,
    lam_: Basic,
    assumptions: Vec<Basic>,
}

impl TangentParts {
    fn between(&self, t0: &Basic, t1: &Basic) -> OptR {
        let (Some(first_sign), Some(second_sign)) = (self.sign(t0)?, self.sign(t1)?) else {
            return Ok(None);
        };
        if first_sign == 0 || second_sign == 0 || first_sign == second_sign {
            let sigma: i64 = if first_sign == 1 || second_sign == 1 { 1 } else { -1 };
            return self.piece(&m2(&int(sigma), t0)?, &m2(&int(sigma), t1)?, &int(sigma));
        }
        let first = self.piece(&m2(&int(first_sign), t0)?, &int(0), &int(first_sign))?;
        let second = self.piece(&int(0), &m2(&int(second_sign), t1)?, &int(second_sign))?;
        match (first, second) {
            (Some(a), Some(b)) => Ok(Some(a2(&a, &b)?)),
            _ => Ok(None),
        }
    }

    fn sign(&self, tau: &Basic) -> PolyResult<Option<i64>> {
        if *tau == int(0) {
            return Ok(Some(0));
        }
        if is_oo(tau) {
            return Ok(Some(1));
        }
        if is_neg_oo(tau) {
            return Ok(Some(-1));
        }
        if ask_rel(RelOp::Gt, tau, &int(0), &self.assumptions)? == Some(true) {
            return Ok(Some(1));
        }
        if ask_rel(RelOp::Lt, tau, &int(0), &self.assumptions)? == Some(true) {
            return Ok(Some(-1));
        }
        Ok(None)
    }

    fn s_of(&self, u: &Basic) -> R {
        if is_oo(u) {
            return Ok(int(1));
        }
        let u2: Basic = pwi(u, 2)?;
        cancel(&d2(&u2, &a2(&pwi(&self.lam_, 2)?, &u2)?)?)
    }

    fn piece(&self, u0: &Basic, u1: &Basic, sigma: &Basic) -> OptR {
        let (s0, s1) = (self.s_of(u0)?, self.s_of(u1)?);
        if s0 == s1 {
            return Ok(Some(int(0)));
        }
        let Some(increasing) = ask_rel(RelOp::Lt, &s0, &s1, &self.assumptions)? else {
            return Ok(None);
        };
        let (lower, upper) = if increasing { (&s0, &s1) } else { (&s1, &s0) };
        let mut total: Basic = int(0);
        if self.q != int(0) {
            let legendre: Radical = Radical::Legendre(self.m.clone());
            let field: &dyn Fractions = self.field.as_ref();
            let at_s0 = from_zero(
                &self.q,
                &self.s,
                &s0,
                &legendre,
                &self.assumptions,
                lower,
                upper,
                field,
                &[],
                true,
                false,
            )?;
            let at_s1 = from_zero(
                &self.q,
                &self.s,
                &s1,
                &legendre,
                &self.assumptions,
                lower,
                upper,
                field,
                &[],
                true,
                false,
            )?;
            let (Some(at_s0), Some(at_s1)) = (at_s0, at_s1) else {
                return Ok(None);
            };
            total = a2(&total, &m2(sigma, &s2(&at_s1, &at_s0)?)?)?;
        }
        if self.h != int(0) {
            if !poles_outside(&self.h, &self.s, lower, upper, &self.assumptions)? {
                return Ok(None);
            }
            let Some(big_f) = odd_antiderivative(&self.h, &self.s, &self.m)? else {
                return Ok(None);
            };
            total = s2(&a2(&total, &subs(&big_f, &self.s, &s1)?)?, &subs(&big_f, &self.s, &s0)?)?;
        }
        Ok(Some(total))
    }
}

fn poles_outside(h: &Basic, s: &Basic, lower: &Basic, upper: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let (_, denominator) = numer_denom(&cancel(h)?)?;
    if !denominator.has(s) {
        return Ok(true);
    }
    let Some((_, factors)) = factor_list_(&denominator, s)? else {
        return Ok(false);
    };
    for (factor, _) in factors {
        if !factor.has(s) {
            continue;
        }
        let Some(d) = degree(&factor, s)? else { return Ok(false) };
        let candidates = if d <= 2 {
            low_degree_roots(&factor, s)?
        } else {
            real_roots_rational(&factor, s)?
        };
        let Some(candidates) = candidates else { return Ok(false) };
        for p in candidates {
            let real: Option<bool> = is(&p, Predicate::extended_real);
            if real == Some(false) {
                continue;
            }
            if real.is_none()
                && ask_rel(
                    RelOp::Eq,
                    &crate::functions::elementary::complexes::im(&p)?,
                    &int(0),
                    assumptions,
                )? == Some(false)
            {
                continue;
            }
            if ask_rel(RelOp::Gt, &m2(&s2(&p, lower)?, &s2(&p, upper)?)?, &int(0), assumptions)? != Some(true) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn odd_antiderivative(h: &Basic, s: &Basic, m: &Basic) -> OptR {
    let v: Basic = positive_dummy("v");
    let at_v: Basic = d2(&s2(&int(1), &pwi(&v, 2)?)?, m)?;
    let rational: Basic = cancel(&d2(&m2(&int(-2), &subs(h, s, &at_v)?)?, m)?)?;
    if !is_rational_function(&rational, &v) {
        return Ok(None);
    }
    let symbol: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
    let found = crate::timeout::attempt_within(budget(), || {
        let integrand = crate::integrals::risch::rationaltools::Integrand::of(&rational)?;
        crate::integrals::risch::rationaltools::ratint(&integrand, &v, &symbol, None)
    })?;
    let Some(big_f) = found else { return Ok(None) };
    Ok(Some(subs(&big_f, &v, &sqrt(&s2(&int(1), &m2(m, s)?)?)?)?))
}

fn at_arcsine(f: &Basic, x: &Basic, s: &Basic) -> R {
    let (root, co_root) = (sqrt(s)?, sqrt(&s2(&int(1), s)?)?);
    let node = |g: Function| apply(g, std::slice::from_ref(x));
    let rule: Vec<(Basic, Basic)> = vec![
        (node(Function::Sin)?, root.clone()),
        (node(Function::Cos)?, co_root.clone()),
        (node(Function::Tan)?, d2(&root, &co_root)?),
        (node(Function::Cot)?, d2(&co_root, &root)?),
        (node(Function::Sec)?, d2(&int(1), &co_root)?),
        (node(Function::Csc)?, d2(&int(1), &root)?),
    ];
    subs(&replaced(f, &rule)?, x, &asin(&root)?)
}

/// `Q(sin(x)**2) (1 - m sin(x)**2)**(+-1/2)` over `(0, phi)` through
/// `s = sin(x)**2`; a function of `cos(x)` alone over `(0, phi)` with
/// `phi <= pi` at the half angle, `cos(x) = 1 - 2*sin(x/2)**2`
/// (`_trigonometric`).
fn trigonometric(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    let mut found = trigonometric_squares(f, x, a, b, assumptions)?;
    if found.is_some() {
        return Ok(found);
    }
    let cosine: Basic = apply(Function::Cos, std::slice::from_ref(x))?;
    if *a == int(0)
        && f.has(&cosine)
        && ask_rel(RelOp::Gt, b, &int(0), assumptions)? == Some(true)
        && ask_rel(RelOp::Le, b, &pi(), assumptions)? == Some(true)
    {
        let u: Basic = real_dummy("u");
        let sine: Basic = apply(Function::Sin, std::slice::from_ref(&u))?;
        let rule: Vec<(Basic, Basic)> = vec![(cosine.clone(), s2(&int(1), &m2(&int(2), &pwi(&sine, 2)?)?)?)];
        let g: Basic = replaced(f, &rule)?;
        if !g.has(x) {
            found = trigonometric_squares(&m2(&int(2), &g)?, &u, a, &d2(b, &int(2))?, assumptions)?;
        }
    }
    if let Some(value) = &found {
        if value.condition == crate::core::logic::true_() {
            return Ok(found);
        }
    }
    let Some((h, v, lower, upper)) = cosine_substitution(f, x, a, b, assumptions)? else {
        return Ok(found);
    };
    let mut value: Option<ConditionalValue> = reduce(&h, &v, &lower, &upper, assumptions, 0)?;
    if value.is_none() {
        value = by_signs(&h, &v, &lower, &upper, assumptions)?;
    }
    Ok(if value.is_none() { found } else { value })
}

/// `(h, u, lower, upper)` with `Integral(f, (x, a, b)) == Integral(h, (u,
/// lower, upper))` for a function `f` of `cos(x)` alone over a range with
/// `0 <= a < b <= pi`, on which `u = cos(x)` decreases from `cos(a)` to
/// `cos(b)` and `dx = -du/sqrt(1 - u**2)`: `h = f(u)/sqrt(1 - u**2)`,
/// algebraic when `f` is. The radicand of `f` is not asked to be positive:
/// `1/sqrt(a - cos(x))` over `(0, pi)` becomes `1/(sqrt(a - u)*sqrt(1 -
/// u**2))` over `(-1, 1)`, whose cases in `a` are those of the position of
/// `a` against the range. `None` when `f` is another function of `x` or the
/// range is not known to lie in `[0, pi]` (`cosine_substitution`).
pub fn cosine_substitution(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<(Basic, Basic, Basic, Basic)>> {
    let cosine: Basic = apply(Function::Cos, std::slice::from_ref(x))?;
    if !f.has(&cosine) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    if *a != int(0) && ask_rel(RelOp::Ge, a, &int(0), assumptions)? != Some(true) {
        return Ok(None);
    }
    if *b != pi() && ask_rel(RelOp::Le, b, &pi(), assumptions)? != Some(true) {
        return Ok(None);
    }
    if ask_rel(RelOp::Lt, a, b, assumptions)? != Some(true) {
        return Ok(None);
    }
    let u: Basic = real_dummy("u");
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(cosine, u.clone());
    let g: Basic = f.xreplace(&rule);
    if g.has(x) {
        return Ok(None);
    }
    let h: Basic = d2(&g, &sqrt(&s2(&int(1), &pwi(&u, 2)?)?)?)?;
    let upper: Basic = apply(Function::Cos, std::slice::from_ref(a))?;
    let lower: Basic = apply(Function::Cos, std::slice::from_ref(b))?;
    Ok(Some((h, u, lower, upper)))
}

/// `(B, k)` with `base == (1 - x**2)**k * B`, `k` as large as it goes, `B` a
/// polynomial in `x` (`_without_one_minus_square`).
fn without_one_minus_square(base: &Basic, x: &Basic) -> PolyResult<(Basic, i64)> {
    let mut base: Basic = base.clone();
    let mut k: i64 = 0;
    let one_minus_square: Basic = s2(&int(1), &pwi(x, 2)?)?;
    loop {
        let quotient: Basic = cancel(&d2(&base, &one_minus_square)?)?;
        if !is_polynomial(&quotient, x) {
            return Ok((base, k));
        }
        base = quotient;
        k += 1;
    }
}

/// `Integral(f, (x, 0, b))` with `0 < b <= 1` for an integrand with the
/// square root of `1 - x**2` in it, by `x = sin(theta)`: the Legendre normal
/// forms `R(x**2) (1 - m x**2)**(+-1/2) / sqrt(1 - x**2)` become
/// `Q(sin(theta)**2) (1 - m sin(theta)**2)**(+-1/2)` over `(0, asin(b))`,
/// read by the trigonometric route, which needs no order of the roots of the
/// radicand: the modulus `m` may be any expression. A square root of a
/// product with the factor `1 - x**2` is split, which holds on the range,
/// where `1 - x**2 > 0`, and `sqrt(1 - x**2)` is `cos(theta) > 0`. The value
/// of the complete integrals holds for every complex `m`: both sides are
/// analytic in `m` off the ray `m >= 1` and agree for `0 < m < 1`, and on
/// the ray the principal square root of the integrand is the limit from `Im
/// m < 0`, the side of the values of the functions there. `None` when the
/// integrand is not of this form or the trigonometric route has no value
/// (`sine_substitution`).
pub fn sine_substitution(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    if *a != int(0) || b.has(x) || !f.has(x) {
        return Ok(None);
    }
    if *b != int(1)
        && (ask_rel(RelOp::Gt, b, &int(0), assumptions)? != Some(true)
            || ask_rel(RelOp::Le, b, &int(1), assumptions)? != Some(true))
    {
        return Ok(None);
    }
    let theta: Basic = real_dummy("theta");
    let sine: Basic = apply(Function::Sin, std::slice::from_ref(&theta))?;
    // (twice the exponent of 1 - x**2, the exponent of cos(theta) after the
    // substitution)
    let mut doubled: Int = Int::from(0);
    let mut rest: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(f) {
        let half_odd: Option<Int> = if factor.is_pow() && factor.args()[0].has(x) {
            let exponent = factor.args()[1].as_rational();
            exponent.filter(|r| denom(r) == Int::from(2)).map(numer)
        } else {
            None
        };
        if let Some(p) = half_odd {
            let base: &Basic = &factor.args()[0];
            if !is_polynomial(base, x) {
                return Ok(None);
            }
            let (remaining, k) = without_one_minus_square(base, x)?;
            doubled += Int::from(k) * p;
            if remaining.has(x) {
                rest.push(pw(&subs(&remaining, x, &sine)?, &factor.args()[1])?);
            } else if remaining != int(1) {
                // (a constant left: the square root of a negative number
                // splits only for a positive one, and the trigonometric
                // route reads its constants itself)
                return Ok(None);
            }
        } else if factor.has(x) {
            if !is_rational_function(&factor, x) {
                return Ok(None);
            }
            rest.push(subs(&factor, x, &sine)?);
        } else {
            rest.push(factor);
        }
    }
    // dx = cos(theta) dtheta and (1 - x**2)**e = cos(theta)**(2*e)
    let Ok(doubled) = i64::try_from(&doubled) else {
        return Ok(None);
    };
    if doubled == 0 || doubled % 2 == 0 {
        return Ok(None);
    }
    rest.push(pwi(&s2(&int(1), &pwi(&sine, 2)?)?, (doubled + 1) / 2)?);
    let integrand: Basic = crate::core::mul::mul(&rest)?;
    let upper: Basic = if *b == int(1) { d2(&pi(), &int(2))? } else { asin(b)? };
    trigonometric_squares(&integrand, &theta, &int(0), &upper, assumptions)
}

/// `Q(sin(x)**2) (1 - m sin(x)**2)**(+-1/2)` over `(0, phi)` with
/// `phi <= pi/2`. When the sign of the constant term `alpha` of the
/// radicand `alpha*(1 - m*s)` is not known and its symbols are real, the
/// value holds under the condition `alpha > 0` (`_trigonometric_squares`).
fn trigonometric_squares(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    let half_pi: Basic = d2(&pi(), &int(2))?;
    if *a != int(0)
        || ask_rel(RelOp::Gt, b, &int(0), assumptions)? != Some(true)
        || ask_rel(RelOp::Le, b, &half_pi, assumptions)? != Some(true)
    {
        return Ok(None);
    }
    let s: Basic = positive_dummy("s");
    let h: Basic = d2(&at_arcsine(f, x, &s)?, &int(2))?;
    let mut radical_: Option<(Basic, Basic)> = None;
    let mut seen: Vec<Basic> = Vec::new();
    for node in h.preorder() {
        if !node.is_pow() || seen.contains(&node) {
            continue;
        }
        seen.push(node.clone());
        let exponent: &Basic = &node.args()[1];
        let is_half: bool = exponent
            .as_rational()
            .is_some_and(|r| *r == crate::numbers::rat(1, 2) || *r == crate::numbers::rat(-1, 2));
        if is_half && node.has(&s) {
            let base: &Basic = &node.args()[0];
            if radical_.is_some() || !is_polynomial(base, &s) || degree(base, &s)? != Some(1) {
                return Ok(None);
            }
            radical_ = Some((base.clone(), exponent.clone()));
        }
    }
    let Some((radical_, exponent)) = radical_ else {
        return Ok(None);
    };
    let alpha: Basic = subs(&radical_, &s, &int(0))?;
    let mut condition: Basic = crate::core::logic::true_();
    let mut extended: Vec<Basic> = assumptions.to_vec();
    let positive: Option<bool> = ask_rel(RelOp::Gt, &alpha, &int(0), assumptions)?;
    if positive != Some(true) {
        let free = alpha.free_symbols();
        if positive == Some(false)
            || free.is_empty()
            || free
                .iter()
                .any(|symbol| crate::core::expr::is(symbol, Predicate::extended_real) != Some(true))
        {
            return Ok(None);
        }
        condition = rel(RelOp::Gt, &alpha, &int(0))?;
        extended = with_facts(assumptions, std::slice::from_ref(&condition));
    }
    let assumptions: &[Basic] = &extended;
    let m: Basic = cancel(&d2(&neg(&s2(&radical_, &alpha)?)?, &m2(&alpha, &s)?)?)?;
    if m.has(&s) {
        return Ok(None);
    }
    let mut q: Basic = cancel(&d2(&h, &pw(&radical_, &exponent)?)?)?;
    if !is_rational_function(&q, &s) {
        return Ok(None);
    }
    q = if exponent == neg(&half())? {
        d2(&q, &sqrt(&alpha)?)?
    } else {
        chain(&[q.clone(), sqrt(&alpha)?, s2(&int(1), &m2(&m, &s)?)?])?
    };
    let upper: Basic = if *b == half_pi {
        int(1)
    } else {
        pwi(&apply(Function::Sin, std::slice::from_ref(b))?, 2)?
    };
    let found = legendre_reduction(
        &Reduction {
            q,
            m,
            s: s.clone(),
            lower: int(0),
            upper,
        },
        assumptions,
    )?;
    Ok(found.map(|value| ConditionalValue::new(value, condition)))
}
