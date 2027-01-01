//! Port of `sympy_extras/series/fouriercoefficients.py`: the Fourier
//! series of piecewise exponential-trigonometric polynomials, with the
//! coefficients in closed form for a symbolic index.
//!
//! For `f` on `(a, b)`, extended with the period `T = b - a`, and `omega =
//! 2*pi/T`, `f ~ a0/2 + sum_(n >= 1) a_n cos(n omega x) + b_n sin(n omega x)`.
//!
//! **The pieces.** `f` is a `Piecewise` whose conditions are bounds `x < c`,
//! `x <= c`, `x > c` or `x >= c`, or an expression; `Abs`, `sign` and
//! `Heaviside` of a linear function of `x`, or of the sine or cosine of one
//! (with numbers), are split at their zeros. The order of breakpoints with
//! parameters is decided from the assumptions; when it is not, the ends of
//! the pieces are `Min` and `Max` of the breakpoints.
//!
//! **The integrals.** On a piece `f` is a sum of terms `x**k*exp(p*x)*(alpha
//! cos(q*x) + beta sin(q*x))`; the product with `cos(nu*x)` or `sin(nu*x)` (`nu
//! = n*omega`) is a sum of `x**k*exp(p*x)*cos(r*x)` and `sin(r*x)` with `r =
//! q +- nu`, whose antiderivatives are the real and imaginary parts of
//! `exp(l*x)*sum_j (-1)**j*k!/(k - j)!*x**(k - j)/l**(j + 1)`, `l = p + I*r`
//! (Tolstov, *Fourier Series*, ch. 1 and 3), unless `p = r = 0`.
//!
//! **The isolated values.** The index `n` stays a symbol; a term with `p = 0`
//! and `r = q - n*omega` is degenerate at `n = q/omega`, where the formula
//! divides by zero (the resonance: `x*sin(x)` on `(-pi, pi)` has `a_n =
//! -2*(-1)**n/(n**2 - 1)` but `a_1 = -1/2`). Each such value of `n` which is a
//! positive integer, or of a parameter which makes a term degenerate, gets
//! its own case, the value computed at the point rather than taken as a
//! limit.
//!
//! At a point the series converges to the mean of the one-sided limits of
//! the periodic extension (Dirichlet; Zygmund, *Trigonometric Series*, ch.
//! II): [`fourier_sum_at`].

#![allow(clippy::mutable_key_type)]

use std::collections::{HashMap, HashSet, VecDeque};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, is_expr, is_integer_class, terms_of};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::elementary::inverse_rewrites::{call, n as num, X};

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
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
fn cos(a: &Basic) -> R {
    crate::functions::elementary::trigonometric::cos(a)
}
fn sin(a: &Basic) -> R {
    crate::functions::elementary::trigonometric::sin(a)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn has_piecewise(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise))
}
fn is_zero(e: &Basic) -> Option<bool> {
    is(e, Predicate::zero)
}
fn not_implemented<T>(message: String) -> PolyResult<T> {
    Err(PolyError::NotImplemented(message))
}
/// `isinstance(e, Integer)`: its value.
fn integer(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
/// `float(e.evalf())` of a real number.
fn to_float(e: &Basic) -> PolyResult<f64> {
    let (re, im) = crate::core::random::to_complex(e)?;
    if im != 0.0 {
        return Err(PolyError::Type(format!("cannot convert {} to a float", e)));
    }
    Ok(re)
}

/// The coefficients `a0`, `an`, `bn` in the index `n`: `an` and `bn` are
/// `Piecewise` with the isolated values of `n` where the general formula
/// fails (`FourierCoefficients`).
#[derive(Debug, Clone)]
pub struct FourierCoefficients {
    pub a0: Basic,
    pub an: Basic,
    pub bn: Basic,
    pub n: Basic,
    pub x: Basic,
    pub omega: Basic,
}

impl FourierCoefficients {
    /// `(a_k, b_k)` (`coefficients`).
    pub fn coefficients(&self, k: i64) -> PolyResult<(Basic, Basic)> {
        if k < 1 {
            return Err(value_error("the index of a harmonic is at least one".to_string()));
        }
        Ok((subs(&self.an, &self.n, &int(k))?, subs(&self.bn, &self.n, &int(k))?))
    }

    /// The `k`-th term of the series (`term`).
    pub fn term(&self, k: i64) -> R {
        if k == 0 {
            return d2(&self.a0, &int(2));
        }
        let (a, b) = self.coefficients(k)?;
        let angle: Basic = m2(&m2(&int(k), &self.omega)?, &self.x)?;
        a2(&m2(&a, &cos(&angle)?)?, &m2(&b, &sin(&angle)?)?)
    }

    /// The partial sum up to the harmonic `order` (`partial_sum`).
    pub fn partial_sum(&self, order: i64) -> R {
        let terms: Vec<Basic> = (0..=order).map(|k| self.term(k)).collect::<PolyResult<_>>()?;
        crate::core::add::add(&terms)
    }

    pub fn repr(&self) -> String {
        format!("FourierCoefficients(a0={}, an={}, bn={})", self.a0, self.an, self.bn)
    }
}

// ---------------------------------------------------------------- deciding the order of the breakpoints

/// The order of two expressions, from the assumptions on the symbols, then
/// from the statements given (`_Decider`).
struct Decider<'a> {
    assumptions: &'a [Basic],
}

impl Decider<'_> {
    /// Whether `e > 0` (`None` when not decided).
    fn positive(&self, e: &Basic) -> PolyResult<Option<bool>> {
        if is(e, Predicate::extended_positive) == Some(true) {
            return Ok(Some(true));
        }
        if is(e, Predicate::extended_nonpositive) == Some(true) {
            return Ok(Some(false));
        }
        if self.assumptions.is_empty() || e.free_symbols().is_empty() {
            return Ok(None);
        }
        use crate::assumptions::ask::ask;
        if ask(
            &crate::core::relational::gt(e, &Basic::zero())?,
            self.assumptions,
            None,
        )? == Some(true)
        {
            return Ok(Some(true));
        }
        if ask(
            &crate::core::relational::le(e, &Basic::zero())?,
            self.assumptions,
            None,
        )? == Some(true)
        {
            return Ok(Some(false));
        }
        Ok(None)
    }

    /// Whether `a < b`.
    fn less(&self, a: &Basic, b: &Basic) -> PolyResult<Option<bool>> {
        self.positive(&expand(&s2(b, a)?)?)
    }

    /// Whether `a <= b`.
    fn at_most(&self, a: &Basic, b: &Basic) -> PolyResult<Option<bool>> {
        Ok(self.positive(&expand(&s2(a, b)?)?)?.map(|decided| !decided))
    }

    fn maximum(&self, a: &Basic, b: &Basic) -> R {
        if self.at_most(a, b)? == Some(true) {
            return Ok(b.clone());
        }
        if self.at_most(b, a)? == Some(true) {
            return Ok(a.clone());
        }
        crate::functions::elementary::miscellaneous::max_(&[a.clone(), b.clone()])
    }

    fn minimum(&self, a: &Basic, b: &Basic) -> R {
        if self.at_most(a, b)? == Some(true) {
            return Ok(a.clone());
        }
        if self.at_most(b, a)? == Some(true) {
            return Ok(b.clone());
        }
        crate::functions::elementary::miscellaneous::min_(&[a.clone(), b.clone()])
    }

    /// Whether the interval `(a, b)` is proved empty.
    fn empty(&self, a: &Basic, b: &Basic) -> PolyResult<bool> {
        Ok(a == b || self.at_most(b, a)? == Some(true))
    }
}

// ---------------------------------------------------------------- the pieces

/// An expression on an interval: `(expression, from, to)` (`Piece`).
type Piece = (Basic, Basic, Basic);

/// The side of a bound of `x`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Upper,
    Lower,
}

/// `(Upper, c)` for `x < c` or `x <= c`, `(Lower, c)` for `x > c` or `x >=
/// c` (either side written first) (`_bound`).
fn bound(condition: &Basic, x: &Basic) -> PolyResult<(Side, Basic)> {
    if let Head::Relational(op @ (RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge)) = condition.head() {
        let below: bool = matches!(op, RelOp::Lt | RelOp::Le);
        let (lhs, rhs) = (&condition.args()[0], &condition.args()[1]);
        if lhs == x && !rhs.has(x) {
            return Ok((if below { Side::Upper } else { Side::Lower }, rhs.clone()));
        }
        if rhs == x && !lhs.has(x) {
            return Ok((if below { Side::Lower } else { Side::Upper }, lhs.clone()));
        }
    }
    not_implemented(format!(
        "the condition {}: the pieces must be given by bounds x < c, x <= c, x > c or x >= c",
        condition
    ))
}

/// `(expression, from, to)` on the consecutive pieces of the interval (`Min`
/// and `Max` of the breakpoints when their order is not decided) (`_split`).
fn split(f: &Basic, x: &Basic, low: &Basic, high: &Basic, decide: &Decider<'_>) -> PolyResult<Vec<Piece>> {
    let folded: Basic = if has_piecewise(f) {
        crate::functions::elementary::piecewise::piecewise_fold(f, Some(true))?
    } else {
        f.clone()
    };
    if !matches!(folded.head(), Head::Piecewise) {
        if has_piecewise(&folded) {
            return not_implemented(format!("a Piecewise inside {}", folded));
        }
        return Ok(vec![(folded, low.clone(), high.clone())]);
    }
    let mut pieces: Vec<Piece> = Vec::new();
    // what the earlier conditions leave: an interval
    let (mut left, mut right): (Basic, Basic) = (low.clone(), high.clone());
    for pair in folded.args() {
        let (expression, condition) = (&pair.args()[0], &pair.args()[1]);
        if !is_expr(expression) {
            return Err(PolyError::Type(format!("{} is not an expression", expression)));
        }
        if decide.empty(&left, &right)? {
            break;
        }
        if matches!(condition.head(), Head::BooleanTrue) {
            pieces.push((expression.clone(), left.clone(), right.clone()));
            left = right.clone();
            break;
        }
        let (side, c) = bound(condition, x)?;
        if side == Side::Upper {
            let cut: Basic = decide.maximum(&left, &decide.minimum(&c, &right)?)?;
            if !decide.empty(&left, &cut)? {
                pieces.push((expression.clone(), left, cut.clone()));
            }
            left = cut;
        } else {
            let cut: Basic = decide.minimum(&right, &decide.maximum(&c, &left)?)?;
            if !decide.empty(&cut, &right)? {
                pieces.push((expression.clone(), cut.clone(), right));
            }
            right = cut;
        }
    }
    if !decide.empty(&left, &right)? {
        return Err(value_error(format!(
            "the function is not defined on ({}, {})",
            left, right
        )));
    }
    if let Some((expression, _, _)) = pieces.iter().find(|p| has_piecewise(&p.0)) {
        return not_implemented(format!("a Piecewise inside {}", expression));
    }
    Ok(pieces)
}

/// `(s, t)` with `u = s*x + t`, or `None` (`_linear`).
fn linear(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let e: Basic = expand(u)?;
    let s: Basic = expand(&diff(&e, x)?)?;
    if s.has(x) {
        return Ok(None);
    }
    Ok(Some((s, expand(&subs(&e, x, &Basic::zero())?)?)))
}

/// The `Abs`, `sign` and `Heaviside` of `e` with `x`, by their strings
/// (`_sign_nodes`).
fn sign_nodes(e: &Basic, x: &Basic) -> Vec<Basic> {
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        matches!(
            n.head(),
            Head::Function(Function::Abs | Function::Sign | Function::Heaviside)
        ) && n.has(x)
    }));
    nodes.sort_by_cached_key(|n| n.to_string());
    nodes
}

/// The expressions in the increasing order of their values.
fn sorted_by_value(points: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    let mut keyed: Vec<(f64, Basic)> = points
        .into_iter()
        .map(|p| Ok((to_float(&p)?, p)))
        .collect::<PolyResult<_>>()?;
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(keyed.into_iter().map(|(_, p)| p).collect())
}

/// The zeros of `u` strictly inside `(low, high)`, in increasing order, where
/// `u` changes its sign: of a linear `u` (`Min` and `Max` of the zero when
/// its place is not decided), of the sine or cosine of a linear function
/// with numbers (`_zeros`).
fn zeros(u: &Basic, x: &Basic, low: &Basic, high: &Basic, decide: &Decider<'_>) -> PolyResult<Vec<Basic>> {
    if let Some((s, t)) = linear(u, x)? {
        if decide.positive(&s)?.is_none() && decide.positive(&neg(&s)?)?.is_none() {
            return not_implemented(format!("the sign of {}", s));
        }
        if s == Basic::zero() {
            return Ok(Vec::new());
        }
        let c: Basic = d2(&neg(&t)?, &s)?;
        if decide.less(low, &c)? == Some(true) && decide.less(&c, high)? == Some(true) {
            return Ok(vec![c]);
        }
        if decide.at_most(&c, low)? == Some(true) || decide.at_most(high, &c)? == Some(true) {
            return Ok(Vec::new());
        }
        return Ok(vec![decide.minimum(&decide.maximum(&c, low)?, high)?]);
    }
    let unknown = || -> PolyResult<Vec<Basic>> { not_implemented(format!("the zeros of {}", u)) };
    if !(u.is_function(Function::Sin) || u.is_function(Function::Cos)) {
        return unknown();
    }
    let Some((s, t)) = linear(&u.args()[0], x)? else {
        return unknown();
    };
    let real_number =
        |v: &Basic| crate::core::assumptions::is_number(v) && is(v, Predicate::real) == Some(true);
    if ![&s, &t, low, high].into_iter().all(real_number) || s == Basic::zero() {
        return unknown();
    }
    let shift: Basic = if u.is_function(Function::Cos) {
        Basic::half()
    } else {
        Basic::zero()
    };
    let of = X::of;
    let pi: Basic = Basic::pi();
    // s x + t = (m + shift) pi
    let at = |point: &Basic| -> R { ((of(&s) * of(point) + of(&t)) / of(&pi) - of(&shift)).0 };
    let ends: Vec<Basic> = sorted_by_value(vec![at(low)?, at(high)?])?;
    let first: Basic = a2(&crate::functions::elementary::integers::floor(&ends[0])?, &int(1))?;
    let last: Basic = s2(&crate::functions::elementary::integers::ceiling(&ends[1])?, &int(1))?;
    let (Some(first), Some(last)) = (integer(&first), integer(&last)) else {
        return unknown();
    };
    if last.saturating_sub(first) > 256 {
        return not_implemented(format!("too many zeros of {}", u));
    }
    let points: Vec<Basic> = (first..=last)
        .map(|m| (((num(m) + of(&shift)) * of(&pi) - of(&t)) / of(&s)).0)
        .collect::<PolyResult<_>>()?;
    sorted_by_value(points)
}

/// `e` with `node` (`Abs(u)`, `sign(u)`, `Heaviside(u)`) written for `u` of
/// the sign `sign` (`_signed`).
fn signed(e: &Basic, node: &Basic, sign: i64) -> R {
    let u: &Basic = &node.args()[0];
    let value: Basic = if node.is_function(Function::Abs) {
        if sign > 0 {
            u.clone()
        } else {
            neg(u)?
        }
    } else if node.is_function(Function::Sign) {
        int(sign)
    } else {
        int(i64::from(sign > 0))
    };
    crate::core::function::xreplace_evaluated(e, &HashMap::from([(node.clone(), value)]))
}

/// The signs of `u` between the consecutive `points` (its zeros found by
/// [`zeros`] between the ends) (`_signs`).
fn signs(u: &Basic, x: &Basic, points: &[Basic], decide: &Decider<'_>) -> PolyResult<Vec<i64>> {
    if let Some((s, t)) = linear(u, x)? {
        if s == Basic::zero() {
            return match decide.positive(&t)? {
                Some(true) => Ok(vec![1]),
                Some(false) if decide.positive(&neg(&t)?)? == Some(true) => Ok(vec![-1]),
                _ => not_implemented(format!("the sign of {}", t)),
            };
        }
        let up: i64 = if decide.positive(&s)? == Some(true) { 1 } else { -1 };
        if points.len() == 3 {
            return Ok(vec![-up, up]);
        }
        let zero: Basic = d2(&neg(&t)?, &s)?;
        if decide.at_most(&zero, &points[0])? == Some(true) {
            return Ok(vec![up]);
        }
        if decide.at_most(&points[1], &zero)? == Some(true) {
            return Ok(vec![-up]);
        }
        return not_implemented(format!("the sign of {} on ({}, {})", u, points[0], points[1]));
    }
    let mut found: Vec<i64> = Vec::new();
    for ends in points.windows(2) {
        let middle: Basic = subs(u, x, &d2(&a2(&ends[0], &ends[1])?, &int(2))?)?;
        let value: f64 = to_float(&middle)?;
        if value == 0.0 {
            return not_implemented(format!("the sign of {} on ({}, {})", u, ends[0], ends[1]));
        }
        found.push(if value > 0.0 { 1 } else { -1 });
    }
    Ok(found)
}

/// The pieces split at the zeros of the arguments of `Abs`, `sign` and
/// `Heaviside`, these written without them (`_refined`).
fn refined(pieces: Vec<Piece>, x: &Basic, decide: &Decider<'_>) -> PolyResult<Vec<Piece>> {
    let mut out: Vec<Piece> = Vec::new();
    let mut work: VecDeque<Piece> = pieces.into();
    let mut rounds: usize = 0;
    while let Some((expression, a, b)) = work.pop_front() {
        rounds += 1;
        if rounds > 4096 {
            return not_implemented("too many pieces".to_string());
        }
        crate::timeout::check()?;
        let Some(node) = sign_nodes(&expression, x).into_iter().next() else {
            out.push((expression, a, b));
            continue;
        };
        let u: &Basic = &node.args()[0];
        let mut points: Vec<Basic> = vec![a.clone()];
        points.extend(zeros(u, x, &a, &b, decide)?);
        points.push(b);
        let found: Vec<i64> = signs(u, x, &points, decide)?;
        let mut parts: Vec<Piece> = Vec::new();
        for (ends, sign) in points.windows(2).zip(found) {
            if decide.empty(&ends[0], &ends[1])? {
                continue;
            }
            parts.push((signed(&expression, &node, sign)?, ends[0].clone(), ends[1].clone()));
        }
        for part in parts.into_iter().rev() {
            work.push_front(part);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- exponential-trigonometric polynomials

/// `(k, p, q)` of a term of [`Terms`].
type Key = (usize, Basic, Basic);

/// `{(k, p, q): (alpha, beta)}`: the sum of `x**k*exp(p*x)*(alpha*cos(q*x) +
/// beta*sin(q*x))`, in the order of the insertions (`Terms`).
#[derive(Clone, Default)]
struct Terms {
    place: HashMap<Key, usize>,
    items: Vec<(Key, (Basic, Basic))>,
}

fn negative(q: &Basic) -> bool {
    if q.is_number_class() {
        return is(q, Predicate::negative) == Some(true);
    }
    crate::core::printing::could_extract_minus_sign(q)
}

impl Terms {
    fn single(k: usize, alpha: &Basic) -> Terms {
        let key: Key = (k, Basic::zero(), Basic::zero());
        Terms {
            place: HashMap::from([(key.clone(), 0)]),
            items: vec![(key, (alpha.clone(), Basic::zero()))],
        }
    }

    /// `_put`.
    fn put(&mut self, k: usize, p: &Basic, q: &Basic, alpha: &Basic, beta: &Basic) -> PolyResult<()> {
        let (p, mut q, mut beta): (Basic, Basic, Basic) = (expand(p)?, expand(q)?, beta.clone());
        if q == Basic::zero() {
            beta = Basic::zero();
        } else if negative(&q) {
            q = neg(&q)?;
            beta = neg(&beta)?;
        }
        let key: Key = (k, p, q);
        if let Some(i) = self.place.get(&key) {
            let old: &(Basic, Basic) = &self.items[*i].1;
            let sum: (Basic, Basic) = (a2(&old.0, alpha)?, a2(&old.1, &beta)?);
            self.items[*i].1 = sum;
        } else {
            self.place.insert(key.clone(), self.items.len());
            self.items.push((key, (alpha.clone(), beta)));
        }
        Ok(())
    }

    /// `_times`.
    fn times(&self, other: &Terms) -> PolyResult<Terms> {
        let of = X::of;
        let mut out: Terms = Terms::default();
        for ((k1, p1, q1), (a1, b1)) in &self.items {
            crate::timeout::check()?;
            for ((k2, p2, q2), (a2_, b2)) in &other.items {
                let (k, p): (usize, Basic) = (k1 + k2, a2(p1, p2)?);
                let (aa, bb): (Basic, Basic) = (m2(a1, a2_)?, m2(b1, b2)?);
                let (ab, ba): (Basic, Basic) = (m2(a1, b2)?, m2(b1, a2_)?);
                let plus: Basic = ((of(&aa) - of(&bb)) / 2).0?;
                let minus: Basic = ((of(&aa) + of(&bb)) / 2).0?;
                out.put(k, &p, &a2(q1, q2)?, &plus, &((of(&ab) + of(&ba)) / 2).0?)?;
                out.put(k, &p, &s2(q1, q2)?, &minus, &((of(&ba) - of(&ab)) / 2).0?)?;
            }
        }
        Ok(out)
    }
}

/// `(p, q)` real with `s = p + I*q`; `NotImplementedError` when the parts are
/// not known (`_real_imaginary`).
fn real_imaginary(s: &Basic) -> PolyResult<(Basic, Basic)> {
    let real = |e: &Basic| is(e, Predicate::real) == Some(true);
    if real(s) {
        return Ok((s.clone(), Basic::zero()));
    }
    let over: Basic = expand(&d2(s, &Basic::imaginary_unit())?)?;
    if real(&over) {
        return Ok((Basic::zero(), over));
    }
    if let Some((re_part, im_part)) = crate::functions::elementary::complexes::as_real_imag(s, true, None)? {
        let known = |e: &Basic| {
            real(e)
                && !e
                    .preorder()
                    .iter()
                    .any(|n| n.is_function(Function::Re) || n.is_function(Function::Im))
        };
        if known(&re_part) && known(&im_part) {
            return Ok((expand(&re_part)?, expand(&im_part)?));
        }
    }
    not_implemented(format!("the real and imaginary parts of {}", s))
}

fn in_exponentials(e: &Basic) -> R {
    expand(&crate::core::rewriting::rewrite(
        e,
        &[],
        "exp",
        &crate::core::rewriting::RewriteHints::default(),
    )?)
}

/// `e` as a sum of `x**k*exp(p*x)*(alpha*cos(q*x) + beta*sin(q*x))` with `p`
/// and `q` real; `NotImplementedError` for another function of `x`
/// (`_terms`).
fn trigonometric_terms(e: &Basic, x: &Basic) -> PolyResult<Terms> {
    if !e.has(x) {
        return Ok(Terms::single(0, e));
    }
    if e == x {
        return Ok(Terms::single(1, &Basic::one()));
    }
    match e.head() {
        Head::Add => {
            let mut out: Terms = Terms::default();
            for arg in e.args() {
                for ((k, p, q), (alpha, beta)) in &trigonometric_terms(arg, x)?.items {
                    out.put(*k, p, q, alpha, beta)?;
                }
            }
            Ok(out)
        }
        Head::Mul => {
            let mut product: Terms = Terms::single(0, &Basic::one());
            for arg in e.args() {
                product = product.times(&trigonometric_terms(arg, x)?)?;
            }
            Ok(product)
        }
        Head::Pow => {
            let Some(exponent) = integer(&e.args()[1]).filter(|n| (0..=64).contains(n)) else {
                return not_implemented(format!("the power {}", e));
            };
            let factor: Terms = trigonometric_terms(&e.args()[0], x)?;
            let mut power: Terms = Terms::single(0, &Basic::one());
            for _ in 0..exponent {
                power = power.times(&factor)?;
            }
            Ok(power)
        }
        Head::Function(Function::Exp) => {
            let Some((s, t)) = linear(&e.args()[0], x)? else {
                return not_implemented(format!("the exponential {}", e));
            };
            let (p, q) = real_imaginary(&s)?;
            let scale: Basic = crate::functions::elementary::exponential::exp(&t)?;
            let mut result: Terms = Terms::default();
            result.put(0, &p, &q, &scale, &m2(&Basic::imaginary_unit(), &scale)?)?;
            Ok(result)
        }
        Head::Function(kind @ (Function::Sin | Function::Cos)) => {
            let Some((s, t)) = linear(&e.args()[0], x)? else {
                return not_implemented(format!("the function {}", e));
            };
            if is(&s, Predicate::real) != Some(true) {
                return trigonometric_terms(&in_exponentials(e)?, x);
            }
            let mut result: Terms = Terms::default();
            let (alpha, beta): (Basic, Basic) = if *kind == Function::Sin {
                (sin(&t)?, cos(&t)?)
            } else {
                (cos(&t)?, neg(&sin(&t)?)?)
            };
            result.put(0, &Basic::zero(), &s, &alpha, &beta)?;
            Ok(result)
        }
        Head::Function(Function::Sinh | Function::Cosh) => trigonometric_terms(&in_exponentials(e)?, x),
        _ => not_implemented(format!(
            "{} is not a sum of products of polynomials, exponentials, sines and cosines of {}",
            e, x
        )),
    }
}

// ---------------------------------------------------------------- the integrals

/// `cos` and `sin` of `m*theta` for the index `m` (a symbol declared an
/// integer, or a number): the multiples of `pi` in `theta` taken out, so that
/// `cos(n*pi) = (-1)**n` and `sin(n*(a + 2*pi)) = sin(n*a)`
/// (`_Angle.values`).
fn angle_values(m: &Basic, theta: &Basic) -> PolyResult<(Basic, Basic)> {
    let pi: Basic = Basic::pi();
    let mut multiple: Basic = Basic::zero();
    let mut rest: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(theta)?) {
        match crate::core::expr::as_coefficient(&term, &pi)?.filter(Basic::is_rational_class) {
            Some(c) => multiple = a2(&multiple, &c)?,
            None => rest.push(term),
        }
    }
    let r: Basic = crate::core::add::add(&rest)?;
    let turned: Basic = expand(&m2(&m2(m, &multiple)?, &pi)?)?;
    let (c1, s1) = (cos(&turned)?, sin(&turned)?);
    let other: Basic = expand(&m2(m, &r)?)?;
    let (c2, s2_) = (cos(&other)?, sin(&other)?);
    Ok((
        expand(&s2(&m2(&c1, &c2)?, &m2(&s1, &s2_)?)?)?,
        expand(&a2(&m2(&s1, &c2)?, &m2(&c1, &s2_)?)?)?,
    ))
}

/// The integrals of `f*cos(nu*x)` and `f*sin(nu*x)` over the pieces, `nu =
/// m*w` for the index `m`; the pairs `(p, r)` of the terms whose degeneracy
/// (`p = r = 0`) is not decided are kept in `undecided` (`_Integrator`).
struct Integrator {
    m: Basic,
    w: Basic,
    undecided: Vec<(Basic, Basic)>,
}

/// The functions of a term `x**k*exp(p*x)*cos(r*x)` (`sin` without `cosine`),
/// `r = q + s*nu`.
struct Wave<'a> {
    k: usize,
    p: &'a Basic,
    q: &'a Basic,
    s: i64,
    cosine: bool,
}

impl Integrator {
    /// `cos((q + s*nu)*t)`, `sin((q + s*nu)*t)` (`_trig`).
    fn trig(&self, q: &Basic, s: i64, t: &Basic) -> PolyResult<(Basic, Basic)> {
        let qt: Basic = expand(&m2(q, t)?)?;
        let (cq, sq) = (cos(&qt)?, sin(&qt)?);
        if s == 0 {
            return Ok((cq, sq));
        }
        let (cn, sn) = angle_values(&self.m, &m2(&self.w, t)?)?;
        let of = X::of;
        Ok((
            expand(&(of(&cq) * of(&cn) - num(s) * of(&sq) * of(&sn)).0?)?,
            expand(&(of(&sq) * of(&cn) + num(s) * of(&cq) * of(&sn)).0?)?,
        ))
    }

    /// The antiderivative of the term at `x = t` (`_primitive`).
    fn primitive(&mut self, wave: &Wave<'_>, t: &Basic) -> R {
        let Wave { k, p, q, s, cosine } = *wave;
        let of = X::of;
        let r: Basic = expand(&(of(q) + num(s) * of(&self.m) * of(&self.w)).0?)?;
        let (p_zero, r_zero) = (is_zero(p), is_zero(&r));
        if p_zero == Some(true) && r_zero == Some(true) {
            if !cosine {
                return Ok(Basic::zero());
            }
            return (of(t).pw(k as i64 + 1) / (k as i64 + 1)).0;
        }
        if p_zero != Some(false) && r_zero != Some(false) {
            self.undecided.push((p.clone(), r.clone()));
        }
        let (c, sn) = self.trig(q, s, t)?;
        let d: Basic = (of(p).pw(2) + of(&r).pw(2)).0?;
        let (mut a, mut b): (Basic, Basic) = (Basic::one(), Basic::zero());
        let mut falling: Basic = Basic::one();
        let mut total: Vec<Basic> = Vec::new();
        for j in 0..=k {
            let next_a: Basic = expand(&(of(&a) * of(p) + of(&b) * of(&r)).0?)?;
            let next_b: Basic = expand(&(of(&b) * of(p) - of(&a) * of(&r)).0?)?;
            a = next_a;
            b = next_b;
            let sign: i64 = if j % 2 == 0 { 1 } else { -1 };
            let left: i64 = (k - j) as i64;
            let coefficient: X = num(sign) * of(&falling) * of(t).pw(left) / of(&d).pw(j as i64 + 1);
            falling = (of(&falling) * left).0?;
            let value: X = if cosine {
                of(&a) * of(&c) - of(&b) * of(&sn)
            } else {
                of(&a) * of(&sn) + of(&b) * of(&c)
            };
            total.push((coefficient * value).0?);
        }
        let growth: Basic = crate::functions::elementary::exponential::exp(&expand(&m2(p, t)?)?)?;
        m2(&growth, &crate::core::add::add(&total)?)
    }

    /// `_definite`.
    fn definite(&mut self, wave: &Wave<'_>, a: &Basic, b: &Basic) -> R {
        let upper: Basic = self.primitive(wave, b)?;
        s2(&upper, &self.primitive(wave, a)?)
    }

    /// `(int f cos(nu x), int f sin(nu x))`; `(int f, 0)` without `harmonic`
    /// (`integrals`).
    fn integrals(&mut self, pieces: &[(Terms, Basic, Basic)], harmonic: bool) -> PolyResult<(Basic, Basic)> {
        let of = X::of;
        let mut cosine: Vec<Basic> = Vec::new();
        let mut sine: Vec<Basic> = Vec::new();
        for (terms, a, b) in pieces {
            for ((k, p, q), (alpha, beta)) in &terms.items {
                crate::timeout::check()?;
                let wave = |s: i64, cosine: bool| Wave { k: *k, p, q, s, cosine };
                if !harmonic {
                    cosine.push(m2(alpha, &self.definite(&wave(0, true), a, b)?)?);
                    if *beta != Basic::zero() {
                        cosine.push(m2(beta, &self.definite(&wave(0, false), a, b)?)?);
                    }
                    continue;
                }
                for s in [1, -1] {
                    let ic: Basic = self.definite(&wave(s, true), a, b)?;
                    let isn: Basic = self.definite(&wave(s, false), a, b)?;
                    cosine.push(((of(alpha) * of(&ic) + of(beta) * of(&isn)) / 2).0?);
                    sine.push((num(s) * (of(alpha) * of(&isn) - of(beta) * of(&ic)) / 2).0?);
                }
            }
        }
        Ok((crate::core::add::add(&cosine)?, crate::core::add::add(&sine)?))
    }
}

// ---------------------------------------------------------------- the cases of the isolated values

/// Values of symbols, in the order found.
type Given = Vec<(Basic, Basic)>;

/// Whether `value` may be a value of `symbol` by its assumptions
/// (`_consistent`).
fn consistent(symbol: &Basic, value: &Basic) -> bool {
    use Predicate::*;
    [integer, positive, nonnegative, negative, nonpositive, real, nonzero]
        .into_iter()
        .all(|p| !(is(symbol, p) == Some(true) && is(value, p) == Some(false)))
}

/// A substitution of the symbols under which `p = r = 0`: a parameter (other
/// than the index `n` and the symbols already substituted) solved from a
/// linear equation first, else `n`; `None` when there is none
/// (`_degenerate`).
fn degenerate(p: &Basic, r: &Basic, n: &Basic, fixed: &Given) -> PolyResult<Option<Given>> {
    let is_fixed = |s: &Basic| fixed.iter().any(|(f, _)| f == s);
    let mut found: Given = Vec::new();
    for e in [r, p] {
        let current: Basic = if found.is_empty() {
            e.clone()
        } else {
            expand(&crate::core::subs::subs_mapping(e, &found)?)?
        };
        match is_zero(&current) {
            Some(true) => continue,
            Some(false) => return Ok(None),
            None => {}
        }
        let free = current.free_symbols();
        let mut candidates: Vec<Basic> = free.iter().filter(|s| !is_fixed(s) && *s != n).cloned().collect();
        candidates.sort_by_cached_key(|s| s.to_string());
        if free.contains(n) && !is_fixed(n) {
            candidates.push(n.clone());
        }
        let mut solved: bool = false;
        for symbol in candidates {
            let slope: Basic = expand(&diff(&current, &symbol)?)?;
            if slope == Basic::zero() || slope.has(&symbol) || is_zero(&slope) != Some(false) {
                continue;
            }
            let value: Basic = expand(&s2(&symbol, &d2(&current, &slope)?)?)?;
            if value.has(&symbol) || !consistent(&symbol, &value) {
                continue;
            }
            if symbol == *n
                && (is(&value, Predicate::integer) == Some(false) || is(&value, Predicate::positive) == Some(false))
            {
                continue;
            }
            match found.iter_mut().find(|(s, _)| *s == symbol) {
                Some(entry) => entry.1 = value,
                None => found.push((symbol, value)),
            }
            solved = true;
            break;
        }
        if !solved {
            return Ok(None);
        }
    }
    Ok(if found.is_empty() { None } else { Some(found) })
}

/// What a computation at the values of the symbols gives: the values, and
/// the pairs `(p, r)` not decided.
type Computed = (Vec<Basic>, Vec<(Basic, Basic)>);

/// The values of `compute` for the generic symbols, with a `Piecewise` case
/// for every substitution which makes a term degenerate, the values at it
/// computed by `compute` (and so with their own cases) (`_with_cases`).
fn with_cases(
    compute: &dyn Fn(&Given) -> PolyResult<Computed>,
    n: &Basic,
    given: &Given,
    depth: usize,
) -> PolyResult<Vec<Basic>> {
    let (values, undecided) = compute(given)?;
    if depth > 6 {
        if !undecided.is_empty() {
            return not_implemented("too many isolated values".to_string());
        }
        return Ok(values);
    }
    let same = |a: &Given, b: &Given| a.len() == b.len() && a.iter().all(|pair| b.contains(pair));
    let mut cases: Vec<(Given, Vec<Basic>)> = Vec::new();
    for (p, r) in &undecided {
        let Some(substitution) = degenerate(p, r, n, given)? else {
            continue;
        };
        if cases.iter().any(|(seen, _)| same(seen, &substitution)) {
            continue;
        }
        let mut inner: Given = given.clone();
        inner.extend(substitution.iter().cloned());
        let special: Vec<Basic> = with_cases(compute, n, &inner, depth + 1)?;
        cases.push((substitution, special));
    }
    if cases.is_empty() {
        return Ok(values);
    }
    let mut conditions: Vec<Basic> = Vec::new();
    for (substitution, _) in &cases {
        let mut ordered: Given = substitution.clone();
        ordered.sort_by_cached_key(|(s, _)| s.to_string());
        let equations: Vec<Basic> = ordered
            .iter()
            .map(|(symbol, v)| crate::core::relational::eq(symbol, v))
            .collect::<PolyResult<_>>()?;
        conditions.push(crate::core::logic::and_(&equations));
    }
    let mut out: Vec<Basic> = Vec::new();
    for (i, value) in values.iter().enumerate() {
        let mut pairs: Vec<(Basic, Basic)> = cases
            .iter()
            .zip(&conditions)
            .map(|((_, special), condition)| (special[i].clone(), condition.clone()))
            .collect();
        pairs.push((value.clone(), crate::core::logic::true_()));
        out.push(crate::functions::elementary::piecewise::piecewise(&pairs)?);
    }
    Ok(out)
}

/// `f` of every branch of the `Piecewise` `e`, evaluated.
pub(crate) fn map_branches(e: &Basic, f: &dyn Fn(&Basic) -> R) -> R {
    let pairs: Vec<(Basic, Basic)> = e
        .args()
        .iter()
        .map(|pair| Ok((f(&pair.args()[0])?, pair.args()[1].clone())))
        .collect::<PolyResult<_>>()?;
    crate::functions::elementary::piecewise::piecewise(&pairs)
}

/// The normal form of `e`, branch by branch in a `Piecewise`
/// (`_simplified`).
fn simplified(e: &Basic) -> R {
    use crate::simplify::normalform::normal_form;
    if matches!(e.head(), Head::Piecewise) {
        return map_branches(e, &simplified);
    }
    if has_piecewise(e) {
        return Ok(e.clone());
    }
    let plain: Basic = presented(&normal_form(e)?)?;
    let Some(as_hyperbolic) = hyperbolic(e)? else {
        return Ok(plain);
    };
    let rewritten: Basic = presented(&normal_form(&as_hyperbolic)?)?;
    let length = |e: &Basic| e.to_string().chars().count();
    Ok(if length(&rewritten) < length(&plain) {
        rewritten
    } else {
        plain
    })
}

/// `e` with `exp(u) = cosh(u) + sinh(u)` when its exponentials come in pairs
/// `exp(u)`, `exp(-u)` (the ends of a symmetric interval: `exp(pi) -
/// exp(-pi)` is `2*sinh(pi)`), `None` otherwise (`_hyperbolic`).
fn hyperbolic(e: &Basic) -> PolyResult<Option<Basic>> {
    let mut powers: Vec<(Basic, Basic)> = e
        .atoms(Some(&|n: &Basic| n.is_function(Function::Exp)))
        .into_iter()
        .map(|node| {
            let u: Basic = node.args()[0].clone();
            (node, u)
        })
        .collect();
    if e.has(&Basic::e()) {
        powers.push((Basic::e(), Basic::one()));
    }
    if powers.is_empty() {
        return Ok(None);
    }
    let exponents: HashSet<Basic> = powers.iter().map(|(_, u)| expand(u)).collect::<PolyResult<_>>()?;
    for u in &exponents {
        if !exponents.contains(&expand(&neg(u)?)?) {
            return Ok(None);
        }
    }
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for (node, u) in powers {
        let value: Basic = (call(Function::Cosh, X::of(&u)) + call(Function::Sinh, X::of(&u))).0?;
        rules.insert(node, value);
    }
    crate::core::function::xreplace_evaluated(e, &rules).map(Some)
}

/// The quotient of the normal form with the denominator in square-free
/// factors (`(n**2 - 1)**2` rather than `n**4 - 2*n**2 + 1`) (`_presented`).
fn presented(e: &Basic) -> R {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(e)?;
    if denominator.free_symbols().is_empty() {
        return d2(&numerator, &denominator);
    }
    let bottom: Basic = match crate::polys::polytools::sqf(&denominator, &[], true) {
        Ok(found) => found,
        Err(PolyError::Polys(crate::error::PolysErrorKind::PolynomialError, _) | PolyError::Value(_)) => denominator,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => denominator,
        Err(other) => return Err(other),
    };
    d2(&numerator, &bottom)
}

// ---------------------------------------------------------------- the coefficients

/// `_prepared`.
fn prepared(f: &Basic, x: &Basic, low: &Basic, high: &Basic, decide: &Decider<'_>) -> PolyResult<Vec<Piece>> {
    refined(split(f, x, low, high, decide)?, x, decide)
}

/// `_check_index`.
fn check_index(n: Option<&Basic>) -> R {
    let index: Basic = match n {
        Some(n) => n.clone(),
        None => crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0,
    };
    if is(&index, Predicate::integer) != Some(true) || is(&index, Predicate::positive) != Some(true) {
        return Err(value_error(
            "the index must be a symbol declared a positive integer".to_string(),
        ));
    }
    Ok(index)
}

/// `scale` times the integrals of `f`, `f*cos(n*w*x)` and `f*sin(n*w*x)` over
/// the pieces, with the cases (`_coefficients`).
fn coefficients(
    pieces: &[Piece],
    x: &Basic,
    index: &Basic,
    w: &Basic,
    scale: &Basic,
) -> PolyResult<(Basic, Basic, Basic)> {
    let at = |e: &Basic, given: &Given| -> R {
        if given.is_empty() {
            return Ok(e.clone());
        }
        crate::core::subs::subs_mapping(e, given)
    };
    let substituted = |given: &Given| -> PolyResult<Vec<(Terms, Basic, Basic)>> {
        pieces
            .iter()
            .map(|(expression, a, b)| {
                let (expression, a, b) = (at(expression, given)?, at(a, given)?, at(b, given)?);
                Ok((trigonometric_terms(&expression, x)?, a, b))
            })
            .collect()
    };
    let compute = |given: &Given, m: &Basic, harmonic: bool| -> PolyResult<Computed> {
        let mut integrator: Integrator = Integrator {
            m: m.clone(),
            w: at(w, given)?,
            undecided: Vec::new(),
        };
        let (c, s) = integrator.integrals(&substituted(given)?, harmonic)?;
        let factor: Basic = at(scale, given)?;
        let mut values: Vec<Basic> = vec![m2(&c, &factor)?];
        if harmonic {
            values.push(m2(&s, &factor)?);
        }
        Ok((values, integrator.undecided))
    };
    let mean = |given: &Given| compute(given, &Basic::zero(), false);
    let harmonics = |given: &Given| compute(given, &at(index, given)?, true);
    let generic: Given = Vec::new();
    let a0: Vec<Basic> = with_cases(&mean, index, &generic, 0)?;
    let waves: Vec<Basic> = with_cases(&harmonics, index, &generic, 0)?;
    Ok((simplified(&a0[0])?, simplified(&waves[0])?, simplified(&waves[1])?))
}

fn check_increasing(decide: &Decider<'_>, low: &Basic, high: &Basic) -> R {
    let period: Basic = s2(high, low)?;
    if decide.positive(&period)? != Some(true) {
        return Err(value_error(format!(
            "the interval ({}, {}) is not increasing",
            low, high
        )));
    }
    Ok(period)
}

/// The Fourier coefficients on `interval = (a, b)` (the period is `b - a`) of
/// a sum of products of polynomials, exponentials, sines, cosines, hyperbolic
/// sines and cosines of linear functions of `x`, or of a `Piecewise` of such
/// functions whose conditions are bounds of `x` (`Abs`, `sign` and
/// `Heaviside` of linear functions, and of sines and cosines of linear
/// functions with numbers, are split at their zeros). `n` is the index of the
/// formulas (a positive integer symbol named `n` by default); `an` and `bn`
/// are `Piecewise` with the isolated values of `n` (or of the parameters) at
/// which the general formula fails. `assumptions` (statements such as `c <
/// 2*pi`) decide the order of breakpoints with parameters; when it is not
/// decided, the pieces end at `Min` and `Max` of them. `NotImplementedError`
/// for another function (`fourier_coefficients`).
pub fn fourier_coefficients(
    f: &Basic,
    x: &Basic,
    interval: (&Basic, &Basic),
    n: Option<&Basic>,
    assumptions: &[Basic],
) -> PolyResult<FourierCoefficients> {
    let (low, high) = interval;
    let decide: Decider<'_> = Decider { assumptions };
    let period: Basic = check_increasing(&decide, low, high)?;
    let index: Basic = check_index(n)?;
    let omega: Basic = d2(&m2(&int(2), &Basic::pi())?, &period)?;
    let pieces: Vec<Piece> = prepared(f, x, low, high, &decide)?;
    let (a0, an, bn) = coefficients(&pieces, x, &index, &omega, &d2(&int(2), &period)?)?;
    Ok(FourierCoefficients {
        a0,
        an,
        bn,
        n: index,
        x: x.clone(),
        omega,
    })
}

/// The half-range Fourier series of `f` on `(0, L)`: the sine series (`kind`
/// `"sine"`, the series of the odd extension of `f` to `(-L, L)`, `b_n = 2/L
/// int_0^L f(x) sin(n pi x/L) dx`) or the cosine series (`"cosine"`, of the
/// even extension); the functions are those of [`fourier_coefficients`]
/// (`half_range_coefficients`).
pub fn half_range_coefficients(
    f: &Basic,
    x: &Basic,
    interval: (&Basic, &Basic),
    kind: &str,
    n: Option<&Basic>,
    assumptions: &[Basic],
) -> PolyResult<FourierCoefficients> {
    if !matches!(kind, "sine" | "cosine") {
        return Err(value_error(format!(
            "the kind of a half-range series is 'sine' or 'cosine', not '{}'",
            kind
        )));
    }
    let (low, length) = interval;
    if *low != Basic::zero() {
        return Err(value_error("a half-range series is on an interval (0, L)".to_string()));
    }
    let decide: Decider<'_> = Decider { assumptions };
    if decide.positive(length)? != Some(true) {
        return Err(value_error(format!("the interval (0, {}) is not increasing", length)));
    }
    let index: Basic = check_index(n)?;
    let omega: Basic = d2(&Basic::pi(), length)?;
    let pieces: Vec<Piece> = prepared(f, x, low, length, &decide)?;
    let (a0, an, bn) = coefficients(&pieces, x, &index, &omega, &d2(&int(2), length)?)?;
    let sine: bool = kind == "sine";
    Ok(FourierCoefficients {
        a0: if sine { Basic::zero() } else { a0 },
        an: if sine { Basic::zero() } else { an },
        bn: if sine { bn } else { Basic::zero() },
        n: index,
        x: x.clone(),
        omega,
    })
}

/// The partial sum of the Fourier series (`fourier_partial_sum`).
pub fn fourier_partial_sum(f: &Basic, x: &Basic, interval: (&Basic, &Basic), order: i64) -> R {
    fourier_coefficients(f, x, interval, None, &[])?.partial_sum(order)
}

/// `_one_sided`.
fn one_sided(e: &Basic, x: &Basic, point: &Basic, direction: &str) -> R {
    let value: Basic = subs(e, x, point)?;
    if is(&value, Predicate::finite) == Some(true) && !has_piecewise(&value) {
        return Ok(value);
    }
    crate::core::limits::limit(e, x, point, direction)
}

/// The sum at `point` of the Fourier series of `f` on `interval = (a, b)`:
/// the mean of the one-sided limits at `point` of the periodic extension of
/// `f` (Dirichlet's theorem, for `f` piecewise smooth), which is `f(point)`
/// where the extension is continuous and `(f(a+) + f(b-))/2` at the ends of
/// the interval. A number `point` outside the interval is moved into it by
/// the period (`fourier_sum_at`).
pub fn fourier_sum_at(
    f: &Basic,
    x: &Basic,
    interval: (&Basic, &Basic),
    point: &Basic,
    assumptions: &[Basic],
) -> R {
    use crate::core::assumptions::is_number;
    let (low, high) = interval;
    let decide: Decider<'_> = Decider { assumptions };
    let period: Basic = check_increasing(&decide, low, high)?;
    let mut t: Basic = point.clone();
    if is_number(&t) && is_number(low) && is_number(high) {
        let turns: Basic = crate::functions::elementary::integers::floor(&d2(&s2(&t, low)?, &period)?)?;
        if !is_integer_class(&turns) {
            return not_implemented(format!("the place of {} in the period", t));
        }
        t = expand(&s2(&t, &m2(&turns, &period)?)?)?;
    }
    let pieces: Vec<Piece> = prepared(f, x, low, high, &decide)?;
    let side = |target: &Basic, left: bool| -> R {
        for (e, a, b) in &pieces {
            if left && decide.less(a, target)? == Some(true) && decide.at_most(target, b)? == Some(true) {
                return one_sided(e, x, target, "-");
            }
            if !left && decide.at_most(a, target)? == Some(true) && decide.less(target, b)? == Some(true) {
                return one_sided(e, x, target, "+");
            }
        }
        not_implemented(format!("the piece of the function at {}", target))
    };
    let mean = |first: &Basic, second: &Basic| -> R { simplified(&d2(&a2(first, second)?, &int(2))?) };
    let equal = |a: &Basic, b: &Basic| -> PolyResult<bool> { Ok(a == b || expand(&s2(a, b)?)? == Basic::zero()) };
    if equal(&t, low)? || equal(&t, high)? {
        return mean(&side(low, false)?, &side(high, true)?);
    }
    if decide.less(low, &t)? != Some(true) || decide.less(&t, high)? != Some(true) {
        return not_implemented(format!("the place of {} in the interval ({}, {})", t, low, high));
    }
    mean(&side(&t, true)?, &side(&t, false)?)
}
