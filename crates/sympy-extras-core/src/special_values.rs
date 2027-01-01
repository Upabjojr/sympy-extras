//! Port of `sympy_extras/_special_values.py`: the special values of the
//! parameters of a result (the zeros of the bases of negative powers, of
//! the arguments of logarithms, the pole of `zeta`), where the generic
//! formula is undefined, and the cases computed there
//! ([`with_special_values`]): `Piecewise((value_at_point, Eq(p, v)), ...,
//! (generic, True))`.

#![allow(clippy::mutable_key_type, clippy::type_complexity, clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

type R = PolyResult<Basic>;

/// A point: the values of some parameters, sorted by the names.
pub type Point = Vec<(Basic, Basic)>;

/// Closed intervals of the parameters, `a` in `(-1.0, 1.0)`.
pub type Windows = Vec<(Basic, (f64, f64))>;

/// The computation of the value at a point under the assumptions there.
pub type Compute<'a> = &'a dyn Fn(&Point, &[Basic]) -> PolyResult<Option<Basic>>;

pub(crate) const MAX_POINTS: usize = 4;
const CANDIDATE_SECONDS: f64 = 2.0;
const BUDGET_SHARE: f64 = 0.1;
const REMAINING_SHARE: f64 = 0.5;
const MAX_RADICAL_DEGREE: i64 = 2;
/// The most operations of a real root in radicals of a polynomial of a
/// higher degree which is listed (`-3*2**(1/3)/2`, the root of the
/// discriminant `4*a**3 + 27` of `x**3 + a*x + 1`, has 4; Cardano's forms of
/// the roots of a general cubic have 15 and more).
const MAX_RADICAL_OPS: i64 = 8;
/// The largest degree of an irreducible polynomial whose real roots are
/// listed as `CRootOf` (or cosines).
const MAX_ALGEBRAIC_DEGREE: i64 = 6;

/// The end of a budget of seconds (in the units of the settings, like the
/// time limits), or no end for `None` (`_Deadline`).
pub(crate) struct Deadline {
    end: Option<Instant>,
}

impl Deadline {
    pub(crate) fn new(seconds: Option<f64>) -> Deadline {
        let scale: f64 = crate::settings::settings().time_scale;
        Deadline {
            end: seconds.map(|s| Instant::now() + Duration::from_secs_f64((s * scale).max(0.0))),
        }
    }

    fn left(&self, cap: Option<f64>) -> Option<f64> {
        let Some(end) = self.end else { return cap };
        let now: Instant = Instant::now();
        let secs: f64 = if end > now {
            (end - now).as_secs_f64()
        } else {
            -(now - end).as_secs_f64()
        };
        let left: f64 = secs / crate::settings::settings().time_scale;
        Some(match cap {
            None => left,
            Some(c) => c.min(left),
        })
    }

    pub(crate) fn up(&self) -> bool {
        self.left(None).is_some_and(|l| l <= 0.0)
    }
}

fn name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

fn point_of(mut items: Vec<(Basic, Basic)>) -> Point {
    items.sort_by(|a, b| name(&a.0).cmp(&name(&b.0)).then_with(|| a.0.cmp(&b.0)));
    items
}

fn rule(point: &Point) -> HashMap<Basic, Basic> {
    point.iter().cloned().collect()
}

/// `e` with the parameters replaced by their values, evaluated; at an
/// algebraic value of degree three or more which is no radical
/// ([`algebraic_value`]) the polynomials in its parameter reduced first by
/// its minimal polynomial, so that the polynomials which vanish there are 0:
/// `a**3 - 3*a + 1` at `a = 2*cos(2*pi/9)` is 0 (substituted, it is a sum of
/// cosines which is not known to vanish) (`_replaced`, `replaced_at_point`).
pub fn replaced(e: &Basic, point: &Point) -> R {
    let mut reduced: Basic = e.clone();
    for (p, v) in point {
        if algebraic_value(v) {
            reduced = reduced_at(&reduced, p, v)?;
        }
    }
    crate::core::function::xreplace_evaluated(&reduced, &rule(point))
}

/// The condition `b` at the point (`_replaced_boolean`).
fn replaced_boolean(b: &Basic, point: &Point) -> R {
    crate::core::function::xreplace_evaluated(b, &rule(point))
}

/// Whether `v` is a number written with a `CRootOf` or with trigonometric
/// functions: a point of [`algebraic_real_roots`] (or another number), whose
/// polynomials do not vanish by themselves (`algebraic_value`).
pub fn algebraic_value(v: &Basic) -> bool {
    v.free_symbols().is_empty()
        && has_head(v, &|n| {
            matches!(
                n.head(),
                Head::ComplexRootOf(_) | Head::Function(Function::Cos | Function::Sin)
            )
        })
}

/// The coefficients of a polynomial in one symbol, by degree.
pub(crate) type Coefficients = Vec<(i64, Basic)>;

thread_local! {
    /// The minimal polynomials of the algebraic values, by value.
    static MINIMAL_POLYNOMIALS: RefCell<HashMap<Basic, Option<Coefficients>>> = RefCell::new(HashMap::new());
}

/// The coefficients of the minimal polynomial of `v`, by increasing degree;
/// `None` when `v` is not found algebraic (`_minimal_coefficients`).
pub(crate) fn minimal_coefficients(v: &Basic) -> PolyResult<Option<Coefficients>> {
    if let Some(known) = MINIMAL_POLYNOMIALS.with(|m| m.borrow().get(v).cloned()) {
        return Ok(known);
    }
    let found: Option<Coefficients> = match crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(v) {
        Ok(dense) => {
            let n: usize = dense.len().saturating_sub(1);
            let mut by_degree: Coefficients = Vec::new();
            for (i, c) in dense.into_iter().enumerate() {
                if !c.is_zero() {
                    by_degree.push(((n - i) as i64, Basic::integer(c)));
                }
            }
            by_degree.reverse();
            Some(by_degree)
        }
        Err(err) if crate::solvers::kovacic::failure(&err) => None,
        Err(err) => return Err(err),
    };
    MINIMAL_POLYNOMIALS.with(|m| m.borrow_mut().insert(v.clone(), found.clone()));
    Ok(found)
}

/// The largest degree of the coefficients, 0 without any.
fn largest_degree(cs: &[(i64, Basic)]) -> i64 {
    cs.iter().map(|(d, _)| *d).max().unwrap_or(0)
}

/// `e` with its polynomials in `p` (the sums, products and powers
/// polynomial in `p`) written as their remainders by the minimal polynomial
/// of `v`, collected in `p` (`_reduced_at`).
fn reduced_at(e: &Basic, p: &Basic, v: &Basic) -> R {
    let Some(minimal) = minimal_coefficients(v)?.filter(|m| !m.is_empty()) else {
        return Ok(e.clone());
    };
    reduced_node(e, p, &minimal, largest_degree(&minimal))
}

/// The remainder of the polynomial with the coefficients `cs` in `p` by the
/// polynomial `minimal` of degree `d`.
fn remainder_by(cs: Coefficients, p: &Basic, minimal: &[(i64, Basic)], d: i64) -> R {
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul};
    let lead: &Basic = &minimal.iter().find(|(k, _)| *k == d).expect("a leading coefficient").1;
    let mut c: Coefficients = cs;
    while !c.is_empty() && largest_degree(&c) >= d {
        let k: i64 = largest_degree(&c);
        let place: usize = c.iter().position(|(j, _)| *j == k).expect("the leading term");
        let (_, top) = c.remove(place);
        for (j, mj) in minimal {
            if *j == d {
                continue;
            }
            let taken: Basic = div(&mul(&[top.clone(), mj.clone()])?, lead)?;
            let at: i64 = k - d + j;
            let old: Basic = c
                .iter()
                .find(|(i, _)| *i == at)
                .map_or_else(Basic::zero, |(_, u)| u.clone());
            let value: Basic = crate::core::function::expand_default(&sub(&old, &taken)?)?;
            match c.iter_mut().find(|(i, _)| *i == at) {
                Some(entry) => entry.1 = value,
                None => c.push((at, value)),
            }
        }
        c.retain(|(_, u)| *u != Basic::zero());
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (j, cj) in &c {
        terms.push(mul(&[cj.clone(), crate::core::power::pow(p, &Basic::int(*j))?])?);
    }
    add(&terms)
}

fn reduced_node(node: &Basic, p: &Basic, minimal: &[(i64, Basic)], d: i64) -> R {
    if !node.free_symbols().contains(p) {
        // (a CRootOf of a polynomial in p has p bound)
        return Ok(node.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in node.args() {
        args.push(if crate::core::expr::is_expr(a) {
            reduced_node(a, p, minimal, d)?
        } else {
            a.clone()
        });
    }
    let rebuilt: Basic = if args.as_slice() == node.args() {
        node.clone()
    } else {
        crate::core::function::rebuild_evaluated(node, args)?
    };
    if (rebuilt.is_add() || rebuilt.is_mul() || rebuilt.is_pow()) && rebuilt.free_symbols().contains(p) {
        if let Some(cs) = coefficients(&rebuilt, p)? {
            if rebuilt.is_add() || largest_degree(&cs) >= d {
                return remainder_by(cs, p, minimal, d);
            }
        }
    }
    Ok(rebuilt)
}

fn symbols(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols()
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_) | Head::Dummy(..)))
        .collect()
}

fn sorted(symbols: &BTreeSet<Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = symbols.iter().cloned().collect();
    v.sort_by_key(name);
    v
}

fn has_head(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}

fn infinite(e: &Basic) -> bool {
    has_head(e, &|n| matches!(n.head(), Head::Infinity | Head::NegativeInfinity))
}

fn is_an_infinity(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
    )
}

fn nan_or_zoo(e: &Basic) -> bool {
    has_head(e, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}

fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}

fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}

fn polynomial(e: &Basic, syms: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, syms, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
}

/// The coefficients of `e` as a polynomial in `p` (`_coefficients`).
fn coefficients(e: &Basic, p: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    let mut gathered: Vec<(i64, Vec<Basic>)> = Vec::new();
    for t in crate::core::expr::terms_of(&crate::core::function::expand_default(e)?) {
        let (c, k) = crate::solvers::solvers::as_coeff_exponent(&t, p)?;
        let Some(k) = as_int(&k).filter(|k| *k >= 0) else {
            return Ok(None);
        };
        if c.has(p) {
            return Ok(None);
        }
        match gathered.iter_mut().find(|(d, _)| *d == k) {
            Some(entry) => entry.1.push(c),
            None => gathered.push((k, vec![c])),
        }
    }
    let mut result: Vec<(i64, Basic)> = Vec::new();
    for (degree, cs) in gathered {
        let coefficient: Basic = crate::core::add::add(&cs)?;
        if coefficient != Basic::zero() {
            result.push((degree, coefficient));
        }
    }
    Ok(Some(result))
}

fn as_int(e: &Basic) -> Option<i64> {
    match e.head() {
        Head::Rational {
            integer_class: true, ..
        } => i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok(),
        _ => None,
    }
}

fn total_degree(e: &Basic, syms: &[Basic]) -> PolyResult<Option<i64>> {
    let mut degree: i64 = 0;
    for t in crate::core::expr::terms_of(&crate::core::function::expand_default(e)?) {
        let mut rest: Basic = t;
        let mut d: i64 = 0;
        for s in syms {
            let (c, k) = crate::solvers::solvers::as_coeff_exponent(&rest, s)?;
            let Some(k) = as_int(&k).filter(|k| *k >= 0) else {
                return Ok(None);
            };
            if c.has(s) {
                return Ok(None);
            }
            d += k;
            rest = c;
        }
        if rest != Basic::zero() {
            degree = degree.max(d);
        }
    }
    Ok(Some(degree))
}

fn not_looked_into(node: &Basic) -> bool {
    matches!(node.head(), Head::Sum | Head::Product | Head::Integral)
}

/// Whether `e` has an unevaluated sum, product or integral. Each different
/// subexpression is looked at once (an expression in radicals repeats a few
/// large ones many times) (`_unevaluated`).
fn unevaluated(e: &Basic) -> bool {
    let mut seen: HashSet<Basic> = HashSet::new();
    let mut stack: Vec<Basic> = vec![e.clone()];
    while let Some(node) = stack.pop() {
        if seen.contains(&node) {
            continue;
        }
        if not_looked_into(&node) {
            return true;
        }
        stack.extend(node.args().iter().cloned());
        seen.insert(node);
    }
    false
}

/// The special points of the parameters in `value` (`special_points`).
pub fn special_points(
    value: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
    seconds: Option<f64>,
) -> PolyResult<Vec<Point>> {
    special_points_within(value, parameters, assumptions, &Deadline::new(seconds), &Vec::new())
}

fn special_points_within(
    value: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
    deadline: &Deadline,
    windows: &Windows,
) -> PolyResult<Vec<Point>> {
    let wanted: BTreeSet<Basic> = parameters.iter().cloned().collect();
    points_of(
        &undefined_parts(value, &wanted)?,
        parameters,
        assumptions,
        deadline,
        windows,
    )
}

/// The text by which the points are sorted.
pub(crate) fn point_key(point: &Point) -> String {
    let mut items: Vec<String> = point.iter().map(|(k, v)| format!("({}, {})", k, v)).collect();
    items.sort();
    format!("[{}]", items.join(", "))
}

fn points_of(
    parts: &[Basic],
    parameters: &[Basic],
    assumptions: &[Basic],
    deadline: &Deadline,
    windows: &Windows,
) -> PolyResult<Vec<Point>> {
    let wanted: BTreeSet<Basic> = parameters.iter().cloned().collect();
    let mut found: Vec<Point> = Vec::new();
    for part in parts {
        if deadline.up() {
            break;
        }
        for point in zeros(part, &wanted, deadline, windows)? {
            if !found.contains(&point) && point_assumptions_within(&point, assumptions, deadline)?.is_some() {
                found.push(point);
            }
        }
    }
    found.sort_by_key(point_key);
    Ok(found)
}

/// The expressions at whose zeros a subexpression of `e` is undefined
/// (`_undefined_parts`).
pub(crate) fn undefined_parts(e: &Basic, parameters: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    // (each different subexpression is walked once: the parts which a
    // repeated one gives are listed at its first occurrence, the order of the
    // parts is that of the walk of the whole tree)
    fn walk(
        node: &Basic,
        parameters: &BTreeSet<Basic>,
        parts: &mut Vec<Basic>,
        seen: &mut HashSet<Basic>,
    ) -> PolyResult<()> {
        if !seen.insert(node.clone()) {
            return Ok(());
        }
        if not_looked_into(node) {
            return Ok(());
        }
        let mut push = |u: Basic| {
            if symbols(&u).iter().any(|s| parameters.contains(s)) && !parts.contains(&u) {
                parts.push(u);
            }
        };
        match node.head() {
            Head::Pow => {
                let exponent: &Basic = &node.args()[1];
                let depends: bool = symbols(exponent).iter().any(|s| parameters.contains(s));
                if is(exponent, Predicate::negative) == Some(true)
                    || (depends && is(exponent, Predicate::nonnegative) != Some(true))
                {
                    push(node.args()[0].clone());
                }
            }
            Head::Function(Function::Log) => push(node.args()[0].clone()),
            Head::Function(Function::Zeta) if node.args().len() == 1 => {
                push(crate::core::add::sub(&node.args()[0], &Basic::one())?)
            }
            // the logarithmic singularity at 0 (the bug: Ei(a) - Ei(2*a) + log(2), the value of
            // Integral((exp(a*t) - exp(2*a*t))/t, (t, 0, 1)), had no case at a = 0, where it is nan)
            Head::Function(Function::Ei | Function::Ci | Function::Chi) => push(node.args()[0].clone()),
            Head::Function(Function::Expint) if node.args().len() == 2 => push(node.args()[1].clone()),
            // the first poles, at 0, -1, -2: of the gamma function (the bug: gamma(a) - gamma(a)/2**a, the
            // integral of x**(a - 1)*(exp(-x) - exp(-2*x)) over (0, oo) for a > -1, had no case at a = 0,
            // where it is nan and the integral log(2)), and of the incomplete one in its order
            // (E*(a - 1)*lowergamma(a - 1, 1), in the sum of 1/RisingFactorial(a, k) from 0 to n, had no case
            // at a = 1)
            Head::Function(Function::Gamma | Function::LowerGamma) => {
                for shift in 0..3 {
                    push(crate::core::add::add(&[node.args()[0].clone(), Basic::int(shift)])?);
                }
            }
            // (the first poles in the lower parameters, at 0, -1, -2: b**n*hyper((n/2 + 1,), (n + 1,), z)/gamma(n +
            // 1), an integral of besselj(n, b*x), was 0 at n = -1, -2, where hyper is not defined)
            Head::Hyper => {
                for parameter in crate::functions::special::hyper::hyper_bq(node) {
                    for shift in 0..3 {
                        push(crate::core::add::add(&[parameter.clone(), Basic::int(shift)])?);
                    }
                }
            }
            // (the logarithmic singularities at 1 and -1: 4*x*(3/(2*x) + (3*x - 3)*atanh(sqrt(x))/(2*x**(3/2)))/3,
            // the sum of x**k/(k**2 - 1/4) from 1 for |x| <= 1, had no case at x = 1, where it is nan)
            Head::Function(Function::Atanh | Function::Acoth) => {
                push(crate::core::add::sub(&node.args()[0], &Basic::one())?);
                push(crate::core::add::add(&[node.args()[0].clone(), Basic::one()])?);
            }
            Head::Function(Function::LogIntegral) => push(crate::core::add::sub(&node.args()[0], &Basic::one())?),
            // an infinity times factors with parameters: 0*oo at their zeros
            // (the bug: oo*a, the integral of a*exp(1/x) over (0, 1), was nan
            // at a = 0, where the integral is 0)
            Head::Mul if node.args().iter().any(is_an_infinity) => {
                for f in node.args() {
                    if !is_an_infinity(f) {
                        push(f.clone());
                    }
                }
            }
            _ => {}
        }
        for a in node.args() {
            walk(a, parameters, parts, seen)?;
        }
        Ok(())
    }
    let mut parts: Vec<Basic> = Vec::new();
    walk(e, parameters, &mut parts, &mut HashSet::new())?;
    Ok(parts)
}

/// The expressions whose zeros may leave a condition undefined or false at
/// an isolated point: the parts of the sides of its relations whose zeros
/// leave them undefined ([`undefined_parts`]), and the difference of the
/// sides of an inequation `Ne(lhs, rhs)` (`_condition_parts`).
fn condition_parts(condition: &Basic, parameters: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for atom in condition.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(_)))) {
        let mut found: Vec<Basic> = undefined_parts(&atom.args()[0], parameters)?;
        found.extend(undefined_parts(&atom.args()[1], parameters)?);
        if matches!(atom.head(), Head::Relational(crate::core::basic::RelOp::Ne)) {
            found.push(crate::core::add::sub(&atom.args()[0], &atom.args()[1])?);
        }
        for part in found {
            if symbols(&part).iter().any(|s| parameters.contains(s)) && !parts.contains(&part) {
                parts.push(part);
            }
        }
    }
    Ok(parts)
}

/// The differences of the sides of the strict inequalities of a condition
/// which are polynomials in the parameters: their zeros are the ends of the
/// region of the branch which it leaves out (`c = 0` of `c > 0`), where the
/// value may fall to the fallback between two open cases (known bugs, batch
/// 31: the integral of `atan(1/(x - c))` over `(0, 1)` for a real `c` had the
/// cases `c < 0 | c > 1`, `0 < c < 1`, `Eq(c, 1)` and the unevaluated
/// integral at `c = 0`) (`_boundary_parts`).
fn boundary_parts(condition: &Basic, parameters: &BTreeSet<Basic>) -> PolyResult<Vec<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for atom in condition.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Relational(RelOp::Lt | RelOp::Gt))
    })) {
        let part: Basic = crate::core::add::sub(&atom.args()[0], &atom.args()[1])?;
        let found: BTreeSet<Basic> = symbols(&part).intersection(parameters).cloned().collect();
        if !found.is_empty() && polynomial(&part, &sorted(&found)) && !parts.contains(&part) {
            parts.push(part);
        }
    }
    Ok(parts)
}

/// Whether the condition of every evaluated branch is false at the point: it
/// lies between the cases, and the value there is the fallback's
/// (`_between_cases`).
fn between_cases(bs: &[(Basic, Basic)], point: &Point) -> PolyResult<bool> {
    for (e, condition) in bs {
        if unevaluated(e) {
            continue;
        }
        match condition_at(condition, point)? {
            Some(at) if is_false(&at) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Whether two points of the same parameters have the same numerical values
/// (`CRootOf(a**3 - 3*a + 1, 1)` and `2*cos(2*pi/9)`); points with symbols in
/// their values only when they are equal (`_same_point`).
fn same_point(first: &Point, second: &Point) -> bool {
    if first.len() != second.len() {
        return false;
    }
    for (p, v) in first.iter() {
        let Some((_, w)) = second.iter().find(|(q, _)| q == p) else {
            return false;
        };
        if v == w {
            continue;
        }
        if !v.free_symbols().is_empty() || !w.free_symbols().is_empty() {
            return false;
        }
        let value = |e: &Basic| crate::numeric::reliable_complex(e, 20, &[]);
        let (Some((a, b)), Some((c, d))) = (value(v), value(w)) else {
            return false;
        };
        if (a - c).hypot(b - d) > 1e-12 * a.hypot(b).max(1.0) {
            return false;
        }
    }
    true
}

/// The key of the zeros of a part: the part, the parameters, the windows
/// (the ends by their bits).
type ZerosKey = (Basic, Vec<Basic>, Vec<(Basic, u64, u64)>);

thread_local! {
    /// The zeros found inside [`shared_zeros`], `None` outside.
    static SHARED_ZEROS: RefCell<Option<HashMap<ZerosKey, Vec<Point>>>> = const { RefCell::new(None) };
}

/// Inside `compute`, the zeros of each part of the candidates are computed
/// once for all the calls of [`with_special_values`]: for the entries of a
/// function of a matrix, whose denominators (the differences of the
/// eigenvalues, in radicals) are the same in every entry (the bug: the
/// exponential of `[[0, 1, 1], [2, 1, 0], [-1, 2, 1 - a]]` solved them again
/// for each of its nine entries). Zeros found when the time was up are not
/// kept (`shared_zeros`).
pub fn shared_zeros<T>(compute: impl FnOnce() -> T) -> T {
    /// Forgets the zeros when the outermost call ends.
    struct Outermost(bool);
    impl Drop for Outermost {
        fn drop(&mut self) {
            if self.0 {
                SHARED_ZEROS.with(|memo| *memo.borrow_mut() = None);
            }
        }
    }
    let outermost: bool = SHARED_ZEROS.with(|memo| {
        let mut memo = memo.borrow_mut();
        let first: bool = memo.is_none();
        if first {
            *memo = Some(HashMap::new());
        }
        first
    });
    let _guard = Outermost(outermost);
    compute()
}

/// The zeros of `part` in the parameters which are points of the parameters
/// (`_zeros`). Inside [`shared_zeros`] the zeros of a part are computed once.
fn zeros(part: &Basic, parameters: &BTreeSet<Basic>, deadline: &Deadline, windows: &Windows) -> PolyResult<Vec<Point>> {
    let mut ends: Vec<(Basic, u64, u64)> = windows
        .iter()
        .map(|(p, (low, high))| (p.clone(), low.to_bits(), high.to_bits()))
        .collect();
    ends.sort_by_cached_key(|(p, ..)| p.to_string());
    let key: ZerosKey = (part.clone(), parameters.iter().cloned().collect(), ends);
    let (shared, known) = SHARED_ZEROS.with(|memo| match memo.borrow().as_ref() {
        None => (false, None),
        Some(memo) => (true, memo.get(&key).cloned()),
    });
    if let Some(points) = known {
        return Ok(points);
    }
    let found: Vec<Point> = part_zeros(part, parameters, deadline, windows)?;
    if shared && !deadline.up() {
        SHARED_ZEROS.with(|memo| {
            if let Some(memo) = memo.borrow_mut().as_mut() {
                memo.insert(key, found.clone());
            }
        });
    }
    Ok(found)
}

/// The zeros of [`zeros`], computed (`_part_zeros`).
fn part_zeros(
    part: &Basic,
    parameters: &BTreeSet<Basic>,
    deadline: &Deadline,
    windows: &Windows,
) -> PolyResult<Vec<Point>> {
    let syms: BTreeSet<Basic> = symbols(part);
    if !syms.iter().any(|s| parameters.contains(s)) {
        return Ok(Vec::new());
    }
    if part.is_symbol() {
        return Ok(vec![vec![(part.clone(), Basic::zero())]]);
    }
    let ordered: Vec<Basic> = sorted(&syms);
    let factors: Vec<Basic> = if syms.iter().all(|s| parameters.contains(s))
        && polynomial(part, &ordered)
        && total_degree(part, &ordered)? == Some(1)
    {
        vec![part.clone()]
    } else {
        let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
        if seconds.is_some_and(|s| s <= 0.0) {
            return Ok(Vec::new());
        }
        let factored =
            crate::timeout::attempt_within(seconds, || crate::polys::polytools::factor(part, &[], false, true))?;
        crate::core::expr::factors_of(factored.as_ref().unwrap_or(part))
    };
    let mut points: Vec<Point> = Vec::new();
    for f in factors {
        let mut g: Basic = f;
        let mut fractional: bool = false;
        while g.is_pow() && is(&g.args()[1], Predicate::positive) == Some(true) {
            fractional = fractional || !crate::core::expr::is_integer_class(&g.args()[1]);
            g = g.args()[0].clone();
        }
        let g_syms: Vec<Basic> = sorted(&symbols(&g));
        if g_syms.is_empty() || g_syms.iter().any(|s| !parameters.contains(s)) {
            continue;
        }
        if g.is_function(Function::Abs) {
            // |u| vanishes where u does, whose factors are looked into (the
            // period 2*pi/Abs(a*b) of sin(a*b*x) had no case at a = 0 nor at
            // b = 0)
            for point in part_zeros(&g.args()[0], parameters, deadline, windows)? {
                if !points.contains(&point) {
                    points.push(point);
                }
            }
            continue;
        }
        // the base of a root is not factored by factor (the bug: the Wronskian sqrt(b**2 - 4*k**2) of the
        // general solution of y'' + b*y' + k**2*y = exp(x/2) gave no case at b = 2*k, b = -2*k)
        let found: Vec<Point> = if fractional {
            part_zeros(&g, parameters, deadline, windows)?
        } else {
            factor_zeros(&g, &g_syms, deadline, windows)?
        };
        for point in found {
            if real_for_real_parameters(&point[0].1)? && !points.contains(&point) {
                points.push(point);
            }
        }
    }
    Ok(points)
}

/// [`factor_zeros`] with no time limit and no windows (for the tests of the
/// port).
pub fn zeros_of_factor(g: &Basic, syms: &[Basic]) -> PolyResult<Vec<Point>> {
    factor_zeros(g, syms, &Deadline::new(None), &Vec::new())
}

/// The zeros of an irreducible factor; of an infinite solution set
/// (`sin(pi*a)`), the solutions inside the bounded window of the parameter,
/// when there is one ([`windows_of`]) (`_factor_zeros`).
fn factor_zeros(g: &Basic, syms: &[Basic], deadline: &Deadline, windows: &Windows) -> PolyResult<Vec<Point>> {
    if polynomial(g, syms) {
        let mut polynomials: Vec<(Basic, Vec<(i64, Basic)>)> = Vec::new();
        for p in syms {
            let Some(cs) = coefficients(g, p)? else {
                return Ok(Vec::new());
            };
            polynomials.push((p.clone(), cs));
        }
        let degree_of = |cs: &[(i64, Basic)]| cs.iter().map(|(d, _)| *d).max().unwrap_or(0);
        let coefficient = |cs: &[(i64, Basic)], d: i64| cs.iter().find(|(k, _)| *k == d).map(|(_, c)| c.clone());
        for constant in [true, false] {
            for (p, cs) in &polynomials {
                if degree_of(cs) == 1 {
                    let c1: Basic = coefficient(cs, 1).expect("a linear coefficient");
                    if !constant || symbols(&c1).is_empty() {
                        let c0: Basic = coefficient(cs, 0).unwrap_or_else(Basic::zero);
                        let value: Basic = crate::core::mul::div(&crate::core::mul::neg(&c0)?, &c1)?;
                        let mut solved: Vec<Point> = vec![vec![(p.clone(), value)]];
                        if !constant {
                            solved.extend(vanishing_coefficient_points(&c1, &c0, syms, deadline)?);
                        }
                        return Ok(solved);
                    }
                }
            }
        }
        if syms.len() != 1 {
            if definite_form(g, syms)? {
                return Ok(vec![point_of(
                    syms.iter().map(|p| (p.clone(), Basic::zero())).collect(),
                )]);
            }
            return split_quadratic(&polynomials, deadline);
        }
        let (p, cs) = &polynomials[0];
        let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
        if seconds.is_some_and(|s| s <= 0.0) {
            return Ok(Vec::new());
        }
        let found: Vec<Basic> = crate::timeout::attempt_within(seconds, || real_roots(g, p))?.unwrap_or_default();
        let degree: i64 = degree_of(cs);
        // (a small real radical of a higher degree too: the bug was that 1/(x**3 + a*x + 1) had no case at
        // the double root of the denominator, a = -3*2**(1/3)/2, where the RootSum of its antiderivative
        // degenerates, its leading coefficient 4*a**3 + 27 zero)
        let all: usize = found.len();
        let mut listed: Vec<Point> = small_roots(found, degree)?
            .into_iter()
            .map(|r| vec![(p.clone(), r)])
            .collect();
        if listed.is_empty() && degree > MAX_RADICAL_DEGREE {
            // the real roots which are no small radicals (those of a**3 - 3*a + 1 are complex radicals,
            // casus irreducibilis: the integral of exp((a**3 - 3*a + 1)*x) over (0, 1) had no case)
            listed = algebraic_real_roots(cs, p)?
                .into_iter()
                .map(|r| vec![(p.clone(), r)])
                .collect();
        } else if listed.len() < all && degree > MAX_RADICAL_DEGREE {
            // some roots small, the others not: a reducible polynomial (its factorisation not reached in time, or
            // not asked for), each irreducible factor by itself (the bug: those of (a - 2)*(a**3 - 3*a + 1) were
            // the point a = 2 alone, its casus irreducibilis factor gave none)
            listed = real_roots_by_factors(g, p, deadline)?;
        }
        return Ok(listed);
    }
    for p in syms {
        let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
        if seconds.is_some_and(|s| s <= 0.0) {
            return Ok(Vec::new());
        }
        let solutions = crate::timeout::attempt_within(seconds, || real_solutions(g, p))?;
        if let Some(s) = solutions {
            if matches!(s.head(), Head::FiniteSet) && !s.args().is_empty() && s.args().len() <= MAX_POINTS {
                return Ok(s.args().iter().map(|v| vec![(p.clone(), v.clone())]).collect());
            }
            if let Some((_, window)) = windows.iter().find(|(q, _)| q == p) {
                let inside: Vec<Basic> = solutions_inside(&s, *window)?.unwrap_or_default();
                if !inside.is_empty() {
                    return Ok(inside.into_iter().map(|v| vec![(p.clone(), v)]).collect());
                }
            }
        }
    }
    Ok(Vec::new())
}

/// The roots of a polynomial of degree `degree` which are small radicals.
fn small_roots(found: Vec<Basic>, degree: i64) -> PolyResult<Vec<Basic>> {
    let mut small: Vec<Basic> = Vec::new();
    for r in found {
        if degree <= MAX_RADICAL_DEGREE
            || is(&r, Predicate::rational) == Some(true)
            || crate::core::function::count_ops(&r)? <= MAX_RADICAL_OPS
        {
            small.push(r);
        }
    }
    Ok(small)
}

/// The real roots of a polynomial `g` in one parameter `p`, as points, factor
/// by factor: the small radicals of [`real_roots`] when all those of the
/// factor are, otherwise those of [`algebraic_real_roots`]
/// (`_real_roots_by_factors`).
fn real_roots_by_factors(g: &Basic, p: &Basic, deadline: &Deadline) -> PolyResult<Vec<Point>> {
    let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
    if seconds.is_some_and(|s| s <= 0.0) {
        return Ok(Vec::new());
    }
    let factored = crate::timeout::attempt_within(seconds, || crate::polys::polytools::factor_list(g, &[]))?;
    let Some((_, factors)) = factored else {
        return Ok(Vec::new());
    };
    let mut listed: Vec<Point> = Vec::new();
    for (h, _) in factors {
        let Some(cs) = coefficients(&h, p)? else {
            continue;
        };
        let found: Vec<Basic> = real_roots(&h, p)?;
        let all: usize = found.len();
        let small: Vec<Basic> = small_roots(found, largest_degree(&cs))?;
        let values: Vec<Basic> = if small.len() == all {
            small
        } else {
            algebraic_real_roots(&cs, p)?
        };
        for v in values {
            let point: Point = vec![(p.clone(), v)];
            if !listed.contains(&point) {
                listed.push(point);
            }
        }
    }
    Ok(listed)
}

/// Whether `g`, a polynomial in two or more parameters, is a sum of terms
/// with numerical coefficients of one sign and even powers of every
/// parameter, a pure power of each among them, without a constant term
/// (`a**2 + b**2`, `-a**2 - a**2*b**2 - b**4`): over the reals it vanishes
/// where all its parameters are 0 only, an isolated point (the sum of
/// `1/(k*(k + a**2 + b**2))` had no case at `a = b = 0`, where it is
/// `pi**2/6`) (`_definite_form`).
pub(crate) fn definite_form(g: &Basic, syms: &[Basic]) -> PolyResult<bool> {
    let terms: Vec<Basic> = crate::core::expr::terms_of(&crate::core::function::expand_default(g)?);
    if terms.is_empty() {
        return Ok(false);
    }
    let mut signs: BTreeSet<bool> = BTreeSet::new();
    let mut pure: BTreeSet<Basic> = BTreeSet::new();
    for t in &terms {
        let mut rest: Basic = t.clone();
        let mut powers: Vec<Basic> = Vec::new();
        for s in syms {
            let (c, k) = crate::solvers::solvers::as_coeff_exponent(&rest, s)?;
            let Some(k) = as_int(&k).filter(|k| *k >= 0 && k % 2 == 0) else {
                return Ok(false);
            };
            if c.has(s) {
                return Ok(false);
            }
            if k != 0 {
                powers.push(s.clone());
            }
            rest = c;
        }
        if let [only] = powers.as_slice() {
            pure.insert(only.clone());
        }
        if rest == *t || !rest.is_rational_class() {
            // (a constant term, or a coefficient which is not a number)
            return Ok(false);
        }
        signs.insert(is(&rest, Predicate::positive) == Some(true));
    }
    // (a pure power of each parameter: a**2*b**2 + b**4 is zero on the line b = 0)
    Ok(signs.len() == 1 && syms.iter().all(|s| pure.contains(s)))
}

/// The real roots of an irreducible polynomial with rational coefficients
/// of degree three to [`MAX_ALGEBRAIC_DEGREE`]: those of a cubic with three
/// real roots by cosines when the angle is a rational multiple of `pi`
/// (`2*cos(2*pi/9)` for `a**3 - 3*a + 1`, DLMF 1.11.iii), the others as
/// `CRootOf` (`_algebraic_real_roots`).
fn algebraic_real_roots(cs: &[(i64, Basic)], p: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul};
    use crate::core::power::pow;
    use crate::numbers::{rat, Rat};
    let degree: i64 = largest_degree(cs);
    if degree > MAX_ALGEBRAIC_DEGREE || !cs.iter().all(|(_, c)| c.is_rational_class()) {
        return Ok(Vec::new());
    }
    if degree == 3 {
        let get = |d: i64| -> Rat {
            cs.iter()
                .find(|(k, _)| *k == d)
                .and_then(|(_, c)| c.as_rational().cloned())
                .unwrap_or(Rat::ZERO)
        };
        let (c3, c2, c1, c0) = (get(3), get(2), get(1), get(0));
        let n = |k: i64| rat(k, 1);
        let shift: Rat = &c2 / (n(3) * &c3);
        let big_p: Rat = (n(3) * &c3 * &c1 - &c2 * &c2) / (n(3) * &c3 * &c3);
        let big_q: Rat =
            (n(2) * &c2 * &c2 * &c2 - n(9) * &c3 * &c2 * &c1 + n(27) * &c3 * &c3 * &c0) / (n(27) * &c3 * &c3 * &c3);
        if n(4) * &big_p * &big_p * &big_p + n(27) * &big_q * &big_q < Rat::ZERO {
            let root: Basic = pow(&Basic::from_rational(n(-3) / &big_p), &Basic::half())?;
            let cosine: Basic = mul(&[Basic::from_rational(n(3) * &big_q / (n(2) * &big_p)), root])?;
            let angle: Basic = crate::functions::elementary::inverse::acos(&cosine)?;
            if !has_head(&angle, &|m| m.is_function(Function::Acos)) {
                let scale: Basic = mul(&[
                    Basic::int(2),
                    pow(&Basic::from_rational(-(&big_p / n(3))), &Basic::half())?,
                ])?;
                let mut found: Vec<Basic> = Vec::new();
                for k in 0..3 {
                    let turned: Basic = sub(
                        &div(&angle, &Basic::int(3))?,
                        &mul(&[Basic::from_rational(rat(2 * k, 3)), Basic::pi()])?,
                    )?;
                    let wave: Basic = crate::functions::elementary::trigonometric::cos(&turned)?;
                    found.push(sub(
                        &mul(&[scale.clone(), wave])?,
                        &Basic::from_rational(shift.clone()),
                    )?);
                }
                let mut valued: Vec<(f64, Basic)> = Vec::new();
                for r in found {
                    let Some(value) = to_float(&r) else {
                        return Err(PolyError::Type(format!("cannot convert {} to a float", r)));
                    };
                    valued.push((value, r));
                }
                valued.sort_by(|a, b| a.0.total_cmp(&b.0));
                return Ok(valued.into_iter().map(|(_, r)| r).collect());
            }
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in cs {
        terms.push(mul(&[c.clone(), pow(p, &Basic::int(*k))?])?);
    }
    crate::polys::complexrootof::real_roots(&add(&terms)?, Some(p), true)
}

/// `float(e)`, `None` for an expression which is not a finite real number.
fn to_float(e: &Basic) -> Option<f64> {
    let (re, im) = crate::core::evalf::parts(&crate::core::evalf::numeric_value(e, 53)?);
    let value: f64 = re.to_f64().value();
    (im.to_f64().value() == 0.0 && value.is_finite()).then_some(value)
}

/// `(c1, c0)` for `e = c1*p + c0` with numbers `c1` and `c0`, `c1` not zero
/// identically.
fn numerical_line(e: &Basic, p: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(cs) = coefficients(e, p)? else {
        return Ok(None);
    };
    let of = |d: i64| cs.iter().find(|(k, _)| *k == d).map(|(_, c)| c.clone());
    if cs.iter().map(|(d, _)| *d).max() != Some(1) || cs.iter().any(|(_, c)| !c.free_symbols().is_empty()) {
        return Ok(None);
    }
    Ok(of(1).map(|c1| (c1, of(0).unwrap_or_else(Basic::zero))))
}

/// The bounded intervals of the parameters which the conjunctions of
/// `conditions` state (`(a > -1) & (a < 1)`, `Max(0, a) < Min(1, a + 1)`:
/// `a` in `[-1, 1]`), closed whatever the relations (the condition at a
/// point decides); the relations read are those between sides whose
/// difference is linear in one parameter, with numerical coefficients.
/// `re(a)` counts as `a`: the windows only pick the real zeros of the factors,
/// at which `re(a) = a` (known bugs, batch 39: the condition `Max(0, re(a)) <
/// Min(1, re(a) + 1)` of the integral of `x**a/((x + 1)*(x + 2))` over `(0,
/// oo)` for a complex `a` had no window, and the value `pi*(2**a -
/// 1)/sin(pi*a)` no case `a = 0`, nan there for `log(2)`) (`_windows`).
pub fn windows_of(conditions: &[Basic], parameters: &[Basic]) -> PolyResult<Windows> {
    let mut lower: Vec<(Basic, f64)> = Vec::new();
    let mut upper: Vec<(Basic, f64)> = Vec::new();
    let parts_of = |e: &Basic, f: Function| -> Vec<Basic> {
        if e.is_function(f) {
            e.args().to_vec()
        } else {
            vec![e.clone()]
        }
    };
    for condition in conditions {
        let conjuncts: Vec<Basic> = if matches!(condition.head(), Head::And) {
            condition.args().to_vec()
        } else {
            vec![condition.clone()]
        };
        for c in &conjuncts {
            // small - big < 0, for each pair of a Max on the small side and a
            // Min on the big one
            let (small, big): (&Basic, &Basic) = match c.head() {
                Head::Relational(RelOp::Gt | RelOp::Ge) => (&c.args()[1], &c.args()[0]),
                Head::Relational(RelOp::Lt | RelOp::Le) => (&c.args()[0], &c.args()[1]),
                _ => continue,
            };
            for u in parts_of(small, Function::Max) {
                for v in parts_of(big, Function::Min) {
                    let mut difference: Basic = crate::core::add::sub(&u, &v)?;
                    let real_parts: HashMap<Basic, Basic> = difference
                        .preorder()
                        .into_iter()
                        .filter(|node| node.is_function(Function::Re) && parameters.contains(&node.args()[0]))
                        .map(|node| (node.clone(), node.args()[0].clone()))
                        .collect();
                    if !real_parts.is_empty() {
                        difference = crate::core::function::xreplace_evaluated(&difference, &real_parts)?;
                    }
                    let difference: Basic = crate::core::function::expand_default(&difference)?;
                    let syms: Vec<Basic> = sorted(&symbols(&difference));
                    let [p] = syms.as_slice() else {
                        continue;
                    };
                    if !parameters.contains(p) {
                        continue;
                    }
                    let Some((c1, c0)) = numerical_line(&difference, p)? else {
                        continue;
                    };
                    let (Some(c1), Some(c0)) = (to_float(&c1), to_float(&c0)) else {
                        continue;
                    };
                    let bound: f64 = -c0 / c1;
                    if !bound.is_finite() {
                        continue;
                    }
                    // c1*p + c0 < 0: p < bound for c1 > 0, p > bound for c1 < 0
                    let side: &mut Vec<(Basic, f64)> = if c1 > 0.0 { &mut upper } else { &mut lower };
                    match side.iter_mut().find(|(q, _)| q == p) {
                        Some((_, known)) => *known = if c1 > 0.0 { known.min(bound) } else { known.max(bound) },
                        None => side.push((p.clone(), bound)),
                    }
                }
            }
        }
    }
    let mut found: Windows = Vec::new();
    for (p, low) in lower {
        if let Some((_, high)) = upper.iter().find(|(q, high)| *q == p && low <= *high) {
            found.push((p, (low, *high)));
        }
    }
    Ok(found)
}

/// The elements in the closed `window` of a union of images of the integers
/// under linear maps `c1*k + c0` (the zeros of `sin(pi*a)`), at most
/// [`MAX_POINTS`] of them, in increasing order; `None` for a set of another
/// form (`_solutions_inside`).
fn solutions_inside(solutions: &Basic, window: (f64, f64)) -> PolyResult<Option<Vec<Basic>>> {
    let parts: Vec<Basic> = if matches!(solutions.head(), Head::Union) {
        solutions.args().to_vec()
    } else {
        vec![solutions.clone()]
    };
    let (lo, hi) = window;
    let mut found: Vec<(f64, Basic)> = Vec::new();
    for part in &parts {
        let members: Vec<Basic> = match part.head() {
            Head::FiniteSet => part
                .args()
                .iter()
                .filter(|v| crate::core::expr::is_expr(v))
                .cloned()
                .collect(),
            // (the solvers may write the integers as the set itself, the image
            // of k -> k)
            Head::ImageSet | Head::Integers => {
                let (k, image): (Basic, Basic) = if matches!(part.head(), Head::Integers) {
                    let k: Basic = crate::core::symbol::Dummy::new("k", &[]).0;
                    (k.clone(), k)
                } else {
                    let (variables, image, bases) = (&part.args()[0], &part.args()[1], &part.args()[2..]);
                    let ([k], [Head::Integers]) = (
                        variables.args(),
                        bases.iter().map(Basic::head).cloned().collect::<Vec<Head>>().as_slice(),
                    ) else {
                        return Ok(None);
                    };
                    if !crate::core::expr::is_expr(image) {
                        return Ok(None);
                    }
                    (k.clone(), crate::core::function::expand_default(image)?)
                };
                let k: &Basic = &k;
                let Some((c1, c0)) = numerical_line(&image, k)? else {
                    return Ok(None);
                };
                let (Some(c1), Some(c0)) = (to_float(&c1), to_float(&c0)) else {
                    return Ok(None);
                };
                if c1 == 0.0 {
                    return Ok(None);
                }
                let (a, b) = ((lo - c0) / c1, (hi - c0) / c1);
                let (first, last) = (a.min(b).floor() - 1.0, a.max(b).ceil() + 1.0);
                if last - first > (4 * MAX_POINTS + 2) as f64 {
                    return Ok(None);
                }
                let mut members: Vec<Basic> = Vec::new();
                for j in (first as i64)..=(last as i64) {
                    let at: Basic = crate::core::subs::subs(&image, k, &Basic::int(j))?;
                    members.push(crate::core::function::expand_default(&at)?);
                }
                members
            }
            _ => return Ok(None),
        };
        for v in members {
            if !v.free_symbols().is_empty() {
                return Ok(None);
            }
            let Some(value) = to_float(&v) else {
                return Err(PolyError::Type(format!("cannot convert {} to float", v)));
            };
            if lo - 1e-12 <= value && value <= hi + 1e-12 && found.iter().all(|(_, known)| *known != v) {
                found.push((value, v));
            }
        }
    }
    if found.len() > MAX_POINTS {
        return Ok(None);
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Some(found.into_iter().map(|(_, v)| v).collect()))
}

/// The zeros of an irreducible polynomial in several parameters which is
/// of degree two in one of them, `A p**2 + B p + C` with a numerical `A`,
/// whose discriminant is a positive number times a square: the two
/// hyperplanes `p = (-B +- sqrt(B**2 - 4 A C))/(2 A)` over a real quadratic
/// field (the bug: the double characteristic root of `3*y'' + b*y' + k**2*y
/// = x**3 - 3` at `b**2 = 12*k**2`, `b = 2*sqrt(3)*k` and `b =
/// -2*sqrt(3)*k`, had no case). No point for another polynomial
/// (`_split_quadratic`).
fn split_quadratic(polynomials: &[(Basic, Vec<(i64, Basic)>)], deadline: &Deadline) -> PolyResult<Vec<Point>> {
    use crate::core::add::{add, sub};
    use crate::core::function::expand_default;
    use crate::core::mul::{div, mul, neg};
    use crate::core::power::pow;
    for (p, cs) in polynomials {
        let get = |d: i64| cs.iter().find(|(k, _)| *k == d).map(|(_, c)| c.clone());
        if cs.iter().map(|(d, _)| *d).max().unwrap_or(0) != 2 {
            continue;
        }
        let a: Basic = get(2).expect("a quadratic coefficient");
        if !symbols(&a).is_empty() {
            continue;
        }
        let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
        if seconds.is_some_and(|s| s <= 0.0) {
            return Ok(Vec::new());
        }
        let (b, c) = (get(1).unwrap_or_else(Basic::zero), get(0).unwrap_or_else(Basic::zero));
        let discriminant: Basic =
            expand_default(&sub(&pow(&b, &Basic::int(2))?, &mul(&[Basic::int(4), a.clone(), c])?)?)?;
        let Some(factored) = crate::timeout::attempt_within(seconds, || {
            crate::polys::polytools::factor(&discriminant, &[], false, true)
        })?
        else {
            continue;
        };
        let mut number: Basic = Basic::one();
        let mut root: Basic = Basic::one();
        let mut square: bool = true;
        for f in crate::core::expr::factors_of(&factored) {
            if symbols(&f).is_empty() {
                number = mul(&[number, f])?;
                continue;
            }
            match if f.is_pow() { as_int(&f.args()[1]) } else { None } {
                Some(k) if k % 2 == 0 => {
                    root = mul(&[root, pow(&f.args()[0], &Basic::int(k / 2))?])?;
                }
                _ => square = false,
            }
        }
        if !square || !number.is_rational_class() || is(&number, Predicate::positive) != Some(true) {
            continue;
        }
        let half: Basic = mul(&[pow(&number, &Basic::half())?, root])?;
        let two_a: Basic = mul(&[Basic::int(2), a])?;
        let minus_b: Basic = neg(&b)?;
        return Ok(vec![
            vec![(
                p.clone(),
                expand_default(&div(&add(&[minus_b.clone(), half.clone()])?, &two_a)?)?,
            )],
            vec![(p.clone(), expand_default(&div(&sub(&minus_b, &half)?, &two_a)?)?)],
        ]);
    }
    Ok(Vec::new())
}

/// The zeros of `c1*p + c0` which the solution `p = -c0/c1` misses: those
/// where `c1` and `c0` both vanish, a point of `c1 = 0` completed by a zero
/// of `c0` there (the discriminant `b**2 - 4*a*c` is `a = b**2/(4*c)` and
/// also `b = c = 0`; the bug was that `a*y'' + b*y' + c*y = 0` had no case
/// at `b = c = 0`, where its general solution `C1*exp(r1*x) + C2*exp(r2*x)`
/// collapses to `(C1 + C2)`) (`_vanishing_coefficient_points`).
fn vanishing_coefficient_points(
    lead: &Basic,
    rest: &Basic,
    syms: &[Basic],
    deadline: &Deadline,
) -> PolyResult<Vec<Point>> {
    use crate::core::function::expand_default;
    let others: BTreeSet<Basic> = syms.iter().cloned().collect();
    let mut found: Vec<Point> = Vec::new();
    for point in zeros(lead, &others, deadline, &Vec::new())? {
        if deadline.up() {
            break;
        }
        let remainder: Basic = expand_default(&replaced(rest, &point)?)?;
        let mut completed: Vec<Point> = Vec::new();
        if remainder == Basic::zero() {
            completed.push(point);
        } else {
            let mut free: BTreeSet<Basic> = others.clone();
            for (s, v) in &point {
                free.remove(s);
                for t in symbols(v) {
                    free.remove(&t);
                }
            }
            for zero in zeros(&remainder, &free, deadline, &Vec::new())? {
                let mut merged: Vec<(Basic, Basic)> = Vec::new();
                for (s, v) in &point {
                    merged.push((s.clone(), expand_default(&replaced(v, &zero)?)?));
                }
                for (s, v) in zero {
                    match merged.iter_mut().find(|(k, _)| *k == s) {
                        Some(entry) => entry.1 = v,
                        None => merged.push((s, v)),
                    }
                }
                completed.push(point_of(merged));
            }
        }
        for merged in completed {
            if found.contains(&merged) {
                continue;
            }
            let mut real: bool = true;
            for (_, v) in &merged {
                real = real && real_for_real_parameters(v)?;
            }
            if real {
                found.push(merged);
            }
        }
    }
    found.truncate(MAX_POINTS);
    Ok(found)
}

fn real_roots(g: &Basic, p: &Basic) -> PolyResult<Vec<Basic>> {
    match crate::polys::polyroots::roots(g, std::slice::from_ref(p), true, true, Some("R")) {
        Ok(found) => Ok(found.iter().map(|(r, _)| r.clone()).collect()),
        Err(PolyError::Polys(..)) => {
            let listed: Vec<Basic> = match crate::polys::polyroots::ex_roots(g, p) {
                Ok(l) => l,
                Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                    return Ok(Vec::new())
                }
                Err(e) => return Err(e),
            };
            let mut out: Vec<Basic> = Vec::new();
            for r in listed {
                let (n, d) = crate::core::expr::as_numer_denom(&r)?;
                if is(&n, Predicate::real) == Some(true) && is(&d, Predicate::real) == Some(true) {
                    out.push(r);
                }
            }
            Ok(out)
        }
        Err(e) => Err(e),
    }
}

fn real_solutions(g: &Basic, p: &Basic) -> R {
    let equation: Basic = crate::core::relational::eq(g, &Basic::zero())?;
    if let Some(found) = crate::solvers::transcendental::solve_transcendental(&equation, p, None, None, true)? {
        return Ok(found);
    }
    crate::solvers::solveset::solveset(&equation, p, &crate::sets::sets::reals())
}

fn real_for_real_parameters(v: &Basic) -> PolyResult<bool> {
    let replacement: Point = sorted(&symbols(v))
        .into_iter()
        .map(|s| {
            let d: Basic =
                crate::core::symbol::Dummy::new(&name(&s), &[(Predicate::real, true), (Predicate::nonzero, true)]).0;
            (s, d)
        })
        .collect();
    // the numerator and the denominator apart: (1 - 2*k)/(k - 1) is real wherever it is defined (the
    // bug: it was not known real, k - 1 may vanish, and a*x**2*y'' + 2*k*x*y' - k*y = x**k had no case at
    // a = (1 - 2*k)/(k - 1), where its particular solution x**k/(k*(a*k - a + 2*k - 1)) divides by zero)
    let (numerator, denominator) = crate::core::expr::as_numer_denom(v)?;
    for part in [numerator, denominator] {
        if is(&replaced(&part, &replacement)?, Predicate::extended_real) != Some(true) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The operations of the values of a point and their largest magnitude: the
/// simpler points are tried first (`a = 0` before `a = -1`, the budget of the
/// cases running out after one or two) (`_point_size`).
fn point_size(point: &Point) -> PolyResult<(i64, f64)> {
    let mut operations: i64 = 0;
    let mut magnitude: f64 = 0.0;
    for (_, v) in point {
        operations += crate::core::function::count_ops(v)?;
        if v.free_symbols().is_empty() {
            if let Some(value) = to_float(v) {
                magnitude = magnitude.max(value.abs());
            }
        }
    }
    Ok((operations, magnitude))
}

/// `And(Eq(p, v), ...)` of a point, by the names of the parameters
/// (`point_condition`).
pub fn point_condition(point: &Point) -> R {
    let mut items: Vec<&(Basic, Basic)> = point.iter().collect();
    items.sort_by_key(|(k, _)| name(k));
    let parts: Vec<Basic> = items
        .iter()
        .map(|(p, v)| crate::core::relational::eq(p, v))
        .collect::<PolyResult<_>>()?;
    Ok(crate::core::logic::and_(&parts))
}

/// The assumptions at a point, `None` when they do not hold there
/// (`point_assumptions`).
pub fn point_assumptions(point: &Point, assumptions: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    point_assumptions_within(point, assumptions, &Deadline::new(None))
}

fn point_assumptions_within(
    point: &Point,
    assumptions: &[Basic],
    deadline: &Deadline,
) -> PolyResult<Option<Vec<Basic>>> {
    for (p, v) in point {
        if is_false(&crate::core::relational::eq(p, v)?) {
            return Ok(None);
        }
    }
    let mut substituted: Vec<Basic> = Vec::new();
    for item in assumptions {
        let at: Basic = match replaced_boolean(item, point) {
            Ok(a) => a,
            Err(PolyError::Type(_)) => {
                substituted.push(item.clone());
                continue;
            }
            Err(e) => return Err(e),
        };
        if is_false(&at) {
            return Ok(None);
        }
        if !is_true(&at) {
            substituted.push(at);
        }
    }
    let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
    if !substituted.is_empty() && seconds.is_none_or_positive() {
        let formula: Basic = crate::core::logic::and_(&substituted);
        let sat =
            crate::timeout::attempt_within(seconds, || crate::assumptions::sat::satisfiable(&formula, &[], None))?;
        if matches!(sat, Some(crate::assumptions::sat::Sat::Unsatisfiable)) {
            return Ok(None);
        }
    }
    Ok(Some(substituted))
}

trait PositiveOrNone {
    fn is_none_or_positive(&self) -> bool;
}

impl PositiveOrNone for Option<f64> {
    fn is_none_or_positive(&self) -> bool {
        match self {
            None => true,
            Some(s) => *s > 0.0,
        }
    }
}

/// Whether the generic expression is undefined at the point: a `nan`,
/// `zoo` or an infinity which it did not have (`undefined_at`).
pub fn undefined_at(e: &Basic, point: &Point) -> PolyResult<bool> {
    let at: Basic = match replaced(e, point) {
        Ok(a) => a,
        Err(PolyError::Type(_) | PolyError::Value(_) | PolyError::ZeroDivision(_)) => return Ok(true),
        Err(err) => return Err(err),
    };
    if nan_or_zoo(&at) {
        return Ok(true);
    }
    // (and at irrational values: the bug was that the resonance n = -1/2 + sqrt(21)/2 of -x**2*y''/2 +
    // 3*x*y' - n*(n + 1)*y = x**2, where the particular solution -x**2/(n**2 + n - 5) divides by
    // (-1/2 + sqrt(21)/2)**2 + sqrt(21)/2 - 11/2, zero but not until expanded, had no case)
    if point.iter().any(|(_, v)| !v.is_rational_class()) && vanishing_denominator(e, point)? {
        return Ok(true);
    }
    Ok((infinite(&at) && !infinite(e)) || lower_gamma_pole(e, point)? || hypergeometric_pole(e, point)?)
}

/// Whether a lower parameter of a hypergeometric function of `e` is a
/// nonpositive integer `-m` at the point, where its terms are divided by
/// zero from the one of index `m + 1` on, and no upper parameter `-j`, `j <=
/// m`, ends the series before it: the function stays unevaluated there, and
/// a factor which vanishes, `1/gamma(-m)`, hides it (`hypergeometric_pole`).
pub(crate) fn hypergeometric_pole(e: &Basic, point: &Point) -> PolyResult<bool> {
    use crate::functions::special::hyper::{hyper_ap, hyper_bq};
    let nonpositive = |v: &Basic| -> Option<Int> {
        v.as_rational()
            .filter(|_| v.is_integer_value())
            .map(crate::numbers::numer)
            .filter(|n| *n <= Int::ZERO)
    };
    for node in e.preorder() {
        if !matches!(node.head(), Head::Hyper)
            || !hyper_bq(&node)
                .iter()
                .any(|q| symbols(q).iter().any(|s| point.iter().any(|(p, _)| p == s)))
        {
            continue;
        }
        let mut last: Option<Int> = None;
        for q in hyper_bq(&node) {
            if let Some(n) = nonpositive(&replaced(q, point)?) {
                // the largest one, whose pole comes first
                last = Some(match last {
                    Some(l) if l >= n => l,
                    _ => n,
                });
            }
        }
        let Some(last) = last else { continue };
        let mut ends: bool = false;
        for a in hyper_ap(&node) {
            ends = nonpositive(&replaced(a, point)?).is_some_and(|n| n >= last) || ends;
        }
        if !ends {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the point is a pole `lowergamma(-m, x)`, `m` a nonnegative
/// integer and `x` not zero, of an incomplete gamma function of `e`: it
/// stays unevaluated for a symbolic `x`, which may be 0 (where it is 0), and
/// a factor which vanishes there hides it (the bug: `-x**(-n - 2)*x**(n +
/// 1)*(n + 2)*exp(x)*lowergamma(n + 2, x)/(n + 2)! + exp(x)/x`, the sum of
/// `x**k/(k + 1)!` from -2 to `n`, was `exp(x)/x` at `n = -2`, where the sum
/// is 0) (`lower_gamma_pole`).
pub(crate) fn lower_gamma_pole(e: &Basic, point: &Point) -> PolyResult<bool> {
    for node in e.preorder() {
        if !node.is_function(Function::LowerGamma) {
            continue;
        }
        let present: BTreeSet<Basic> = symbols(&node.args()[0]);
        if !point.iter().any(|(s, _)| present.contains(s)) {
            continue;
        }
        let order: Basic = replaced(&node.args()[0], point)?;
        if crate::core::expr::is_integer_class(&order)
            && is(&order, Predicate::nonpositive) == Some(true)
            && is(&replaced(&node.args()[1], point)?, Predicate::zero) != Some(true)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the base of a negative power in `e`, or the argument of a
/// logarithm, vanishes identically at a point whose values are symbolic:
/// substituted it is not zero until expanded (the bug: the particular
/// solution `a*exp(2*x)/(a**2 + a*b - 4*a - 2*b + 4)` was taken for defined
/// at `a = 2 - b`) (`_vanishing_denominator`).
fn vanishing_denominator(node: &Basic, point: &Point) -> PolyResult<bool> {
    if not_looked_into(node) {
        return Ok(false);
    }
    let base: Option<&Basic> = if (node.is_pow() && is(&node.args()[1], Predicate::negative) == Some(true))
        || node.is_function(Function::Log)
    {
        Some(&node.args()[0])
    } else {
        None
    };
    if let Some(base) = base {
        let present: BTreeSet<Basic> = symbols(base);
        if point.iter().any(|(s, _)| present.contains(s)) {
            let substituted: Basic = crate::core::function::expand_default(&replaced(base, point)?)?;
            if substituted == Basic::zero() || cancels(&substituted)? {
                return Ok(true);
            }
        }
    }
    for argument in node.args() {
        if vanishing_denominator(argument, point)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `e`, a rational function of the parameters, is zero in lowest
/// terms (the bug: the base `a*k - a + 2*k - 1` at `a = (1 - 2*k)/(k - 1)`,
/// zero, was not found zero by `expand` alone) (`_cancels`).
fn cancels(e: &Basic) -> PolyResult<bool> {
    let syms: Vec<Basic> = sorted(&symbols(e));
    if crate::core::expr::polynomial_like(e, &syms, crate::core::expr::PolynomialKind::Rational) != Some(true) {
        return Ok(false);
    }
    match crate::polys::polytools::cancel(e, &[]) {
        Ok(c) => Ok(c == Basic::zero()),
        Err(err) if crate::solvers::kovacic::failure(&err) => Ok(false),
        Err(err) => Err(err),
    }
}

fn branches(value: &Basic) -> Vec<(Basic, Basic)> {
    if matches!(value.head(), Head::Piecewise) {
        return value
            .args()
            .iter()
            .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
            .collect();
    }
    vec![(value.clone(), crate::core::logic::true_())]
}

#[derive(PartialEq, Clone, Copy)]
enum Failing {
    /// the unevaluated fallback of the caller
    Fallback,
    /// an undefined branch whose condition the point leaves undecided
    Undecided,
    Undefined,
}

fn condition_at(condition: &Basic, point: &Point) -> PolyResult<Option<Basic>> {
    match replaced_boolean(condition, point) {
        Ok(a) => Ok(Some(a)),
        Err(PolyError::Type(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn taken_undefined(bs: &[(Basic, Basic)], point: &Point) -> PolyResult<Option<Failing>> {
    for (e, condition) in bs {
        let at: Basic = condition_at(condition, point)?.unwrap_or_else(|| condition.clone());
        if is_false(&at) {
            continue;
        }
        let mut failing: Option<Failing> = if unevaluated(e) {
            Some(Failing::Fallback)
        } else if undefined_at(e, point)? {
            Some(Failing::Undefined)
        } else {
            None
        };
        if failing == Some(Failing::Undefined) && !is_true(&at) && !inside_region(condition, &at, point)? {
            // a branch which may not be taken there: the point may lie on the boundary of its region
            // (1/(x**2 - 1) over (p, q) at p = 1)
            failing = Some(Failing::Undecided);
        }
        if failing.is_some() || is_true(&at) {
            return Ok(failing);
        }
    }
    Ok(None)
}

/// The distance of the neighbours of a point at which [`inside_region`]
/// evaluates a condition, `1/1000`.
const NEIGHBOUR_DISTANCE: i64 = 1000;

/// Whether a point of one parameter at a rational value lies inside the
/// region of `condition` in that parameter, for every value of the other
/// parameters: the condition there (`at`) no longer has the parameter, and
/// is the same at both neighbours of the point. The point is then no
/// boundary of the region, and a branch undefined there under a condition on
/// the other parameters is undefined at the point (the bug: the case a = 0
/// of the integral of sin(x)*x**(a - 1)*exp(-b*x) over (0, oo), whose value
/// for b > 0 and a > -1 has gamma(a), was left to the fallback as a point of
/// the boundary of b > 0, and was nan) (`_inside_region`).
fn inside_region(condition: &Basic, at: &Basic, point: &Point) -> PolyResult<bool> {
    let [(p, v)] = point.as_slice() else {
        return Ok(false);
    };
    let free = at.free_symbols();
    if !v.is_rational_class() || free.contains(p) || free.is_empty() {
        return Ok(false);
    }
    if free.iter().any(|s| is(s, Predicate::integer) == Some(true)) {
        // a condition on an integer parameter (m >= 0 of a sum to m + 1): its isolated values are joint
        // points of their own (the sum of (-1)**k*binomial(m, k)/binomial(a + k, k) from 2 to m + 1 at
        // a = -1 is 0 at m = 0 alone, which the case a = -1 with the unevaluated sum lost)
        return Ok(false);
    }
    for sign in [-1, 1] {
        let shift: Basic = Basic::from_rational(crate::numbers::rat(sign, NEIGHBOUR_DISTANCE));
        let neighbour: Point = vec![(p.clone(), crate::core::add::add(&[v.clone(), shift])?)];
        match condition_at(condition, &neighbour)? {
            Some(near) if near == *at => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

fn taken_branch(bs: &[(Basic, Basic)], point: &Point) -> PolyResult<Option<usize>> {
    for (index, (_, condition)) in bs.iter().enumerate() {
        let Some(at) = condition_at(condition, point)? else {
            return Ok(None);
        };
        if is_false(&at) {
            continue;
        }
        return Ok(if is_true(&at) { Some(index) } else { None });
    }
    Ok(None)
}

fn disjuncts(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::Or) {
        return condition.args().to_vec();
    }
    vec![condition.clone()]
}

/// Whether `condition` is a conjunction with two equations giving a symbol
/// different numbers (`Eq(b, -3/2) & Eq(b, 1)`) (`_contradictory`).
fn contradictory(condition: &Basic) -> PolyResult<bool> {
    use crate::core::assumptions::is_number;
    let parts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for part in &parts {
        if !matches!(part.head(), Head::Relational(RelOp::Eq)) {
            continue;
        }
        let (mut lhs, mut rhs) = (&part.args()[0], &part.args()[1]);
        if rhs.is_symbol() && is_number(lhs) {
            std::mem::swap(&mut lhs, &mut rhs);
        }
        if !(lhs.is_symbol() && is_number(rhs)) {
            continue;
        }
        match values.iter_mut().find(|(s, _)| s == lhs) {
            Some(entry) => {
                if is_false(&crate::core::relational::eq(&entry.1, rhs)?) {
                    return Ok(true);
                }
                entry.1 = rhs.clone();
            }
            None => values.push((lhs.clone(), rhs.clone())),
        }
    }
    Ok(false)
}

pub(crate) fn flattened(special: &Basic, point: &Point) -> PolyResult<Vec<(Basic, Basic, usize)>> {
    let mut cases: Vec<(Basic, Basic, usize)> = Vec::new();
    for (e, condition) in branches(special) {
        let mut never: bool = true;
        for c in disjuncts(&condition) {
            never = never && contradictory(&c)?;
        }
        if never {
            // (a branch which never holds: piecewise_fold of the cases of two components, Eq(b, -3/2) &
            // Eq(b, 1))
            continue;
        }
        let inners: Vec<Option<Point>> = disjuncts(&condition)
            .iter()
            .map(condition_point)
            .collect::<PolyResult<_>>()?;
        if inners.iter().all(|i| i.is_some()) {
            for inner in inners.into_iter().flatten() {
                let mut composed: Vec<(Basic, Basic)> = Vec::new();
                for (p, v) in point {
                    composed.push((p.clone(), replaced(v, &inner)?));
                }
                for (p, v) in inner {
                    match composed.iter_mut().find(|(k, _)| *k == p) {
                        Some(entry) => entry.1 = v,
                        None => composed.push((p, v)),
                    }
                }
                let composed: Point = point_of(composed);
                let n: usize = composed.len();
                cases.push((e.clone(), point_condition(&composed)?, n));
            }
        } else {
            let condition: Basic = crate::core::logic::and_(&[point_condition(point)?, condition]);
            cases.push((e, condition, point.len()));
        }
    }
    // the cases are sorted by their number of equations, and the order of
    // the branches of the value at the point must survive it: a branch
    // counts at least as many as those after it
    for i in (0..cases.len().saturating_sub(1)).rev() {
        cases[i].2 = cases[i].2.max(cases[i + 1].2);
    }
    Ok(cases)
}

/// The points of the parameters named by the `Eq` cases of a result
/// (`equality_points`).
pub fn equality_points(value: &Basic, parameters: &[Basic]) -> PolyResult<Vec<Point>> {
    let mut points: Vec<Point> = Vec::new();
    for (_, condition) in branches(value) {
        for d in disjuncts(&condition) {
            if let Some(point) = condition_point(&d)? {
                if !point.is_empty() && point.iter().all(|(p, _)| parameters.contains(p)) && !points.contains(&point) {
                    points.push(point);
                }
            }
        }
    }
    Ok(points)
}

/// The point of a condition `And(Eq(p, v), ...)` solved for the
/// parameters (`condition_point`); `None` for any other condition.
pub fn condition_point(condition: &Basic) -> PolyResult<Option<Point>> {
    if is_true(condition) {
        return Ok(Some(Vec::new()));
    }
    let parts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let mut point: Vec<(Basic, Basic)> = Vec::new();
    for part in parts {
        if !matches!(part.head(), Head::Relational(RelOp::Eq)) {
            return Ok(None);
        }
        let (lhs, rhs) = (&part.args()[0], &part.args()[1]);
        // (by the free symbols: CRootOf(s**3 - 4*s + 1, 0) has s, bound)
        let entry: (Basic, Basic) = if lhs.is_symbol() && !rhs.free_symbols().contains(lhs) {
            (lhs.clone(), rhs.clone())
        } else if rhs.is_symbol() && !lhs.free_symbols().contains(rhs) {
            (rhs.clone(), lhs.clone())
        } else {
            return Ok(None);
        };
        match point.iter_mut().find(|(k, _)| *k == entry.0) {
            // two values for one symbol (the bug: Eq(b, -3/2) & Eq(b, 1), which piecewise_fold makes of two
            // Piecewise in b, was the point b = 1): no point, or one this does not solve for
            Some(e) if e.1 != entry.1 => return Ok(None),
            Some(_) => {}
            None => point.push(entry),
        }
    }
    let mut point: Point = point_of(point);
    for _ in 0..point.len() {
        let solved: Point = point.clone();
        let mut next: Vec<(Basic, Basic)> = Vec::new();
        for (p, v) in &solved {
            next.push((p.clone(), replaced(v, &solved)?));
        }
        point = point_of(next);
    }
    let keys: BTreeSet<Basic> = point.iter().map(|(k, _)| k.clone()).collect();
    if point.iter().any(|(_, v)| symbols(v).iter().any(|s| keys.contains(s))) {
        return Ok(None);
    }
    Ok(Some(point))
}

/// Whether the integrand is defined for generic values of the
/// parameters: no `nan`, `zoo`, power of zero or delta without the
/// variables (`defined_problem`).
pub fn defined_problem(integrand: &Basic, variables: &[Basic]) -> bool {
    if nan_or_zoo(integrand) {
        return false;
    }
    for node in integrand.preorder() {
        if node.is_pow() && is(&node.args()[0], Predicate::zero) == Some(true) {
            return false;
        }
        if matches!(node.head(), Head::Function(Function::DiracDelta))
            && !symbols(&node.args()[0]).iter().any(|s| variables.contains(s))
        {
            return false;
        }
    }
    true
}

/// Whether the numbers `v` and `w` are equal, one written as a `CRootOf` and
/// the other as cosines or radicals (`CRootOf(a**3 - 3*a + 1, 1)` and
/// `2*cos(4*pi/9)`): the same minimal polynomial and the same numerical
/// value (`_same_point_value`).
fn same_point_value(v: &Basic, w: &Basic) -> PolyResult<bool> {
    if v == w {
        return Ok(true);
    }
    if !v.free_symbols().is_empty() || !w.free_symbols().is_empty() || !(algebraic_value(v) || algebraic_value(w)) {
        return Ok(false);
    }
    let (Some(mv), Some(mw)) = (minimal_coefficients(v)?, minimal_coefficients(w)?) else {
        return Ok(false);
    };
    if mv != mw {
        return Ok(false);
    }
    Ok(match (to_float(v), to_float(w)) {
        (Some(a), Some(b)) => (a - b).abs() < 1e-9,
        _ => false,
    })
}

/// The points of one parameter of the cases (`Eq(a, v)`, or a disjunction of
/// such) (`_covered_values`).
fn covered_values(cases: &[(Basic, Basic, usize)]) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut covered: Vec<(Basic, Basic)> = Vec::new();
    for (_, condition, _) in cases {
        for c in disjuncts(condition) {
            if let Some([(symbol, v)]) = condition_point(&c)?.as_deref() {
                if v.free_symbols().is_empty() {
                    covered.push((symbol.clone(), v.clone()));
                }
            }
        }
    }
    Ok(covered)
}

/// Whether `condition`, a formula of comparisons of the real `symbol` with
/// numbers, holds wherever `symbol` is none of the `values` (the condition
/// `a` is no root of `a**3 - 3*a + 1` written with inequalities with its
/// CRootOf): it is sampled between and beyond all the numbers it compares
/// with (`_off_the_points`).
fn off_the_points(condition: &Basic, symbol: &Basic, values: &[Basic]) -> PolyResult<bool> {
    if is(symbol, Predicate::extended_real) != Some(true) {
        return Ok(false);
    }
    let mut numbers: Vec<Basic> = values.to_vec();
    for atom in condition.preorder() {
        if !matches!(atom.head(), Head::Relational(_)) {
            continue;
        }
        let (lhs, rhs) = (&atom.args()[0], &atom.args()[1]);
        if !(crate::core::expr::is_expr(lhs) && crate::core::expr::is_expr(rhs)) {
            return Ok(false);
        }
        if lhs == symbol && rhs.free_symbols().is_empty() {
            numbers.push(rhs.clone());
        } else if rhs == symbol && lhs.free_symbols().is_empty() {
            numbers.push(lhs.clone());
        } else {
            return Ok(false);
        }
    }
    let free = condition.free_symbols();
    if free.len() != 1 || !free.contains(symbol) {
        return Ok(false);
    }
    let mut floats: Vec<f64> = Vec::new();
    for v in &numbers {
        match to_float(v).filter(|f| f.is_finite()) {
            Some(f) => floats.push(f),
            None => return Ok(false),
        }
    }
    floats.sort_by(f64::total_cmp);
    let (Some(first), Some(last)) = (floats.first(), floats.last()) else {
        return Ok(false);
    };
    let mut samples: Vec<f64> = vec![first - 1.0, last + 1.0];
    for pair in floats.windows(2) {
        if pair[1] - pair[0] > 1e-12 {
            samples.push((pair[0] + pair[1]) / 2.0);
        }
    }
    let mut points: Vec<Basic> = Vec::new();
    for f in samples {
        let Ok(exact) = crate::numbers::Rat::try_from(f) else {
            return Ok(false);
        };
        points.push(Basic::from_rational(exact));
    }
    for v in &numbers {
        let mut known: bool = false;
        for w in values {
            known = known || same_point_value(v, w)?;
        }
        if !known {
            points.push(v.clone());
        }
    }
    for point in points {
        if !is_true(&replaced_boolean(condition, &vec![(symbol.clone(), point)])?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The branches of the value after the cases, without those which the cases
/// already take: a branch at points of the cases in another form (`Eq(a,
/// CRootOf(a**3 - 3*a + 1, 0))` after `Eq(a, -2*cos(pi/9))`) is dropped, and
/// a branch whose condition only excludes the points of the cases holds
/// wherever it is reached, so that its condition is `True` and the branches
/// after it are dropped (the bug: the integral of `exp((a**3 - 3*a + 1)*x)`
/// over `(0, 1)` had a generic branch under four disjunctions of
/// inequalities with the roots, then three unreachable unevaluated integrals
/// at them) (`_pruned_branches`).
fn pruned_branches(bs: Vec<(Basic, Basic)>, cases: &[(Basic, Basic, usize)]) -> PolyResult<Vec<(Basic, Basic)>> {
    let covered: Vec<(Basic, Basic)> = covered_values(cases)?;
    if covered.is_empty() {
        return Ok(bs);
    }
    let mut kept: Vec<(Basic, Basic)> = Vec::new();
    for (e, condition) in bs {
        if !is_true(&condition) {
            let mut taken: bool = true;
            for c in disjuncts(&condition) {
                let mut inside: bool = false;
                if let Some([(symbol, value)]) = condition_point(&c)?.as_deref() {
                    for (s, v) in &covered {
                        inside = inside || (s == symbol && same_point_value(value, v)?);
                    }
                }
                taken = taken && inside;
            }
            if taken {
                continue;
            }
            let free: Vec<Basic> = condition.free_symbols().into_iter().collect();
            if let [symbol] = free.as_slice() {
                let values: Vec<Basic> = covered
                    .iter()
                    .filter(|(s, _)| s == symbol)
                    .map(|(_, v)| v.clone())
                    .collect();
                if !values.is_empty() && off_the_points(&condition, symbol, &values)? {
                    kept.push((e, crate::core::logic::true_()));
                    return Ok(kept);
                }
            }
        }
        kept.push((e, condition));
    }
    Ok(kept)
}

/// Whether `point` gives rational values to all the parameters of `e`
/// (`_fixes_all`).
fn fixes_all(e: &Basic, point: &Point, parameters: &[Basic]) -> bool {
    point.iter().all(|(_, v)| v.is_rational_class())
        && symbols(e)
            .iter()
            .all(|s| !parameters.contains(s) || point.iter().any(|(p, _)| p == s))
}

/// `value` with the cases of the special points of the parameters where
/// it is undefined (or `degenerate` says it degenerates), each computed by
/// `compute` under the assumptions there (`with_special_values`).
///
/// With `condition_points` the isolated values at which the *condition* of
/// a branch is undefined or excludes a point (a zero of the base of a
/// negative power in it, `a**(-2) > 0` at `a = 0`; the point of
/// `Ne(a, 0)`; the end of a strict inequality, `c = 0` of `c > 0`, between
/// two open cases, when every evaluated branch leaves it out and it is no
/// other candidate in another form) are candidates as well: the value is left
/// to the fallback there, and the problem at the point decides.
///
/// The points not reached in time, those whose problem takes longer and those
/// which `compute` cannot solve are left out; with `complete` the result is
/// `None` instead (Python raises `CasesIncomplete`) when the budget runs out
/// before the candidates are all found and every point where the branch taken
/// is (or may be) undefined is decided, so that the caller does not return a
/// value which is wrong at a point not reached (known bugs, batch 31: the
/// solution of a recurrence was `0*zoo` at `a = -1`, the budget spent on the
/// points before it).
///
/// At most `max_points` points get cases.
///
/// With `algebraic_points` the real roots of irreducible polynomials of
/// degree three and more which are no small radicals are candidates too, as
/// `CRootOf` or cosines ([`replaced`], which the `compute` and `defined` of
/// the caller must substitute them with: a plain substitution leaves the
/// polynomials which vanish there unsimplified).
pub fn with_complete_special_values(
    value: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
    compute: Compute,
    defined: Option<&dyn Fn(&Point) -> bool>,
    sympy_style: bool,
    budget: Option<f64>,
    keep_unevaluated: bool,
    degenerate: Option<&dyn Fn(&Basic) -> PolyResult<Vec<Basic>>>,
    condition_points: bool,
    settled: &[Basic],
    max_points: usize,
    algebraic_points: bool,
    complete: bool,
) -> PolyResult<Option<Basic>> {
    if parameters.is_empty() {
        return Ok(Some(value.clone()));
    }
    let mut limit: Option<f64> = budget;
    if limit.is_none() {
        limit = crate::settings::settings().timeout.map(|t| BUDGET_SHARE * t);
    }
    if let Some(enclosing) = crate::timeout::remaining_time() {
        let share: f64 = REMAINING_SHARE * enclosing;
        limit = Some(limit.map_or(share, |l| l.min(share)));
    }
    let deadline: Deadline = Deadline::new(limit);
    let bs: Vec<(Basic, Basic)> = branches(value);
    let mut points: Vec<Point> = Vec::new();
    let mut degenerate_at: Vec<(Point, usize)> = Vec::new();
    for (index, (e, holds)) in bs.iter().enumerate() {
        if unevaluated(e) || settled.contains(holds) {
            continue;
        }
        // the bounded window of a parameter in which the branch holds: the
        // zeros of a periodic factor inside it are candidates (the bug:
        // pi*a/sin(pi*a), the integral of x**a/(1 + x)**2 over (0, oo) for
        // -1 < a < 1, was nan at a = 0, where the integral is 1)
        let mut conditions: Vec<Basic> = vec![holds.clone()];
        conditions.extend_from_slice(assumptions);
        let windows: Windows = windows_of(&conditions, parameters)?;
        for point in special_points_within(e, parameters, assumptions, &deadline, &windows)? {
            if !points.contains(&point) {
                points.push(point);
            }
        }
        if condition_points {
            let set_of_parameters: BTreeSet<Basic> = parameters.iter().cloned().collect();
            for point in points_of(
                &condition_parts(holds, &set_of_parameters)?,
                parameters,
                assumptions,
                &deadline,
                &Vec::new(),
            )? {
                if !points.contains(&point) {
                    points.push(point);
                }
            }
            for point in points_of(
                &boundary_parts(holds, &set_of_parameters)?,
                parameters,
                assumptions,
                &deadline,
                &Vec::new(),
            )? {
                // (only a point which every case leaves out, and not again in another form: the end q = 0 of q > 0
                // in the cases of Abs(x) over (p, q), which p <= 0 and p >= 0 cover, was a case of its own, and
                // a = CRootOf(a**3 - 3*a + 1, 1) repeated a = 2*cos(2*pi/9))
                if !points.contains(&point)
                    && between_cases(&bs, &point)?
                    && !points.iter().any(|other| same_point(&point, other))
                {
                    points.push(point);
                }
            }
        }
        // the zeros of the coefficients on which the roots by the formulas of Cardano and Ferrari in the branch
        // may be 0/0 (the bug: the general solution of y(4) + 2*a*y(1) - 3*y = 0 by the Ferrari roots of its
        // characteristic polynomial was nan at a = 0, with no case); kept as degenerate points (the problem
        // is solved there) unless the nan of the branch shows at the point: a rational point of a cubic which
        // fixes all the parameters
        for (g, kind) in crate::polys::polyroots::formula_degeneracies_in(e)? {
            for point in points_of(&[g], parameters, assumptions, &deadline, &Vec::new())? {
                if kind == crate::polys::polyroots::FormulaKind::Quartic || !fixes_all(e, &point, parameters) {
                    degenerate_at.push((point.clone(), index));
                }
                if !points.contains(&point) {
                    points.push(point);
                }
            }
        }
        let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
        let Some(callback) = degenerate else { continue };
        if seconds.is_some_and(|s| s <= 0.0) {
            continue;
        }
        let parts: Vec<Basic> = crate::timeout::attempt_within(seconds, || callback(e))?.unwrap_or_default();
        for point in points_of(&parts, parameters, assumptions, &deadline, &Vec::new())? {
            degenerate_at.push((point.clone(), index));
            if !points.contains(&point) {
                points.push(point);
            }
        }
    }
    if complete && deadline.up() {
        // the candidates of the special values were not all found in time
        return Ok(None);
    }
    if !algebraic_points {
        points.retain(|point| !point.iter().any(|(_, v)| algebraic_value(v)));
    }
    // the points where the branch taken is undefined first, those left to the fallback after them (the bug:
    // x**(a - 1)*(exp(-x) - 1/(1 + x)) over (0, oo) had no case a = 0, where the formula of -2 < a < 1 is
    // 0*zoo: its budget went to a = -2, on the boundary of the strip, whose integral diverges); the cases
    // keep the order of the points, whatever the order they are tried in
    let mut candidates: Vec<(&Point, Vec<Basic>, Failing, (i64, f64), usize)> = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if deadline.up() {
            if complete {
                // the special values were not all decided in time
                return Ok(None);
            }
            break;
        }
        let at: Option<Vec<Basic>> = point_assumptions_within(point, assumptions, &deadline)?;
        let mut failing: Option<Failing> = if at.is_none() {
            None
        } else {
            taken_undefined(&bs, point)?
        };
        if failing.is_none() && at.is_some() {
            let taken: Option<usize> = taken_branch(&bs, point)?;
            if let Some(t) = taken {
                if degenerate_at.contains(&(point.clone(), t)) {
                    failing = Some(Failing::Undefined);
                }
            }
        }
        let (Some(failing), Some(at)) = (failing, at) else {
            continue;
        };
        candidates.push((point, at, failing, point_size(point)?, index));
    }
    candidates.sort_by(|a, b| {
        (a.2 != Failing::Undefined)
            .cmp(&(b.2 != Failing::Undefined))
            .then(a.3 .0.cmp(&b.3 .0))
            .then(a.3 .1.total_cmp(&b.3 .1))
    });
    let mut placed: Vec<((Basic, Basic, usize), usize)> = Vec::new();
    let mut listed: usize = 0;
    // whether a point from the place on is not left to the fallback
    let undecided_from: Vec<bool> = (0..candidates.len())
        .map(|place| candidates[place..].iter().any(|item| item.2 != Failing::Fallback))
        .collect();
    for (place, (point, at, failing, _, index)) in candidates.into_iter().enumerate() {
        if listed >= max_points || deadline.up() {
            if complete && deadline.up() && undecided_from[place] {
                return Ok(None);
            }
            break;
        }
        if let Some(d) = defined {
            if !d(point) {
                continue;
            }
        }
        let remaining: Option<f64> = deadline.left(None);
        if remaining.is_some_and(|r| r <= 0.0) {
            if complete && undecided_from[place] {
                return Ok(None);
            }
            break;
        }
        let special: Option<Basic> = crate::timeout::attempt_within(remaining, || compute(point, &at))?.flatten();
        if special.is_none() && complete && failing != Failing::Fallback && deadline.up() {
            // (the problem at the point not solved in time, not proved to have no value)
            return Ok(None);
        }
        let Some(mut special) = special else { continue };
        if nan_or_zoo(&special) {
            continue;
        }
        if failing == Failing::Undecided && matches!(special.head(), Head::Piecewise) && unevaluated(&special) {
            // the cases with a value of an undefined branch whose region the point may meet (the bug:
            // 1/((x - a)*(x - b)) over (0, 1) was nan at a = b = 2, with no case Eq(a, b))
            let valued: Vec<(Basic, Basic)> = branches(&special)
                .into_iter()
                .filter(|(e, _)| !unevaluated(e) && !infinite(e))
                .collect();
            if !valued.is_empty() {
                special = crate::functions::elementary::piecewise::piecewise(&valued)?;
            }
        }
        if failing != Failing::Undefined && (unevaluated(&special) || infinite(&special)) {
            continue;
        }
        if !keep_unevaluated && unevaluated(&special) {
            continue;
        }
        listed += 1;
        for case in flattened(&special, point)? {
            if placed.iter().all(|(other, _)| case.1 != other.1) {
                placed.push((case, index));
            }
        }
    }
    if placed.is_empty() {
        return Ok(Some(value.clone()));
    }
    // a stable sort, the larger points first
    placed.sort_by_key(|(case, place)| (std::cmp::Reverse(case.2), *place));
    let cases: Vec<(Basic, Basic, usize)> = placed.into_iter().map(|(case, _)| case).collect();
    let single: Option<Point> = if sympy_style && cases.len() == 1 && !matches!(value.head(), Head::Piecewise) {
        condition_point(&cases[0].1)?.filter(|p| !p.is_empty())
    } else {
        None
    };
    if let Some(single) = single {
        let mut items: Vec<&(Basic, Basic)> = single.iter().collect();
        items.sort_by_key(|(k, _)| name(k));
        let parts: Vec<Basic> = items
            .iter()
            .map(|(p, v)| crate::core::relational::ne(p, v))
            .collect::<PolyResult<_>>()?;
        let generic: Basic = crate::core::logic::or_(&parts);
        return crate::functions::elementary::piecewise::piecewise(&[
            (value.clone(), generic),
            (cases[0].0.clone(), crate::core::logic::true_()),
        ])
        .map(Some);
    }
    // consecutive cases with one value are joined here, as a disjunction of points: piecewise would join
    // them in conjunctive form (SymPy's distribute_and_over_or), Eq(b, -1) & (Eq(b, -1) | Eq(k, -1/2)) &
    // ... for the two points b = -1, k = -1/2 and b = -1, k = 1/2
    let kept: Vec<(Basic, Basic)> = pruned_branches(bs, &cases)?;
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (e, condition, _) in cases {
        match pairs.last_mut() {
            Some(last) if last.0 == e => last.1 = crate::core::logic::or_(&[last.1.clone(), condition]),
            _ => pairs.push((e, condition)),
        }
    }
    pairs.extend(kept);
    crate::functions::elementary::piecewise::piecewise(&pairs).map(Some)
}

/// [`with_complete_special_values`] of the points found and decided in time
/// (`complete=False`).
pub fn with_special_values_and_algebraic_points(
    value: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
    compute: Compute,
    defined: Option<&dyn Fn(&Point) -> bool>,
    sympy_style: bool,
    budget: Option<f64>,
    keep_unevaluated: bool,
    degenerate: Option<&dyn Fn(&Basic) -> PolyResult<Vec<Basic>>>,
    condition_points: bool,
    settled: &[Basic],
    max_points: usize,
    algebraic_points: bool,
) -> R {
    let found: Option<Basic> = with_complete_special_values(
        value,
        parameters,
        assumptions,
        compute,
        defined,
        sympy_style,
        budget,
        keep_unevaluated,
        degenerate,
        condition_points,
        settled,
        max_points,
        algebraic_points,
        false,
    )?;
    // (never incomplete without `complete`)
    Ok(found.unwrap_or_else(|| value.clone()))
}

/// [`with_special_values_and_algebraic_points`] without the algebraic points.
pub fn with_special_values_up_to(
    value: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
    compute: Compute,
    defined: Option<&dyn Fn(&Point) -> bool>,
    sympy_style: bool,
    budget: Option<f64>,
    keep_unevaluated: bool,
    degenerate: Option<&dyn Fn(&Basic) -> PolyResult<Vec<Basic>>>,
    condition_points: bool,
    settled: &[Basic],
    max_points: usize,
) -> R {
    with_special_values_and_algebraic_points(
        value,
        parameters,
        assumptions,
        compute,
        defined,
        sympy_style,
        budget,
        keep_unevaluated,
        degenerate,
        condition_points,
        settled,
        max_points,
        false,
    )
}

/// [`with_special_values_up_to`] with the default number of points
/// (`_MAX_POINTS`).
pub fn with_special_values(
    value: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
    compute: Compute,
    defined: Option<&dyn Fn(&Point) -> bool>,
    sympy_style: bool,
    budget: Option<f64>,
    keep_unevaluated: bool,
    degenerate: Option<&dyn Fn(&Basic) -> PolyResult<Vec<Basic>>>,
    condition_points: bool,
    settled: &[Basic],
) -> R {
    with_special_values_up_to(
        value,
        parameters,
        assumptions,
        compute,
        defined,
        sympy_style,
        budget,
        keep_unevaluated,
        degenerate,
        condition_points,
        settled,
        MAX_POINTS,
    )
}

/// A problem at a value of a function of the parameters: its expressions
/// there, and the assumptions (`KernelCompute`).
pub type KernelCompute<'a> = &'a dyn Fn(&[Basic], &[Basic]) -> PolyResult<Option<Basic>>;

/// `value`, that of the `problem` (the integrand and the bounds), with a
/// case for each value of a *function* of the `parameters` at which it is
/// undefined, when the values of the parameters themselves are no finite
/// list: `sin(a) = 0` for `exp(x*sin(a))/sin(a)`, `log(a) = -a - 1` for
/// `exp(x*(a + log(a) + 1))/(a + log(a) + 1)`. The function is a parameter
/// of its own in the value and in the problem, whose special values are
/// those of [`with_special_values`]; the problem is solved again there by
/// `compute(expressions, assumptions)` (the bug: the integral of
/// `exp(x)*exp(x*sin(a))` had no case for `sin(a) = -1`, `a = 7*pi/2`, where
/// its value is `zoo`; sympy/sympy#31287) (`with_kernel_values`).
pub fn with_kernel_values(
    value: &Basic,
    problem: &[Basic],
    parameters: &[Basic],
    assumptions: &[Basic],
    compute: KernelCompute,
    defined: &dyn Fn(&[Basic]) -> bool,
    sympy_style: bool,
    budget: Option<f64>,
    keep_unevaluated: bool,
) -> R {
    let mut value: Basic = value.clone();
    let mut limit: Option<f64> = budget;
    if limit.is_none() {
        limit = crate::settings::settings().timeout.map(|t| BUDGET_SHARE * t);
    }
    if let Some(enclosing) = crate::timeout::remaining_time() {
        let share: f64 = REMAINING_SHARE * enclosing;
        limit = Some(limit.map_or(share, |l| l.min(share)));
    }
    let deadline: Deadline = Deadline::new(limit);
    for kernel in kernels_without_points(&value, parameters, &deadline)? {
        if deadline.up() {
            break;
        }
        let w: Basic = kernel_dummy(&kernel);
        let forth: HashMap<Basic, Basic> = HashMap::from([(kernel.clone(), w.clone())]);
        let inside: Vec<Basic> = problem
            .iter()
            .map(|e| crate::core::function::xreplace_evaluated(e, &forth))
            .collect::<PolyResult<_>>()?;
        if !inside.iter().any(|e| e.has(&w)) {
            continue;
        }
        let generic: Basic = crate::core::function::xreplace_evaluated(&value, &forth)?;
        let problem_at =
            |point: &Point| -> PolyResult<Vec<Basic>> { inside.iter().map(|e| replaced(e, point)).collect() };
        let at_point = |point: &Point, at: &[Basic]| -> PolyResult<Option<Basic>> { compute(&problem_at(point)?, at) };
        // an error of the test (Python's raises through with_special_values)
        // is kept and raised after it
        let failure: RefCell<Option<PolyError>> = RefCell::new(None);
        let known = |point: &Point| -> bool {
            if failure.borrow().is_some() || !symbols_of_point(point).contains(&w) {
                return false;
            }
            let check = || -> PolyResult<bool> { Ok(attainable(&kernel, &w, point)? && defined(&problem_at(point)?)) };
            check().unwrap_or_else(|e| {
                *failure.borrow_mut() = Some(e);
                false
            })
        };
        let present: BTreeSet<Basic> = generic.free_symbols();
        let mut others: Vec<Basic> = vec![w.clone()];
        others.extend(parameters.iter().filter(|p| present.contains(p)).cloned());
        let found: R = with_special_values(
            &generic,
            &others,
            assumptions,
            &at_point,
            Some(&known),
            sympy_style,
            deadline.left(None),
            keep_unevaluated,
            None,
            false,
            &[],
        );
        if let Some(e) = failure.into_inner() {
            return Err(e);
        }
        let found: Basic = found?;
        if found != generic {
            let back: HashMap<Basic, Basic> = HashMap::from([(w.clone(), kernel.clone())]);
            value = crate::core::function::xreplace_evaluated(&found, &back)?;
        }
    }
    Ok(value)
}

/// The parameter which stands for a function of the parameters: real when
/// the function is.
pub(crate) fn kernel_dummy(kernel: &Basic) -> Basic {
    let facts: &[(Predicate, bool)] = if is(kernel, Predicate::extended_real) == Some(true) {
        &[(Predicate::real, true)]
    } else {
        &[]
    };
    crate::core::symbol::Dummy::new("w", facts).0
}

/// Whether the function `kernel` may take its value at the point: not
/// `exp(a) = 0`, nor `sin(a) = 2` for a real `a` (`_attainable`).
fn attainable(kernel: &Basic, w: &Basic, point: &Point) -> PolyResult<bool> {
    let [(symbol, v)] = point.as_slice() else {
        return Ok(true);
    };
    if symbol != w || !v.free_symbols().is_empty() {
        return Ok(true);
    }
    if is_false(&crate::core::relational::eq(kernel, v)?) {
        return Ok(false);
    }
    let parameters: Vec<Basic> = sorted(&symbols(kernel));
    let [parameter] = parameters.as_slice() else {
        return Ok(true);
    };
    let solutions: Option<Basic> = crate::timeout::attempt_within(Some(CANDIDATE_SECONDS), || {
        real_solutions(&crate::core::add::sub(kernel, v)?, parameter)
    })?;
    Ok(!solutions.is_some_and(|s| matches!(s.head(), Head::EmptySet)))
}

/// The functions with symbols among the subexpressions of `e` (the
/// `DefinedFunction` atoms of the Python).
pub(crate) fn functions_with_symbols(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(_)) && !n.free_symbols().is_empty()
    }))
}

/// The functions which are in no other one of the list: `sin(sin(a))` and
/// not `sin(a)`.
pub(crate) fn outermost(functions: &[Basic]) -> Vec<Basic> {
    functions
        .iter()
        .filter(|g| !functions.iter().any(|h| *g != h && h.has(g)))
        .cloned()
        .collect()
}

/// The functions of the parameters alone (`sin(a)`, `log(a)`) in the parts
/// of the branches of `value` whose zeros may leave it undefined, for the
/// parts whose zeros are no list of points (`_kernels_without_points`).
fn kernels_without_points(value: &Basic, parameters: &[Basic], deadline: &Deadline) -> PolyResult<Vec<Basic>> {
    let wanted: BTreeSet<Basic> = parameters.iter().cloned().collect();
    let mut kernels: Vec<Basic> = Vec::new();
    for (branch, _) in branches(value) {
        if unevaluated(&branch) {
            continue;
        }
        for part in undefined_parts(&branch, &wanted)? {
            if deadline.up() {
                return Ok(kernels);
            }
            if !symbols(&part).is_subset(&wanted) {
                continue;
            }
            let functions: Vec<Basic> = functions_with_symbols(&part)
                .into_iter()
                .filter(|n| !matches!(n.head(), Head::Function(Function::Abs | Function::Max | Function::Min)))
                .collect();
            let mut outer: Vec<Basic> = outermost(&functions);
            if outer.is_empty() {
                continue;
            }
            // (a point where the part is not found zero gave no case: a = LambertW(exp(-1)) for a + log(a) + 1)
            let points: Vec<Point> = zeros(&part, &wanted, deadline, &Vec::new())?;
            let mut all_zero: bool = !points.is_empty();
            for point in &points {
                if crate::core::function::expand_default(&replaced(&part, point)?)? != Basic::zero() {
                    all_zero = false;
                    break;
                }
            }
            if all_zero {
                continue;
            }
            outer.sort_by_cached_key(|g| g.to_string());
            for g in outer {
                if !kernels.contains(&g) {
                    kernels.push(g);
                }
            }
        }
    }
    Ok(kernels)
}

/// The isolated values of the `parameters` at which the terms of an
/// unevaluated sum or product in `value` are undefined, whatever the index:
/// [`special_points`] does not look into them, and a factor which vanishes
/// at the point hides the undefined terms (`points_of_inner_sums`).
pub fn points_of_inner_sums(value: &Basic, parameters: &[Basic], seconds: Option<f64>) -> PolyResult<Vec<Point>> {
    let mut points: Vec<Point> = Vec::new();
    for (point, bound) in inner_points(value, parameters, &Deadline::new(seconds))? {
        if !points.contains(&point) && symbols_of_point(&point).is_disjoint(&bound) {
            points.push(point);
        }
    }
    Ok(points)
}

/// Whether the terms of an unevaluated sum or product in `value` are
/// undefined at values of the `parameters` which depend on the index: no
/// finite number of cases describes them (`Sum(1/(j*z - 1), (j, 1, n))` at
/// `z = 1/j`) (`poles_moving_with_the_index`).
pub fn poles_moving_with_the_index(value: &Basic, parameters: &[Basic], seconds: Option<f64>) -> PolyResult<bool> {
    let found: Vec<InnerPoint> = inner_points(value, parameters, &Deadline::new(seconds))?;
    Ok(found.iter().any(|(point, bound)| {
        let named: BTreeSet<Basic> = symbols_of_point(point);
        !named.is_disjoint(bound) && !named.is_subset(bound)
    }))
}

/// The symbols of the equations of a point (`_symbols_of_point`).
fn symbols_of_point(point: &Point) -> BTreeSet<Basic> {
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    for (p, v) in point {
        found.insert(p.clone());
        found.extend(symbols(v));
    }
    found
}

/// A point at which the terms of an unevaluated sum are undefined, with the
/// indices of the sum.
type InnerPoint = (Point, BTreeSet<Basic>);

/// The points at which the terms of an unevaluated sum or product in `value`
/// are undefined, with the indices of that sum, which count as parameters
/// here (`{z: 1/j}` for `1/(j*z - 1)`) (`_inner_points`).
fn inner_points(value: &Basic, parameters: &[Basic], deadline: &Deadline) -> PolyResult<Vec<InnerPoint>> {
    let mut inner_sums: Vec<Basic> = value.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Sum | Head::Product)));
    inner_sums.sort_by_cached_key(|s| s.to_string());
    let mut found: Vec<InnerPoint> = Vec::new();
    for inner in inner_sums {
        let function: &Basic = &inner.args()[0];
        let bound: BTreeSet<Basic> = crate::concrete::expr_with_limits::bound_symbols(&inner)
            .into_iter()
            .collect();
        let mut wanted: Vec<Basic> = parameters.iter().filter(|p| !bound.contains(p)).cloned().collect();
        wanted.extend(sorted(&bound));
        let wanted_set: BTreeSet<Basic> = wanted.iter().cloned().collect();
        for point in points_of(
            &undefined_parts(function, &wanted_set)?,
            &wanted,
            &[],
            deadline,
            &Vec::new(),
        )? {
            if undefined_at(function, &point)? {
                found.push((point, bound.clone()));
            }
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Since the solvers round the zeros of `sin(pi*a)` are the set of the
    /// integers itself, not a union of two images of them: the window then had no
    /// candidates, and the value `pi*(2**a - 1)/sin(pi*a)` of the integral of
    /// `x**a/((x + 1)*(x + 2))` over `(0, oo)` was `nan` at `a = 0`.
    #[test]
    fn zeros_written_as_the_integers_inside_a_window() {
        let integers: Basic = Basic::atom(Head::Integers);
        let expected: Vec<Basic> = (-1..=1).map(Basic::int).collect();
        assert_eq!(solutions_inside(&integers, (-1.0, 1.0)), Ok(Some(expected)));
        assert_eq!(solutions_inside(&integers, (0.5, 0.75)), Ok(Some(Vec::new())));
    }

    #[test]
    fn the_end_of_two_open_cases_is_a_candidate() {
        use crate::core::relational::{gt, lt};
        let t: Basic = crate::core::symbol::Symbol::new("t", &[(Predicate::real, true)]).0;
        let (below, above) = (
            lt(&t, &Basic::zero()).expect("t < 0"),
            gt(&t, &Basic::zero()).expect("t > 0"),
        );
        let parameters: BTreeSet<Basic> = std::iter::once(t.clone()).collect();
        assert_eq!(boundary_parts(&above, &parameters), Ok(vec![t.clone()]));
        let bs: Vec<(Basic, Basic)> = vec![(Basic::int(1), below), (Basic::int(2), above)];
        assert_eq!(between_cases(&bs, &vec![(t.clone(), Basic::zero())]), Ok(true));
        assert_eq!(between_cases(&bs, &vec![(t.clone(), Basic::one())]), Ok(false));
        let root: Basic = crate::core::power::pow(&Basic::int(2), &Basic::half()).expect("sqrt(2)");
        assert!(same_point(&vec![(t.clone(), root.clone())], &vec![(t.clone(), root)]));
        assert!(!same_point(&vec![(t.clone(), Basic::one())], &vec![(t, Basic::zero())]));
    }

    #[test]
    fn no_time_for_the_cases_is_incomplete() {
        let a: Basic = crate::core::symbol::Symbol::new("a", &[]).0;
        let value: Basic = crate::core::mul::div(&Basic::one(), &a).expect("1/a");
        let compute = |_: &Point, _: &[Basic]| Ok(Some(Basic::int(5)));
        let found = |budget: Option<f64>, complete: bool| {
            with_complete_special_values(
                &value,
                std::slice::from_ref(&a),
                &[],
                &compute,
                None,
                false,
                budget,
                true,
                None,
                false,
                &[],
                4,
                false,
                complete,
            )
        };
        assert_eq!(found(Some(0.0), true), Ok(None));
        assert_eq!(found(Some(0.0), false), Ok(Some(value.clone())));
        assert!(matches!(found(None, true), Ok(Some(e)) if matches!(e.head(), Head::Piecewise)));
    }
}
