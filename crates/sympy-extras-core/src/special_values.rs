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

type R = PolyResult<Basic>;

/// A point: the values of some parameters, sorted by the names.
pub type Point = Vec<(Basic, Basic)>;

/// Closed intervals of the parameters, `a` in `(-1.0, 1.0)`.
type Windows = Vec<(Basic, (f64, f64))>;

/// The computation of the value at a point under the assumptions there.
pub type Compute<'a> = &'a dyn Fn(&Point, &[Basic]) -> PolyResult<Option<Basic>>;

const MAX_POINTS: usize = 4;
const CANDIDATE_SECONDS: f64 = 2.0;
const BUDGET_SHARE: f64 = 0.1;
const REMAINING_SHARE: f64 = 0.5;
const MAX_RADICAL_DEGREE: i64 = 2;

struct Deadline {
    end: Option<Instant>,
}

impl Deadline {
    fn new(seconds: Option<f64>) -> Deadline {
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

    fn up(&self) -> bool {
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

/// `e` with the parameters replaced by their values (`_replaced`).
pub fn replaced(e: &Basic, point: &Point) -> R {
    crate::core::function::xreplace_evaluated(e, &rule(point))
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
            return split_quadratic(&polynomials, deadline);
        }
        let (p, cs) = &polynomials[0];
        let seconds: Option<f64> = deadline.left(Some(CANDIDATE_SECONDS));
        if seconds.is_some_and(|s| s <= 0.0) {
            return Ok(Vec::new());
        }
        let found: Vec<Basic> = crate::timeout::attempt_within(seconds, || real_roots(g, p))?.unwrap_or_default();
        if found.is_empty() {
            return Ok(Vec::new());
        }
        let degree: i64 = degree_of(cs);
        return Ok(found
            .into_iter()
            .filter(|r| degree <= MAX_RADICAL_DEGREE || is(r, Predicate::rational) == Some(true))
            .map(|r| vec![(p.clone(), r)])
            .collect());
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
/// difference is linear in one parameter, with numerical coefficients
/// (`_windows`).
fn windows_of(conditions: &[Basic], parameters: &[Basic]) -> PolyResult<Windows> {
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
                    let difference: Basic = crate::core::function::expand_default(&crate::core::add::sub(&u, &v)?)?;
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
            Head::ImageSet => {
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
                let image: Basic = crate::core::function::expand_default(image)?;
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
        let at: Basic = match replaced(item, point) {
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
    Ok(infinite(&at) && !infinite(e))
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
    Fallback,
    Undefined,
}

fn condition_at(condition: &Basic, point: &Point) -> PolyResult<Option<Basic>> {
    match replaced(condition, point) {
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
        if failing == Some(Failing::Undefined) && !is_true(&at) {
            failing = Some(Failing::Fallback);
        }
        if failing.is_some() || is_true(&at) {
            return Ok(failing);
        }
    }
    Ok(None)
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
        let entry: (Basic, Basic) = if lhs.is_symbol() && !rhs.has(lhs) {
            (lhs.clone(), rhs.clone())
        } else if rhs.is_symbol() && !lhs.has(rhs) {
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

/// `value` with the cases of the special points of the parameters where
/// it is undefined (or `degenerate` says it degenerates), each computed by
/// `compute` under the assumptions there (`with_special_values`).
///
/// With `condition_points` the isolated values at which the *condition* of
/// a branch is undefined or excludes a point (a zero of the base of a
/// negative power in it, `a**(-2) > 0` at `a = 0`; the point of
/// `Ne(a, 0)`) are candidates as well: the value is left to the fallback
/// there, and the problem at the point decides.
///
/// At most `max_points` points get cases.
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
    if parameters.is_empty() {
        return Ok(value.clone());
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
    let mut cases: Vec<(Basic, Basic, usize)> = Vec::new();
    let mut listed: usize = 0;
    for point in &points {
        if listed >= max_points || deadline.up() {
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
        let Some(failing) = failing else { continue };
        if let Some(d) = defined {
            if !d(point) {
                continue;
            }
        }
        let remaining: Option<f64> = deadline.left(None);
        if remaining.is_some_and(|r| r <= 0.0) {
            break;
        }
        let at: Vec<Basic> = at.unwrap_or_default();
        let special: Option<Basic> = crate::timeout::attempt_within(remaining, || compute(point, &at))?.flatten();
        let Some(special) = special else { continue };
        if nan_or_zoo(&special) {
            continue;
        }
        if failing == Failing::Fallback && (unevaluated(&special) || infinite(&special)) {
            continue;
        }
        if !keep_unevaluated && unevaluated(&special) {
            continue;
        }
        listed += 1;
        for case in flattened(&special, point)? {
            if cases.iter().all(|other| case.1 != other.1) {
                cases.push(case);
            }
        }
    }
    if cases.is_empty() {
        return Ok(value.clone());
    }
    // a stable sort, the larger points first
    cases.sort_by_key(|c| std::cmp::Reverse(c.2));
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
        ]);
    }
    // consecutive cases with one value are joined here, as a disjunction of points: piecewise would join
    // them in conjunctive form (SymPy's distribute_and_over_or), Eq(b, -1) & (Eq(b, -1) | Eq(k, -1/2)) &
    // ... for the two points b = -1, k = -1/2 and b = -1, k = 1/2
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (e, condition, _) in cases {
        match pairs.last_mut() {
            Some(last) if last.0 == e => last.1 = crate::core::logic::or_(&[last.1.clone(), condition]),
            _ => pairs.push((e, condition)),
        }
    }
    pairs.extend(bs);
    crate::functions::elementary::piecewise::piecewise(&pairs)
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
