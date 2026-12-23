//! The cases of the real parameters of a definite integral (the part of
//! `sympy_extras/integrals/definite.py` after `_refuted`): with one real
//! parameter the line of the parameter ([`crate::integrals::parameterline`],
//! `_ParameterCases`), with two or three the space of the parameters
//! ([`crate::integrals::parameterspace`], `_ParameterRegions`), cut where a
//! singularity of the integrand enters or leaves the range; each cell or
//! region is classified at its samples, integrated under its own condition
//! and checked against the quadrature at its samples.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use super::{
    conditional_integral, conditional_integral_with_cells, fresh, gives_a_value, grows_like_a_pole_with, has_head,
    has_infinity, has_nan_or_zoo, is_true_b, mpf, pairs, quadrature_with, singular_points, sorted_symbols, true_b,
    with, xr,
};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{numeric_value, parts, Real};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::{ConditionalValue, Values};
use crate::integrals::parameterline::{merged_condition, parameter_line, Cell, ParameterLine};
use crate::integrals::parameterspace::{parameter_space, ParameterSpace, Region};
use crate::integrals::quadrature::Point;
use crate::numbers::Rat;
use crate::polys::polytools::Poly;
use crate::timeout::{attempt_or_expire, clock};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type OptCV = PolyResult<Option<ConditionalValue>>;

/// The samples of a cell of the line of a parameter at which a value must
/// agree with the quadrature (every sample of a cell with fewer)
/// (`_CELL_AGREEMENTS`).
const CELL_AGREEMENTS: usize = 3;

/// The walls between two regions with a value on which the integral is
/// computed (as many as the factors of the space may be) (`_MAX_WALLS`).
const MAX_WALLS: usize = 9;

/// The walls beyond which the others are not computed (`_MAX_OUTER_WALLS`).
const MAX_OUTER_WALLS: usize = 4;

/// The isolated points of the space of the parameters which are computed
/// (`_MAX_POINTS`).
const MAX_POINTS: usize = 4;

/// The most real parameters whose space is decomposed (`_MAX_PARAMETERS`).
const MAX_PARAMETERS: usize = 3;

fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}

fn time_scale() -> f64 {
    crate::settings::settings().time_scale
}

/// The errors after which the Python gives up (`BasePolynomialError`,
/// `ValueError`, `TypeError`, `ZeroDivisionError`, `NotImplementedError`):
/// a time limit and a gap of the port go on.
pub(super) fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::TimeLimit(m)) => Err(PolyError::TimeLimit(m)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(_) => Ok(None),
    }
}

/// `has(nan, zoo, oo)` (not `-oo`).
fn has_nan_zoo_oo(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity | Head::Infinity))
}

fn is_rational_number(e: &Basic) -> bool {
    e.is_number_node() && e.as_rational().is_some()
}

fn infinite(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

fn has_piecewise(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Piecewise))
}

fn has_integral(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Integral))
}

/// Whether `e` is a power of the given kind of exponent: a rational one
/// with the denominator 2 or, without `half`, any but 1.
fn root_node(e: &Basic, half: bool) -> bool {
    e.is_pow()
        && e.args()[1].is_number_node()
        && e.args()[1].as_rational().is_some_and(|r| {
            let q: crate::numbers::Int = crate::numbers::denom(r);
            if half {
                q == crate::numbers::Int::from(2)
            } else {
                q != crate::numbers::Int::ONE
            }
        })
}

fn is_positive_exponent(e: &Basic) -> bool {
    e.args()[1].as_rational().is_some_and(|r| *r > Rat::ZERO)
}

fn polynomial_in(e: &Basic, gens: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, gens, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
}

/// `log(r*x - 1)` in place of `log(x - 1/r)` in an antiderivative: the two
/// differ by a constant on each side of the singular point. (The bug:
/// `1/(r*x - 1)` over `(0, 1)` had the value `(log((r - 1)/r) -
/// log(-1/r))/r`, which goes through complex logarithms for `0 < r < 1`, in
/// place of `log(1 - r)/r`.) (`_with_cleared_logarithms`)
pub(super) fn with_cleared_logarithms(big_f: &Basic, x: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in big_f.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Function(Function::Log)))) {
        let argument: &Basic = &node.args()[0];
        if !polynomial_in(argument, std::slice::from_ref(x)) {
            continue;
        }
        let (numerator, denominator) =
            crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(argument, false, true)?)?;
        let symbols: Vec<Basic> = denominator.free_symbols().into_iter().collect();
        if !symbols.is_empty() && !denominator.has(x) && polynomial_in(&denominator, &symbols) {
            rule.insert(
                node.clone(),
                crate::functions::elementary::exponential::log(&numerator)?,
            );
        }
    }
    Ok(if rule.is_empty() {
        big_f.clone()
    } else {
        big_f.xreplace(&rule)
    })
}

/// The real part of a number at 20 digits.
fn real_value(e: &Basic) -> Option<(Real, Real)> {
    let value = numeric_value(e, crate::numeric::dps_to_prec(20))?;
    Some(parts(&value))
}

pub(super) fn to_rat(x: &Real) -> Rat {
    crate::assumptions::ivarith::real_to_rat(x)
}

fn tolerance() -> Rat {
    Rat::ONE / Rat::from(crate::numbers::Int::from(10u8).pow(12))
}

fn size(q: &Rat) -> Rat {
    if *q < Rat::ZERO {
        -q.clone()
    } else {
        q.clone()
    }
}

/// Whether `value` at the `values` of the parameters is the number
/// `expected` of the quadrature ([`super::agrees`]), `None` when that is not
/// known; the time limit in force which expired inside the evaluation (whose
/// errors are no value there) is an error here, not a verdict to keep.
pub(super) fn agrees(value: &Basic, expected: (f64, f64), values: &Values) -> PolyResult<Option<bool>> {
    #[cfg(test)]
    tests::interrupted(value, values)?;
    let verdict: Option<bool> = super::agrees(value, expected, values);
    if verdict.is_none() {
        crate::timeout::check()?;
    }
    Ok(verdict)
}

/// [`quadrature_with`] whose value is known not to exist, the time not
/// being up, when it is `None`.
pub(super) fn quadrature(
    g: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    inside: &[Basic],
    integrable: bool,
) -> PolyResult<Option<(f64, f64)>> {
    let found: Option<(f64, f64)> = quadrature_with(g, x, a, b, inside, integrable)?;
    if found.is_none() {
        crate::timeout::check()?;
    }
    Ok(found)
}

/// The verdicts of the samples a check reached, by candidate (Python's
/// identity of the candidates is their equality here).
struct Verdicts<K> {
    by_candidate: Vec<(Basic, HashMap<K, Option<bool>>)>,
}

impl<K: std::hash::Hash + Eq> Verdicts<K> {
    fn new() -> Verdicts<K> {
        Verdicts {
            by_candidate: Vec::new(),
        }
    }

    /// The verdicts of the samples at which `value` was compared with the
    /// quadrature (`checked`).
    fn checked(&mut self, value: &Basic) -> &mut HashMap<K, Option<bool>> {
        let position: usize = match self.by_candidate.iter().position(|(candidate, _)| candidate == value) {
            Some(k) => k,
            None => {
                self.by_candidate.push((value.clone(), HashMap::new()));
                self.by_candidate.len() - 1
            }
        };
        &mut self.by_candidate[position].1
    }

    /// The most samples at which one of the candidates is confirmed
    /// (`progress`).
    fn progress(&self, candidates: &[Basic]) -> usize {
        self.by_candidate
            .iter()
            .filter(|(candidate, _)| candidates.contains(candidate))
            .map(|(_, verdicts)| verdicts.values().filter(|v| **v == Some(true)).count())
            .max()
            .unwrap_or(0)
    }
}

/// The candidates whose check was cut short, after the check of `value`: it
/// waits to be taken up again when it was `cut`, and no longer when it was
/// not.
fn await_check(pending: &mut Vec<Basic>, value: &Basic, cut: bool) {
    if !cut {
        pending.retain(|other| other != value);
    } else if !pending.contains(value) {
        pending.push(value.clone());
    }
}

// ---------------------------------------------------------------------------
// The time

/// The time of the cases: a `part` of the time limit from the start, the
/// time of the methods on the whole line or space (`elsewhere`) not
/// counted (`_Timed`).
struct Timed {
    part: f64,
    start: f64,
    elsewhere: f64,
    /// the steps which ran out of their time, or were not begun for want of it
    cuts: std::cell::Cell<usize>,
    /// the time taken beyond that of the cases to finish the checks which
    /// were cut short
    overdraft: f64,
    /// the cells or regions in which the integral converges and no value was
    /// found, as conditions on the parameters
    open_cells: Vec<Basic>,
}

impl Timed {
    fn new(part: f64) -> Timed {
        Timed {
            part,
            start: clock(),
            elsewhere: 0.0,
            cuts: std::cell::Cell::new(0),
            overdraft: 0.0,
            open_cells: Vec::new(),
        }
    }

    /// A share of the time limit for one step, within what is left of the
    /// part of it which the cases may take; `0` when it is spent
    /// (`_budget`).
    fn budget(&self, share: f64) -> Option<f64> {
        let t: f64 = timeout()?;
        Some((t / share).min(self.left(t)).max(0.0))
    }

    fn left(&self, timeout: f64) -> f64 {
        timeout * self.part - (clock() - self.start - self.elsewhere) / time_scale()
    }

    fn spent(&self) -> bool {
        self.budget(1.0).is_some_and(|b| b <= 0.0)
    }

    /// The time limit divided by `share` at least for the next step,
    /// whatever the steps before it took (`_grant`).
    fn grant(&mut self, share: f64) {
        if let Some(t) = timeout() {
            if self.left(t) < t / share {
                self.elsewhere += (t / share - self.left(t)) * time_scale();
            }
        }
    }

    /// `seconds` at least (of the settings) for the next step
    /// (`_grant_seconds`).
    fn grant_seconds(&mut self, seconds: f64) {
        if let Some(t) = timeout() {
            if self.left(t) < seconds {
                self.elsewhere += (seconds - self.left(t)) * time_scale();
            }
        }
    }

    /// A step was cut short (`_cut`).
    fn cut(&self) {
        self.cuts.set(self.cuts.get() + 1);
    }

    /// The budget of a step under the time limit divided by `share`
    /// (`Some(None)` without a limit); `None`, and the step counted among
    /// those which were cut, when the time of the cases is spent.
    fn begin(&self, share: f64) -> Option<Option<f64>> {
        let budget: Option<f64> = self.budget(share);
        if budget.is_some_and(|b| b <= 0.0) {
            self.cut();
            return None;
        }
        Some(budget)
    }

    /// One step under the time limit divided by `share`, within the time of
    /// the cases; `None` when that is spent. A step which the time cut short,
    /// or which was not begun for want of it, is counted (`cuts`): its `None`
    /// is not that of a method which has nothing (`_attempt`).
    fn attempt<T>(&self, share: f64, compute: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
        let Some(budget) = self.begin(share) else {
            return Ok(None);
        };
        attempt_or_expire(budget, compute, || self.cut())
    }

    /// What is left of the time beyond that of the cases: an eighth of the
    /// time limit in all, for the checks which were cut short
    /// (`_allowance`).
    fn allowance(&self, timeout: f64) -> f64 {
        (timeout / 8.0 - self.overdraft).max(0.0)
    }

    /// The allowance at least for the next step ([`Self::allowance`]),
    /// beyond the time of the cases when that is spent; what was left of the
    /// time of the cases, and the time now, for [`Self::overdrawn`]
    /// (`_overdrawn`, before the step).
    fn overdraw(&mut self, timeout: f64) -> (f64, f64) {
        let left: f64 = self.left(timeout).max(0.0);
        self.grant_seconds(self.allowance(timeout));
        (left, clock())
    }

    /// The time of a step begun by [`Self::overdraw`]: that of the cases
    /// which it took is not taken from the allowance (`_overdrawn`, after the
    /// step).
    fn overdrawn(&mut self, (left, started): (f64, f64)) {
        self.overdraft += ((clock() - started) / time_scale() - left).max(0.0);
    }

    /// The time of a call of the methods on the whole line or space, and a
    /// quarter of the limit kept to check its values.
    fn account_elsewhere(&mut self, before: f64) {
        self.elsewhere += clock() - before;
        if let Some(t) = timeout() {
            if self.left(t) < t / 4.0 {
                self.elsewhere += (t / 4.0 - self.left(t)) * time_scale();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The cases of one real parameter

/// What is known of the integral in one cell of the line of a parameter.
/// What the time cut short is kept to be taken up again: whether a step of
/// the cell ran out of its time (`cut`), the candidates whose check did
/// (`pending`), and the verdicts of the samples a check reached
/// (`verdicts`) (`_CellState`).
struct CellState {
    index: usize,
    cell: Cell,
    divergent: Option<bool>,
    inside: HashMap<Basic, Vec<Basic>>,
    singular: HashMap<Basic, bool>,
    expected: HashMap<Basic, Option<(f64, f64)>>,
    value: Option<Basic>,
    cut: bool,
    pending: Vec<Basic>,
    verdicts: Verdicts<Basic>,
}

impl CellState {
    fn new(index: usize, cell: Cell) -> CellState {
        CellState {
            index,
            cell,
            divergent: None,
            inside: HashMap::new(),
            singular: HashMap::new(),
            expected: HashMap::new(),
            value: None,
            cut: false,
            pending: Vec::new(),
            verdicts: Verdicts::new(),
        }
    }

    /// The most samples at which a candidate whose check was cut is
    /// confirmed (`progress`).
    fn progress(&self) -> usize {
        self.verdicts.progress(&self.pending)
    }

    /// The values of the parameter at which the cell is checked.
    fn points(&self) -> Vec<Basic> {
        match &self.cell.point {
            Some(point) => vec![point.clone()],
            None => self.cell.samples.clone(),
        }
    }
}

/// `Integral(f, (x, a, b))` on the line of its one real parameter `p` (the
/// line is that of `q`, the plain symbol the statements on a flagged `p`
/// are written on) (`_ParameterCases`).
pub(super) struct ParameterCases {
    f: Basic,
    x: Basic,
    a: Basic,
    b: Basic,
    p: Basic,
    q: Basic,
    line: ParameterLine,
    pub(super) admissible: Vec<usize>,
    assumptions: Vec<Basic>,
    states: Vec<CellState>,
    classified: bool,
    timed: Timed,
    /// the antiderivative of the integrand, once it was looked for
    shared: Option<Option<Basic>>,
    /// the integrand, once no antiderivative of it was found (the methods on
    /// the whole line do not look for it again)
    pub(super) searched_in_vain: super::SearchedInVain,
    /// whether an antiderivative was not found within the time of a step
    slow: bool,
    /// the candidates of Legendre's reduction which were given for a cell
    legendre: Vec<Basic>,
    /// the values of the reduction whose condition leaves out every point at
    /// which they are not defined, and the conditions of the cases which have
    /// them ([`Self::complete`])
    settled_values: Vec<Basic>,
    pub(super) settled: Vec<Basic>,
    /// the positive symbols of the real cube roots, by the cube they are the
    /// root of (one for the cells of the same sign: their reductions are the
    /// same computation under other relations)
    cube_roots: HashMap<Basic, Basic>,
    /// the candidates of Legendre's reduction which were computed, by cell
    /// and reduction (`None`: the reduction has nothing)
    reductions: HashMap<(usize, usize), Option<Basic>>,
}

/// A binomial cubic `c*x**3 + alpha*p + beta` among the polynomials of the
/// line, with rational `c`, `alpha` and `beta` (an item of
/// `_binomial_cubics`).
pub(super) struct BinomialCubic {
    lead: Rat,
    /// `alpha*p + beta`
    constant: Basic,
    alpha: Rat,
    beta: Rat,
}

impl ParameterCases {
    fn at(&self, e: &Basic, v: &Basic) -> R {
        xr(e, &[(self.p.clone(), v.clone())])
    }

    /// The cells in which the integral converges and no value was found, as
    /// conditions on the parameter (after [`Self::complete`]).
    pub(super) fn open_cells(&self) -> &[Basic] {
        &self.timed.open_cells
    }

    /// The candidate of a Legendre reduction of a cell, computed once under
    /// a quarter of the time limit; one which the time cut short is computed
    /// again when the cell is taken up again (`_reduction`).
    fn reduction(&mut self, key: (usize, usize), compute: impl FnOnce() -> OptR) -> OptR {
        if let Some(known) = self.reductions.get(&key) {
            return Ok(known.clone());
        }
        let cuts: usize = self.timed.cuts.get();
        let found: Option<Basic> = self.timed.attempt(4.0, compute)?.flatten();
        if found.is_none() && self.timed.cuts.get() > cuts {
            return Ok(None);
        }
        self.reductions.insert(key, found.clone());
        Ok(found)
    }

    /// A candidate of Legendre's reduction is one (each once).
    fn note_reduction(&mut self, value: &Basic) {
        if !self.legendre.contains(value) {
            self.legendre.push(value.clone());
        }
    }

    /// The real singular points of the integrand at `p = v` in the closed
    /// range and strictly inside it (`_singular_at`).
    fn singular_at(&self, v: &Basic) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
        let mut points: Vec<Basic> = Vec::new();
        if is_rational_number(v) {
            for polynomial in &self.line.polynomials {
                let u: Basic = xr(polynomial, &[(self.q.clone(), v.clone())])?;
                if !u.has(&self.x) {
                    if u == Basic::zero() {
                        return Ok(None);
                    }
                    continue;
                }
                let Some(roots) = soft(crate::polys::complexrootof::real_roots(&u, Some(&self.x), true))? else {
                    return Ok(None);
                };
                for r in roots {
                    if !points.contains(&r) {
                        points.push(r);
                    }
                }
            }
        } else if v
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::Exp1 | Head::Function(Function::Exp)))
        {
            // a cut at an exponential of a number, where a zero is at an end:
            // the zeros by the formulas, the end itself where they are equal
            for polynomial in &self.line.polynomials {
                let u: Basic = xr(polynomial, &[(self.q.clone(), v.clone())])?;
                let Some(zeros) = formula_zeros(&[u], &self.x)? else {
                    return Ok(None);
                };
                for zero in zeros {
                    let imaginary: Basic = crate::functions::elementary::complexes::im(&zero)?;
                    let real: bool =
                        numeric_value(&imaginary, 60).is_some_and(|v| v == crate::core::evalf::Complex::ZERO);
                    if !real {
                        continue;
                    }
                    let mut point: Basic = zero.clone();
                    for end in [&self.b, &self.a] {
                        if !infinite(end) {
                            let distance: Basic = crate::core::add::sub(&zero, end)?;
                            if crate::polys::polytools::cancel(&distance, &[])? == Basic::zero() {
                                point = end.clone();
                            }
                        }
                    }
                    points.push(point);
                }
            }
        } else {
            let g: Basic = self.at(&self.f, v)?;
            let (x, a, b) = (self.x.clone(), self.a.clone(), self.b.clone());
            let Some(found) = self.timed.attempt(8.0, || singular_points(&g, &x, &a, &b))?.flatten() else {
                return Ok(None);
            };
            points = found;
        }
        points_in_range(&points, &self.a, &self.b)
    }

    fn inside(&mut self, i: usize, v: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        if !self.states[i].inside.contains_key(v) {
            let Some((closed, inside)) = self.singular_at(v)? else {
                return Ok(None);
            };
            self.states[i].inside.insert(v.clone(), inside);
            self.states[i].singular.insert(v.clone(), !closed.is_empty());
        }
        Ok(self.states[i].inside.get(v).cloned())
    }

    /// Whether the integral diverges in each cell, at its sample: a
    /// singular point of the closed range at which the integrand grows
    /// like a pole from inside the range, or an infinite end at which it
    /// decays no faster than `1/x` (`classify`).
    fn classify(&mut self) -> PolyResult<()> {
        if self.classified {
            return Ok(());
        }
        self.classified = true;
        for i in 0..self.states.len() {
            let v: Basic = self.states[i].cell.value();
            let located = self.singular_at(&v)?;
            let g: Basic = self.at(&self.f, &v)?;
            let Some((closed, inside)) = located else {
                continue;
            };
            if has_nan_or_zoo(&g) {
                continue;
            }
            self.states[i].inside.insert(v.clone(), inside);
            self.states[i].singular.insert(v.clone(), !closed.is_empty());
            let mut divergent: bool = false;
            for r in &closed {
                if (*r != self.b && grows_like_a_pole_with(&g, &self.x, r, true, true)?)
                    || (*r != self.a && grows_like_a_pole_with(&g, &self.x, r, false, true)?)
                {
                    divergent = true;
                }
            }
            for (end, direction) in [(&self.a, -1i64), (&self.b, 1)] {
                if infinite(end) && decays_slowly(&g, &self.x, direction)? {
                    divergent = true;
                }
            }
            self.states[i].divergent = Some(divergent);
        }
        Ok(())
    }

    /// Whether the integral diverges in every cell of the line which the
    /// assumptions admit, the cuts among them (`diverges_everywhere`).
    pub(super) fn diverges_everywhere(&mut self) -> PolyResult<bool> {
        self.classify()?;
        Ok(self.states.iter().all(|state| state.divergent == Some(true)))
    }

    /// Whether the integral diverges in every interval of the line and
    /// converges at a cut: `a/(t**2 + a*t)**2` over `(-1, 1)` at `a = 0`
    /// alone (`_only_on_cuts`).
    fn only_on_cuts(&self) -> bool {
        self.states
            .iter()
            .all(|state| state.cell.point.is_some() || state.divergent == Some(true))
            && self.states.iter().any(|state| state.divergent == Some(false))
    }

    /// The cells in which the integral does not diverge, as a condition on
    /// the parameter; `None` when a cell is not classified (`guard`).
    pub(super) fn guard(&mut self) -> OptR {
        self.classify()?;
        if self.states.iter().any(|state| state.divergent.is_none()) {
            return Ok(None);
        }
        let kept: Vec<usize> = self
            .states
            .iter()
            .filter(|state| state.divergent == Some(false))
            .map(|state| state.index)
            .collect();
        if kept.len() == self.states.len() {
            return Ok(Some(true_b()));
        }
        Ok(Some(self.condition(&kept)?))
    }

    /// The union of the cells as a condition on the parameter, within the
    /// assumptions: the bounds of the cells which the assumptions do not
    /// admit are left out (`_condition`).
    fn condition(&self, indices: &[usize]) -> R {
        let admissible: BTreeSet<usize> = self.admissible.iter().copied().collect();
        let mut extended: BTreeSet<usize> = indices.iter().copied().collect();
        let mut sorted: Vec<usize> = indices.to_vec();
        sorted.sort_unstable();
        for i in sorted {
            for step in [-1i64, 1] {
                let mut j: i64 = i as i64 + step;
                while j >= 0 && (j as usize) < self.line.cells.len() && !admissible.contains(&(j as usize)) {
                    extended.insert(j as usize);
                    j += step;
                }
            }
        }
        let chosen: Vec<usize> = extended.into_iter().collect();
        merged_condition(&self.line, &chosen, Some(&self.p))
    }

    // -- the check of a value in a cell

    /// Whether `value` agrees with the quadrature at the samples of the
    /// cell, under a quarter of the time limit (`agrees`).
    fn agrees(&mut self, i: usize, value: &Basic) -> PolyResult<bool> {
        if value.free_symbols().iter().any(|s| *s != self.p) || has_integral(value) || has_nan_zoo_oo(value) {
            return Ok(false);
        }
        let mut cut: bool = false;
        let verdict: Option<bool> = match self.timed.begin(4.0) {
            None => {
                cut = true;
                None
            }
            Some(budget) => {
                let verdict = attempt_or_expire(budget, || self.confirmed(i, value), || cut = true)?;
                if cut {
                    self.timed.cut();
                }
                verdict
            }
        };
        // (cut short: the samples it reached are kept, and the check is taken up again when the cells have had
        // their time)
        await_check(&mut self.states[i].pending, value, cut);
        Ok(verdict == Some(true))
    }

    /// The values of the parameter at which a value is compared with the
    /// quadrature in a cell: its samples, moved next to them to values at
    /// which the real root of the binomial cubic under the root is a rational
    /// number, when there is one (a value in that root is then a small number
    /// of a quadratic field: the numbers of `sqrt(t**3 - a)/(t + 2)**3` over
    /// `(1, oo)` in the radicals of `7**(1/3)` took more than its
    /// quadratures) (`_check_points`).
    fn check_points(&self, i: usize) -> PolyResult<Vec<Basic>> {
        let state: &CellState = &self.states[i];
        if state.cell.point.is_some() {
            return Ok(state.points());
        }
        let cubics: Vec<BinomialCubic> = self.binomial_cubics()?;
        let [cubic] = cubics.as_slice() else {
            return Ok(state.points());
        };
        let number = |bound: &Option<Basic>| -> Option<Rat> {
            match mpf(bound.as_ref()?)? {
                Point::Finite(value) => Some(to_rat(&value)),
                _ => None,
            }
        };
        let (lower, upper) = (number(&state.cell.lower), number(&state.cell.upper));
        let mut found: Vec<Basic> = Vec::new();
        for sample in &state.cell.samples {
            let mut moved: Basic = sample.clone();
            if let Some(at_sample) = sample.as_rational().filter(|_| sample.is_number_node()) {
                let cube: Rat = -(&cubic.alpha * at_sample + &cubic.beta) / &cubic.lead;
                let root_size: f64 = size(&cube).to_f64().value().powf(1.0 / 3.0);
                for denominator in [1i64, 2, 3, 4, 6, 8, 12, 16, 24] {
                    let scaled: f64 = root_size * denominator as f64;
                    let mut numerator: i64 = scaled.round() as i64;
                    if (scaled - scaled.floor()) == 0.5 && numerator % 2 != 0 {
                        // (Python rounds a half to the even number)
                        numerator -= 1;
                    }
                    if numerator == 0 {
                        continue;
                    }
                    let root: Rat =
                        crate::numbers::rat(if cube > Rat::ZERO { numerator } else { -numerator }, denominator);
                    let at: Rat = (-(&cubic.lead * &root * &root * &root) - &cubic.beta) / &cubic.alpha;
                    let candidate: Basic = Basic::from_rational(at.clone());
                    let four: Rat = crate::numbers::rat(4, 1);
                    if !found.contains(&candidate)
                        && !state.cell.samples.contains(&candidate)
                        && size(&(&at - at_sample)) <= (Rat::ONE + size(&at)) / four
                        && lower.as_ref().map_or(true, |bound| at > *bound)
                        && upper.as_ref().map_or(true, |bound| at < *bound)
                    {
                        moved = candidate;
                        break;
                    }
                }
            }
            found.push(moved);
        }
        Ok(found)
    }

    fn confirmed(&mut self, i: usize, value: &Basic) -> PolyResult<bool> {
        let points: Vec<Basic> = self.check_points(i)?;
        let mut confirmed: usize = 0;
        for v in &points {
            let known: Option<Option<bool>> = self.states[i].verdicts.checked(value).get(v).copied();
            let verdict: Option<bool> = match known {
                Some(verdict) => verdict,
                None => {
                    if !self.states[i].expected.contains_key(v) {
                        let expected: Option<(f64, f64)> = match self.inside(i, v)? {
                            None => {
                                crate::timeout::check()?;
                                None
                            }
                            Some(inside) => {
                                let integrable: bool = self.states[i].singular.get(v).copied().unwrap_or(false);
                                let g: Basic = self.at(&self.f, v)?;
                                quadrature(&g, &self.x, &self.a, &self.b, &inside, integrable)?
                            }
                        };
                        self.states[i].expected.insert(v.clone(), expected);
                    }
                    let verdict: Option<bool> = match self.states[i].expected.get(v).copied().flatten() {
                        None => None,
                        Some(expected) => agrees(value, expected, &vec![(self.p.clone(), v.clone())])?,
                    };
                    // (kept: a check which the time cuts short goes on from the sample it had reached)
                    self.states[i].verdicts.checked(value).insert(v.clone(), verdict);
                    verdict
                }
            };
            if verdict == Some(false) {
                return Ok(false);
            }
            if verdict == Some(true) {
                confirmed += 1;
            }
        }
        Ok(confirmed >= CELL_AGREEMENTS.min(points.len()))
    }

    // -- the value in a cell

    /// A positive symbol `s` for a half-line cell, with the parameter in it
    /// and `s` in the parameter (`_substitution`).
    fn substitution(&self, cell: &Cell) -> PolyResult<Option<(Basic, Basic, Basic)>> {
        let s: Basic = fresh("s", &[(Predicate::positive, true)]);
        match (&cell.lower, &cell.upper) {
            (None, Some(upper)) => Ok(Some((
                s.clone(),
                crate::core::add::sub(upper, &s)?,
                crate::core::add::sub(upper, &self.p)?,
            ))),
            (Some(lower), None) => Ok(Some((
                s.clone(),
                crate::core::add::add(&[lower.clone(), s.clone()])?,
                crate::core::add::sub(&self.p, lower)?,
            ))),
            _ => Ok(None),
        }
    }

    /// The singular points of `g` strictly inside the range as expressions
    /// in `symbol`, in their order, placed by their values at the `sample`,
    /// each with its sign there (`_symbolic_inside`).
    fn symbolic_inside(
        &self,
        g: &Basic,
        under: &[Basic],
        symbol: &Basic,
        sample: &Basic,
        expected: usize,
    ) -> PolyResult<Option<Vec<(Basic, i32)>>> {
        if expected == 0 {
            return Ok(Some(Vec::new()));
        }
        let x: Basic = self.x.clone();
        let Some(mut found) = self
            .timed
            .attempt(8.0, || {
                crate::integrals::antiderivative::singularities(g, &x, under, None)
            })?
            .flatten()
        else {
            return Ok(None);
        };
        // the zeros of the radicands above the line, where the line is cut
        // too (singularities() lists the poles: the bug: sqrt(t +
        // a)*exp(-a**2*t) over (0, oo) had no candidate for a < 0)
        let mut radicands: Vec<Basic> = Vec::new();
        for node in g.atoms(Some(&|n: &Basic| root_node(n, false))) {
            let base: &Basic = &node.args()[0];
            if is_positive_exponent(&node) && base.has(&x) && polynomial_in(base, std::slice::from_ref(&x)) {
                radicands.push(base.clone());
            }
        }
        for point in formula_zeros(&radicands, &x)?.unwrap_or_default() {
            if !found.contains(&point) {
                found.push(point);
            }
        }
        placed_inside(&found, &[(symbol.clone(), sample.clone())], &self.a, &self.b, expected)
    }

    /// An antiderivative of the integrand `g` in the positive symbol of a
    /// half-line, within the time of a step; none once one was not found in
    /// that time (`_own_antiderivative`).
    fn own_antiderivative(&mut self, g: &Basic) -> OptR {
        if self.slow {
            return Ok(None);
        }
        let budget: Option<f64> = self.timed.budget(8.0);
        let start: f64 = clock();
        let x: Basic = self.x.clone();
        let found: Option<Basic> = self
            .timed
            .attempt(8.0, || {
                crate::integrals::antiderivative::antiderivative(g, &x, &[], false)
            })?
            .flatten();
        if found.is_none() && budget.is_some_and(|b| (clock() - start) / time_scale() > 0.8 * b) {
            self.slow = true;
        }
        Ok(usable_antiderivative(found, g))
    }

    /// The antiderivative of the integrand in the parameter, found once for
    /// the cells of the line, under a quarter of the time limit
    /// (`_shared_antiderivative`).
    fn shared_antiderivative(&mut self) -> OptR {
        if self.shared.is_none() {
            let (f, x, assumptions) = (self.f.clone(), self.x.clone(), self.assumptions.clone());
            let budget: Option<f64> = self.timed.budget(4.0);
            let found: Option<Basic> = self
                .timed
                .attempt(4.0, || {
                    crate::integrals::antiderivative::antiderivative(&f, &x, &assumptions, false)
                })?
                .flatten();
            let whole: bool = match (budget, timeout()) {
                (Some(b), Some(t)) => b >= t / 8.0,
                _ => true,
            };
            if found.is_none() && whole {
                // (the search had the eighth of the time limit which it takes)
                self.searched_in_vain.borrow_mut().insert(self.f.clone());
            }
            self.shared = Some(usable_antiderivative(found, &self.f));
        }
        Ok(self.shared.clone().flatten())
    }

    pub(super) fn has_half_powers(&self) -> bool {
        self.f.preorder().iter().any(|node| {
            node.is_pow()
                && node.args()[1].is_number_node()
                && node.args()[1]
                    .as_rational()
                    .is_some_and(|r| crate::numbers::denom(r) == crate::numbers::Int::from(2))
        })
    }

    /// Whether an exponential in the integrand has an exponent with a pole in
    /// `x` (`exp(a/x)`) (`_has_essential_singularity`).
    fn has_essential_singularity(&self) -> bool {
        self.f.preorder().iter().any(|node| {
            node.is_function(Function::Exp)
                && node.has(&self.x)
                && !polynomial_in(&node.args()[0], std::slice::from_ref(&self.x))
        })
    }

    /// `oo` or `-oo` where the integrand of a cell grows like an exponential
    /// of a pole and keeps one sign ([`super::Integrator`]'s
    /// `exponential_divergence`), `None` otherwise (`_exponential_infinity`).
    fn exponential_infinity(&self, i: usize) -> OptR {
        let condition: Basic = self.states[i].cell.condition(&self.p)?;
        let under: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&condition));
        let integrator = super::Integrator::new(&under, true, false, false, false, true);
        let found: Option<ConditionalValue> = integrator.exponential_divergence(&self.f, &self.x, &self.a, &self.b)?;
        Ok(found
            .filter(|v| is_true_b(&v.condition) && infinite(&v.value))
            .map(|v| v.value))
    }

    /// The value of the methods on the integral under the condition of the
    /// cell, in the positive symbol of a half-line (the forms of Mellin's
    /// method and of the incomplete gamma functions need the sign of the
    /// coefficient of the pole of the exponent) (`_methods_in_cell`).
    fn methods_in_cell(&self, i: usize) -> OptR {
        let usable = |found: Option<ConditionalValue>| -> Option<Basic> {
            let polar = |n: &Basic| n.is_function(Function::ExpPolar);
            found
                .filter(|v| is_true_b(&v.condition) && !has_integral(&v.value) && !v.value.preorder().iter().any(polar))
                .map(|v| v.value)
        };
        let cell: &Cell = &self.states[i].cell;
        if let Some((s, forward, backward)) = self.substitution(cell)? {
            let g: Basic = xr(&self.f, &[(self.p.clone(), forward)])?;
            let found: Option<ConditionalValue> =
                conditional_integral(&g, &self.x, &self.a, &self.b, &self.assumptions, false, false, false)?;
            return match usable(found) {
                None => Ok(None),
                Some(value) => xr(&value, &[(s, backward)]).map(Some),
            };
        }
        let condition: Basic = cell.condition(&self.p)?;
        let under: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&condition));
        Ok(usable(conditional_integral(
            &self.f, &self.x, &self.a, &self.b, &under, false, false, false,
        )?))
    }

    /// The antiderivative of `log(P)*R` by parts, or of a rational function
    /// ([`crate::integrals::logarithmic::rational_antiderivative`]), in the
    /// forms of the cell of the `sample`: the signs of the discriminants,
    /// which are constant in a cell, are read there
    /// (`_sampled_antiderivative`).
    fn sampled_antiderivative(&self, sample: &Basic) -> OptR {
        let here: Values = vec![(self.p.clone(), sample.clone())];
        if super::rational_function(&self.f, std::slice::from_ref(&self.x)) {
            // (at once and in a real form, where the general methods need a
            // second, or have none in their time: the bug: 1/((t + 1)**2*(t**2
            // + b*t + b)) over (0, oo), a wall of 1/((t**2 - a*t + 1)*(t**2 +
            // b*t + b)), had no value there)
            return match crate::integrals::logarithmic::rational_antiderivative(&self.f, &self.x, true, Some(&here))? {
                None => Ok(None),
                Some(big_f) => with_cleared_logarithms(&big_f, &self.x).map(Some),
            };
        }
        crate::integrals::logarithmic::logarithm_times_rational(&self.f, &self.x, Some(&here))
    }

    /// The integral of the integrand `g` with logarithms over simple poles in
    /// the cell of the `sample`
    /// ([`crate::integrals::dilogarithms::logarithm_over_poles`]); `None` for
    /// a linear logarithm over linear factors, whose antiderivative in
    /// polylogarithms gives one value for several cells (`_over_poles`).
    fn over_poles(&self, g: &Basic, sample: &Values) -> OptR {
        if !super::has_function(g, &[Function::Log])
            || crate::integrals::logarithmic::logarithm_power_times_rational(g, &self.x)?.is_some()
        {
            return Ok(None);
        }
        crate::integrals::dilogarithms::logarithm_over_poles(g, &self.x, &self.a, &self.b, Some(sample))
    }

    /// The candidates of [`Self::over_poles`] and, with half powers and
    /// `radical`, of the square root of a quadratic between the ends
    /// ([`crate::integrals::quadraticradicals::quadratic_radical_integral`])
    /// in the forms of the `sample`, offered to the cell.
    fn offer_between_the_ends(
        &mut self,
        i: usize,
        g: &Basic,
        sample: &Values,
        logarithm: bool,
        radical: bool,
    ) -> PolyResult<bool> {
        if logarithm {
            let found: Option<Basic> = self.timed.attempt(8.0, || self.over_poles(g, sample))?.flatten();
            if let Some(found) = found {
                if self.offer(i, &found)? {
                    return Ok(true);
                }
            }
        }
        if radical && self.has_half_powers() {
            use crate::integrals::quadraticradicals::quadratic_radical_integral;
            let found: Option<Basic> = self
                .timed
                .attempt(8.0, || {
                    quadratic_radical_integral(g, &self.x, &self.a, &self.b, Some(sample))
                })?
                .flatten();
            if let Some(found) = found {
                return self.offer(i, &found);
            }
        }
        Ok(false)
    }

    /// The candidates of the antiderivative `F` under the assumptions of a
    /// cell: its one-sided limits at the ends and at the singular points
    /// `inside` the range, with real logarithms and as it is
    /// (`_limit_values`); each offered to the cell, `true` when the offers
    /// end.
    fn offer_limit_values(
        &mut self,
        i: usize,
        big_f: Option<Basic>,
        under: &[Basic],
        inside: Option<&[(Basic, i32)]>,
        sample: Option<&Values>,
        back: Option<&(Basic, Basic)>,
    ) -> PolyResult<bool> {
        let (Some(inside), Some(big_f)) = (inside, big_f) else {
            return Ok(false);
        };
        let mut forms: Vec<Basic> = vec![crate::integrals::antiderivative::real_logarithms(&big_f, &self.x)?];
        if !forms.contains(&big_f) {
            forms.push(big_f.clone());
        }
        let mut bounds: Vec<(Basic, i32)> = vec![(self.a.clone(), 0)];
        bounds.extend(inside.iter().cloned());
        bounds.push((self.b.clone(), 0));
        for form in forms {
            let x: Basic = self.x.clone();
            let Some(total) = self
                .timed
                .attempt(8.0, || between(&form, &x, &bounds, under, sample))?
                .flatten()
            else {
                continue;
            };
            let moduli: Option<Basic> = match sample {
                None => None,
                Some(sample) => with_moduli(&total, sample)?,
            };
            if let Some(moduli) = moduli {
                if self.offer(i, &moduli)? {
                    return Ok(true);
                }
            }
            let candidate: Basic = match back {
                Some((s, backward)) => xr(&total, &[(s.clone(), backward.clone())])?,
                None => total,
            };
            if self.offer(i, &candidate)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// A candidate for the value in a cell (`_settle` for one candidate):
    /// `true` when the offers end, the value found or the time spent.
    fn offer(&mut self, i: usize, candidate: &Basic) -> PolyResult<bool> {
        if self.agrees(i, candidate)? {
            self.states[i].value = Some(candidate.clone());
            return Ok(true);
        }
        Ok(self.timed.spent())
    }

    /// Whether the integrand is `R(x)*P(x)**(n/2)` with one cubic or
    /// quartic `P` under the half powers and a rational `R` which is not a
    /// monomial `c*x**k`: Legendre's reduction is then the method of the
    /// cells, tried before the others, and where it has the value of a cell
    /// the others are not tried in the cells it leaves (the bug:
    /// `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` had its cells or not as
    /// the antiderivatives and the methods on the whole line, which have
    /// nothing for such an integrand and took three quarters of the time
    /// limit before the reduction, left time for them). With a monomial `R`
    /// the methods on the whole line have the short hypergeometric forms,
    /// and the order is theirs first (`_legendre_first`).
    pub(super) fn legendre_first(&self) -> bool {
        let mut radicands: Vec<Basic> = Vec::new();
        let mut rule: Vec<(Basic, Basic)> = Vec::new();
        for node in self.f.preorder() {
            if node.is_pow()
                && node.args()[1].is_number_node()
                && node.args()[1]
                    .as_rational()
                    .is_some_and(|r| crate::numbers::denom(r) == crate::numbers::Int::from(2))
                && node.args()[0].has(&self.x)
            {
                if !radicands.contains(&node.args()[0]) {
                    radicands.push(node.args()[0].clone());
                }
                if !rule.iter().any(|(k, _)| *k == node) {
                    rule.push((node.clone(), Basic::one()));
                }
            }
        }
        if radicands.len() != 1 {
            return false;
        }
        let radicand: &Basic = &radicands[0];
        let decided = || -> PolyResult<bool> {
            // (Python's xreplace: the rebuilt nodes are not evaluated)
            let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
            let rest: Basic = self.f.xreplace(&map);
            let gens: &[Basic] = std::slice::from_ref(&self.x);
            let degree: i64 = Poly::new(radicand, gens)?.degree(0)?;
            if degree != 3 && degree != 4 {
                return Ok(false);
            }
            let (numerator, denominator) =
                crate::core::expr::as_numer_denom(&crate::polys::polytools::cancel(&rest, &[])?)?;
            Ok(Poly::new(&numerator, gens)?.monoms()?.len() > 1 || Poly::new(&denominator, gens)?.monoms()?.len() > 1)
        };
        // (BasePolynomialError, ValueError, TypeError, NotImplementedError: no)
        decided().unwrap_or(false)
    }

    /// Whether a cell has a value of Legendre's reduction (`_reduced`; the
    /// Python's identity of the candidates is their equality here).
    fn reduced(&self) -> bool {
        self.states
            .iter()
            .any(|state| state.value.as_ref().is_some_and(|value| self.legendre.contains(value)))
    }

    /// A quarter of the time limit for the next step of Legendre's
    /// reduction in a cell (the reduction, the check of its value), whatever
    /// the cells before it took, while the cells together are within the
    /// whole time limit: the reductions are the method of such an
    /// integrand, the methods on the whole line (whose half of the limit
    /// this is) are not run where they have a value, and a cell does not
    /// lose its value to the time of the cells before it (the bug: which of
    /// the cells of `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` had their
    /// values changed with the load of the machine, each step running under
    /// what the half of the limit of the cells had left) (`_legendre_step`).
    fn legendre_step(&mut self) {
        let Some(timeout) = timeout() else {
            return;
        };
        let left: f64 = self.timed.left(timeout);
        let allowed: f64 = (timeout / 4.0).min(timeout - (clock() - self.timed.start) / time_scale());
        if allowed > left {
            self.timed.elsewhere += (allowed - left) * time_scale();
        }
    }

    /// Notes `value` when the points at which it is not defined are those of
    /// the condition of the reduction (`settled`) (`_as_settled`).
    fn as_settled(&mut self, value: Option<&Basic>, settled: bool) {
        if let Some(value) = value.filter(|_| settled) {
            if !self.settled_values.contains(value) {
                self.settled_values.push(value.clone());
            }
        }
    }

    /// The candidates of Legendre's reduction in a cell, offered in turn:
    /// of the integrand under the relations of the cell, and (`cube_roots`)
    /// of a binomial cubic at its real cube root (`_legendre_candidates`);
    /// `true` when the offers end.
    fn legendre_candidates(&mut self, i: usize, cube_roots: bool) -> PolyResult<bool> {
        // a square root of a cubic or a quartic whose roots the relations of the cell order: Legendre's elliptic
        // integrals (the bug: 1/sqrt((1 - t**2)*(1 - a*t**2)) over (0, 1), which is elliptic_k(a) for 0 < a < 1,
        // came back unevaluated, the roots having no order on the whole line of the parameter)
        let cell_condition: Basic = self.states[i].cell.condition(&self.p)?;
        let within: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&cell_condition));
        if cube_roots {
            self.legendre_step();
        }
        let (f, x, a, b) = (self.f.clone(), self.x.clone(), self.a.clone(), self.b.clone());
        let settled: std::cell::Cell<bool> = std::cell::Cell::new(false);
        let value: Option<Basic> = self.reduction((self.states[i].index, 0), || {
            let Some(reduced) = crate::integrals::elliptic::elliptic_integral(&f, &x, &a, &b, &within)? else {
                return Ok(None);
            };
            settled.set(reduced.settled);
            if is_true_b(&reduced.condition) {
                return Ok(Some(reduced.value));
            }
            if only_inequations(&reduced.condition) {
                // a value which holds off isolated points of the cell (a pole of the integrand sent to infinity by
                // the substitution of the reduction): no value at them
                return Ok(Some(unevaluated_piecewise(&[(reduced.value, reduced.condition)])));
            }
            Ok(None)
        })?;
        self.as_settled(value.as_ref(), settled.get());
        if let Some(value) = value {
            self.note_reduction(&value);
            if cube_roots {
                self.legendre_step();
            }
            if self.offer(i, &value)? {
                return Ok(true);
            }
        }
        if cube_roots {
            return self.cube_root_candidates(i, true);
        }
        Ok(false)
    }

    /// The candidates for the value in an interval of the line, in the
    /// parameter, offered in turn. On a half-line, in a positive symbol: by
    /// the antiderivative of the integrand in that symbol, then by the
    /// antiderivative in the parameter written in it. Then the values of
    /// the other cells, and the antiderivative in the parameter under the
    /// condition of the cell. With `part` 1 the candidates of Legendre's
    /// reduction alone ([`Self::legendre_first`]), with 2 the others
    /// (`_interval_candidates`).
    fn interval_candidates(&mut self, i: usize, part: u8) -> PolyResult<()> {
        let sample: Basic = self.states[i].cell.samples[0].clone();
        let located: Option<Vec<Basic>> = self.inside(i, &sample)?;
        let expected: Option<usize> = located.as_ref().map(Vec::len);
        if part == 1 {
            if expected.is_some() {
                self.legendre_candidates(i, true)?;
            }
            return Ok(());
        }
        let cell_condition: Basic = self.states[i].cell.condition(&self.p)?;
        let within: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&cell_condition));
        if let Some(expected) = expected {
            // a logarithm of a polynomial times a rational function, by parts in the forms of this cell, the
            // singular points inside the range by the formulas
            let here: Values = vec![(self.p.clone(), sample.clone())];
            let sampled: Option<Basic> = {
                let this: &ParameterCases = self;
                this.timed
                    .attempt(8.0, || this.sampled_antiderivative(&sample))?
                    .flatten()
            };
            let zeros: Option<Vec<Basic>> = match &sampled {
                None => None,
                Some(_) if expected == 0 => None,
                Some(_) => {
                    let mut polynomials: Vec<Basic> = Vec::new();
                    for polynomial in &self.line.polynomials {
                        polynomials.push(xr(polynomial, &[(self.q.clone(), self.p.clone())])?);
                    }
                    formula_zeros(&polynomials, &self.x)?
                }
            };
            let quick: Option<Vec<(Basic, i32)>> = match &zeros {
                // (no zero to place: those of t**4 + a, which have no formula
                // here, are not asked for)
                None if sampled.is_some() && expected == 0 => Some(Vec::new()),
                None => None,
                Some(zeros) => placed_inside(zeros, &here, &self.a, &self.b, expected)?,
            };
            if quick.is_some() && self.offer_limit_values(i, sampled, &within, quick.as_deref(), Some(&here), None)? {
                return Ok(());
            }
            // a logarithm of a rational function over simple poles, in real
            // dilogarithms between the ends (the bug: log(t**2 + a)/(t + 2)
            // over (0, 1) had no value for any a, after a minute)
            let f: Basic = self.f.clone();
            if self.offer_between_the_ends(i, &f, &here, true, false)? {
                return Ok(());
            }
        }
        // the square root of a quadratic between the ends, in the forms of the
        // cell
        let f: Basic = self.f.clone();
        let at_sample: Values = vec![(self.p.clone(), sample.clone())];
        if self.offer_between_the_ends(i, &f, &at_sample, false, true)? {
            return Ok(());
        }
        if expected.is_some() && self.has_half_powers() && part == 0 && self.legendre_candidates(i, false)? {
            return Ok(());
        }
        let cell: Cell = self.states[i].cell.clone();
        if let Some((s, forward, backward)) = self.substitution(&cell)? {
            let g: Basic = xr(&self.f, &[(self.p.clone(), forward.clone())])?;
            let at: Basic = xr(&backward, &[(self.p.clone(), sample.clone())])?;
            let inside: Option<Vec<(Basic, i32)>> = match expected {
                None => None,
                Some(expected) => self.symbolic_inside(&g, &[], &s, &at, expected)?,
            };
            if let Some(inside) = inside {
                let back: (Basic, Basic) = (s.clone(), backward.clone());
                let own: Option<Basic> = self.own_antiderivative(&g)?;
                if self.offer_limit_values(i, own, &[], Some(&inside), None, Some(&back))? {
                    return Ok(());
                }
                if let Some(shared) = self.shared_antiderivative()? {
                    let moved: Basic = xr(&shared, &[(self.p.clone(), forward.clone())])?;
                    if self.offer_limit_values(i, Some(moved), &[], Some(&inside), None, Some(&back))? {
                        return Ok(());
                    }
                }
            }
        }
        // the values of the other cells, the nearest first, before the relations of the cell are given to the
        // solvers
        for value in self.known_values(i) {
            if self.offer(i, &value)? {
                return Ok(());
            }
        }
        let inside: Option<Vec<(Basic, i32)>> = match expected {
            None => None,
            Some(expected) => {
                let f: Basic = self.f.clone();
                let p: Basic = self.p.clone();
                self.symbolic_inside(&f, &within, &p, &sample, expected)?
            }
        };
        if inside.is_some() {
            let shared: Option<Basic> = self.shared_antiderivative()?;
            if self.offer_limit_values(i, shared, &within, inside.as_deref(), None, None)? {
                return Ok(());
            }
        }
        if self.has_essential_singularity() {
            // an exponential whose exponent has a pole: the integral by the
            // methods in the cell, where the sign of the coefficient of the
            // pole is known (the bug: x*exp(2*a/x**3) over (0, 2) had no
            // value for a < 0, which the methods give under a < 0 at once,
            // the antiderivative having no limit at 0 in its forms)
            let in_cell: Option<Basic> = {
                let this: &ParameterCases = self;
                this.timed.attempt(4.0, || this.methods_in_cell(i))?.flatten()
            };
            if let Some(in_cell) = in_cell {
                self.offer(i, &in_cell)?;
            }
        }
        Ok(())
    }

    /// The binomial cubics `c*x**3 + alpha*p + beta` among the polynomials
    /// of the line, with rational `c`, `alpha` and `beta`
    /// (`_binomial_cubics`).
    pub(super) fn binomial_cubics(&self) -> PolyResult<Vec<BinomialCubic>> {
        let rational = |e: &Basic| -> Option<Rat> { e.as_rational().filter(|_| e.is_number_node()).cloned() };
        let mut found: Vec<BinomialCubic> = Vec::new();
        for polynomial in &self.line.polynomials {
            let cubic = soft((|| -> PolyResult<Option<BinomialCubic>> {
                let moved: Basic = xr(polynomial, &[(self.q.clone(), self.p.clone())])?;
                let poly = crate::polys::polytools::Poly::new(&moved, std::slice::from_ref(&self.x))?;
                if poly.degree(0)? != 3 || poly.nth(&[2])? != Basic::zero() || poly.nth(&[1])? != Basic::zero() {
                    return Ok(None);
                }
                let (lead, constant) = (poly.nth(&[3])?, poly.nth(&[0])?);
                let inner = crate::polys::polytools::Poly::new(&constant, std::slice::from_ref(&self.p))?;
                let (alpha, beta) = (inner.nth(&[1])?, inner.nth(&[0])?);
                let (Some(lead), Some(alpha), Some(beta)) = (rational(&lead), rational(&alpha), rational(&beta)) else {
                    return Ok(None);
                };
                if inner.degree(0)? != 1 {
                    return Ok(None);
                }
                Ok(Some(BinomialCubic {
                    lead,
                    constant,
                    alpha,
                    beta,
                }))
            })())?
            .flatten();
            if let Some(cubic) = cubic {
                found.push(cubic);
            }
        }
        Ok(found)
    }

    /// The candidates of Legendre's reduction for a binomial cubic `c*x**3 +
    /// alpha*p + beta` under a square root (`c`, `alpha` and `beta`
    /// rational), which has no factor over the rational functions of the
    /// parameter: in a cell of the line its constant term keeps its sign
    /// `sigma`, the real root is `sigma*r` with the positive `r =
    /// (sigma*(-(alpha*p + beta)/c))**(1/3)`, and in the symbol `r` the
    /// cubic is `c*(x - sigma*r)*(x**2 + sigma*r*x + r**2)`, one real root
    /// and a complex pair, whose position against the range the relations
    /// of the cell decide (Byrd–Friedman 240, 241; the bug: `1/sqrt(t**3 -
    /// a)` over `(2, 3)` came back unevaluated for `a < 27`, the cubic having
    /// no root [`crate::integrals::elliptic::elliptic_integral`] could
    /// order) (`_cube_root_candidates`); each offered to the cell (with
    /// `granted`, as the candidates of Legendre's reduction of
    /// [`Self::legendre_candidates`], each step under its own quarter of the
    /// limit); `true` when the offers end.
    fn cube_root_candidates(&mut self, i: usize, granted: bool) -> PolyResult<bool> {
        use crate::core::relational as rl;
        let sample: Basic = self.states[i].cell.samples[0].clone();
        let rational = |e: &Basic| -> Option<Rat> { e.as_rational().filter(|_| e.is_number_node()).cloned() };
        for (
            number,
            BinomialCubic {
                lead,
                constant,
                alpha,
                beta,
            },
        ) in self.binomial_cubics()?.into_iter().enumerate()
        {
            let cube: Basic =
                crate::core::mul::neg(&crate::core::mul::div(&constant, &Basic::from_rational(lead.clone()))?)?;
            let at: Basic = self.at(&cube, &sample)?;
            let Some(at_value) = rational(&at) else {
                continue;
            };
            if at_value == Rat::ZERO {
                continue;
            }
            let sigma: Rat = if at_value > Rat::ZERO { Rat::ONE } else { -Rat::ONE };
            let key: Basic = crate::core::mul::mul(&[Basic::from_rational(sigma.clone()), cube.clone()])?;
            let made: Basic = fresh("r", &[(Predicate::positive, true)]);
            let r: Basic = self.cube_roots.entry(key).or_insert(made).clone();
            let r3: Basic = crate::core::power::pow(&r, &super::int(3))?;
            // forward = (-lead*sigma*r**3 - beta)/alpha
            let forward: Basic = crate::core::mul::div(
                &crate::core::add::sub(
                    &crate::core::mul::mul(&[Basic::from_rational(-(&lead * &sigma)), r3.clone()])?,
                    &Basic::from_rational(beta.clone()),
                )?,
                &Basic::from_rational(alpha.clone()),
            )?;
            // the cell in r: sigma*r**3 = cube is linear in the parameter (the bounds at the cubes of rational
            // numbers are linear in r)
            let slope: Rat = &sigma * &(-(&alpha / &lead));
            let mut bounds: Vec<Basic> = Vec::new();
            let cell: Cell = self.states[i].cell.clone();
            for (bound, above) in [(cell.lower.as_ref(), true), (cell.upper.as_ref(), false)] {
                let Some(bound) = bound else {
                    continue;
                };
                let increasing: bool = (slope > Rat::ZERO) == above;
                let limit_: Basic =
                    crate::core::mul::mul(&[Basic::from_rational(sigma.clone()), self.at(&cube, bound)?])?;
                if let Some(root) = rational_cube_root(&limit_) {
                    let root: Basic = Basic::from_rational(root);
                    bounds.push(if increasing {
                        rl::gt(&r, &root)?
                    } else {
                        rl::lt(&r, &root)?
                    });
                } else if is(&limit_, Predicate::positive) == Some(true) {
                    bounds.push(if increasing {
                        rl::gt(&r3, &limit_)?
                    } else {
                        rl::lt(&r3, &limit_)?
                    });
                }
            }
            let g: Basic = self.at(&self.f, &forward)?;
            let (x, a, b) = (self.x.clone(), self.a.clone(), self.b.clone());
            if granted {
                self.legendre_step();
            }
            let root: Basic = crate::core::power::pow(
                &crate::core::mul::mul(&[Basic::from_rational(sigma.clone()), cube.clone()])?,
                &Basic::from_rational(crate::numbers::rat(1, 3)),
            )?;
            let back: [(Basic, Basic); 1] = [(r.clone(), root)];
            let settled: std::cell::Cell<bool> = std::cell::Cell::new(false);
            let candidate: Option<Basic> = self.reduction((self.states[i].index, number + 1), || {
                let Some(reduced) = crate::integrals::elliptic::elliptic_integral(&g, &x, &a, &b, &bounds)? else {
                    return Ok(None);
                };
                settled.set(reduced.settled);
                if is_true_b(&reduced.condition) {
                    return Ok(Some(xr(&reduced.value, &back)?));
                }
                if !only_inequations(&reduced.condition) {
                    return Ok(None);
                }
                // (off isolated points of the cell, as above)
                // (the points as values of the parameter: Ne(a, 10 - 6*sqrt(3)) for Ne((-a)**(1/3), -1 + sqrt(3)))
                let mut off: Vec<Basic> = Vec::new();
                for part in conjuncts(&reduced.condition) {
                    off.push(crate::solvers::transcendental::parameter_condition(&xr(&part, &back)?)?);
                }
                let off: Basic = crate::core::logic::and_(&off);
                Ok(Some(unevaluated_piecewise(&[(xr(&reduced.value, &back)?, off)])))
            })?;
            self.as_settled(candidate.as_ref(), settled.get());
            if let Some(candidate) = candidate {
                if granted {
                    // (a candidate of Legendre's reduction, its check under a step of its own)
                    self.note_reduction(&candidate);
                    self.legendre_step();
                }
                if self.offer(i, &candidate)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The candidates for the value at a cut at which no value of a
    /// neighbouring cell is defined: the antiderivative of `log(P)*R` by
    /// parts at the cut ([`crate::integrals::logarithmic::logarithm_times_rational`])
    /// between the ends and the singular points inside the range, then the
    /// limits at the cut of the values of the neighbouring cells (the bug:
    /// `log(t**2 - a*t + 1)/(t + 1)**2` over `(0, oo)` at `a = 2`, where the
    /// values of both neighbours divide by zero, had `2*Subs(Derivative(hyper((1,
    /// 2), (_beta + 1,), -1), _beta), _beta, 1) - 1 + log(2)`, the value of
    /// the methods on the integral at the cut, which has no number and was
    /// not checked: it is 0) (`_cut_candidates`); each offered to the cell.
    fn cut_candidates(&mut self, i: usize, cut: &Basic) -> PolyResult<()> {
        let g: Basic = self.at(&self.f, cut)?;
        if !has_nan_or_zoo(&g) && self.offer_between_the_ends(i, &g, &Vec::new(), true, true)? {
            return Ok(());
        }
        let inside: Option<Vec<Basic>> = self.states[i].inside.get(cut).cloned();
        if let Some(inside) = inside {
            if !has_nan_or_zoo(&g) {
                let mut placed: Vec<(Basic, Point)> = Vec::new();
                for r in &inside {
                    if let Some(number) = mpf(r) {
                        placed.push((r.clone(), number));
                    }
                }
                if placed.len() == inside.len() {
                    placed.sort_by(|u, v| point_order(&u.1, &v.1));
                    let ordered: Vec<(Basic, i32)> = placed.into_iter().map(|(r, _)| (r, 0)).collect();
                    let nothing: Values = Vec::new();
                    let x: Basic = self.x.clone();
                    let big_f: Option<Basic> = self
                        .timed
                        .attempt(8.0, || {
                            crate::integrals::logarithmic::logarithm_times_rational(&g, &x, None)
                        })?
                        .flatten();
                    if self.offer_limit_values(i, big_f, &[], Some(&ordered), Some(&nothing), None)? {
                        return Ok(());
                    }
                }
            }
        }
        let index: usize = self.states[i].index;
        let mut order: Vec<usize> = (0..self.states.len()).collect();
        order.sort_by_key(|j| (self.states[*j].index as i64 - index as i64).abs());
        for j in order {
            let Some(value) = self.states[j].value.clone() else {
                continue;
            };
            if j == i || (self.states[j].index as i64 - index as i64).abs() != 1 {
                continue;
            }
            if has_head(&value, &|h| {
                matches!(
                    h,
                    Head::Function(Function::EllipticF) | Head::Function(Function::EllipticPi)
                )
            }) {
                // (a value of Legendre's reduction with incomplete integrals: its limit at a cut is not found, and
                // took the time of two steps at every cut)
                continue;
            }
            let direction: &str = if self.states[j].index < index { "-" } else { "+" };
            let p: Basic = self.p.clone();
            let found: Option<Basic> = self
                .timed
                .attempt(8.0, || crate::core::limits::limit(&value, &p, cut, direction))?;
            if let Some(found) = found {
                if is(&found, Predicate::finite) == Some(true)
                    && !has_head(&found, &|h| matches!(h, Head::Limit))
                    && !has_infinity(&found)
                    && self.offer(i, &found)?
                {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// The infinity to which the integral diverges at a cut of the line at
    /// which the integrand keeps one sign, `oo` or `-oo`, or one imaginary
    /// direction, `oo*I` or `-oo*I` (the principal root of a negative
    /// radicand): every polynomial the integrand at the cut is built from has
    /// its real zeros of the range among the nodes, and between them (at the
    /// middle of each piece) the integrand has that direction; `None`
    /// otherwise (`1/x` over `(-1, 1)`) (`_signed_divergence`).
    fn signed_divergence(&self, cut: &Basic) -> OptR {
        let g: Basic = self.at(&self.f, cut)?;
        let (Some(lo), Some(hi)) = (mpf(&self.a), mpf(&self.b)) else {
            return Ok(None);
        };
        if has_nan_or_zoo(&g) {
            return Ok(None);
        }
        let Some(parts_found) = crate::integrals::parameterline::singular_polynomials(&g, &self.x, None, false)? else {
            return Ok(None);
        };
        let mut zeros: Vec<Point> = Vec::new();
        for u in parts_found.0.iter().chain(parts_found.1.iter()) {
            if !u.has(&self.x) {
                continue;
            }
            let Some(roots) = soft(crate::polys::complexrootof::real_roots(u, Some(&self.x), true))? else {
                return Ok(None);
            };
            for r in roots {
                let Some(number) = mpf(&r) else {
                    return Ok(None);
                };
                if lo.less(&number) && number.less(&hi) {
                    zeros.push(number);
                }
            }
        }
        zeros.sort_by(point_order);
        let mut nodes: Vec<Point> = vec![lo];
        nodes.extend(zeros);
        nodes.push(hi);
        let mut signs: BTreeSet<usize> = BTreeSet::new();
        let tiny: Rat = tolerance();
        for window in nodes.windows(2) {
            let (lower, upper) = (&window[0], &window[1]);
            let middle: Rat = match (lower, upper) {
                (Point::Finite(l), Point::Finite(u)) => {
                    let (l, u) = (to_rat(l), to_rat(u));
                    if &u - &l < tiny {
                        continue;
                    }
                    (&l + &u) / Rat::from(crate::numbers::Int::from(2u8))
                }
                (Point::Finite(l), _) => to_rat(l) + Rat::ONE,
                (_, Point::Finite(u)) => to_rat(u) - Rat::ONE,
                _ => Rat::ZERO,
            };
            let Some(at) = soft(crate::core::subs::subs(&g, &self.x, &Basic::from_rational(middle)))? else {
                return Ok(None);
            };
            let Some(value) = numeric_value(&at, crate::numeric::dps_to_prec(30)) else {
                return Ok(None);
            };
            let (real, imaginary) = parts(&value);
            let (real, imaginary) = (super::to_f64(&real), super::to_f64(&imaginary));
            if !real.is_finite() || !imaginary.is_finite() {
                return Ok(None);
            }
            if imaginary == 0.0 && real != 0.0 {
                signs.insert(if real > 0.0 { 0 } else { 2 });
            } else if real == 0.0 && imaginary != 0.0 {
                signs.insert(if imaginary > 0.0 { 1 } else { 3 });
            } else {
                return Ok(None);
            }
        }
        if signs.len() != 1 {
            return Ok(None);
        }
        let infinity: Basic = Basic::oo();
        let imaginary: Basic = crate::core::mul::mul(&[infinity.clone(), Basic::imaginary_unit()])?;
        let directions: [Basic; 4] = [
            infinity.clone(),
            imaginary.clone(),
            crate::core::mul::neg(&infinity)?,
            crate::core::mul::neg(&imaginary)?,
        ];
        Ok(Some(directions[*signs.iter().next().expect("one sign")].clone()))
    }

    fn defined_at(&self, value: &Basic, cut: &Basic) -> bool {
        let Ok(at) = self.at(value, cut) else {
            return false;
        };
        if !crate::core::assumptions::is_number(&at) || has_infinity(&at) {
            return false;
        }
        if is(&at, Predicate::finite) == Some(true) {
            return true;
        }
        // (an elliptic integral at numbers does not say that it is finite: its number does)
        let Some(number) = numeric_value(&at, crate::numeric::dps_to_prec(20)) else {
            return false;
        };
        let (re, im) = parts(&number);
        super::to_f64(&re).is_finite() && super::to_f64(&im).is_finite()
    }

    /// The offers of candidates to a cell (`offers`, which gives the cell its
    /// value), after which the cell is one which the time cut short when a
    /// step of it did not have its time, or the cell its turn; whether a
    /// value was found (`_settle`).
    fn settling(&mut self, i: usize, offers: impl FnOnce(&mut ParameterCases) -> PolyResult<()>) -> PolyResult<bool> {
        let cuts: usize = self.timed.cuts.get();
        offers(self)?;
        if self.states[i].value.is_some() {
            return Ok(true);
        }
        if self.timed.cuts.get() > cuts || self.timed.spent() {
            self.states[i].cut = true;
        }
        Ok(false)
    }

    /// Offers the candidates in turn; whether a value was found (`_settle`).
    fn settle(&mut self, i: usize, candidates: &[Basic]) -> PolyResult<bool> {
        self.settling(i, |this| {
            for candidate in candidates {
                if this.offer(i, candidate)? {
                    break;
                }
            }
            Ok(())
        })
    }

    /// The cells which the time cut short, taken up again where they stopped
    /// before they are left without a value: the cells nearest to their value
    /// first (a candidate confirmed at the most samples), the checks which
    /// were cut go on from the sample they had reached, with an eighth of the
    /// time limit in all beyond the time of the cells when that is spent;
    /// then (`first`: the cells of Legendre's reduction) the candidates
    /// again, those found being kept, within the time of the cells (the bug:
    /// the cell `a > 1` of `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` was
    /// lost on a loaded machine with its value found and confirmed at two
    /// samples, the third running out of the time of the cells) (`_resume`).
    fn resume(&mut self, intervals: &[usize], first: bool) -> PolyResult<()> {
        let Some(timeout) = timeout() else {
            return Ok(());
        };
        let mut unfinished: Vec<usize> = intervals
            .iter()
            .copied()
            .filter(|i| self.states[*i].value.is_none() && self.states[*i].cut)
            .collect();
        unfinished.sort_by_key(|i| std::cmp::Reverse(self.states[*i].progress()));
        for i in unfinished {
            for candidate in self.states[i].pending.clone() {
                if self.timed.allowance(timeout) <= 0.0 && self.timed.spent() {
                    break;
                }
                let begun: (f64, f64) = self.timed.overdraw(timeout);
                let agreed: bool = self.agrees(i, &candidate)?;
                self.timed.overdrawn(begun);
                if agreed {
                    self.states[i].value = Some(candidate);
                    break;
                }
            }
            if self.states[i].value.is_none() && first && self.states[i].pending.is_empty() {
                self.settling(i, |this| this.interval_candidates(i, 1))?;
            }
        }
        Ok(())
    }

    fn known_values(&self, but: usize) -> Vec<Basic> {
        let index: usize = self.states[but].index;
        let mut order: Vec<usize> = (0..self.states.len()).collect();
        order.sort_by_key(|j| (self.states[*j].index as i64 - index as i64).abs());
        let mut found: Vec<Basic> = Vec::new();
        for j in order {
            if j == but {
                continue;
            }
            if let Some(value) = &self.states[j].value {
                if !found.contains(value) {
                    if off_isolated_points(value) {
                        // the points off which it holds are known in its own
                        // cell only: in another one the samples would confirm
                        // it with no case at the points where it has no value
                        continue;
                    }
                    found.push(value.clone());
                }
            }
        }
        found
    }

    /// The values of the methods on the whole line (`generic`) as
    /// candidates for the cells, with their principal forms; under the time
    /// limit divided by `share` when one is given (the limit of `generic`
    /// itself otherwise). Their time is not that of the cells, which keep a
    /// quarter of the limit for the checks of these values and for the cuts
    /// (`_whole_line`).
    fn whole_line(&mut self, generic: &mut dyn FnMut() -> OptCV, share: Option<f64>) -> PolyResult<Vec<Basic>> {
        let before: f64 = clock();
        let found: Option<ConditionalValue> = match (share, timeout()) {
            (Some(share), Some(timeout)) => crate::timeout::attempt_within(Some(timeout / share), generic)?.flatten(),
            _ => generic()?,
        };
        // (and a quarter of the limit to check its values in the cells, and for the cuts)
        self.timed.account_elsewhere(before);
        match &found {
            None => Ok(Vec::new()),
            Some(found) => with_principal_forms(&value_branches(&found.value)?),
        }
    }

    /// The cases of the parameter: a value in every cell where one is found
    /// and confirmed, none where the integral diverges; `None` when no
    /// interval of the line has a value. The values of the methods on the
    /// whole line (`generic`, run only when a cell is left without a value)
    /// are candidates in every cell, as are the values of the other cells;
    /// the value at a cut is that of a neighbouring cell when it holds
    /// there, or the integral at the cut (`complete`).
    pub(super) fn complete(&mut self, generic: &mut dyn FnMut() -> OptCV) -> OptCV {
        if !crate::settings::settings().numerical_checks {
            return Ok(None);
        }
        self.classify()?;
        let intervals: Vec<usize> = (0..self.states.len())
            .filter(|i| self.states[*i].cell.point.is_none() && self.states[*i].divergent == Some(false))
            .collect();
        let points: Vec<usize> = (0..self.states.len())
            .filter(|i| self.states[*i].cell.point.is_some() && self.states[*i].divergent == Some(false))
            .collect();
        if intervals.is_empty() && (points.is_empty() || !self.only_on_cuts()) {
            return Ok(None);
        }
        let first: bool = self.legendre_first();
        for &i in &intervals {
            if self.timed.spent() {
                // (not begun: taken up again like the cells which were cut short)
                self.states[i].cut = true;
                continue;
            }
            self.settling(i, |this| this.interval_candidates(i, if first { 1 } else { 0 }))?;
        }
        // (before the reduction is taken to have nothing for a cell, and before the values of the other cells and of
        // the methods on the whole line are offered to a cell whose own candidate waits for the end of its check:
        // the form of a case is that of a free machine)
        self.resume(&intervals, first)?;
        if first && !self.reduced() {
            // (no cell has a value of Legendre's reduction: the other candidates)
            for &i in &intervals {
                if self.timed.spent() {
                    break;
                }
                if self.states[i].value.is_none() {
                    self.settling(i, |this| this.interval_candidates(i, 2))?;
                }
            }
        }
        // the square root of a binomial cubic, which has no rational factor, beside a monomial: the methods on the
        // whole line have their short forms in a moment or not at all (gamma functions for 1/sqrt(t**3 + a) over
        // (0, oo) in half a second, nothing for 1/sqrt(t**3 - a) over (1, oo) in forty), and the reduction at the
        // real cube root has the cells they leave: an eighth of the limit for them, not the half which the cells
        // without another method wait for (the bug: 1/sqrt(t**3 - a) over (1, oo) and t/sqrt(t**3 - a) over (2,
        // 3) took forty seconds of a limit of thirty, fifteen of them in the methods on the whole line, which gave
        // nothing)
        let cubic: bool = !first && self.has_half_powers() && !self.binomial_cubics()?.is_empty();
        if intervals.iter().any(|i| self.states[*i].value.is_none()) && !(first && self.reduced()) {
            let branches: Vec<Basic> = self.whole_line(generic, if cubic { Some(8.0) } else { None })?;
            for &i in &intervals {
                if self.states[i].value.is_none() {
                    let mut candidates: Vec<Basic> = branches.clone();
                    candidates.extend(self.known_values(i));
                    self.settle(i, &candidates)?;
                }
            }
        }
        if intervals.iter().any(|i| self.states[*i].value.is_none()) && self.has_half_powers() && !first {
            // at the real cube root of the constant term of the cubic (an eighth of the limit for each cell,
            // whatever the methods on the whole line took: the reduction takes a second)
            for &i in &intervals {
                if self.states[i].value.is_none() {
                    self.timed.grant(8.0);
                    self.settling(i, |this| this.cube_root_candidates(i, false).map(|_| ()))?;
                }
            }
        }
        self.resume(&intervals, false)?;
        for &i in &points {
            let Some(cut) = self.states[i].cell.point.clone() else {
                continue;
            };
            // (the value of a neighbour at a cut is checked in a moment: the cuts are not left out because the
            // cells took long)
            self.timed.grant(16.0);
            if first {
                // (the integral at the cut is the method there, a Legendre reduction at numbers: its step whole)
                self.timed.grant(8.0);
            }
            // (a value of a neighbouring cell which is defined at the cut as it is written: 2*sqrt(-a)*atan(1/
            // sqrt(-a)) has the limit 0 at a = 0 and no value there)
            // (nor a value of Legendre's reduction where it is the method of the cells: at a cut a pole or an end
            // meets a root of the radicand, the value written for the cell divides by zero or takes the logarithm
            // of zero there behind hidden zeros, and the substitution, which resolves them, does not end; the
            // integral at the cut is computed)
            let defined: Vec<Basic> = self
                .known_values(i)
                .into_iter()
                .filter(|value| !(first && self.legendre.contains(value)) && self.defined_at(value, &cut))
                .collect();
            if self.settle(i, &defined)? || self.timed.spent() {
                continue;
            }
            if self.settling(i, |this| this.cut_candidates(i, &cut))? || self.timed.spent() {
                continue;
            }
            let g: Basic = self.at(&self.f, &cut)?;
            if first
                && self.settling(i, |this| {
                    if let Some(value) = this.reduction_at_number(&g)? {
                        this.offer(i, &value)?;
                    }
                    Ok(())
                })?
            {
                continue;
            }
            let (x, a, b) = (self.x.clone(), self.a.clone(), self.b.clone());
            let direct = self
                .timed
                .attempt(8.0, || conditional_integral(&g, &x, &a, &b, &[], false, false, false))?
                .flatten();
            if let Some(direct) = direct {
                if is_true_b(&direct.condition) {
                    if first {
                        self.timed.grant(16.0);
                    }
                    self.settle(i, std::slice::from_ref(&direct.value))?;
                }
            }
        }
        for i in 0..self.states.len() {
            // a cut at which the integral of a root diverges to a signed infinity (a rational integrand keeps its
            // unevaluated integral there, as before: 1/(t**2 - a) over (0, 1) at a = 1)
            let Some(cut) = self.states[i].cell.point.clone() else {
                if self.states[i].divergent == Some(true)
                    && self.states[i].value.is_none()
                    && self.has_essential_singularity()
                {
                    // an interval in which an exponential grows faster than
                    // every power at a pole of its exponent: the signed
                    // infinity, as the methods give it under the condition of
                    // the cell (the bug: exp(-a**2/t) over (-1, 1) lost its
                    // value oo off a = 0 when the line took the exponentials
                    // of rational functions)
                    self.states[i].value = self.exponential_infinity(i)?;
                }
                continue;
            };
            if self.states[i].divergent == Some(true) && is_rational_number(&cut) && self.has_half_powers() {
                self.states[i].value = self.signed_divergence(&cut)?;
            }
        }
        if !first {
            self.unify_lengths(&intervals)?;
        }
        self.unify_signs(&intervals)?;
        self.unify_moduli(&intervals)?;
        let mut groups: Vec<(Basic, Vec<usize>)> = Vec::new();
        for state in &self.states {
            let Some(value) = &state.value else {
                continue;
            };
            match groups.iter_mut().find(|(v, _)| v == value) {
                Some((_, indices)) => indices.push(state.index),
                None => groups.push((value.clone(), vec![state.index])),
            }
        }
        if groups.is_empty() || (!intervals.is_empty() && intervals.iter().all(|i| self.states[*i].value.is_none())) {
            // (nothing, or the cuts alone: the methods on the whole line have the value under their own
            // condition, or nothing has)
            return Ok(None);
        }
        if groups.len() == 1 && groups[0].1.len() == self.states.len() {
            return Ok(Some(ConditionalValue::new(groups[0].0.clone(), true_b())));
        }
        // the cells in which the integral converges and which are left without a value: named, each with the
        // unevaluated integral, by the caller which gives the cases (which cells have their value may change with
        // the time the machine leaves them: the cases which are given do not)
        for i in 0..self.states.len() {
            if self.states[i].value.is_none() && self.states[i].divergent == Some(false) {
                let open: Basic = self.condition(&[self.states[i].index])?;
                self.timed.open_cells.push(open);
            }
        }
        let mut pairs_found: Vec<(Basic, Basic)> = Vec::new();
        for (value, indices) in &groups {
            let mut value: Basic = value.clone();
            let mut condition: Basic = self.condition(indices)?;
            let exceptional: Vec<Basic> = self.exceptional_points(&value);
            let known: bool = self.settled_values.contains(&value);
            if !exceptional.is_empty() {
                // a value which holds off isolated points of its cells: the points leave the condition of the case
                // and are cases of their own, before it, with the integral at the point (the unevaluated one when
                // it is not found)
                value = value.args()[0].args()[0].clone();
                let mut parts_found: Vec<Basic> = vec![condition];
                for point in &exceptional {
                    parts_found.push(crate::core::relational::ne(&self.p, point)?);
                }
                condition = crate::core::logic::and_(&parts_found);
                for point in &exceptional {
                    let at: Basic = crate::core::relational::eq(&self.p, point)?;
                    match self.at_exceptional_point(point)? {
                        None => self.timed.open_cells.push(at),
                        Some(found) => pairs_found.push((found, at)),
                    }
                }
            }
            if known {
                // (as it is, and as piecewise() writes it behind the cases of
                // the points)
                let plain: Basic = self.condition(indices)?;
                self.settled.extend([condition.clone(), plain]);
            }
            pairs_found.push((value, condition));
        }
        if pairs_found.len() == 1 {
            let (value, condition) = pairs_found.remove(0);
            return Ok(Some(ConditionalValue::new(value, condition)));
        }
        let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
        Ok(Some(ConditionalValue::new(
            unevaluated_piecewise(&pairs_found),
            crate::core::logic::or_(&conditions),
        )))
    }

    /// The value of another cell in place of one which is at least five times
    /// as long (not of one which is a little longer: the real logarithms of
    /// `1/(t**2 - a)` for `a > 1` stay beside the shorter
    /// `atan(1/sqrt(-a))/sqrt(-a)` of `a < 0`), when it agrees with the
    /// quadrature in the cell too (the quadratures are kept): which of its
    /// candidates a cell takes depends on the time it has (the bug: `(t +
    /// 1)/(sqrt(a - t**2)*(t**2 + 1))` over `(0, 3)` had one value for `a >
    /// 0` with a time limit of 30 seconds, and with 90 a second one for `a >
    /// 9` in fourth roots, ten times as long) (`_unify_lengths`).
    fn unify_lengths(&mut self, intervals: &[usize]) -> PolyResult<()> {
        for &i in intervals {
            let Some(current) = self.states[i].value.clone() else {
                continue;
            };
            let length: i64 = super::ops(&current)?;
            let mut others: Vec<(i64, Basic)> = Vec::new();
            for value in self.known_values(i) {
                others.push((super::ops(&value)?, value));
            }
            others.sort_by_key(|(count, _)| *count);
            for (count, value) in others {
                if 5 * count > length {
                    break;
                }
                let here: Values = vec![(self.p.clone(), self.states[i].cell.samples[0].clone())];
                if real_form(&current, &here)? && !real_form(&value, &here)? {
                    // (real logarithms are not given up for an arctangent at
                    // imaginary numbers)
                    continue;
                }
                if self.agrees(i, &value)? {
                    self.states[i].value = Some(value);
                    break;
                }
            }
        }
        Ok(())
    }

    /// One value with `log(Abs(u))` for the cells whose real values differ by
    /// the signs of the arguments of their logarithms: one case for `log(2 -
    /// sqrt(a))` and `log(sqrt(a) - 2)` (`_unify_moduli`).
    fn unify_moduli(&mut self, intervals: &[usize]) -> PolyResult<()> {
        let mut cells: Vec<(usize, Basic)> = Vec::new();
        for &i in intervals {
            let Some(value) = self.states[i].value.clone() else {
                continue;
            };
            if real_form(&value, &vec![(self.p.clone(), self.states[i].cell.samples[0].clone())])? {
                cells.push((i, value));
            }
        }
        for (i, value) in common_moduli(&cells)? {
            self.states[i].value = Some(value);
        }
        Ok(())
    }

    /// One value for the cells of an integrand with an exponential whose
    /// values differ by the sign in a logarithm of the parameter, with
    /// `log(Abs(a))`, when it agrees with the quadrature in each of them:
    /// `Ei(a) - log(Abs(a)) - EulerGamma` for `(exp(a*t) - 1)/t` over `(0,
    /// 1)` is the value for `a < 0` and for `a > 0` (the bug: it came in two
    /// cases, with `log(-a)` and `log(a)`) (`_unify_signs`).
    fn unify_signs(&mut self, intervals: &[usize]) -> PolyResult<()> {
        if !super::has_function(&self.f, &[Function::Exp]) {
            return Ok(());
        }
        let valued: Vec<usize> = intervals
            .iter()
            .copied()
            .filter(|i| self.states[*i].value.is_some())
            .collect();
        if valued
            .iter()
            .all(|i| self.states[*i].value == self.states[valued[0]].value)
        {
            return Ok(());
        }
        let negative: Basic = crate::core::mul::neg(&self.p)?;
        let p: Basic = self.p.clone();
        let of_the_parameter = |node: &Basic| {
            matches!(node.head(), Head::Function(Function::Log)) && (node.args()[0] == p || node.args()[0] == negative)
        };
        let absolute = |node: &Basic| -> R {
            crate::functions::elementary::exponential::log(&crate::functions::elementary::complexes::abs_(
                &node.args()[0],
            )?)
        };
        for &i in &valued {
            let Some(current) = self.states[i].value.clone() else {
                continue;
            };
            if !super::has_function(&current, &[Function::Log]) {
                continue;
            }
            let value: Basic = super::replace_where(&current, &of_the_parameter, &absolute)?;
            if value == current {
                continue;
            }
            let mut holds: bool = true;
            for &other in &valued {
                if !self.agrees(other, &value)? {
                    holds = false;
                    break;
                }
            }
            if holds {
                for &other in &valued {
                    self.states[other].value = Some(value.clone());
                }
                return Ok(());
            }
        }
        Ok(())
    }

    /// Legendre's reduction of the integrand `g` at a number of the
    /// parameter: where it is the method of the cells, the others are not
    /// tried before it (they spent most of the time of `sqrt(t**3 - a)/(t +
    /// 2)**3` over `(1, oo)` at the cuts `-8` and `1` and the two exceptional
    /// points, and found nothing) (`_reduction_at_number`).
    fn reduction_at_number(&self, g: &Basic) -> OptR {
        let found: Option<ConditionalValue> = self
            .timed
            .attempt(8.0, || {
                crate::integrals::elliptic::elliptic_integral(g, &self.x, &self.a, &self.b, &[])
            })?
            .flatten();
        Ok(found
            .filter(|found| is_true_b(&found.condition))
            .map(|found| found.value))
    }

    /// The numbers `c` of a value which is the one branch of a `Piecewise`
    /// under conditions `Ne(p, c)` alone (a value of Legendre's reduction
    /// which holds off isolated points of its cell); none for any other value
    /// (`_exceptional_points`).
    fn exceptional_points(&self, value: &Basic) -> Vec<Basic> {
        if !off_isolated_points(value) {
            return Vec::new();
        }
        let mut points: Vec<Basic> = Vec::new();
        for part in conjuncts(&value.args()[0].args()[1]) {
            let (lhs, rhs) = (&part.args()[0], &part.args()[1]);
            let point: &Basic = if *lhs == self.p { rhs } else { lhs };
            if (*lhs != self.p && *rhs != self.p) || !point.free_symbols().is_empty() {
                return Vec::new();
            }
            points.push(point.clone());
        }
        points
    }

    /// The real zeros of the polynomials of the line at the number `point`
    /// of the parameter (not a rational one: their coefficients are algebraic
    /// numbers) in the closed range and strictly inside it, as numbers of
    /// thirty digits and more for the nodes of a quadrature; `None` when they
    /// are not found, a polynomial vanishes, or a zero is not told from an
    /// end of the range (`_singular_numbers`).
    fn singular_numbers(&self, point: &Basic) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
        let (Some(lo), Some(hi)) = (mpf(&self.a), mpf(&self.b)) else {
            return Ok(None);
        };
        let prec: usize = crate::numeric::dps_to_prec(40);
        let ten = |k: usize| -> Rat { Rat::ONE / Rat::from(crate::numbers::Int::from(10u8).pow(k)) };
        let (tiny, close): (Rat, Rat) = (ten(25), ten(20));
        let mut points: Vec<Basic> = Vec::new();
        for polynomial in &self.line.polynomials {
            let u: Basic = xr(polynomial, &[(self.q.clone(), point.clone())])?;
            if !u.has(&self.x) {
                if u == Basic::zero() {
                    return Ok(None);
                }
                continue;
            }
            let Some(by_power) = super::coefficients(&u, &self.x)? else {
                return Ok(None);
            };
            // (the leading coefficient first)
            let mut numbers: Vec<crate::core::evalf::Complex> = Vec::new();
            for c in by_power.iter().rev() {
                let Some(number) = numeric_value(c, prec) else {
                    return Ok(None);
                };
                numbers.push(number);
            }
            let vanishes = |z: &crate::core::evalf::Complex| -> bool {
                let (re, im) = parts(z);
                re == Real::ZERO && im == Real::ZERO
            };
            if numbers.first().map_or(true, vanishes) {
                return Ok(None);
            }
            let Some(zeros) = crate::polys::regularchains::solutions::polyroots_complex(&numbers, 200, 200, prec)
            else {
                return Ok(None);
            };
            for zero in &zeros {
                let (re, im) = parts(zero);
                let (re, im) = (to_rat(&re), to_rat(&im));
                // (1 + |re| + |im| for mpmath's 1 + |z|)
                if size(&im) > &tiny * &(Rat::ONE + size(&re) + size(&im)) {
                    continue;
                }
                let near: Option<&Basic> = [(&self.a, &lo), (&self.b, &hi)]
                    .into_iter()
                    .find(|(_, number)| match number {
                        Point::Finite(number) => size(&(&re - &to_rat(number))) < &close * &(Rat::ONE + size(&re)),
                        _ => false,
                    })
                    .map(|(end, _)| end);
                if let Some(end) = near {
                    // (a zero at the end for every value of the parameter: the
                    // bug: sqrt((t - 1)*(t**2 + a*t + 1))/(t + 2)**2 over (0,
                    // 1) had no value at the exceptional points 1 and -1)
                    if super::expand(&crate::core::subs::subs(&u, &self.x, end)?)? != Basic::zero() {
                        return Ok(None);
                    }
                    points.push(end.clone());
                    continue;
                }
                points.push(Basic::from_rational(re));
            }
        }
        points_in_range(&points, &self.a, &self.b)
    }

    /// The integral at an isolated value `point` of the parameter at which
    /// the value of its cell is not defined, by the methods on the integral
    /// at that number (an eighth of the time limit, whatever the cells took),
    /// confirmed by the quadrature there; `None` when it is not found (the
    /// bug: `sqrt(t**3 - a)/(t + 2)**3` over `(1, oo)` had no value at `a =
    /// 10 - 6*sqrt(3)` and `a = 10 + 6*sqrt(3)`, which the conditions of two
    /// cases left out inside their values) (`_at_exceptional_point`).
    fn at_exceptional_point(&mut self, point: &Basic) -> OptR {
        let g: Basic = self.at(&self.f, point)?;
        if has_nan_or_zoo(&g) {
            return Ok(None);
        }
        let Some((closed, inside)) = self.singular_numbers(point)? else {
            return Ok(None);
        };
        for by_reduction in [true, false] {
            if by_reduction && !self.legendre_first() {
                continue;
            }
            self.timed.grant(8.0);
            let candidate: Option<Basic> = if by_reduction {
                self.reduction_at_number(&g)?
            } else {
                self.timed
                    .attempt(8.0, || {
                        conditional_integral(&g, &self.x, &self.a, &self.b, &[], false, false, false)
                    })?
                    .flatten()
                    .filter(|direct| is_true_b(&direct.condition) && !super::is_unevaluated(&direct.value))
                    .map(|direct| direct.value)
            };
            let Some(value) = candidate else {
                continue;
            };
            self.timed.grant(16.0);
            let confirmed: Option<bool> = self.timed.attempt(8.0, || {
                let expected = quadrature(&g, &self.x, &self.a, &self.b, &inside, !closed.is_empty())?;
                Ok(match expected {
                    None => false,
                    Some(expected) => agrees(&value, expected, &Vec::new())? == Some(true),
                })
            })?;
            if confirmed == Some(true) {
                return Ok(Some(value));
            }
        }
        Ok(None)
    }
}

/// The order of two points of the extended real line.
fn point_order(u: &Point, v: &Point) -> std::cmp::Ordering {
    if u.less(v) {
        std::cmp::Ordering::Less
    } else if v.less(u) {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

/// The rational cube root of a positive rational number which is a cube
/// (`_rational_cube_root`).
fn rational_cube_root(q: &Basic) -> Option<Rat> {
    let value: &Rat = q.as_rational().filter(|_| q.is_number_node())?;
    if crate::numbers::numer(value) <= crate::numbers::Int::ZERO {
        return None;
    }
    let three: crate::numbers::Int = crate::numbers::Int::from(3u8);
    let (numerator, exact) = crate::core::intfunc::integer_nthroot(&crate::numbers::numer(value), &three).ok()?;
    let (denominator, exact_) = crate::core::intfunc::integer_nthroot(&crate::numbers::denom(value), &three).ok()?;
    if exact && exact_ {
        Some(Rat::from(numerator) / Rat::from(denominator))
    } else {
        None
    }
}

/// The zeros in `x` of polynomials of degree at most two with parameters in
/// their coefficients, by the formulas; `None` when one has a higher degree
/// (`_formula_zeros`).
fn formula_zeros(polynomials: &[Basic], x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut points: Vec<Basic> = Vec::new();
    for u in polynomials {
        if !u.has(x) {
            continue;
        }
        let found = soft((|| -> PolyResult<Option<Vec<Basic>>> {
            let poly = crate::polys::polytools::Poly::new(u, std::slice::from_ref(x))?;
            match poly.degree(0)? {
                1 => Ok(Some(crate::polys::polyroots::roots_linear(&poly)?)),
                2 => Ok(Some(crate::polys::polyroots::roots_quadratic(&poly)?)),
                _ => Ok(None),
            }
        })())?;
        match found {
            Some(Some(roots)) => points.extend(roots),
            _ => return Ok(None),
        }
    }
    Ok(Some(points))
}

/// Those of the points (expressions in the parameters) which are real and
/// strictly inside the range at the sample `values`, in their order there,
/// each with its sign; `None` when a point has no number, or they are not
/// the `expected` number of them (`_placed_inside`).
fn placed_inside(
    found: &[Basic],
    values: &[(Basic, Basic)],
    a: &Basic,
    b: &Basic,
    expected: usize,
) -> PolyResult<Option<Vec<(Basic, i32)>>> {
    let (Some(lo), Some(hi)) = (mpf(a), mpf(b)) else {
        return Ok(None);
    };
    let mut placed: Vec<(Rat, Basic)> = Vec::new();
    for point in found {
        let Some((re, im)) = real_value(&xr(point, values)?) else {
            return Ok(None);
        };
        if size(&to_rat(&im)) > tolerance() {
            continue;
        }
        let real: Point = Point::Finite(re.clone());
        let number: Rat = to_rat(&re);
        if lo.less(&real) && real.less(&hi) && placed.iter().all(|(other, _)| size(&(&number - other)) > tolerance()) {
            placed.push((number, point.clone()));
        }
    }
    if placed.len() != expected {
        return Ok(None);
    }
    placed.sort_by(|u, v| u.0.cmp(&v.0));
    Ok(Some(
        placed
            .into_iter()
            .map(|(real, point)| {
                let sign: i32 = if real > Rat::ZERO {
                    1
                } else if real < Rat::ZERO {
                    -1
                } else {
                    0
                };
                (point, sign)
            })
            .collect(),
    ))
}

/// The candidates with, before each which is written on the Riemann
/// surface of the logarithm, its projection to the principal sheet
/// (`exp_polar(z)` as `exp(z)`, `polar_lift(z)` as `z`)
/// (`_with_principal_forms`).
fn with_principal_forms(branches: &[Basic]) -> PolyResult<Vec<Basic>> {
    let polar = |h: &Head| matches!(h, Head::Function(Function::ExpPolar | Function::PolarLift));
    let mut found: Vec<Basic> = Vec::new();
    for branch in branches {
        if has_head(branch, &polar) {
            let mut rule: HashMap<Basic, Basic> = HashMap::new();
            for node in branch.preorder() {
                if !polar(node.head()) || rule.contains_key(&node) {
                    continue;
                }
                let argument: Basic = node.args()[0].clone();
                let replacement: Basic = if matches!(node.head(), Head::Function(Function::ExpPolar)) {
                    crate::functions::elementary::exponential::exp(&argument)?
                } else {
                    argument
                };
                rule.insert(node.clone(), replacement);
            }
            let principal: Option<Basic> = soft(crate::core::function::xreplace_evaluated(branch, &rule))?;
            if let Some(principal) = principal {
                if !found.contains(&principal) && !has_head(&principal, &polar) && !has_nan_or_zoo(&principal) {
                    found.push(principal);
                }
            }
        }
        if !found.contains(branch) {
            found.push(branch.clone());
        }
    }
    Ok(found)
}

/// Those of the points (numbers) which are real and lie in the closed range
/// `[a, b]`, and those strictly inside it; `None` when a point cannot be
/// placed (`_points_in_range`).
fn points_in_range(points: &[Basic], a: &Basic, b: &Basic) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
    let (Some(lo), Some(hi)) = (mpf(a), mpf(b)) else {
        return Ok(None);
    };
    let mut closed: Vec<Basic> = Vec::new();
    let mut inside: Vec<Basic> = Vec::new();
    for r in points {
        let real: Option<bool> = is(r, Predicate::real);
        if !r.free_symbols().is_empty() || real != Some(true) {
            if !r.free_symbols().is_empty() || real.is_none() {
                return Ok(None);
            }
            continue;
        }
        if r == a || r == b {
            closed.push(r.clone());
            continue;
        }
        let Some(number) = mpf(r) else {
            return Ok(None);
        };
        if lo.less(&number) && number.less(&hi) {
            closed.push(r.clone());
            inside.push(r.clone());
        }
    }
    Ok(Some((closed, inside)))
}

/// Whether `p` is known to be real, from its flags or the assumptions.
pub(super) fn known_real(p: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is(p, Predicate::extended_real) == Some(true) {
        return Ok(true);
    }
    let query: Basic = crate::assumptions::facts::element(p, &crate::sets::sets::reals())?;
    Ok(crate::assumptions::ask::ask(&query, assumptions, None)? == Some(true))
}

fn lookup(plain: &[(Basic, Basic)], p: &Basic) -> Basic {
    plain
        .iter()
        .find(|(s, _)| s == p)
        .map_or_else(|| p.clone(), |(_, q)| q.clone())
}

/// The line of the one real parameter of `Integral(f, (x, a, b))` with the
/// cells which the assumptions (and the flags of the symbol) admit; `None`
/// when there is not exactly one parameter, it is not known real, or the
/// line cannot be built (`_parameter_cases`).
pub(super) fn parameter_cases(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ParameterCases>> {
    let mut parameters: BTreeSet<Basic> = f.free_symbols();
    parameters.extend(a.free_symbols());
    parameters.extend(b.free_symbols());
    parameters.remove(x);
    if parameters.len() != 1 || !f.has(x) {
        return Ok(None);
    }
    let p: Basic = parameters.into_iter().next().expect("one parameter");
    if !known_real(&p, assumptions)? {
        return Ok(None);
    }
    let plain: Vec<(Basic, Basic)> = crate::integrals::conditions::plain_symbols(std::slice::from_ref(&p));
    let q: Basic = lookup(&plain, &p);
    let real: Basic = crate::assumptions::facts::element(&q, &crate::sets::sets::reals())?;
    let statements: Vec<Basic> =
        crate::integrals::conditions::with_symbol_facts(assumptions, std::slice::from_ref(&p), &plain)?
            .iter()
            .flat_map(crate::integrals::conditions::conjuncts)
            .filter(|part| {
                // (the statements of other symbols say nothing of the line: with element(b, Reals) among the
                // assumptions, no cell was admissible, and the cases of Abs(x - a) over (0, 1) were left to
                // the methods on the whole line)
                let free = part.free_symbols();
                *part != real && (free.contains(&q) || free.is_empty())
            })
            .collect();
    let g: Basic = xr(f, &[(p.clone(), q.clone())])?;
    let Some(line) = soft(parameter_line(&g, x, a, b, &q, &statements))?.flatten() else {
        return Ok(None);
    };
    let mut admissible: Vec<usize> = Vec::new();
    for (i, cell) in line.cells.iter().enumerate() {
        let mut verdicts: Vec<Basic> = Vec::new();
        for statement in &statements {
            verdicts.push(xr(statement, &[(q.clone(), cell.value())])?);
        }
        if verdicts.iter().all(|v| *v == true_b()) {
            admissible.push(i);
        } else if !verdicts
            .iter()
            .all(|v| *v == true_b() || *v == crate::core::logic::false_())
        {
            return Ok(None);
        }
    }
    if admissible.is_empty() {
        return Ok(None);
    }
    let states: Vec<CellState> = admissible
        .iter()
        .map(|i| CellState::new(*i, line.cells[*i].clone()))
        .collect();
    Ok(Some(ParameterCases {
        f: f.clone(),
        x: x.clone(),
        a: a.clone(),
        b: b.clone(),
        p,
        q,
        line,
        admissible,
        assumptions: assumptions.to_vec(),
        states,
        classified: false,
        // (the cases take at most half of the time limit)
        timed: Timed::new(0.5),
        shared: None,
        searched_in_vain: super::SearchedInVain::default(),
        slow: false,
        legendre: Vec::new(),
        settled_values: Vec::new(),
        settled: Vec::new(),
        cube_roots: HashMap::new(),
        reductions: HashMap::new(),
    }))
}

// ---------------------------------------------------------------------------
// The cases of several real parameters

/// What is known of the integral in one region of the space of the
/// parameters (`_RegionState`).
struct RegionState {
    index: usize,
    region: Region,
    divergent: Option<bool>,
    inside: HashMap<usize, Vec<Basic>>,
    singular: HashMap<usize, bool>,
    expected: HashMap<usize, Option<(f64, f64)>>,
    value: Option<Basic>,
    /// the candidates whose check the time cut short
    pending: Vec<Basic>,
    /// the verdicts of the samples (by their index) a check reached
    verdicts: Verdicts<usize>,
}

/// `Integral(f, (x, a, b))` on the space of its several real parameters
/// (`back` maps the plain symbols of the space to the parameters)
/// (`_ParameterRegions`).
pub(super) struct ParameterRegions {
    f: Basic,
    x: Basic,
    a: Basic,
    b: Basic,
    back: Vec<(Basic, Basic)>,
    space: ParameterSpace,
    assumptions: Vec<Basic>,
    parameters: Vec<Basic>,
    states: Vec<RegionState>,
    classified: bool,
    timed: Timed,
    /// the antiderivative by the general methods, once it was looked for
    shared: Option<Option<Basic>>,
    /// the integrand, once no antiderivative of it was found (the methods on
    /// the whole space do not look for it again)
    pub(super) searched_in_vain: super::SearchedInVain,
}

impl ParameterRegions {
    fn new(
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        back: Vec<(Basic, Basic)>,
        space: ParameterSpace,
        assumptions: &[Basic],
    ) -> ParameterRegions {
        let parameters: Vec<Basic> = space.parameters.iter().map(|q| lookup(&back, q)).collect();
        let states: Vec<RegionState> = space
            .regions
            .iter()
            .enumerate()
            .map(|(index, region)| RegionState {
                index,
                region: region.clone(),
                divergent: None,
                inside: HashMap::new(),
                singular: HashMap::new(),
                expected: HashMap::new(),
                value: None,
                pending: Vec::new(),
                verdicts: Verdicts::new(),
            })
            .collect();
        ParameterRegions {
            f: f.clone(),
            x: x.clone(),
            a: a.clone(),
            b: b.clone(),
            back,
            space,
            assumptions: assumptions.to_vec(),
            parameters,
            states,
            classified: false,
            timed: Timed::new(1.0),
            shared: None,
            searched_in_vain: super::SearchedInVain::default(),
        }
    }

    /// The sample on the parameters of the integrand (`_values`).
    pub(super) fn values(&self, sample: &Values) -> Values {
        sample.iter().map(|(q, v)| (lookup(&self.back, q), v.clone())).collect()
    }

    /// The regions in which the integral converges and no value was found, as
    /// conditions on the parameters (after [`Self::complete`]).
    pub(super) fn open_cells(&self) -> &[Basic] {
        &self.timed.open_cells
    }

    fn on_parameters(&self, condition: &Basic) -> R {
        if self.back.is_empty() {
            return Ok(condition.clone());
        }
        xr(condition, &self.back)
    }

    /// The ends of the range at a sample of the parameters, the lower one
    /// first, and the orientation of the range there (`-1` when the ends
    /// with parameters are the other way round); `None` when they are equal
    /// or are not numbers (`_ends`).
    fn ends(&self, values: &Values) -> PolyResult<Option<(Basic, Basic, i32)>> {
        let (lower, upper) = (xr(&self.a, values)?, xr(&self.b, values)?);
        let negative_oo: Basic = crate::core::mul::neg(&Basic::oo())?;
        if lower == negative_oo || upper == Basic::oo() {
            if lower == Basic::oo()
                || upper == negative_oo
                || ![&lower, &upper]
                    .iter()
                    .all(|end| is_rational_number(end) || infinite(end))
            {
                return Ok(None);
            }
            return Ok(Some((lower, upper, 1)));
        }
        let (Some(l), Some(u)) = (
            lower.as_rational().filter(|_| lower.is_number_node()),
            upper.as_rational().filter(|_| upper.is_number_node()),
        ) else {
            return Ok(None);
        };
        if l == u {
            return Ok(None);
        }
        if l > u {
            return Ok(Some((upper, lower, -1)));
        }
        Ok(Some((lower, upper, 1)))
    }

    /// The singular points of the integrand at the `i`-th sample of the
    /// region; whether they are found (`_locate`).
    fn locate(&mut self, s: usize, i: usize) -> PolyResult<bool> {
        if self.states[s].inside.contains_key(&i) {
            return Ok(true);
        }
        let sample: Values = self.states[s].region.samples[i].clone();
        let mut points: Vec<Basic> = Vec::new();
        for polynomial in &self.space.polynomials {
            let u: Basic = xr(polynomial, &sample)?;
            if !u.has(&self.x) {
                if u == Basic::zero() {
                    return Ok(false);
                }
                continue;
            }
            let Some(roots) = soft(crate::polys::complexrootof::real_roots(&u, Some(&self.x), true))? else {
                return Ok(false);
            };
            for r in roots {
                if !points.contains(&r) {
                    points.push(r);
                }
            }
        }
        let values: Values = self.values(&sample);
        let Some((lower, upper, _)) = self.ends(&values)? else {
            return Ok(false);
        };
        let Some((closed, inside)) = points_in_range(&points, &lower, &upper)? else {
            return Ok(false);
        };
        self.states[s].inside.insert(i, inside);
        self.states[s].singular.insert(i, !closed.is_empty());
        Ok(true)
    }

    /// Whether the integral diverges at the `i`-th sample of the region
    /// (`_diverges_at`).
    fn diverges_at(&mut self, s: usize, i: usize) -> PolyResult<Option<bool>> {
        let values: Values = self.values(&self.states[s].region.samples[i].clone());
        let g: Basic = xr(&self.f, &values)?;
        let ends: Option<(Basic, Basic, i32)> = self.ends(&values)?;
        if has_nan_or_zoo(&g) || ends.is_none() || !self.locate(s, i)? {
            return Ok(None);
        }
        let (lower, upper, _) = ends.expect("ends");
        let state: &RegionState = &self.states[s];
        self.diverges_between(&g, &lower, &upper, &state.inside[&i], state.singular[&i])
            .map(Some)
    }

    /// Whether the integral diverges in each region: at the samples of all
    /// its cells, which must agree (`classify`).
    fn classify(&mut self) -> PolyResult<()> {
        if self.classified {
            return Ok(());
        }
        self.classified = true;
        for s in 0..self.states.len() {
            let mut verdicts: Vec<Option<bool>> = Vec::new();
            for i in 0..self.states[s].region.samples.len() {
                verdicts.push(self.diverges_at(s, i)?);
            }
            if verdicts.iter().all(|v| *v == Some(false)) {
                self.states[s].divergent = Some(false);
            } else if verdicts.iter().all(|v| *v == Some(true)) {
                self.states[s].divergent = Some(true);
            }
        }
        Ok(())
    }

    // -- the check of a value in a region

    /// Whether `value` agrees with the quadrature at the samples of the
    /// region, under half of the time limit (`agrees`).
    fn agrees(&mut self, s: usize, value: &Basic) -> PolyResult<bool> {
        if value.free_symbols().iter().any(|p| !self.parameters.contains(p))
            || has_integral(value)
            || has_nan_zoo_oo(value)
        {
            return Ok(false);
        }
        let mut cut: bool = false;
        let verdict: Option<bool> = match self.timed.begin(2.0) {
            None => {
                cut = true;
                None
            }
            Some(budget) => {
                let verdict = attempt_or_expire(budget, || self.confirmed(s, value), || cut = true)?;
                if cut {
                    self.timed.cut();
                }
                verdict
            }
        };
        // (cut short: taken up again from the sample it had reached)
        await_check(&mut self.states[s].pending, value, cut);
        Ok(verdict == Some(true))
    }

    /// Whether a value given for the whole space is wrong in one of its
    /// regions: finite where the integral diverges at every sample of a
    /// region, or different from the quadrature at a sample of a region
    /// where it converges. A region which cannot be checked (no quadrature,
    /// the time) refutes nothing (`refutes`).
    pub(super) fn refutes(&mut self, value: &Basic) -> PolyResult<bool> {
        if value.free_symbols().iter().any(|p| !self.parameters.contains(p))
            || has_integral(value)
            || has_nan_zoo_oo(value)
        {
            return Ok(false);
        }
        self.classify()?;
        for s in 0..self.states.len() {
            if self.states[s].divergent == Some(true) {
                return Ok(true);
            }
            if self.states[s].divergent != Some(false) {
                continue;
            }
            let budget: Option<f64> = self.timed.budget(2.0);
            if budget.is_some_and(|b| b <= 0.0) {
                continue;
            }
            let differs = crate::timeout::attempt_within(budget, || -> PolyResult<bool> {
                let samples: Vec<Values> = self.states[s].region.samples.clone();
                for (i, sample) in samples.iter().enumerate() {
                    let values: Values = self.values(sample);
                    self.expect(s, i, &values)?;
                    let Some(expected) = self.states[s].expected[&i] else {
                        continue;
                    };
                    if agrees(value, expected, &values)? == Some(false) {
                        return Ok(true);
                    }
                }
                Ok(false)
            })?;
            if differs == Some(true) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The quadrature at the sample `i` of the region, computed once
    /// (`_expect`).
    fn expect(&mut self, s: usize, i: usize, values: &Values) -> PolyResult<()> {
        if self.states[s].expected.contains_key(&i) {
            return Ok(());
        }
        let mut found: Option<(f64, f64)> = None;
        if let Some((lower, upper, orientation)) = self.ends(values)? {
            if self.locate(s, i)? {
                let inside: Vec<Basic> = self.states[s].inside[&i].clone();
                let integrable: bool = self.states[s].singular[&i];
                let oriented: Option<(f64, f64)> =
                    quadrature(&xr(&self.f, values)?, &self.x, &lower, &upper, &inside, integrable)?;
                let sign: f64 = f64::from(orientation);
                found = oriented.map(|(re, im)| (sign * re, sign * im));
            }
        }
        // (once it is computed: a quadrature which the time cuts short is not one which has no value)
        self.states[s].expected.insert(i, found);
        Ok(())
    }

    fn confirmed(&mut self, s: usize, value: &Basic) -> PolyResult<bool> {
        let samples: Vec<Values> = self.states[s].region.samples.clone();
        let cells: usize = self.states[s].region.cells;
        let mut confirmed: usize = 0;
        for (i, sample) in samples.iter().enumerate() {
            let known: Option<Option<bool>> = self.states[s].verdicts.checked(value).get(&i).copied();
            let verdict: Option<bool> = match known {
                Some(verdict) => verdict,
                None => {
                    let values: Values = self.values(sample);
                    self.expect(s, i, &values)?;
                    let verdict: Option<bool> = match self.states[s].expected[&i] {
                        None => None,
                        Some(expected) => agrees(value, expected, &values)?,
                    };
                    // (kept: a check which the time cuts short goes on from the sample it had reached)
                    self.states[s].verdicts.checked(value).insert(i, verdict);
                    verdict
                }
            };
            if verdict == Some(false) || (verdict.is_none() && i < cells) {
                return Ok(false);
            }
            if verdict == Some(true) {
                confirmed += 1;
            }
        }
        Ok(confirmed >= CELL_AGREEMENTS.min(samples.len()))
    }

    // -- the value in a region

    /// An antiderivative of the integrand in the forms of the region of the
    /// sample `values` ([`crate::integrals::logarithmic`]), or the
    /// antiderivative of the general methods (`_antiderivative`).
    pub(super) fn antiderivative(&mut self, values: &Values) -> OptR {
        let rational: bool = crate::core::expr::polynomial_like(
            &self.f,
            std::slice::from_ref(&self.x),
            crate::core::expr::PolynomialKind::Rational,
        ) == Some(true);
        let mut found: Option<Basic> = if rational {
            match crate::integrals::logarithmic::rational_antiderivative(&self.f, &self.x, true, Some(values))? {
                None => None,
                Some(big_f) => Some(with_cleared_logarithms(&big_f, &self.x)?),
            }
        } else {
            crate::integrals::logarithmic::logarithm_times_rational(&self.f, &self.x, Some(values))?
        };
        if found.is_none() {
            if self.shared.is_none() {
                let shared: Option<Basic> =
                    crate::integrals::antiderivative::antiderivative(&self.f, &self.x, &self.assumptions, false)?;
                if shared.is_none() {
                    self.searched_in_vain.borrow_mut().insert(self.f.clone());
                }
                self.shared = Some(shared);
            }
            found = self.shared.clone().flatten();
        }
        Ok(usable_antiderivative(found, &self.f))
    }

    /// The singular points of the integrand strictly inside the range as
    /// expressions in the parameters, in their order, placed by their
    /// values at the sample, each with its sign there (`_symbolic_inside`).
    fn symbolic_inside(
        &self,
        under: &[Basic],
        values: &Values,
        expected: usize,
    ) -> PolyResult<Option<Vec<(Basic, i32)>>> {
        let Some((lower, upper, _)) = self.ends(values)? else {
            return Ok(None);
        };
        if expected == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut polynomials: Vec<Basic> = Vec::new();
        for polynomial in &self.space.polynomials {
            polynomials.push(xr(polynomial, &self.back)?);
        }
        if let Some(zeros) = formula_zeros(&polynomials, &self.x)? {
            if let Some(quick) = placed_inside(&zeros, values, &lower, &upper, expected)? {
                return Ok(Some(quick));
            }
        }
        let (f, x) = (self.f.clone(), self.x.clone());
        let Some(found) = self
            .timed
            .attempt(8.0, || {
                crate::integrals::antiderivative::singularities(&f, &x, under, None)
            })?
            .flatten()
        else {
            return Ok(None);
        };
        placed_inside(&found, values, &lower, &upper, expected)
    }

    /// The candidates which are evaluated between the ends, in the forms of
    /// the region: the logarithms over simple poles and the square root of a
    /// quadratic (the bug: `t*sqrt((a + t)*(t + 1))/(b + t)` over `(1, 2)`
    /// had no value in any region) (the first part of `_candidates`).
    fn candidates_between_the_ends(&mut self, s: usize, values: &Values) -> PolyResult<bool> {
        use crate::integrals::dilogarithms::logarithm_over_poles;
        use crate::integrals::quadraticradicals::quadratic_radical_integral;
        let Some((_, _, orientation)) = self.ends(values)? else {
            return Ok(false);
        };
        // (the ends in their order in the region)
        let (lower, upper) = if orientation > 0 {
            (self.a.clone(), self.b.clone())
        } else {
            (self.b.clone(), self.a.clone())
        };
        if super::has_function(&self.f, &[Function::Log])
            && crate::integrals::logarithmic::logarithm_power_times_rational(&self.f, &self.x)?.is_none()
        {
            let found: Option<Basic> = self
                .timed
                .attempt(4.0, || {
                    logarithm_over_poles(&self.f, &self.x, &lower, &upper, Some(values))
                })?
                .flatten();
            if let Some(found) = found {
                if self.offer(s, &oriented(found, orientation)?)? {
                    return Ok(true);
                }
            }
        }
        let half_powers: Vec<Basic> = self.f.atoms(Some(&|node| {
            node.is_pow()
                && node.has(&self.x)
                && node.args()[1]
                    .as_rational()
                    .is_some_and(|q| crate::numbers::denom(q) == crate::numbers::Int::from(2))
        }));
        if half_powers.is_empty() || self.algebraic_antiderivative(&half_powers)? {
            return Ok(false);
        }
        let found: Option<Basic> = self
            .timed
            .attempt(4.0, || {
                quadratic_radical_integral(&self.f, &self.x, &lower, &upper, Some(values))
            })?
            .flatten();
        match found {
            Some(found) => self.offer(s, &oriented(found, orientation)?),
            None => Ok(false),
        }
    }

    /// Whether the integrand is a polynomial times one half-integer power of
    /// a linear polynomial: its antiderivative is another, one formula for
    /// every region (`2*(sqrt(b - a) - sqrt(-a))` for `1/sqrt(t - a)` over
    /// `(0, b)`), where the forms of the single regions would be as many
    /// cases (`_algebraic_antiderivative`).
    fn algebraic_antiderivative(&self, half_powers: &[Basic]) -> PolyResult<bool> {
        let [node] = half_powers else {
            return Ok(false);
        };
        let slope: Basic = crate::core::function::diff(&node.args()[0], &[(self.x.clone(), 1)])?;
        let rest: Basic = crate::core::mul::div(&self.f, node)?;
        Ok(!slope.has(&self.x) && polynomial_in(&rest, std::slice::from_ref(&self.x)))
    }

    /// The candidates for the value in a region: those between the ends
    /// ([`Self::candidates_between_the_ends`]); the antiderivative in the
    /// forms of the region between the ends and the singular points inside
    /// the range, with real logarithms and as it is; then the values of the
    /// other regions (`_candidates`), offered in turn.
    fn candidates(&mut self, s: usize) -> PolyResult<()> {
        let values: Values = self.values(&self.states[s].region.samples[0].clone());
        if self.candidates_between_the_ends(s, &values)? {
            return Ok(());
        }
        let found: Option<Basic> = match self.timed.begin(4.0) {
            None => None,
            Some(budget) => crate::timeout::attempt_within(budget, || self.antiderivative(&values))?.flatten(),
        };
        if let Some(big_f) = found {
            let condition: Basic = self.on_parameters(&self.space.condition(&[self.states[s].index], &[])?)?;
            let under: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&condition));
            let count: usize = self.states[s].inside.get(&0).map_or(0, Vec::len);
            let inside: Option<Vec<(Basic, i32)>> = self.symbolic_inside(&under, &values, count)?;
            let ends: Option<(Basic, Basic, i32)> = self.ends(&values)?;
            if let (Some(inside), Some((_, _, orientation))) = (inside, ends) {
                let mut forms: Vec<Basic> = vec![crate::integrals::antiderivative::real_logarithms(&big_f, &self.x)?];
                if !forms.contains(&big_f) {
                    forms.push(big_f.clone());
                }
                // (ends with parameters which are the other way round in the region: minus the integral from the
                // upper one)
                let (first, last) = if orientation > 0 {
                    (self.a.clone(), self.b.clone())
                } else {
                    (self.b.clone(), self.a.clone())
                };
                let mut bounds: Vec<(Basic, i32)> = vec![(first, 0)];
                bounds.extend(inside);
                bounds.push((last, 0));
                for form in forms {
                    let x: Basic = self.x.clone();
                    let total = self
                        .timed
                        .attempt(8.0, || between(&form, &x, &bounds, &under, Some(&values)))?
                        .flatten();
                    if let Some(total) = total {
                        for candidate in with_moduli(&total, &values)?.into_iter().chain([total]) {
                            if self.offer(s, &oriented(candidate, orientation)?)? {
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }
        for value in self.known_values(s) {
            if self.offer(s, &value)? {
                return Ok(());
            }
        }
        Ok(())
    }

    fn known_values(&self, but: usize) -> Vec<Basic> {
        let mut found: Vec<Basic> = Vec::new();
        for (j, state) in self.states.iter().enumerate() {
            if j == but {
                continue;
            }
            if let Some(value) = &state.value {
                if !found.contains(value) {
                    found.push(value.clone());
                }
            }
        }
        found
    }

    fn offer(&mut self, s: usize, candidate: &Basic) -> PolyResult<bool> {
        if self.agrees(s, candidate)? {
            self.states[s].value = Some(candidate.clone());
            return Ok(true);
        }
        Ok(self.timed.spent())
    }

    fn settle(&mut self, s: usize, candidates: &[Basic]) -> PolyResult<bool> {
        for candidate in candidates {
            if self.agrees(s, candidate)? {
                self.states[s].value = Some(candidate.clone());
                return Ok(true);
            }
            if self.timed.spent() {
                break;
            }
        }
        Ok(false)
    }

    /// The cells of the walls onto which the value of the two regions they
    /// separate continues, and the walls all of whose cells are of this
    /// kind (`_continued`).
    #[allow(clippy::type_complexity)]
    fn continued(&self) -> PolyResult<(Vec<Vec<i32>>, Vec<(Basic, Basic)>)> {
        let mut verified: Vec<Vec<i32>> = Vec::new();
        let mut covered: Vec<(Basic, Basic)> = Vec::new();
        for wall in self.space.linear_walls()? {
            let Some(position) = self.space.wall_position(&wall)? else {
                continue;
            };
            let cells: Vec<Vec<i32>> = self
                .space
                .realised
                .iter()
                .filter(|signs| {
                    signs[position] == 0 && signs.iter().enumerate().all(|(i, sign)| i == position || *sign != 0)
                })
                .cloned()
                .collect();
            let mut every: bool = !cells.is_empty();
            for signs in cells {
                let side = |side: i32| -> Option<&RegionState> {
                    let mut moved: Vec<i32> = signs.clone();
                    moved[position] = side;
                    self.states.iter().find(|state| state.region.signs == moved)
                };
                let (above, below) = (side(1), side(-1));
                let mut samples: Vec<Values> = Vec::new();
                for state in [above, below].into_iter().flatten() {
                    samples.extend(state.region.samples.iter().cloned());
                }
                let shared: Option<&Basic> = match (above, below) {
                    (Some(above), Some(below)) if above.value == below.value => above.value.as_ref(),
                    _ => None,
                };
                let Some(value) = shared else {
                    // a cell of the wall on which the integral diverges (at the samples of its two sides moved onto
                    // it): there is nothing to compute there (the bug: the wall a = b of log(t**2 + a)/(t**2 + b)
                    // over (0, oo), on which the value of the regions b > 0 holds, was integrated for a quarter of
                    // the time limit for its half a = b < 0, where the pole of the range is not removable, and
                    // nothing came of it)
                    if !self.diverges_on(&wall, &signs, &samples)? {
                        every = false;
                    }
                    continue;
                };
                // (an eighth of the time limit for each cell of a wall, whatever is left of the time of the
                // regions)
                let verdict = crate::timeout::attempt_within(timeout().map(|t| t / 8.0), || {
                    self.holds_on(&wall, &signs, value, &samples)
                })?;
                if verdict != Some(true) {
                    every = false;
                    continue;
                }
                verified.push(signs);
            }
            if every {
                covered.push(wall);
            }
        }
        // the points where the walls meet (the cells of dimension zero): the one value of the regions and of the
        // verified cells of the walls round a point holds at it when it is defined there and agrees with the
        // integral at the point (where the ends of the range meet it is zero)
        let by_signs = |signs: &Vec<i32>| -> Option<&RegionState> {
            self.states.iter().find(|state| state.region.signs == *signs)
        };
        for (signs, sample) in &self.space.points {
            let Some(sample) = sample else {
                continue;
            };
            if verified.contains(signs) {
                continue;
            }
            let around: Vec<&Vec<i32>> = self
                .space
                .realised
                .iter()
                .filter(|other| *other != signs && signs.iter().zip(other.iter()).all(|(u, v)| u == v || *u == 0))
                .collect();
            let mut values: Vec<Option<Basic>> = Vec::new();
            for other in &around {
                if let Some(state) = by_signs(other) {
                    if !values.contains(&state.value) {
                        values.push(state.value.clone());
                    }
                }
            }
            if values.len() != 1
                || around
                    .iter()
                    .any(|other| by_signs(other).is_none() && !verified.contains(*other))
            {
                continue;
            }
            let Some(only) = values.remove(0) else {
                continue;
            };
            let verdict = crate::timeout::attempt_within(timeout().map(|t| t / 16.0), || self.holds_at(&only, sample))?;
            if verdict == Some(true) {
                verified.push(signs.clone());
            }
        }
        Ok((verified, covered))
    }

    /// Whether `value` is the integral at the point `moved` of the space of
    /// the parameters: it agrees with the quadrature there, or is zero where
    /// the ends of the range meet (`_holds_at`).
    fn holds_at(&self, value: &Basic, moved: &Values) -> PolyResult<bool> {
        let values: Values = self.values(moved);
        let (lower, upper) = (xr(&self.a, &values)?, xr(&self.b, &values)?);
        let meet: bool = is_rational_number(&lower) && lower == upper;
        let mut expected: (f64, f64) = (0.0, 0.0);
        if !meet {
            let g_at: Basic = xr(&self.f, &values)?;
            if has_nan_or_zoo(&g_at) {
                return Ok(false);
            }
            let mut points: Vec<Basic> = Vec::new();
            for polynomial in &self.space.polynomials {
                let u: Basic = xr(polynomial, moved)?;
                if u.has(&self.x) {
                    let Some(roots) = soft(crate::polys::complexrootof::real_roots(&u, Some(&self.x), true))? else {
                        return Ok(false);
                    };
                    for r in roots {
                        if !points.contains(&r) {
                            points.push(r);
                        }
                    }
                } else if u == Basic::zero() {
                    return Ok(false);
                }
            }
            let Some((lo, hi, orientation)) = self.ends(&values)? else {
                return Ok(false);
            };
            let Some((closed, inside)) = points_in_range(&points, &lo, &hi)? else {
                return Ok(false);
            };
            let Some(oriented) = quadrature_with(&g_at, &self.x, &lo, &hi, &inside, !closed.is_empty())? else {
                return Ok(false);
            };
            let sign: f64 = f64::from(orientation);
            expected = (sign * oriented.0, sign * oriented.1);
        }
        Ok(agrees(value, expected, &values)? == Some(true))
    }

    /// The `sample` moved onto the `wall`, and the signs of the factors of
    /// the space there; `None` when it is not a point of rational numbers.
    fn moved_onto(&self, wall: &(Basic, Basic), sample: &Values) -> PolyResult<Option<(Values, Vec<i32>)>> {
        let (q, g) = wall;
        let mut moved: Values = sample.clone();
        let on_wall: Basic = xr(g, sample)?;
        for entry in moved.iter_mut() {
            if entry.0 == *q {
                entry.1 = on_wall.clone();
            }
        }
        if moved.iter().any(|(_, v)| !is_rational_number(v)) {
            return Ok(None);
        }
        let mut at: Vec<i32> = Vec::new();
        for factor in &self.space.factors {
            let v: Basic = xr(factor, &moved)?;
            if let Some(r) = v.as_rational().filter(|_| v.is_number_node()) {
                at.push(if *r > Rat::ZERO {
                    1
                } else if *r < Rat::ZERO {
                    -1
                } else {
                    0
                });
            }
        }
        Ok(Some((moved, at)))
    }

    /// Whether the integral diverges on the cell `signs` of the `wall`: at
    /// every one of the `samples` moved onto the wall which falls in the
    /// cell, two of them at least (the singularities keep their positions in
    /// a cell, as in a region) (`_diverges_on`).
    fn diverges_on(&self, wall: &(Basic, Basic), signs: &[i32], samples: &[Values]) -> PolyResult<bool> {
        let mut divergent: usize = 0;
        let mut seen: Vec<Values> = Vec::new();
        for sample in samples {
            let Some((moved, at)) = self.moved_onto(wall, sample)? else {
                continue;
            };
            if seen.contains(&moved) {
                continue;
            }
            seen.push(moved.clone());
            if at.as_slice() != signs {
                continue;
            }
            if self.diverges_where(&moved)? != Some(true) {
                return Ok(false);
            }
            divergent += 1;
        }
        Ok(divergent >= 2)
    }

    /// Whether the integral diverges at a point of the space of the
    /// parameters (as [`Self::diverges_at`] at a sample of a region)
    /// (`_diverges_where`).
    fn diverges_where(&self, sample: &Values) -> PolyResult<Option<bool>> {
        let values: Values = self.values(sample);
        let g: Basic = xr(&self.f, &values)?;
        if has_nan_or_zoo(&g) {
            return Ok(None);
        }
        let Some((lower, upper, _)) = self.ends(&values)? else {
            return Ok(None);
        };
        let mut points: Vec<Basic> = Vec::new();
        for polynomial in &self.space.polynomials {
            let u: Basic = xr(polynomial, sample)?;
            if u.has(&self.x) {
                let Some(roots) = soft(crate::polys::complexrootof::real_roots(&u, Some(&self.x), true))? else {
                    return Ok(None);
                };
                for r in roots {
                    if !points.contains(&r) {
                        points.push(r);
                    }
                }
            } else if u == Basic::zero() {
                return Ok(None);
            }
        }
        let Some((closed, inside)) = points_in_range(&points, &lower, &upper)? else {
            return Ok(None);
        };
        self.diverges_between(&g, &lower, &upper, &inside, !closed.is_empty())
            .map(Some)
    }

    /// Whether the integrand `g` at a point of the space grows like a pole
    /// at one of the points `inside` the range or (`singular`: there are
    /// singular points in the closed range) at a finite end, from inside the
    /// range, or decays no faster than `1/x` at an infinite end.
    fn diverges_between(
        &self,
        g: &Basic,
        lower: &Basic,
        upper: &Basic,
        inside: &[Basic],
        singular: bool,
    ) -> PolyResult<bool> {
        let mut closed: Vec<Basic> = inside.to_vec();
        if singular {
            for end in [lower, upper] {
                if !infinite(end) && !closed.contains(end) {
                    closed.push(end.clone());
                }
            }
        }
        for r in &closed {
            if (r != upper && grows_like_a_pole_with(g, &self.x, r, true, true)?)
                || (r != lower && grows_like_a_pole_with(g, &self.x, r, false, true)?)
            {
                return Ok(true);
            }
        }
        for (end, direction) in [(lower, -1i64), (upper, 1)] {
            if infinite(end) && decays_slowly(g, &self.x, direction)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn holds_on(&self, wall: &(Basic, Basic), signs: &[i32], value: &Basic, samples: &[Values]) -> PolyResult<bool> {
        let mut confirmed: usize = 0;
        let mut seen: Vec<Values> = Vec::new();
        for sample in samples {
            let Some((moved, at)) = self.moved_onto(wall, sample)? else {
                continue;
            };
            if seen.contains(&moved) {
                continue;
            }
            seen.push(moved.clone());
            if at.as_slice() != signs {
                continue;
            }
            if !self.holds_at(value, &moved)? {
                return Ok(false);
            }
            confirmed += 1;
            if confirmed >= CELL_AGREEMENTS {
                break;
            }
        }
        Ok(confirmed >= 2)
    }

    /// One value for the regions in which the value of another region holds
    /// as well, the value of the most regions first (`_unify`).
    fn unify(&mut self, states: &[usize]) -> PolyResult<()> {
        let mut regions: Vec<(usize, Basic)> = Vec::new();
        for &s in states {
            let Some(value) = self.states[s].value.clone() else {
                continue;
            };
            if real_form(&value, &self.values(&self.states[s].region.samples[0]))? {
                regions.push((s, value));
            }
        }
        // (real values which differ by the signs in their logarithms)
        for (s, value) in common_moduli(&regions)? {
            self.states[s].value = Some(value);
        }
        let mut values: Vec<Basic> = Vec::new();
        for &s in states {
            if let Some(value) = &self.states[s].value {
                if !values.contains(value) {
                    values.push(value.clone());
                }
            }
        }
        if values.len() < 2 {
            return Ok(());
        }
        let count = |value: &Basic, this: &ParameterRegions| -> usize {
            states
                .iter()
                .filter(|s| this.states[**s].value.as_ref() == Some(value))
                .count()
        };
        let counts: Vec<usize> = values.iter().map(|v| count(v, self)).collect();
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by_key(|i| std::cmp::Reverse(counts[*i]));
        for k in order {
            let value: Basic = values[k].clone();
            for &s in states {
                let Some(current) = self.states[s].value.clone() else {
                    continue;
                };
                if current == value
                    || self.timed.spent()
                    || !states.iter().any(|o| self.states[*o].value.as_ref() == Some(&value))
                {
                    continue;
                }
                let at: Values = self.values(&self.states[s].region.samples[0].clone());
                if real_form(&current, &at)? && !real_form(&value, &at)? {
                    // (an arctangent is not given up for logarithms at complex numbers which hold as well)
                    continue;
                }
                if self.agrees(s, &value)? {
                    self.states[s].value = Some(value.clone());
                }
            }
        }
        Ok(())
    }

    /// The parameter of a wall and the polynomial in the others which it is
    /// on it.
    fn equation_of(&self, wall: &(Basic, Basic)) -> PolyResult<(Basic, Basic)> {
        let renamed: Values = self
            .space
            .parameters
            .iter()
            .map(|other| (other.clone(), lookup(&self.back, other)))
            .collect();
        Ok((lookup(&self.back, &wall.0), xr(&wall.1, &renamed)?))
    }

    /// The equation of a wall on the parameters (`_wall_equation`).
    fn wall_equation(&self, wall: &(Basic, Basic)) -> R {
        let (p, at) = self.equation_of(wall)?;
        crate::core::relational::eq(&p, &at)
    }

    /// Whether the assumptions leave out a wall, which has then no case (the
    /// bug: `1/(x**2 - 1)` over `(p, q)` under `p < q` had the case `(0,
    /// Eq(p, q))` once its wall `p = q` was among those which are computed:
    /// the assumption on the wall, `q < q`, is not written false for symbols
    /// which are not declared real) (`excluded` in `_walls`).
    fn excluded(&self, wall: &(Basic, Basic)) -> PolyResult<bool> {
        let on_wall: Basic = self.wall_equation(wall)?;
        Ok(crate::assumptions::ask::ask(&on_wall, &self.assumptions, None)? == Some(false))
    }

    /// The integral on the walls on which a parameter is a polynomial in the
    /// others, each with its condition (`_walls`).
    ///
    /// The curved walls between two regions with a value are computed with a
    /// parameter which is a rational function of the others on them, and
    /// named (among the open cells) when there is none (the bug: the
    /// condition `Ne(a*b**2, 1)` of `1/((t**2 + b**2)*(a*t**2 + 1))` over
    /// `(0, oo)` left out `a = 1/b**2`, where the integral is `pi/(4*b)` for
    /// `b > 0`, and no case said so).
    ///
    /// All the walls between two regions with a value are computed,
    /// [`MAX_WALLS`] at most (the bug: with four walls in all, `t*sqrt((a +
    /// t)*(t + 1))/(b + t)` over `(1, 2)` had no value on its fifth wall `a =
    /// b`): those beyond the first [`MAX_OUTER_WALLS`] while the walls have
    /// taken less than half of the time limit, and those which are left are
    /// named. The other walls only among the first [`MAX_OUTER_WALLS`]: on a
    /// wall of a region in which the integral diverges it mostly diverges too.
    fn walls(&mut self, valued: &BTreeSet<Vec<i32>>, covered: &[(Basic, Basic)]) -> PolyResult<Vec<(Basic, Basic)>> {
        let mut found: Vec<(Basic, Basic)> = Vec::new();
        let limit: Option<f64> = timeout();
        let mut walls: Vec<((Basic, Basic), i32)> = Vec::new();
        let between_values = |position: usize| -> bool {
            valued.iter().any(|signs| {
                let mut other: Vec<i32> = signs.clone();
                other[position] = -signs[position];
                valued.contains(&other)
            })
        };
        for wall in self.space.linear_walls()? {
            if covered.contains(&wall) || self.excluded(&wall)? {
                continue;
            }
            let position: Option<usize> = self.space.wall_position(&wall)?;
            walls.push((wall, i32::from(!position.is_some_and(between_values))));
        }
        let mut straight: Vec<usize> = Vec::new();
        for wall in self.space.linear_walls()? {
            straight.extend(self.space.wall_position(&wall)?);
        }
        for position in 0..self.space.factors.len() {
            if straight.contains(&position) || !between_values(position) {
                continue;
            }
            match self.space.rational_wall(position)? {
                None => {
                    let zero: Basic = crate::core::relational::eq(&self.space.factors[position], &Basic::zero())?;
                    let open: Basic = self.on_parameters(&zero)?;
                    self.timed.open_cells.push(open);
                }
                Some(curved) => {
                    if !self.excluded(&curved)? {
                        let key: i32 = match self.space.wall_position(&curved)? {
                            Some(found) if between_values(found) => 0,
                            _ => 1,
                        };
                        walls.push((curved, key));
                    }
                }
            }
        }
        walls.sort_by_key(|(_, key)| *key);
        let false_b: Basic = crate::core::logic::false_();
        let started: f64 = clock();
        for (i, ((q, g), key)) in walls.into_iter().enumerate() {
            let spent: bool = limit.is_some_and(|t| clock() - started > t / 2.0 * time_scale());
            let allowed: usize = if key == 0 { MAX_WALLS } else { MAX_OUTER_WALLS };
            if i >= allowed || (i >= MAX_OUTER_WALLS && spent) {
                // (the walls between two regions with a value which are not
                // computed, named: the conditions of the cases leave them out)
                if key == 0 {
                    let open: Basic = self.wall_equation(&(q, g))?;
                    self.timed.open_cells.push(open);
                }
                continue;
            }
            let (p, at) = self.equation_of(&(q, g))?;
            let rule: Values = vec![(p.clone(), at.clone())];
            let substituted = (|| -> PolyResult<(Basic, Basic, Basic, Vec<Basic>, Basic)> {
                let mut h: Basic = xr(&self.f, &rule)?;
                let (lower, upper) = (xr(&self.a, &rule)?, xr(&self.b, &rule)?);
                let mut under: Vec<Basic> = Vec::new();
                for statement in &self.assumptions {
                    under.push(xr(statement, &rule)?);
                }
                // (off the poles of the equation of a curved wall)
                let poles: Basic = crate::core::expr::as_numer_denom(&at)?.1;
                let mut off_poles: Basic = true_b();
                if !poles.free_symbols().is_empty() {
                    off_poles = crate::core::relational::ne(&poles, &Basic::zero())?;
                    under.push(off_poles.clone());
                    let mut gens: Vec<Basic> = vec![self.x.clone()];
                    gens.extend(h.free_symbols().into_iter().filter(|symbol| *symbol != self.x));
                    if super::rational_function(&h, &gens) {
                        h = crate::polys::polytools::cancel(&h, &[])?;
                    }
                }
                Ok((h, lower, upper, under, off_poles))
            })();
            let (h, lower, upper, under, off_poles) = match substituted {
                Ok(found) => found,
                Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
                Err(PolyError::ZeroDivision(_) | PolyError::Value(_) | PolyError::Type(_) | PolyError::Polys(..)) => {
                    continue
                }
                Err(e) => return Err(e),
            };
            if has_infinity(&h) || under.contains(&false_b) || has_nan_or_zoo(&lower) || has_nan_or_zoo(&upper) {
                continue;
            }
            let kept: Vec<Basic> = under.into_iter().filter(|statement| !is_true_b(statement)).collect();
            let value = crate::timeout::attempt_within(limit.map(|t| t / 2.0), || {
                on_the_wall(&h, &self.x, &lower, &upper, &kept)
            })?
            .flatten();
            let on_wall: Basic = crate::core::relational::eq(&p, &at)?;
            let Some(value) = value else {
                if key == 0 {
                    self.timed.open_cells.push(on_wall);
                }
                continue;
            };
            if value.condition == false_b {
                continue;
            }
            // the cases of the wall are cases of the space, in their order (a branch which gives no value keeps
            // the points of its condition from the branches after it)
            let negative_oo = |e: &Basic| has_head(e, &|h| matches!(h, Head::NegativeInfinity));
            if !matches!(value.value.head(), Head::Piecewise) {
                if gives_a_value(&value.value) && !negative_oo(&value.value) {
                    found.push((
                        value.value.clone(),
                        with_equation(
                            &on_wall,
                            &crate::core::logic::and_(&[value.condition.clone(), off_poles]),
                        ),
                    ));
                }
                continue;
            }
            let whole: Basic = value.condition.clone();
            let disjuncts: Vec<Basic> = if matches!(whole.head(), Head::Or) {
                whole.args().to_vec()
            } else {
                vec![whole.clone()]
            };
            let mut blocked: Vec<Basic> = Vec::new();
            for (branch, condition) in pairs(&value.value) {
                if !gives_a_value(&branch) || negative_oo(&branch) || has_piecewise(&branch) {
                    blocked.push(condition);
                    continue;
                }
                let mut parts_found: Vec<Basic> = vec![condition.clone()];
                if !disjuncts.contains(&condition)
                    && crate::timeout::attempt_within(Some(1.0), || {
                        crate::assumptions::ask::ask(&whole, std::slice::from_ref(&condition), None)
                    })?
                    .flatten()
                        != Some(true)
                {
                    // (the condition of the whole value, unless the branch is one of its cases, or lies in them)
                    parts_found.push(whole.clone());
                }
                parts_found.extend(blocked.iter().map(crate::core::logic::not_));
                parts_found.push(off_poles.clone());
                let rest: Basic = crate::core::logic::and_(&parts_found);
                if rest != false_b {
                    found.push((branch, with_equation(&on_wall, &rest)));
                }
            }
        }
        Ok(found)
    }

    /// The integral at the rational isolated points of the space at which no
    /// case of `pairs_found` gives a value and the integral converges, each
    /// under its equations: the isolated real points of one wall and the
    /// points where curved walls meet (the bug: `1/((t**2 + a)*(t**2 - b*t +
    /// 1))` over `(-1, 1)` had no case at `a = 1, b = 0`, the one real point
    /// of `a**2 + a*b**2 - 2*a + 1 = 0` in its region, where the two
    /// quadratics are equal), `MAX_POINTS` of them, named without a value
    /// when none is found (`_meeting_points`).
    fn meeting_points(
        &mut self,
        pairs_found: &[(Basic, Basic)],
        verified: &[Vec<i32>],
        on_walls: &[(Basic, Basic)],
    ) -> PolyResult<Vec<(Basic, Basic)>> {
        let regions: Vec<Vec<i32>> = self
            .states
            .iter()
            .filter(|state| state.value.is_some())
            .map(|state| state.region.signs.clone())
            .collect();
        // (a point of a wall which is computed on its own is one of its
        // special values; not one of a wall on which the value of the regions
        // holds, which is not computed: `on_walls`)
        let mut positions: Vec<usize> = Vec::new();
        for wall in self.space.linear_walls()? {
            if !on_walls.contains(&wall) {
                positions.extend(self.space.wall_position(&wall)?);
            }
        }
        let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
        let known: ConditionalValue =
            ConditionalValue::new(unevaluated_piecewise(pairs_found), crate::core::logic::or_(&conditions));
        let limit: Option<f64> = timeout();
        let mut found: Vec<(Basic, Basic)> = Vec::new();
        let mut computed: usize = 0;
        for (signs, sample) in self.space.points.clone() {
            let Some(sample) = sample else {
                continue;
            };
            if verified.contains(&signs)
                || positions.iter().any(|i| signs[*i] == 0)
                || !regions
                    .iter()
                    .any(|other| signs.iter().zip(other).all(|(u, v)| u == v || *u == 0))
            {
                continue;
            }
            let values: Values = self.values(&sample);
            if covered(Some(&known), &values)? || self.diverges_where(&sample)? != Some(false) {
                continue;
            }
            let Some((lower, upper, orientation)) = self.ends(&values)? else {
                continue;
            };
            let mut equations: Vec<Basic> = Vec::new();
            for (p, v) in &values {
                equations.push(crate::core::relational::eq(p, v)?);
            }
            let at: Basic = crate::core::logic::and_(&equations);
            let mut value: Option<Basic> = None;
            computed += 1;
            if computed <= MAX_POINTS {
                let g: Basic = xr(&self.f, &values)?;
                let reduced: Option<ConditionalValue> = crate::timeout::attempt_within(limit.map(|t| t / 8.0), || {
                    conditional_integral(&g, &self.x, &lower, &upper, &[], false, false, false)
                })?
                .flatten();
                if let Some(reduced) = reduced {
                    if is_true_b(&reduced.condition) && !super::is_unevaluated(&reduced.value) {
                        let oriented: Basic = if orientation > 0 {
                            reduced.value
                        } else {
                            crate::core::mul::neg(&reduced.value)?
                        };
                        let holds: Option<bool> = crate::timeout::attempt_within(limit.map(|t| t / 16.0), || {
                            self.holds_at(&oriented, &sample)
                        })?;
                        if holds == Some(true) {
                            value = Some(oriented);
                        }
                    }
                }
            }
            match value {
                None => self.timed.open_cells.push(at),
                Some(value) => found.push((value, at)),
            }
        }
        Ok(found)
    }

    /// For the tests, the cells of the walls on which a parameter is a
    /// polynomial in others (`wall[1]` with symbols), with whether the
    /// integral diverges on them ([`Self::diverges_on`] at the samples of
    /// their sides).
    pub(super) fn divergence_on_walls(&self) -> PolyResult<Vec<(Vec<i32>, bool)>> {
        let mut found: Vec<(Vec<i32>, bool)> = Vec::new();
        for wall in self.space.linear_walls()? {
            if wall.1.free_symbols().is_empty() {
                continue;
            }
            let Some(position) = self.space.wall_position(&wall)? else {
                continue;
            };
            for signs in &self.space.realised {
                if signs[position] != 0 || signs.iter().enumerate().any(|(i, sign)| i != position && *sign == 0) {
                    continue;
                }
                let mut beside: Vec<Values> = Vec::new();
                for side in [1, -1] {
                    let mut moved: Vec<i32> = signs.clone();
                    moved[position] = side;
                    if let Some(state) = self.states.iter().find(|state| state.region.signs == moved) {
                        beside.extend(state.region.samples.iter().cloned());
                    }
                }
                found.push((signs.clone(), self.diverges_on(&wall, signs, &beside)?));
            }
        }
        Ok(found)
    }

    /// The first sample of the first region (for the tests).
    pub(super) fn first_sample(&self) -> Option<Values> {
        self.states
            .first()
            .and_then(|state| state.region.samples.first().cloned())
    }

    /// The cases of the parameters: a value in every region where one is
    /// found and confirmed, none where the integral diverges or the samples
    /// of a region disagree, and the values on the walls; `None` when no
    /// region has a value (`complete`).
    pub(super) fn complete(&mut self, generic: &mut dyn FnMut() -> OptCV) -> OptCV {
        if !crate::settings::settings().numerical_checks {
            return Ok(None);
        }
        self.classify()?;
        let convergent: Vec<usize> = (0..self.states.len())
            .filter(|s| self.states[*s].divergent == Some(false))
            .collect();
        if convergent.is_empty() {
            return Ok(None);
        }
        for &s in &convergent {
            if self.timed.spent() {
                break;
            }
            self.candidates(s)?;
        }
        if convergent.iter().any(|s| self.states[*s].value.is_none()) {
            let before: f64 = clock();
            let found: Option<ConditionalValue> = generic()?;
            self.timed.account_elsewhere(before);
            let branches: Vec<Basic> = match &found {
                None => Vec::new(),
                Some(found) => with_principal_forms(&value_branches(&found.value)?)?,
            };
            for &s in &convergent {
                if self.states[s].value.is_none() {
                    let mut candidates: Vec<Basic> = branches.clone();
                    candidates.extend(self.known_values(s));
                    self.settle(s, &candidates)?;
                }
            }
        }
        // the checks which the time cut short, taken up again from the sample they had reached, the nearest to their
        // end first, with an eighth of the time limit in all beyond the time of the regions (as the cells of one
        // parameter, ParameterCases::resume)
        if let Some(timeout) = timeout() {
            let progress = |s: &usize| self.states[*s].verdicts.progress(&self.states[*s].pending);
            let mut order: Vec<usize> = convergent.clone();
            order.sort_by_key(|s| std::cmp::Reverse(progress(s)));
            for s in order {
                for candidate in self.states[s].pending.clone() {
                    if self.states[s].value.is_some() || (self.timed.allowance(timeout) <= 0.0 && self.timed.spent()) {
                        break;
                    }
                    let begun: (f64, f64) = self.timed.overdraw(timeout);
                    let agreed: bool = self.agrees(s, &candidate)?;
                    self.timed.overdrawn(begun);
                    if agreed {
                        self.states[s].value = Some(candidate);
                    }
                }
            }
        }
        self.unify(&convergent)?;
        let mut groups: Vec<(Basic, Vec<usize>)> = Vec::new();
        for &s in &convergent {
            let Some(value) = self.states[s].value.clone() else {
                continue;
            };
            let index: usize = self.states[s].index;
            match groups.iter_mut().find(|(v, _)| *v == value) {
                Some((_, indices)) => indices.push(index),
                None => groups.push((value, vec![index])),
            }
        }
        if groups.is_empty() {
            return Ok(None);
        }
        // (the regions in which the integral converges and which are left without a value, named by the caller which
        // gives the cases)
        for &s in &convergent {
            if self.states[s].value.is_none() {
                let open: Basic = self.on_parameters(&self.space.condition(&[self.states[s].index], &[])?)?;
                self.timed.open_cells.push(open);
            }
        }
        let (verified, covered) = self.continued()?;
        let valued: BTreeSet<Vec<i32>> = groups
            .iter()
            .flat_map(|(_, indices)| indices.iter().map(|i| self.states[*i].region.signs.clone()))
            .collect();
        let mut pairs_found: Vec<(Basic, Basic)> = self.walls(&valued, &covered)?;
        for (value, indices) in &groups {
            let chosen: Vec<Vec<i32>> = indices.iter().map(|i| self.states[*i].region.signs.clone()).collect();
            // (the cells of the walls between two regions of this value)
            let between_cells: Vec<Vec<i32>> = verified
                .iter()
                .filter(|signs| {
                    chosen
                        .iter()
                        .any(|other| signs.iter().zip(other.iter()).all(|(u, v)| u == v || *u == 0))
                })
                .cloned()
                .collect();
            let condition: Basic = self.on_parameters(&self.space.condition(indices, &between_cells)?)?;
            pairs_found.push((value.clone(), condition));
        }
        let mut meeting: Vec<(Basic, Basic)> = self.meeting_points(&pairs_found, &verified, &covered)?;
        meeting.append(&mut pairs_found);
        pairs_found = meeting;
        if pairs_found.len() == 1 {
            let (value, condition) = pairs_found.remove(0);
            return Ok(Some(ConditionalValue::new(value, condition)));
        }
        let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
        Ok(Some(ConditionalValue::new(
            unevaluated_piecewise(&pairs_found),
            crate::core::logic::or_(&conditions),
        )))
    }
}

/// `equation & condition` without the conjuncts of the condition which are
/// disjunctions with the equation itself (`Eq(a, b) & (Eq(a, b) | (b > 0))`,
/// which the canonical form of a union makes) (`_with_equation`).
fn with_equation(equation: &Basic, condition: &Basic) -> Basic {
    let mut parts_found: Vec<Basic> = vec![equation.clone()];
    parts_found.extend(
        conjuncts(condition)
            .into_iter()
            .filter(|part| !(matches!(part.head(), Head::Or) && part.args().contains(equation))),
    );
    crate::core::logic::and_(&parts_found)
}

/// Whether every root and every logarithm of the value is taken at a
/// positive number at the sample `values` (`_real_form`).
fn real_form(value: &Basic, values: &Values) -> PolyResult<bool> {
    let mut seen: Vec<Basic> = Vec::new();
    for node in value.preorder() {
        if seen.contains(&node) {
            continue;
        }
        seen.push(node.clone());
        let inner: Basic = if node.is_pow() {
            let exponent: &Basic = &node.args()[1];
            match exponent.as_rational().filter(|_| exponent.is_number_node()) {
                Some(r) if crate::numbers::denom(r) != crate::numbers::Int::ONE => node.args()[0].clone(),
                _ => continue,
            }
        } else if matches!(node.head(), Head::Function(Function::Log)) {
            node.args()[0].clone()
        } else {
            continue;
        };
        let Some((re, im)) = real_value(&xr(&inner, values)?) else {
            return Ok(false);
        };
        if size(&to_rat(&im)) > tolerance() || to_rat(&re) <= Rat::ZERO {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A value over the range from the lower end in the value over the given
/// one, whose ends have this `orientation`.
fn oriented(value: Basic, orientation: i32) -> R {
    if orientation > 0 {
        Ok(value)
    } else {
        crate::core::mul::neg(&value)
    }
}

/// `value` with `log(Abs(u))` for every `log(u)` of the parameters
/// (`_in_moduli`).
fn in_moduli(value: &Basic) -> R {
    use crate::functions::elementary::{complexes::abs_, exponential::log};
    super::replace_where(
        value,
        &|node: &Basic| node.is_function(Function::Log) && !node.free_symbols().is_empty(),
        &|node: &Basic| log(&abs_(&node.args()[0])?),
    )
}

/// The common form with moduli ([`in_moduli`]) of the cells whose `values`
/// differ by the signs of the arguments of their logarithms, for each of
/// these cells.
fn common_moduli(values: &[(usize, Basic)]) -> PolyResult<Vec<(usize, Basic)>> {
    let mut groups: Vec<(Basic, Vec<&(usize, Basic)>)> = Vec::new();
    for cell in values {
        let common: Basic = in_moduli(&cell.1)?;
        match groups.iter_mut().find(|(value, _)| *value == common) {
            Some((_, members)) => members.push(cell),
            None => groups.push((common, vec![cell])),
        }
    }
    let mut changed: Vec<(usize, Basic)> = Vec::new();
    for (common, members) in groups {
        if members.iter().any(|member| member.1 != members[0].1) {
            changed.extend(members.iter().map(|member| (member.0, common.clone())));
        }
    }
    Ok(changed)
}

/// `value` with `log(Abs(u))` for the logarithms of real numbers `u` whose
/// sign the assumptions do not tell, when one of them is negative at the
/// sample `values` of the parameters; `None` when none is. The terms `I*pi`
/// of an antiderivative in logarithms cancel between the ends where the
/// integral is real, and one form holds in several cells (the bug:
/// `1/(t**2 + a*t + b)` over `(0, 1)` had `atan(a/sqrt(4*b - a**2))` at
/// imaginary numbers where the denominator has real zeros). The caller
/// checks the value (`_with_moduli`).
pub(super) fn with_moduli(value: &Basic, values: &Values) -> OptR {
    use crate::functions::elementary::{complexes::abs_, exponential::log};
    let mut rule: Values = Vec::new();
    let mut negative: bool = false;
    for node in value.atoms(Some(&|n| n.is_function(Function::Log))) {
        let u: &Basic = &node.args()[0];
        if u.free_symbols().is_empty() || u.is_function(Function::Abs) || is(u, Predicate::positive) == Some(true) {
            continue;
        }
        let Some((re, im)) = real_value(&xr(u, values)?) else {
            continue;
        };
        let (re, im) = (to_rat(&re), to_rat(&im));
        if size(&im) > tolerance() * (Rat::ONE + size(&re).max(size(&im))) {
            continue;
        }
        negative = negative || re < Rat::ZERO;
        rule.push((node.clone(), log(&abs_(u)?)?));
    }
    if !negative {
        return Ok(None);
    }
    Ok(Some(xr(value, &rule)?))
}

/// The integral on a wall of the space of the parameters, under a quarter
/// of the time limit of the settings (`_on_the_wall`).
fn on_the_wall(h: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let Some(t) = timeout() else {
        return conditional_integral(h, x, a, b, assumptions, false, false, false);
    };
    let _configured = crate::settings::configure(&crate::settings::Changes {
        timeout: Some(t / 4.0),
        ..Default::default()
    })?;
    conditional_integral(h, x, a, b, assumptions, false, false, false)
}

/// The space of the several real parameters of `Integral(f, (x, a, b))`
/// with the regions which the assumptions (and the flags of the symbols)
/// admit; `None` when there are not two or three parameters, one is not
/// known real, or the space cannot be decomposed, within an eighth of the
/// time limit. With `symbolic_ends` the ends may be polynomials in the
/// parameters (which are then one to three) (`_parameter_regions`).
pub(super) fn parameter_regions(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    symbolic_ends: bool,
) -> PolyResult<Option<ParameterRegions>> {
    let mut free: BTreeSet<Basic> = f.free_symbols();
    free.extend(a.free_symbols());
    free.extend(b.free_symbols());
    free.remove(x);
    let parameters: Vec<Basic> = sorted_symbols(free);
    let symbolic: bool = !a.free_symbols().is_empty() || !b.free_symbols().is_empty();
    let fewest: usize = if symbolic { 1 } else { 2 };
    if !(fewest..=MAX_PARAMETERS).contains(&parameters.len()) || !f.has(x) || (symbolic && !symbolic_ends) {
        return Ok(None);
    }
    for p in &parameters {
        if !known_real(p, assumptions)? {
            return Ok(None);
        }
    }
    let plain: Vec<(Basic, Basic)> = crate::integrals::conditions::plain_symbols(&parameters);
    let mut forward: Values = Vec::new();
    let mut back: Values = Vec::new();
    for p in &parameters {
        if let Some((_, q)) = plain.iter().find(|(s, _)| s == p) {
            forward.push((p.clone(), q.clone()));
            back.push((q.clone(), p.clone()));
        }
    }
    let mut real: Vec<Basic> = Vec::new();
    for p in &parameters {
        real.push(crate::assumptions::facts::element(
            &lookup(&plain, p),
            &crate::sets::sets::reals(),
        )?);
    }
    let statements: Vec<Basic> = crate::integrals::conditions::with_symbol_facts(assumptions, &parameters, &plain)?
        .into_iter()
        .filter(|statement| !real.contains(statement))
        .collect();
    let on_plain: Vec<Basic> = parameters.iter().map(|p| lookup(&plain, p)).collect();
    let g: Basic = if forward.is_empty() {
        f.clone()
    } else {
        xr(f, &forward)?
    };
    let lower: Basic = if forward.is_empty() {
        a.clone()
    } else {
        xr(a, &forward)?
    };
    let upper: Basic = if forward.is_empty() {
        b.clone()
    } else {
        xr(b, &forward)?
    };
    let decomposed = |refine: bool| -> PolyResult<Option<ParameterSpace>> {
        Ok(soft(parameter_space(&g, x, &lower, &upper, &on_plain, &statements, refine))?.flatten())
    };
    let budget: Option<f64> = timeout().map(|t| t / 8.0);
    let space: Option<ParameterSpace> = crate::timeout::attempt_within(budget, || decomposed(false))?.flatten();
    let Some(space) = space.filter(|space| space.regions.len() >= 2) else {
        // (one region: the assumptions settle the position of every singularity, and the methods on the whole
        // space hold in it)
        return Ok(None);
    };
    let mut regions: ParameterRegions = ParameterRegions::new(f, x, a, b, back.clone(), space, assumptions);
    if !crate::settings::settings().numerical_checks {
        return Ok(Some(regions));
    }
    regions.classify()?;
    if regions.states.iter().any(|state| state.divergent.is_none()) {
        // the samples of a region disagree: the singularities lie on different sides of the range in its parts,
        // which the signs of the derivatives at the ends separate
        if let Some(refined) = crate::timeout::attempt_within(budget, || decomposed(true))?.flatten() {
            regions = ParameterRegions::new(f, x, a, b, back, refined, assumptions);
            regions.classify()?;
        }
    }
    Ok(Some(regions))
}

/// `F` when it is an antiderivative in closed form, without cases of its
/// own (`_usable_antiderivative`).
fn usable_antiderivative(big_f: Option<Basic>, g: &Basic) -> Option<Basic> {
    let big_f: Basic = big_f?;
    if has_integral(&big_f) || (has_piecewise(&big_f) && !has_piecewise(g)) {
        return None;
    }
    Some(big_f)
}

/// The sum of the differences of the one-sided limits of `F` over the
/// pieces between the `bounds` (each with its sign, for a point which is
/// not a number); `None` when a limit is infinite or not found (`_between`).
fn between(big_f: &Basic, x: &Basic, bounds: &[(Basic, i32)], assumptions: &[Basic], sample: Option<&Values>) -> OptR {
    let infinities = |e: &Basic| has_head(e, &|h| matches!(h, Head::Infinity | Head::NegativeInfinity));
    let mut total: Basic = Basic::zero();
    for window in bounds.windows(2) {
        let ((lower, below), (upper, above)) = (&window[0], &window[1]);
        let right: Option<Basic> = limit_at(big_f, x, upper, *above, "-", assumptions, sample)?;
        let left: Option<Basic> = limit_at(big_f, x, lower, *below, "+", assumptions, sample)?;
        let (Some(right), Some(left)) = (right, left) else {
            return Ok(None);
        };
        if infinities(&right) || infinities(&left) {
            return Ok(None);
        }
        total = crate::core::add::add(&[total, crate::core::add::sub(&right, &left)?])?;
    }
    Ok(if has_infinity(&total) { None } else { Some(total) })
}

/// The one-sided limit of `F` at `point`; at a symbolic point of the sign
/// `sign_` where that gives nothing, the limit along `x = point*(1 + h)`
/// (`_limit_at`).
fn limit_at(
    big_f: &Basic,
    x: &Basic,
    point: &Basic,
    sign_: i32,
    direction: &str,
    assumptions: &[Basic],
    sample: Option<&Values>,
) -> OptR {
    let number: bool = crate::core::assumptions::is_number(point);
    if !infinite(point) && number {
        // the value at a number where it is finite: the limit under the assumptions of a cell takes the solvers
        // a second at each end, and a value on the wrong side of a cut which ends there gives a candidate which
        // the quadrature refuses
        let at: Option<Basic> = soft(crate::core::subs::subs(big_f, x, point))?;
        if let Some(at) = at {
            if !has_infinity(&at) {
                return Ok(Some(at));
            }
        }
    }
    if let Some(sample) = sample {
        if sign_ == 0 && !point.free_symbols().is_empty() && !infinite(point) {
            // an end of the range with parameters: the value there, when it has a finite number at the sample of
            // the region (the candidate is compared with the quadrature at every sample)
            if let Some(at) = soft(crate::core::subs::subs(big_f, x, point))? {
                if !has_infinity(&at) {
                    let number = match soft(xr(&at, sample))? {
                        Some(moved) => numeric_value(&moved, crate::numeric::dps_to_prec(20)),
                        None => None,
                    };
                    if let Some(number) = number {
                        let (re, im) = parts(&number);
                        if super::to_f64(&re).is_finite() && super::to_f64(&im).is_finite() {
                            return Ok(Some(at));
                        }
                    }
                }
            }
        }
    }
    if !point.free_symbols().is_empty() && radicand_vanishes(big_f, x, point)? {
        // a zero of a radicand inside the range, where the square root is
        // continuous: the value there, a candidate as the one above (the bug:
        // the limit at a of the antiderivative of 1/(sqrt(t*(t - a))*(t +
        // 1)**3) was not found in the time of a step, three times over, and
        // the integral over (0, oo) came back unevaluated)
        if let Some(at) = soft(crate::core::subs::subs(big_f, x, point))? {
            if !has_infinity(&at) {
                return Ok(Some(at));
            }
        }
    }
    if infinite(point) {
        // a sum of logarithms and arctangents with rational coefficients: the coefficients of log(x) cancel and
        // the constants are left; the signs it depends on are read at the sample of the cell
        // (at -oo in -x: the bug: 1/((t**2 - a*t + 1)*(t**2 - b*t + 1)) over the whole line had no value)
        let towards: Basic = if *point == Basic::oo() {
            big_f.clone()
        } else {
            crate::core::subs::subs(big_f, x, &crate::core::mul::neg(x)?)?
        };
        let structural: Option<Basic> =
            crate::integrals::logarithmic::limit_at_infinity(&towards, x, sample.map(Vec::as_slice))?;
        if let Some(structural) = structural {
            if !has_infinity(&structural) {
                return Ok(Some(structural));
            }
        }
    }
    let polylogarithms: bool = big_f
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(Function::PolyLog)));
    if (sample.is_some() || polylogarithms) && !infinite(point) {
        // logarithms which cancel at a zero of their polynomials: at a singular point inside the range (sqrt(a) for
        // log(t**2 - a)*R); and the antiderivatives in polylogarithms, at a point where an argument reaches the
        // branch point 1 or a logarithm beside a vanishing factor its zero (the bug: the limits of log(s + 2)*log(t
        // + 1) - polylog(2, (s + 1)*(t + 1)/(s + 2)) at t = 1/(s + 1) were not found in the time of a step, four
        // times over, the cell a < -1 of log(a*t + 1)/(t + 1) over (0, 1) took the time of all the cells, and the
        // integral came back unevaluated)
        let structural: Option<Basic> =
            crate::integrals::logarithmic::limit_at_point(big_f, x, point, direction, sample.map(Vec::as_slice))?;
        if let Some(structural) = structural {
            if !has_infinity(&structural) {
                return Ok(Some(structural));
            }
        }
    }
    let value: Option<Basic> =
        crate::integrals::antiderivative::one_sided_limit(big_f, x, point, direction, assumptions)?;
    if value.is_some() || number || sign_ == 0 {
        return Ok(value);
    }
    let h: Basic = fresh("h", &[(Predicate::positive, true)]);
    let step: Basic = if (direction == "+") == (sign_ > 0) {
        h.clone()
    } else {
        crate::core::mul::neg(&h)?
    };
    let moved: Basic = crate::core::mul::mul(&[point.clone(), crate::core::add::add(&[Basic::one(), step])?])?;
    let shifted: Basic = crate::core::subs::subs(big_f, x, &moved)?;
    let found = crate::timeout::attempt_within(timeout(), || {
        crate::assumptions::limits::limit(&shifted, &h, &Basic::zero(), "+", assumptions, None)
    });
    let found: Option<Basic> = match found {
        Ok(found) => found,
        Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
        Err(PolyError::Value(_))
        | Err(PolyError::Type(_))
        | Err(PolyError::NotImplemented(_))
        | Err(PolyError::Pole(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(found) = found else {
        return Ok(None);
    };
    if has_head(&found, &|hd| matches!(hd, Head::Limit | Head::Piecewise)) || has_infinity(&found) || found.has(&h) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// Whether a polynomial in `x` under a positive half-integer power in `F` is
/// zero at `point` (`_radicand_vanishes`).
fn radicand_vanishes(big_f: &Basic, x: &Basic, point: &Basic) -> PolyResult<bool> {
    for node in big_f.atoms(Some(&|n: &Basic| root_node(n, true))) {
        let base: &Basic = &node.args()[0];
        if is_positive_exponent(&node)
            && base.has(x)
            && polynomial_in(base, std::slice::from_ref(x))
            && super::expand(&crate::core::subs::subs(base, x, point)?)? == Basic::zero()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `|g(x)| * |x|` does not shrink as `x` grows in the `direction`
/// (`g` algebraic, logarithmic or exponential at infinity): `g` decays no faster than `1/x`, and is not integrable there
/// (`_decays_slowly`).
fn decays_slowly(g: &Basic, x: &Basic, direction: i64) -> PolyResult<bool> {
    let mut sizes: Vec<Real> = Vec::new();
    for k in [3u32, 5, 7] {
        let point: Basic = Basic::from_rational(Rat::from(
            crate::numbers::Int::from(direction) * crate::numbers::Int::from(10u8).pow(k as usize),
        ));
        let Some(at) = soft(crate::core::subs::subs(g, x, &point))? else {
            return Ok(false);
        };
        let Some(value) = numeric_value(&at, crate::numeric::dps_to_prec(30)) else {
            return Ok(false);
        };
        let (re, im) = parts(&value);
        if re.repr().is_infinite() || im.repr().is_infinite() {
            return Ok(false);
        }
        // (not a float: an exponential is beyond them)
        sizes.push(crate::integrals::quadrature::modulus(&(re, im)) * super::rreal(10i64.pow(k)));
    }
    let not_smaller = |u: &Real, v: &Real| -> bool { u * super::rreal(10) >= v * super::rreal(9) };
    Ok(sizes[0] > Real::ZERO && not_smaller(&sizes[1], &sizes[0]) && not_smaller(&sizes[2], &sizes[1]))
}

/// The values of the branches of a value with cases (the value itself
/// without them), those which claim something (`_value_branches`).
fn value_branches(value: &Basic) -> PolyResult<Vec<Basic>> {
    if !has_piecewise(value) {
        return Ok(if gives_a_value(value) {
            vec![value.clone()]
        } else {
            Vec::new()
        });
    }
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(value, None)?;
    if !matches!(folded.head(), Head::Piecewise) {
        return Ok(Vec::new());
    }
    let mut found: Vec<Basic> = Vec::new();
    for (branch, _) in pairs(&folded) {
        if gives_a_value(&branch) && !has_piecewise(&branch) && !found.contains(&branch) {
            found.push(branch);
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// A cubic under a square root whose one real root is the parameter

/// `(A, B)` for `P = A(x) + B*p` with `A` a cubic in `x` with rational
/// coefficients whose derivative has no real root and `B` a rational
/// number, not zero: `P` has then exactly one real root for every real `p`,
/// a strictly monotone function of `p`; `None` for anything else
/// (`_monotone_cubic`).
fn monotone_cubic(big_p: &Basic, x: &Basic, p: &Basic) -> PolyResult<Option<(Poly, Rat)>> {
    let found = soft((|| -> PolyResult<Option<(Poly, Rat)>> {
        let both: Poly = Poly::new(big_p, &[x.clone(), p.clone()])?;
        let in_x: Poly = Poly::new(big_p, std::slice::from_ref(x))?;
        if in_x.degree(0)? != 3 || both.degree(1)? != 1 {
            return Ok(None);
        }
        let big_b: Basic = super::expand(&crate::core::add::sub(
            &crate::core::subs::subs(big_p, p, &Basic::one())?,
            &crate::core::subs::subs(big_p, p, &Basic::zero())?,
        )?)?;
        let big_a: Basic = super::expand(&crate::core::add::sub(
            big_p,
            &crate::core::mul::mul(&[big_b.clone(), p.clone()])?,
        )?)?;
        let Some(b_value) = big_b.as_rational().filter(|_| big_b.is_number_node()).cloned() else {
            return Ok(None);
        };
        if b_value == Rat::ZERO || big_a.has(p) {
            return Ok(None);
        }
        let cubic: Poly = Poly::new(&big_a, std::slice::from_ref(x))?;
        let coefficients: Vec<Basic> = cubic.all_coeffs()?;
        let mut rationals: Vec<Rat> = Vec::new();
        for c in &coefficients {
            let Some(value) = c.as_rational().filter(|_| c.is_number_node()) else {
                return Ok(None);
            };
            rationals.push(value.clone());
        }
        if rationals.len() != 4 {
            return Ok(None);
        }
        let (c3, c2, c1) = (&rationals[0], &rationals[1], &rationals[2]);
        // the discriminant of the derivative 3 c3 x**2 + 2 c2 x + c1
        let four: Rat = Rat::from(crate::numbers::Int::from(4u8));
        let twelve: Rat = Rat::from(crate::numbers::Int::from(12u8));
        let discriminant: Rat = &four * &(c2 * c2) - &twelve * &(c3 * c1);
        if discriminant >= Rat::ZERO {
            return Ok(None);
        }
        Ok(Some((cubic, b_value)))
    })())?;
    Ok(found.flatten())
}

/// `Integral(f, (x, a, b))` for an `f` with the square root of a cubic `P =
/// A(x) + B*p` in `x` which has one real root for every value of the one
/// real parameter `p` (`A` strictly monotone: `x**3 + x + p`), by the
/// change of the parameter to that root `r`: `p = -A(r)/B` is a bijection
/// of the real line, `P = (x - r) Q(x, r)` with a quadratic `Q` without real
/// roots, and the integral with the parameter `r` has its cases on the line
/// of `r` (the position of `r` against the ends), which are intervals of
/// `p`. The value is written with the root as `IndexedRoot`, which is exact
/// and has its numerical value at every number `p`; an end of the range may
/// be that root. (The bug: `1/sqrt(t**3 + t + a)` over `(0, oo)` came back
/// unevaluated: the root is not a rational function of `a`, and the cubic
/// has no factor to order the range against.) The cases are checked against
/// the quadrature at samples of `p`; `None` when there is no such cubic, the
/// parameter has other assumptions than being real, or there is no value
/// (`_by_the_real_root`). `open_cells` receives the cells of the line of the
/// root in which the integral converges and no value was found, as conditions
/// on `p`, and `settled` the conditions of the cases which leave out every
/// point at which their value is not defined.
pub(super) fn by_the_real_root(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    open_cells: &mut Vec<Basic>,
    settled: &mut Vec<Basic>,
) -> OptCV {
    use crate::core::relational as rl;
    let mut parameters: BTreeSet<Basic> = f.free_symbols();
    parameters.extend(a.free_symbols());
    parameters.extend(b.free_symbols());
    parameters.remove(x);
    if parameters.len() != 1 || !crate::settings::settings().numerical_checks {
        return Ok(None);
    }
    let p: Basic = parameters.into_iter().next().expect("one parameter");
    if !known_real(&p, assumptions)? {
        return Ok(None);
    }
    let plain: Vec<(Basic, Basic)> = crate::integrals::conditions::plain_symbols(std::slice::from_ref(&p));
    let q: Basic = lookup(&plain, &p);
    let real: Basic = crate::assumptions::facts::element(&q, &crate::sets::sets::reals())?;
    if crate::integrals::conditions::with_symbol_facts(assumptions, std::slice::from_ref(&p), &plain)?
        .iter()
        .any(|statement| *statement != real)
    {
        return Ok(None);
    }
    let mut radicands: Vec<Basic> = Vec::new();
    for node in f.atoms(Some(&|n: &Basic| n.is_pow())) {
        let exponent: &Basic = &node.args()[1];
        let half: bool = exponent.is_number_node()
            && exponent
                .as_rational()
                .is_some_and(|r| crate::numbers::denom(r) == crate::numbers::Int::from(2));
        if half && node.args()[0].has(x) && !radicands.contains(&node.args()[0]) {
            radicands.push(node.args()[0].clone());
        }
    }
    if radicands.len() != 1 {
        return Ok(None);
    }
    let big_p: Basic = radicands.remove(0);
    let Some((cubic, big_b)) = monotone_cubic(&big_p, x, &p)? else {
        return Ok(None);
    };
    let big_b_expr: Basic = Basic::from_rational(big_b.clone());
    let root: Basic = crate::polys::cad::indexedroot::indexed_root(&big_p, x, 0)?;
    let r: Basic = super::fresh("r", &[(Predicate::real, true)]);
    let cubic_expr: Basic = cubic.as_expr()?;
    let a_r: Basic = crate::core::subs::subs(&cubic_expr, x, &r)?;
    let divided = soft((|| -> PolyResult<(Poly, Poly)> {
        let shifted: Poly = Poly::new(&crate::core::add::sub(&cubic_expr, &a_r)?, std::slice::from_ref(x))?;
        shifted.div(&Poly::new(&crate::core::add::sub(x, &r)?, std::slice::from_ref(x))?)
    })())?;
    let Some((quotient, remainder)) = divided else {
        return Ok(None);
    };
    if !remainder.is_zero() {
        return Ok(None);
    }
    let factored: Basic = crate::core::mul::mul(&[crate::core::add::sub(x, &r)?, quotient.as_expr()?])?;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(big_p.clone(), factored);
    let mut g: Basic = f.xreplace(&rule);
    let mut ends: Vec<Basic> = Vec::new();
    for end in [a, b] {
        if *end == root {
            ends.push(r.clone());
        } else if end.has(&p) {
            return Ok(None);
        } else {
            ends.push(end.clone());
        }
    }
    if g.has(&p) {
        let forward: Basic = crate::core::mul::div(&crate::core::mul::neg(&a_r)?, &big_b_expr)?;
        g = crate::core::subs::subs(&g, &p, &forward)?;
    }
    let mut inner_open: Vec<Basic> = Vec::new();
    let mut inner_settled: Vec<Basic> = Vec::new();
    let inner: Option<ConditionalValue> = conditional_integral_with_cells(
        &g,
        x,
        &ends[0],
        &ends[1],
        &[],
        false,
        false,
        false,
        &mut inner_open,
        &mut inner_settled,
    )?;
    let Some(inner) = inner else {
        return Ok(None);
    };
    // r rel c for a rational c is a relation of p: A is monotone
    let lead: Basic = cubic.LC()?;
    let Some(lead) = lead.as_rational().filter(|_| lead.is_number_node()).cloned() else {
        return Ok(None);
    };
    let reverses: bool = (lead > Rat::ZERO) == (big_b > Rat::ZERO);
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    back.insert(r.clone(), root.clone());
    let rational = |e: &Basic| -> Option<Rat> { e.as_rational().filter(|_| e.is_number_node()).cloned() };
    let is_number = |e: &Basic| crate::core::assumptions::is_number(e);
    let on_parameter = |condition: &Basic| -> R {
        use crate::core::basic::RelOp;
        let mut relations: HashMap<Basic, Basic> = HashMap::new();
        for atom in condition.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(_)))) {
            let Head::Relational(op) = atom.head() else {
                continue;
            };
            if !atom.has(&r) {
                continue;
            }
            let (mut lhs, mut rhs) = (atom.args()[0].clone(), atom.args()[1].clone());
            let mut mirrored: bool = false;
            if rhs == r && is_number(&lhs) {
                std::mem::swap(&mut lhs, &mut rhs);
                mirrored = true;
            }
            if lhs != r || !(rational(&rhs).is_some() || (is_number(&rhs) && is(&rhs, Predicate::real) == Some(true))) {
                relations.insert(atom.clone(), atom.xreplace(&back));
                continue;
            }
            let bound: Basic = super::expand(&crate::core::mul::div(
                &crate::core::mul::neg(&crate::core::subs::subs(&cubic_expr, x, &rhs)?)?,
                &big_b_expr,
            )?)?;
            // r > c iff A(r) > A(c) (lead > 0) iff -B p > A(c)
            let greater: bool = matches!(op, RelOp::Gt | RelOp::Ge) != mirrored;
            let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
            let relation: Basic = match op {
                RelOp::Eq => rl::eq(&p, &bound)?,
                RelOp::Ne => rl::ne(&p, &bound)?,
                _ if greater != reverses => {
                    if strict {
                        rl::gt(&p, &bound)?
                    } else {
                        rl::ge(&p, &bound)?
                    }
                }
                _ => {
                    if strict {
                        rl::lt(&p, &bound)?
                    } else {
                        rl::le(&p, &bound)?
                    }
                }
            };
            relations.insert(atom.clone(), relation);
        }
        Ok(condition.xreplace(&relations))
    };
    let found_pairs: Vec<(Basic, Basic)> = match inner.cases() {
        Some(cases) => cases,
        None => vec![(inner.value.clone(), inner.condition.clone())],
    };
    // a value which holds off isolated points of its case (the one branch
    // of a Piecewise under conditions Ne(r, c)): the points leave the
    // condition of the case, and are bounds of the cases as the others
    let mut pairs_found: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in found_pairs {
        if off_isolated_points(&value) {
            let branch: &Basic = &value.args()[0];
            let joined: Basic = crate::core::logic::and_(&[condition.clone(), branch.args()[1].clone()]);
            pairs_found.push((branch.args()[0].clone(), joined));
        } else {
            pairs_found.push((value, condition));
        }
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in &pairs_found {
        if has_integral(value) {
            continue;
        }
        cases.push((value.xreplace(&back), on_parameter(condition)?));
    }
    if cases.is_empty() {
        return Ok(None);
    }
    // the cases at values of p at which the root is a rational number: on both sides of every bound of the cases
    // on the line of r
    let mut marks: Vec<Rat> = Vec::new();
    for (_, condition) in &pairs_found {
        for atom in condition.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(_)))) {
            let other: &Basic = if atom.args()[0] == r {
                &atom.args()[1]
            } else {
                &atom.args()[0]
            };
            if let Some(value) = rational(other) {
                if !marks.contains(&value) {
                    marks.push(value);
                }
            }
        }
    }
    marks.sort();
    let number = |q: Rat| Basic::from_rational(q);
    let mut samples: Vec<Rat> = Vec::new();
    if marks.is_empty() {
        samples = vec![
            crate::numbers::rat(-5, 3),
            crate::numbers::rat(-1, 4),
            crate::numbers::rat(2, 5),
            crate::numbers::rat(7, 3),
        ];
    } else {
        let two: Rat = Rat::from(crate::numbers::Int::from(2u8));
        let third: Rat = crate::numbers::rat(1, 3);
        let first: &Rat = &marks[0];
        let last: &Rat = &marks[marks.len() - 1];
        samples.push(first - &two);
        samples.push(first - &third);
        for window in marks.windows(2) {
            samples.push((&window[0] + &window[1]) / &two);
        }
        samples.push(last + &third);
        samples.push(last + &two);
        // and the bounds themselves, for the cases which hold at one of
        // them alone (the bug: with a case Eq(r, 0) among those on the
        // line of the root, which no sample between the bounds confirms,
        // t/sqrt(t**3 + t + a) over (0, 1) had no value at all)
        samples.extend(marks.iter().cloned());
    }
    // (and the isolated points which are not rational: the bug: the case at r
    // = -1 - sqrt(10)/2 of t/sqrt(t**3 + t + a) over (0, 2) was not confirmed
    // by any sample, and the integral had no value at all)
    let mut points: Vec<Basic> = samples.into_iter().map(number).collect();
    for (_, condition) in &pairs_found {
        if matches!(condition.head(), Head::Relational(crate::core::basic::RelOp::Eq)) && condition.args()[0] == r {
            let point: &Basic = &condition.args()[1];
            if is_number(point) && rational(point).is_none() && is(point, Predicate::real) == Some(true) {
                points.push(point.clone());
            }
        }
    }
    let mut confirmed: Vec<usize> = vec![0; cases.len()];
    for sample in points {
        let at_p: Basic = super::expand(&crate::core::mul::div(
            &crate::core::mul::neg(&crate::core::subs::subs(&cubic_expr, x, &sample)?)?,
            &big_b_expr,
        )?)?;
        let values: Values = vec![(p.clone(), at_p)];
        let (lower, upper) = (xr(a, &values)?, xr(b, &values)?);
        let indexed = |e: &Basic| has_head(e, &|h| matches!(h, Head::IndexedRoot));
        if !lower.free_symbols().is_empty() || !upper.free_symbols().is_empty() || indexed(&lower) || indexed(&upper) {
            return Ok(None);
        }
        let mut which: Vec<usize> = Vec::new();
        for (i, (_, condition)) in cases.iter().enumerate() {
            if is_true_b(&xr(condition, &values)?) {
                which.push(i);
            }
        }
        // (once for each case: the cells on the line of the root were checked
        // at their samples, and what is checked here is the way back to the
        // parameter)
        let Some(&first) = which.first().filter(|first| confirmed[**first] == 0) else {
            continue;
        };
        let Some(expected) = quadrature_with(&xr(f, &values)?, x, &lower, &upper, std::slice::from_ref(&sample), true)?
        else {
            continue;
        };
        if agrees(&cases[first].0, expected, &values)? != Some(true) {
            return Ok(None);
        }
        confirmed[first] += 1;
    }
    if confirmed.contains(&0) {
        return Ok(None);
    }
    // the values of p at the bounds of the cases at which none of them
    // holds: the integral at that number, a case of its own when it has
    // a value which the quadrature confirms (the bug: t/sqrt(t**3 + t +
    // a) over (0, 1) had no value at a = 0 and at a = -2, where the root
    // of the cubic is an end of the range)
    for mark in &marks {
        let at_p: Basic = crate::core::mul::div(
            &crate::core::mul::neg(&crate::core::subs::subs(&cubic_expr, x, &number(mark.clone()))?)?,
            &big_b_expr,
        )?;
        let values: Values = vec![(p.clone(), at_p.clone())];
        let mut holds: bool = false;
        for (_, condition) in &cases {
            if is_true_b(&xr(condition, &values)?) {
                holds = true;
                break;
            }
        }
        if holds {
            continue;
        }
        let (lower, upper) = (xr(a, &values)?, xr(b, &values)?);
        let indexed = |e: &Basic| has_head(e, &|h| matches!(h, Head::IndexedRoot));
        if !lower.free_symbols().is_empty() || !upper.free_symbols().is_empty() || indexed(&lower) || indexed(&upper) {
            continue;
        }
        let g_at: Basic = xr(f, &values)?;
        let Some(isolated) = conditional_integral(&g_at, x, &lower, &upper, &[], false, false, false)? else {
            continue;
        };
        if !is_true_b(&isolated.condition) || has_integral(&isolated.value) {
            continue;
        }
        let Some(expected) = quadrature_with(&g_at, x, &lower, &upper, &[number(mark.clone())], true)? else {
            continue;
        };
        if agrees(&isolated.value, expected, &Vec::new())? != Some(true) {
            continue;
        }
        cases.push((isolated.value.clone(), crate::core::relational::eq(&p, &at_p)?));
    }
    for condition in &inner_open {
        open_cells.push(on_parameter(condition)?);
    }
    for condition in &inner_settled {
        settled.push(on_parameter(condition)?);
    }
    if cases.len() == 1 {
        let (value, condition) = cases.remove(0);
        return Ok(Some(ConditionalValue::new(value, condition)));
    }
    let conditions: Vec<Basic> = cases.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        unevaluated_piecewise(&cases),
        crate::core::logic::or_(&conditions),
    )))
}

/// The parts of a conjunction, or the condition itself (`And.make_args`).
fn conjuncts(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    }
}

/// Whether a condition is a conjunction of inequations `Ne(...)`
/// (`all(isinstance(part, Ne) for part in And.make_args(condition))`).
fn only_inequations(condition: &Basic) -> bool {
    conjuncts(condition)
        .iter()
        .all(|part| matches!(part.head(), Head::Relational(crate::core::basic::RelOp::Ne)))
}

/// Whether `value` is the one branch of a `Piecewise` under conditions
/// `Ne(parameter, point)`: a value which holds off isolated points of the
/// cell it was found in (`_off_isolated_points`).
fn off_isolated_points(value: &Basic) -> bool {
    if !matches!(value.head(), Head::Piecewise) || value.args().len() != 1 {
        return false;
    }
    let branch: &Basic = &value.args()[0];
    matches!(branch.head(), Head::ExprCondPair) && only_inequations(&branch.args()[1])
}

/// The unevaluated `Piecewise` of the pairs (the class `Piecewise`).
pub(super) fn unevaluated_piecewise(pairs: &[(Basic, Basic)]) -> Basic {
    crate::functions::elementary::piecewise::piecewise_node(
        pairs
            .iter()
            .map(|(v, c)| crate::functions::elementary::piecewise::expr_cond_pair(v, c))
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Poles which are removable on a curve of the space of the parameters

/// The cases of `first`, then those of `second` where the first claim
/// nothing; the first alone when it has no condition (`_cases_before`).
pub(super) fn cases_before(first: Option<ConditionalValue>, second: Option<ConditionalValue>) -> OptCV {
    let (Some(first), Some(second)) = (&first, &second) else {
        return Ok(if first.is_none() { second } else { first });
    };
    if is_true_b(&first.condition) {
        return Ok(Some(first.clone()));
    }
    let mut pairs_found: Vec<(Basic, Basic)> = claimed_cases(Some(first));
    for (value, condition) in claimed_cases(Some(second)) {
        // (a case of the second which a case of the first with its value contains says nothing new)
        let mut contained: bool = false;
        for (earlier, holds) in &pairs_found {
            if value != *earlier {
                continue;
            }
            let query: Basic = crate::core::logic::and_(&[condition.clone(), crate::core::logic::not_(holds)]);
            let verdict =
                crate::timeout::attempt_within(Some(2.0), || crate::assumptions::sat::satisfiable(&query, &[], None))?;
            if matches!(verdict, Some(crate::assumptions::sat::Sat::Unsatisfiable)) {
                contained = true;
                break;
            }
        }
        if !contained {
            pairs_found.push((value, condition));
        }
    }
    let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        unevaluated_piecewise(&pairs_found),
        crate::core::logic::or_(&conditions),
    )))
}

/// The cases of a value, each with its condition (`_claimed_cases`).
pub(super) fn claimed_cases(found: Option<&ConditionalValue>) -> Vec<(Basic, Basic)> {
    let Some(found) = found else {
        return Vec::new();
    };
    match found.cases() {
        Some(cases) => cases,
        None => vec![(found.value.clone(), found.condition.clone())],
    }
}

/// Whether a case of the value found claims a value at the point `values`
/// of the parameters (`_covered`).
fn covered(found: Option<&ConditionalValue>, values: &Values) -> PolyResult<bool> {
    for (value, condition) in claimed_cases(found) {
        let Some(holds) = soft(xr(&condition, values))? else {
            continue;
        };
        if !is_true_b(&holds) {
            continue;
        }
        let Some(at) = soft(xr(&value, values))? else {
            continue;
        };
        if !has_integral(&at) && !has_infinity(&at) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The cases of the value found as candidates for the integral where a pole
/// is removable: as they are (on the principal sheet,
/// [`with_principal_forms`]), and in the forms of positive parameters, the
/// powers of products and the logarithms of products and powers expanded
/// (`log(1/b)/sqrt(1/b)` as `-log(b)*sqrt(b)`), which continue differently
/// to the other values of the parameters (the quadrature of each cell
/// decides) (`_continuation_candidates`).
fn continuation_candidates(found: Option<&ConditionalValue>) -> PolyResult<Vec<Basic>> {
    let claimed: Vec<Basic> = claimed_cases(found)
        .into_iter()
        .map(|(value, _)| value)
        .filter(|value| gives_a_value(value) && !has_piecewise(value))
        .collect();
    let mut candidates: Vec<Basic> = with_principal_forms(&claimed)?;
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: true,
        complex: false,
        trig: false,
        func: false,
    };
    for value in candidates.clone() {
        let forced = soft((|| -> R {
            let based: Basic = crate::core::function::expand_with(&value, true, hints)?;
            let logs: Basic = crate::core::function::expand_log(&based, true, true, false)?;
            crate::simplify::powsimp::powdenest(&logs, true, false)
        })())?;
        let Some(forced) = forced else {
            continue;
        };
        if !candidates.contains(&forced) && !has_nan_or_zoo(&forced) {
            candidates.push(forced);
        }
    }
    Ok(candidates)
}

/// The value of `Integral(f, (x, a, b))` at the value `v` of its one
/// parameter `p`, when the integral converges there: a candidate which is
/// defined at the point, or the integral without the parameter by the
/// methods (under a quarter of the time limit, or the `whole` of it), in
/// agreement with the quadrature between the singular points; `None` when it
/// diverges, or has no value which the quadrature confirms
/// (`_integral_at_point`).
#[allow(clippy::too_many_arguments)]
fn integral_at_point(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    p: &Basic,
    v: &Basic,
    candidates: &[Basic],
    whole: bool,
) -> OptR {
    let g: Basic = xr(f, &[(p.clone(), v.clone())])?;
    if has_infinity(&g) || g.free_symbols().iter().any(|s| s != x) {
        return Ok(None);
    }
    let Some(points) = singular_points(&g, x, a, b)? else {
        return Ok(None);
    };
    let Some((closed, inside)) = points_in_range(&points, a, b)? else {
        return Ok(None);
    };
    for r in &closed {
        if (r != b && grows_like_a_pole_with(&g, x, r, true, true)?)
            || (r != a && grows_like_a_pole_with(&g, x, r, false, true)?)
        {
            return Ok(None);
        }
    }
    for (end, direction) in [(a, -1i64), (b, 1)] {
        if infinite(end) && decays_slowly(&g, x, direction)? {
            return Ok(None);
        }
    }
    let Some(expected) = quadrature_with(&g, x, a, b, &inside, !closed.is_empty())? else {
        return Ok(None);
    };
    let nothing: Values = Vec::new();
    let confirmed = |value: &Basic| -> PolyResult<bool> {
        if !value.free_symbols().is_empty() || has_integral(value) || has_piecewise(value) || has_infinity(value) {
            return Ok(false);
        }
        Ok(agrees(value, expected, &nothing)? == Some(true))
    };
    for candidate in candidates {
        let Some(at) = soft(xr(candidate, &[(p.clone(), v.clone())]))? else {
            continue;
        };
        if confirmed(&at)? {
            return Ok(Some(at));
        }
    }
    let direct: Option<ConditionalValue> = if whole {
        conditional_integral(&g, x, a, b, &[], false, false, false)?
    } else {
        on_the_wall(&g, x, a, b, &[])?
    };
    if let Some(direct) = direct {
        if is_true_b(&direct.condition) && confirmed(&direct.value)? {
            return Ok(Some(direct.value));
        }
    }
    Ok(None)
}

/// The cases of the isolated values of the one parameter at which a
/// logarithm vanishes at a pole (the real roots of the `loci`), appended to
/// `pairs`: the values at which the integral has no value yet and converges
/// (`_removable_points`).
#[allow(clippy::too_many_arguments)]
fn removable_points(
    found: Option<&ConditionalValue>,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    p: &Basic,
    loci: &[Basic],
    assumptions: &[Basic],
    pairs_found: &mut Vec<(Basic, Basic)>,
) -> PolyResult<()> {
    let candidates: Vec<Basic> = continuation_candidates(found)?;
    let mut seen: Vec<Basic> = Vec::new();
    for locus in loci {
        let Some(roots) = soft(crate::polys::complexrootof::real_roots(locus, Some(p), true))? else {
            continue;
        };
        for v in roots {
            if seen.contains(&v) {
                continue;
            }
            seen.push(v.clone());
            let point: Values = vec![(p.clone(), v.clone())];
            if covered(found, &point)?
                || crate::assumptions::ask::ask(&crate::core::relational::eq(p, &v)?, assumptions, None)? == Some(false)
            {
                continue;
            }
            if let Some(value) = integral_at_point(f, x, a, b, p, &v, &candidates, true)? {
                pairs_found.push((value, crate::core::relational::eq(p, &v)?));
            }
        }
    }
    Ok(())
}

/// The cases of the curves `p = g(r)` of the plane of two parameters on
/// which a logarithm vanishes at a pole (the `loci` which are linear in a
/// parameter with a rational coefficient), appended to `pairs`: the integral
/// on the curve has the one parameter `r`, and in each cell of its line in
/// which it converges and the value found claims nothing, the cases of the
/// value found are the candidates (the analytic continuations of the
/// integral from the regions in which it converges: where the residue of
/// the pole vanishes, the continuations round it agree), each compared with
/// the quadrature at the samples of the cell; the cuts of the line by the
/// values of their neighbours, or the integral at the cut
/// (`_removable_walls`).
#[allow(clippy::too_many_arguments)]
fn removable_walls(
    found: Option<&ConditionalValue>,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    parameters: &[Basic],
    loci: &[Basic],
    assumptions: &[Basic],
    pairs_found: &mut Vec<(Basic, Basic)>,
) -> PolyResult<()> {
    let candidates: Vec<Basic> = continuation_candidates(found)?;
    for locus in loci {
        let mut wall: Option<(Basic, Basic)> = None;
        for p in parameters {
            if !locus.has(p) {
                continue;
            }
            let poly: Poly = Poly::new(locus, std::slice::from_ref(p))?;
            let slope: Basic = poly.nth(&[1])?;
            if poly.degree(0)? == 1 && is_rational_number(&slope) {
                wall = Some((
                    p.clone(),
                    crate::core::mul::div(&crate::core::mul::neg(&poly.nth(&[0])?)?, &slope)?,
                ));
                break;
            }
        }
        let Some((p, g)) = wall else {
            continue;
        };
        let rest: Vec<Basic> = parameters.iter().filter(|r| **r != p).cloned().collect();
        if rest.len() != 1 {
            continue;
        }
        let r: Basic = rest[0].clone();
        let rule: Values = vec![(p.clone(), g.clone())];
        let substituted = (|| -> PolyResult<(Basic, Vec<Basic>)> {
            let h: Basic = xr(f, &rule)?;
            let mut under: Vec<Basic> = Vec::new();
            for statement in assumptions {
                under.push(xr(statement, &rule)?);
            }
            Ok((h, under))
        })();
        let (h, under) = match substituted {
            Ok(found) => found,
            Err(PolyError::ZeroDivision(_)) | Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => continue,
            Err(e) => return Err(e),
        };
        if has_infinity(&h) || under.contains(&crate::core::logic::false_()) {
            continue;
        }
        let kept: Vec<Basic> = under.into_iter().filter(|statement| !is_true_b(statement)).collect();
        let Some(mut line) = parameter_cases(&h, x, a, b, &kept)? else {
            continue;
        };
        line.classify()?;
        let mut on_wall: Vec<Basic> = Vec::new();
        for candidate in &candidates {
            on_wall.push(xr(candidate, &rule)?);
        }
        let mut open_states: Vec<usize> = Vec::new();
        let mut claimed: Vec<usize> = Vec::new();
        for i in 0..line.states.len() {
            if line.states[i].divergent != Some(false) {
                continue;
            }
            let at: Vec<Basic> = line.states[i].points();
            let mut all_covered: bool = !at.is_empty();
            for v in &at {
                let point: Values = vec![(p.clone(), xr(&g, &[(r.clone(), v.clone())])?), (r.clone(), v.clone())];
                if !covered(found, &point)? {
                    all_covered = false;
                    break;
                }
            }
            if all_covered {
                if line.states[i].cell.point.is_none() {
                    continue;
                }
                // (a cut with a case of its own: the value of its neighbours on the curve, when it holds there,
                // joins their cells)
                claimed.push(i);
            }
            open_states.push(i);
        }
        // the candidate which holds in the most cells first: one case for the cells of one value
        let intervals: Vec<usize> = open_states
            .iter()
            .copied()
            .filter(|i| line.states[*i].cell.point.is_none())
            .collect();
        let mut holds: Vec<Vec<usize>> = Vec::new();
        for candidate in &on_wall {
            let mut cells: Vec<usize> = Vec::new();
            for &i in &intervals {
                if line.agrees(i, candidate)? {
                    cells.push(i);
                }
            }
            holds.push(cells);
        }
        let mut order: Vec<usize> = (0..on_wall.len()).collect();
        order.sort_by_key(|k| std::cmp::Reverse(holds[*k].len()));
        for k in order {
            for &i in &holds[k] {
                if line.states[i].value.is_none() {
                    line.states[i].value = Some(on_wall[k].clone());
                }
            }
        }
        for &i in &open_states {
            let Some(cut) = line.states[i].cell.point.clone() else {
                continue;
            };
            line.timed.grant(16.0);
            let mut known: Vec<Basic> = line.known_values(i);
            known.extend(on_wall.iter().cloned());
            let defined: Vec<Basic> = known.into_iter().filter(|value| line.defined_at(value, &cut)).collect();
            if line.settle(i, &defined)? || line.timed.spent() || claimed.contains(&i) {
                continue;
            }
            line.cut_candidates(i, &cut)?;
            if line.states[i].value.is_some() || line.timed.spent() {
                continue;
            }
            if let Some(value) = integral_at_point(&h, x, a, b, &r, &cut, &[], false)? {
                line.states[i].value = Some(value);
            }
        }
        let mut groups: Vec<(Basic, Vec<usize>)> = Vec::new();
        for &i in &open_states {
            let Some(value) = line.states[i].value.clone() else {
                continue;
            };
            let index: usize = line.states[i].index;
            match groups.iter_mut().find(|(v, _)| *v == value) {
                Some((_, indices)) => indices.push(index),
                None => groups.push((value, vec![index])),
            }
        }
        for (value, indices) in groups {
            // (the case of the value found which continues onto the curve is written as it is, in both
            // parameters)
            let mut written: Basic = value.clone();
            for (candidate, restricted) in candidates.iter().zip(on_wall.iter()) {
                if *restricted == value {
                    written = candidate.clone();
                    break;
                }
            }
            let condition: Basic =
                crate::core::logic::and_(&[crate::core::relational::eq(&p, &g)?, line.condition(&indices)?]);
            pairs_found.push((written, condition));
        }
    }
    Ok(())
}

/// The value found for `Integral(f, (x, a, b))` with the cases in which a
/// pole of the integrand `log(P)**k * ...` is removable, the logarithm
/// vanishing at it, on a curve of the plane of two real parameters or at
/// isolated values of one ([`crate::integrals::parameterline::removable_polynomials`]):
/// the integral diverges in the region round the curve, where the pole lies
/// in the range, and converges on it (the bug: `log(t**2 + a)/(t**2 + b)`
/// over `(0, oo)` had the cases of `b > 0` alone; for `b < 0` it converges
/// on the line `a = b + 1`, where `log(t**2 + a)` is zero at the pole
/// `sqrt(-b)`). The cases come first, under a quarter of the time limit;
/// each value agrees with the quadrature at the samples of its cell, and
/// the value at an isolated value of one parameter, the integral without
/// the parameter, with the quadrature there
/// (`_with_removable_singularities`).
pub(super) fn with_removable_singularities(
    found: Option<ConditionalValue>,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> OptCV {
    if !crate::settings::settings().numerical_checks
        || !has_head(f, &|h| matches!(h, Head::Function(Function::Log)))
        || !a.free_symbols().is_empty()
        || !b.free_symbols().is_empty()
        || ![a, b].iter().all(|end| infinite(end) || is_rational_number(end))
    {
        return Ok(found);
    }
    let mut free: BTreeSet<Basic> = f.free_symbols();
    free.remove(x);
    let parameters: Vec<Basic> = sorted_symbols(free);
    if !(1..=2).contains(&parameters.len()) {
        return Ok(found);
    }
    let loci: Vec<Basic> = crate::integrals::parameterline::removable_polynomials(f, x)?;
    if loci.is_empty() {
        return Ok(found);
    }
    for p in &parameters {
        if !known_real(p, assumptions)? {
            return Ok(found);
        }
    }
    let mut pairs_found: Vec<(Basic, Basic)> = Vec::new();
    let budget: Option<f64> = timeout().map(|t| t / 4.0);
    if parameters.len() == 1 {
        // (the integral at a point has no parameter, and the methods take their time on it: half of the limit)
        crate::timeout::attempt_within(budget.map(|t| 2.0 * t), || {
            removable_points(
                found.as_ref(),
                f,
                x,
                a,
                b,
                &parameters[0],
                &loci,
                assumptions,
                &mut pairs_found,
            )
        })?;
    } else {
        crate::timeout::attempt_within(budget, || {
            removable_walls(
                found.as_ref(),
                f,
                x,
                a,
                b,
                &parameters,
                &loci,
                assumptions,
                &mut pairs_found,
            )
        })?;
    }
    if pairs_found.is_empty() {
        return Ok(found);
    }
    let first: usize = pairs_found.len();
    for (value, condition) in claimed_cases(found.as_ref()) {
        // (a case at a point of a curve which has its case now is left out)
        if let Some(point) = crate::special_values::condition_point(&condition)? {
            let keys: BTreeSet<Basic> = point.iter().map(|(k, _)| k.clone()).collect();
            let wanted: BTreeSet<Basic> = parameters.iter().cloned().collect();
            if !point.is_empty() && keys == wanted {
                let mut inside: bool = false;
                for (_, earlier) in &pairs_found[..first] {
                    if is_true_b(&xr(earlier, &point)?) {
                        inside = true;
                        break;
                    }
                }
                if inside {
                    continue;
                }
            }
        }
        pairs_found.push((value, condition));
    }
    let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        unevaluated_piecewise(&pairs_found),
        crate::core::logic::or_(&conditions),
    )))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::integrals::definite::{definite_integral, Options};

    /// Whether the time is up in the comparison of a value at the values of
    /// the parameters.
    type Interruption = Box<dyn FnMut(&Basic, &Values) -> bool>;

    thread_local! {
        static INTERRUPTION: RefCell<Option<Interruption>> = const { RefCell::new(None) };
    }

    /// The comparisons which the test in course interrupts last until the
    /// time limit in force expires.
    pub(super) fn interrupted(value: &Basic, values: &Values) -> PolyResult<()> {
        let up: bool = INTERRUPTION.with(|i| i.borrow_mut().as_mut().is_some_and(|f| f(value, values)));
        if up {
            loop {
                crate::timeout::check()?;
            }
        }
        Ok(())
    }

    fn with_interruption<T>(interruption: Interruption, compute: impl FnOnce() -> T) -> T {
        INTERRUPTION.with(|i| *i.borrow_mut() = Some(interruption));
        let found: T = compute();
        INTERRUPTION.with(|i| *i.borrow_mut() = None);
        found
    }

    /// `Integral(1/(t**2 - a), (t, 0, 1))` for a real `a`, with its integrand
    /// and `a`.
    fn integral() -> (Basic, Basic, Basic) {
        let t: Basic = crate::core::Symbol::new("t", &[]).0;
        let a: Basic = crate::core::Symbol::new("a", &[(Predicate::real, true)]).0;
        let square: Basic = crate::core::power::pow(&t, &Basic::int(2)).unwrap();
        let below: Basic = crate::core::add::sub(&square, &a).unwrap();
        let f: Basic = crate::core::mul::div(&Basic::one(), &below).unwrap();
        (f, t, a)
    }

    fn cases(f: &Basic, t: &Basic) -> Vec<(Basic, String)> {
        let value: Basic = definite_integral(f, t, &Basic::zero(), &Basic::one(), &[], &Options::default()).unwrap();
        pairs(&value).into_iter().map(|(v, c)| (v, c.to_string())).collect()
    }

    fn sample_beyond_one(values: &Values) -> Option<Rat> {
        values
            .first()
            .and_then(|(_, v)| v.as_rational().cloned())
            .filter(|v| *v > Rat::ONE)
    }

    fn short_limit() -> crate::settings::Configured {
        crate::settings::configure(&crate::settings::Changes {
            timeout: Some(8.0),
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn a_check_cut_short_is_taken_up_again() {
        // the bug: a cell whose check ran out of the time of the cells was left without its value, with the
        // candidate found and confirmed at the samples before; here the time cuts the check of every candidate of
        // the cell a > 1 at its third sample, once: the check goes on from that sample, and the value is that of a
        // free machine
        let _limit = short_limit();
        let (f, t, _) = integral();
        let free: Vec<(Basic, String)> = cases(&f, &t);
        let calls: std::rc::Rc<RefCell<Vec<(Basic, Rat)>>> = std::rc::Rc::default();
        let seen = calls.clone();
        let third: Rat = Rat::from(crate::numbers::Int::from(12));
        let cut_at: Rat = third.clone();
        let cut: Vec<(Basic, String)> = with_interruption(
            Box::new(move |value, values| {
                let Some(v) = sample_beyond_one(values) else {
                    return false;
                };
                let call: (Basic, Rat) = (value.clone(), v);
                let first: bool = !seen.borrow().contains(&call);
                seen.borrow_mut().push(call.clone());
                call.1 == cut_at && first
            }),
            || cases(&f, &t),
        );
        let calls: Vec<(Basic, Rat)> = calls.borrow().clone();
        assert!(calls.iter().any(|(_, v)| *v == third));
        for call in calls.iter().filter(|(_, v)| *v != third) {
            assert_eq!(calls.iter().filter(|other| *other == call).count(), 1, "{call:?}");
        }
        assert_eq!(cut, free);
        let conditions: Vec<&str> = free.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(conditions, ["a < 0", "a > 1", "True"]);
    }

    #[test]
    fn a_cell_left_without_its_value_is_a_named_case() {
        // the bug: a cell whose computation ran out of its time was left out without a trace, and the last case did
        // not tell a cell which was not finished from one where the integral diverges (0 <= a <= 1 here)
        let _limit = short_limit();
        let (f, t, _) = integral();
        let cut: Vec<(Basic, String)> =
            with_interruption(Box::new(|_, values| sample_beyond_one(values).is_some()), || {
                cases(&f, &t)
            });
        let conditions: Vec<&str> = cut.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(conditions, ["a < 0", "a > 1", "True"]);
        assert!(!has_integral(&cut[0].0));
        assert!(matches!(cut[1].0.head(), Head::Integral) && cut[1].0 == cut[2].0);
        // (no case for the cells where the integral diverges, nor for a cell with its value)
        let free: Vec<(Basic, String)> = cases(&f, &t);
        assert_eq!(free.len(), 3);
        assert!(!has_integral(&free[0].0) && !has_integral(&free[1].0));
    }

    #[test]
    fn the_exact_number_of_a_negative_float_keeps_its_sign() {
        // (the bug of the Python: the mantissa of an mpmath number has no sign; the one of a float here has)
        let number = |p: i64, q: i64| Basic::from_rational(crate::numbers::rat(p, q));
        for (p, q) in [(-2, 1), (-3, 4), (3, 4), (0, 1)] {
            let (re, _) = real_value(&number(p, q)).unwrap();
            assert_eq!(to_rat(&re), crate::numbers::rat(p, q));
        }
    }
}
