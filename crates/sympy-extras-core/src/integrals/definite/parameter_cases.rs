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
    agrees, conditional_integral, fresh, gives_a_value, grows_like_a_pole_with, has_head, has_infinity,
    has_nan_or_zoo, is_true_b, mpf, pairs, quadrature_with, singular_points, sorted_symbols, true_b, with, xr,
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
use crate::timeout::clock;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type OptCV = PolyResult<Option<ConditionalValue>>;

/// The samples of a cell of the line of a parameter at which a value must
/// agree with the quadrature (every sample of a cell with fewer)
/// (`_CELL_AGREEMENTS`).
const CELL_AGREEMENTS: usize = 3;

/// The walls of the space of the parameters on which the integral is
/// computed (`_MAX_WALLS`).
const MAX_WALLS: usize = 4;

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
fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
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

/// The real part of a number at 20 digits.
fn real_value(e: &Basic) -> Option<(Real, Real)> {
    let value = numeric_value(e, crate::numeric::dps_to_prec(20))?;
    Some(parts(&value))
}

fn to_rat(x: &Real) -> Rat {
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

// ---------------------------------------------------------------------------
// The time

/// The time of the cases: a `part` of the time limit from the start, the
/// time of the methods on the whole line or space (`elsewhere`) not
/// counted (`_Timed`).
struct Timed {
    part: f64,
    start: f64,
    elsewhere: f64,
}

impl Timed {
    fn new(part: f64) -> Timed {
        Timed { part, start: clock(), elsewhere: 0.0 }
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

    /// One step under the time limit divided by `share`, within the time of
    /// the cases; `None` when that is spent (`_attempt`).
    fn attempt<T>(&self, share: f64, compute: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
        let budget: Option<f64> = self.budget(share);
        if budget.is_some_and(|b| b <= 0.0) {
            return Ok(None);
        }
        crate::timeout::attempt_within(budget, compute)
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

/// What is known of the integral in one cell of the line of a parameter
/// (`_CellState`).
struct CellState {
    index: usize,
    cell: Cell,
    divergent: Option<bool>,
    inside: HashMap<Basic, Vec<Basic>>,
    singular: HashMap<Basic, bool>,
    expected: HashMap<Basic, Option<(f64, f64)>>,
    value: Option<Basic>,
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
        }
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
    /// whether an antiderivative was not found within the time of a step
    slow: bool,
}

impl ParameterCases {
    fn at(&self, e: &Basic, v: &Basic) -> R {
        xr(e, &[(self.p.clone(), v.clone())])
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

    /// The cells in which the integral does not diverge, as a condition on
    /// the parameter; `None` when a cell is not classified (`guard`).
    pub(super) fn guard(&mut self) -> OptR {
        self.classify()?;
        if self.states.iter().any(|state| state.divergent.is_none()) {
            return Ok(None);
        }
        let kept: Vec<usize> =
            self.states.iter().filter(|state| state.divergent == Some(false)).map(|state| state.index).collect();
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
        let budget: Option<f64> = self.timed.budget(4.0);
        if budget.is_some_and(|b| b <= 0.0) {
            return Ok(false);
        }
        let verdict = crate::timeout::attempt_within(budget, || self.confirmed(i, value))?;
        Ok(verdict == Some(true))
    }

    fn confirmed(&mut self, i: usize, value: &Basic) -> PolyResult<bool> {
        let points: Vec<Basic> = self.states[i].points();
        let mut confirmed: usize = 0;
        for v in &points {
            if !self.states[i].expected.contains_key(v) {
                let expected: Option<(f64, f64)> = match self.inside(i, v)? {
                    None => None,
                    Some(inside) => {
                        let integrable: bool = self.states[i].singular.get(v).copied().unwrap_or(false);
                        let g: Basic = self.at(&self.f, v)?;
                        quadrature_with(&g, &self.x, &self.a, &self.b, &inside, integrable)?
                    }
                };
                self.states[i].expected.insert(v.clone(), expected);
            }
            let Some(expected) = self.states[i].expected.get(v).copied().flatten() else {
                continue;
            };
            let verdict: Option<bool> = agrees(value, expected, &vec![(self.p.clone(), v.clone())]);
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
        let Some(found) = self
            .timed
            .attempt(8.0, || crate::integrals::antiderivative::singularities(g, &x, under, None))?
            .flatten()
        else {
            return Ok(None);
        };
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
            .attempt(8.0, || crate::integrals::antiderivative::antiderivative(g, &x, &[], false))?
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
            let found: Option<Basic> = self
                .timed
                .attempt(4.0, || crate::integrals::antiderivative::antiderivative(&f, &x, &assumptions, false))?
                .flatten();
            self.shared = Some(usable_antiderivative(found, &self.f));
        }
        Ok(self.shared.clone().flatten())
    }

    fn has_half_powers(&self) -> bool {
        self.f.preorder().iter().any(|node| {
            node.is_pow()
                && node.args()[1].is_number_node()
                && node.args()[1].as_rational().is_some_and(|r| crate::numbers::denom(r) == crate::numbers::Int::from(2))
        })
    }

    /// The antiderivative of `log(P)*R` by parts in the forms of the cell of
    /// the `sample` (`_sampled_antiderivative`).
    fn sampled_antiderivative(&self, sample: &Basic) -> OptR {
        let here: Values = vec![(self.p.clone(), sample.clone())];
        crate::integrals::logarithmic::logarithm_times_rational(&self.f, &self.x, Some(&here))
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
            let Some(total) = self.timed.attempt(8.0, || between(&form, &x, &bounds, under, sample))?.flatten() else {
                continue;
            };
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

    /// The candidates for the value in an interval of the line, offered in
    /// turn (`_interval_candidates`).
    fn interval_candidates(&mut self, i: usize) -> PolyResult<()> {
        let sample: Basic = self.states[i].cell.samples[0].clone();
        let located: Option<Vec<Basic>> = self.inside(i, &sample)?;
        let expected: Option<usize> = located.as_ref().map(Vec::len);
        let cell_condition: Basic = self.states[i].cell.condition(&self.p)?;
        let within: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&cell_condition));
        if let Some(expected) = expected {
            // a logarithm of a polynomial times a rational function, by parts in the forms of this cell, the
            // singular points inside the range by the formulas
            let here: Values = vec![(self.p.clone(), sample.clone())];
            let sampled: Option<Basic> = {
                let this: &ParameterCases = self;
                this.timed.attempt(8.0, || this.sampled_antiderivative(&sample))?.flatten()
            };
            let zeros: Option<Vec<Basic>> = match &sampled {
                None => None,
                Some(_) => {
                    let mut polynomials: Vec<Basic> = Vec::new();
                    for polynomial in &self.line.polynomials {
                        polynomials.push(xr(polynomial, &[(self.q.clone(), self.p.clone())])?);
                    }
                    formula_zeros(&polynomials, &self.x)?
                }
            };
            let quick: Option<Vec<(Basic, i32)>> = match &zeros {
                None => None,
                Some(zeros) => placed_inside(zeros, &here, &self.a, &self.b, expected)?,
            };
            if quick.is_some()
                && self.offer_limit_values(i, sampled, &within, quick.as_deref(), Some(&here), None)?
            {
                return Ok(());
            }
        }
        if expected.is_some() && self.has_half_powers() {
            // a square root of a cubic or a quartic whose roots the relations of the cell order: Legendre's
            // elliptic integrals
            let (f, x, a, b) = (self.f.clone(), self.x.clone(), self.a.clone(), self.b.clone());
            let reduced = self
                .timed
                .attempt(4.0, || crate::integrals::elliptic::elliptic_integral(&f, &x, &a, &b, &within))?
                .flatten();
            if let Some(reduced) = reduced {
                if is_true_b(&reduced.condition) && self.offer(i, &reduced.value)? {
                    return Ok(());
                }
            }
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
            self.offer_limit_values(i, shared, &within, inside.as_deref(), None, None)?;
        }
        Ok(())
    }

    fn defined_at(&self, value: &Basic, cut: &Basic) -> bool {
        let Ok(at) = self.at(value, cut) else {
            return false;
        };
        crate::core::assumptions::is_number(&at) && is(&at, Predicate::finite) == Some(true) && !has_infinity(&at)
    }

    /// Offers the candidates in turn; whether a value was found (`_settle`).
    fn settle(&mut self, i: usize, candidates: &[Basic]) -> PolyResult<bool> {
        for candidate in candidates {
            if self.agrees(i, candidate)? {
                self.states[i].value = Some(candidate.clone());
                return Ok(true);
            }
            if self.timed.spent() {
                break;
            }
        }
        Ok(false)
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
                    found.push(value.clone());
                }
            }
        }
        found
    }

    /// The cases of the parameter: a value in every cell where one is found
    /// and confirmed, none where the integral diverges; `None` when no
    /// interval of the line has a value (`complete`).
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
        if intervals.is_empty() {
            return Ok(None);
        }
        for &i in &intervals {
            if self.timed.spent() {
                break;
            }
            self.interval_candidates(i)?;
        }
        if intervals.iter().any(|i| self.states[*i].value.is_none()) {
            let before: f64 = clock();
            let found: Option<ConditionalValue> = generic()?;
            self.timed.account_elsewhere(before);
            let branches: Vec<Basic> = match &found {
                None => Vec::new(),
                Some(found) => with_principal_forms(&value_branches(&found.value)?)?,
            };
            for &i in &intervals {
                if self.states[i].value.is_none() {
                    let mut candidates: Vec<Basic> = branches.clone();
                    candidates.extend(self.known_values(i));
                    self.settle(i, &candidates)?;
                }
            }
        }
        for &i in &points {
            let Some(cut) = self.states[i].cell.point.clone() else {
                continue;
            };
            // (a value of a neighbouring cell which is defined at the cut as it is written: 2*sqrt(-a)*atan(1/
            // sqrt(-a)) has the limit 0 at a = 0 and no value there)
            let defined: Vec<Basic> =
                self.known_values(i).into_iter().filter(|value| self.defined_at(value, &cut)).collect();
            if self.settle(i, &defined)? || self.timed.spent() {
                continue;
            }
            let g: Basic = self.at(&self.f, &cut)?;
            let (x, a, b) = (self.x.clone(), self.a.clone(), self.b.clone());
            let direct = self
                .timed
                .attempt(8.0, || conditional_integral(&g, &x, &a, &b, &[], false, false, false))?
                .flatten();
            if let Some(direct) = direct {
                if is_true_b(&direct.condition) {
                    self.settle(i, std::slice::from_ref(&direct.value))?;
                }
            }
        }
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
        if groups.is_empty() || intervals.iter().all(|i| self.states[*i].value.is_none()) {
            // (nothing, or the cuts alone: the methods on the whole line have the value under their own
            // condition, or nothing has)
            return Ok(None);
        }
        if groups.len() == 1 && groups[0].1.len() == self.states.len() {
            return Ok(Some(ConditionalValue::new(groups[0].0.clone(), true_b())));
        }
        let mut pairs_found: Vec<(Basic, Basic)> = Vec::new();
        for (value, indices) in &groups {
            pairs_found.push((value.clone(), self.condition(indices)?));
        }
        if pairs_found.len() == 1 {
            let (value, condition) = pairs_found.remove(0);
            return Ok(Some(ConditionalValue::new(value, condition)));
        }
        let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
        Ok(Some(ConditionalValue::new(
            crate::functions::elementary::piecewise::piecewise(&pairs_found)?,
            crate::core::logic::or_(&conditions),
        )))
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
fn known_real(p: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is(p, Predicate::extended_real) == Some(true) {
        return Ok(true);
    }
    let query: Basic = crate::assumptions::facts::element(p, &crate::sets::sets::reals())?;
    Ok(crate::assumptions::ask::ask(&query, assumptions, None)? == Some(true))
}

fn lookup(plain: &[(Basic, Basic)], p: &Basic) -> Basic {
    plain.iter().find(|(s, _)| s == p).map_or_else(|| p.clone(), |(_, q)| q.clone())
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
            .into_iter()
            .filter(|statement| *statement != real)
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
        } else if !verdicts.iter().all(|v| *v == true_b() || *v == crate::core::logic::false_()) {
            return Ok(None);
        }
    }
    if admissible.is_empty() {
        return Ok(None);
    }
    let states: Vec<CellState> = admissible.iter().map(|i| CellState::new(*i, line.cells[*i].clone())).collect();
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
        slow: false,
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
        }
    }

    /// The sample on the parameters of the integrand (`_values`).
    fn values(&self, sample: &Values) -> Values {
        sample.iter().map(|(q, v)| (lookup(&self.back, q), v.clone())).collect()
    }

    fn on_parameters(&self, condition: &Basic) -> R {
        if self.back.is_empty() {
            return Ok(condition.clone());
        }
        xr(condition, &self.back)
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
        let Some((closed, inside)) = points_in_range(&points, &self.a, &self.b)? else {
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
        if has_nan_or_zoo(&g) || !self.locate(s, i)? {
            return Ok(None);
        }
        let mut closed: Vec<Basic> = self.states[s].inside[&i].clone();
        if self.states[s].singular[&i] {
            for end in [&self.a, &self.b] {
                if !infinite(end) && !closed.contains(end) {
                    closed.push(end.clone());
                }
            }
        }
        for r in &closed {
            if (*r != self.b && grows_like_a_pole_with(&g, &self.x, r, true, true)?)
                || (*r != self.a && grows_like_a_pole_with(&g, &self.x, r, false, true)?)
            {
                return Ok(Some(true));
            }
        }
        for (end, direction) in [(&self.a, -1i64), (&self.b, 1)] {
            if infinite(end) && decays_slowly(&g, &self.x, direction)? {
                return Ok(Some(true));
            }
        }
        Ok(Some(false))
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
        let budget: Option<f64> = self.timed.budget(2.0);
        if budget.is_some_and(|b| b <= 0.0) {
            return Ok(false);
        }
        Ok(crate::timeout::attempt_within(budget, || self.confirmed(s, value))? == Some(true))
    }

    fn confirmed(&mut self, s: usize, value: &Basic) -> PolyResult<bool> {
        let samples: Vec<Values> = self.states[s].region.samples.clone();
        let cells: usize = self.states[s].region.cells;
        let mut confirmed: usize = 0;
        for (i, sample) in samples.iter().enumerate() {
            let values: Values = self.values(sample);
            if !self.states[s].expected.contains_key(&i) {
                let expected: Option<(f64, f64)> = if self.locate(s, i)? {
                    let inside: Vec<Basic> = self.states[s].inside[&i].clone();
                    let integrable: bool = self.states[s].singular[&i];
                    quadrature_with(&xr(&self.f, &values)?, &self.x, &self.a, &self.b, &inside, integrable)?
                } else {
                    None
                };
                self.states[s].expected.insert(i, expected);
            }
            let verdict: Option<bool> = match self.states[s].expected[&i] {
                None => None,
                Some(expected) => agrees(value, expected, &values),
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
    fn antiderivative(&mut self, values: &Values) -> OptR {
        let rational: bool = crate::core::expr::polynomial_like(
            &self.f,
            std::slice::from_ref(&self.x),
            crate::core::expr::PolynomialKind::Rational,
        ) == Some(true);
        let mut found: Option<Basic> = if rational {
            crate::integrals::logarithmic::rational_antiderivative(&self.f, &self.x, true, Some(values))?
        } else {
            crate::integrals::logarithmic::logarithm_times_rational(&self.f, &self.x, Some(values))?
        };
        if found.is_none() {
            if self.shared.is_none() {
                self.shared = Some(crate::integrals::antiderivative::antiderivative(
                    &self.f,
                    &self.x,
                    &self.assumptions,
                    false,
                )?);
            }
            found = self.shared.clone().flatten();
        }
        Ok(usable_antiderivative(found, &self.f))
    }

    /// The singular points of the integrand strictly inside the range as
    /// expressions in the parameters, in their order, placed by their
    /// values at the sample, each with its sign there (`_symbolic_inside`).
    fn symbolic_inside(&self, under: &[Basic], values: &Values, expected: usize) -> PolyResult<Option<Vec<(Basic, i32)>>> {
        if expected == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut polynomials: Vec<Basic> = Vec::new();
        for polynomial in &self.space.polynomials {
            polynomials.push(xr(polynomial, &self.back)?);
        }
        if let Some(zeros) = formula_zeros(&polynomials, &self.x)? {
            if let Some(quick) = placed_inside(&zeros, values, &self.a, &self.b, expected)? {
                return Ok(Some(quick));
            }
        }
        let (f, x) = (self.f.clone(), self.x.clone());
        let Some(found) = self
            .timed
            .attempt(8.0, || crate::integrals::antiderivative::singularities(&f, &x, under, None))?
            .flatten()
        else {
            return Ok(None);
        };
        placed_inside(&found, values, &self.a, &self.b, expected)
    }

    /// The candidates for the value in a region: the antiderivative in the
    /// forms of the region between the ends and the singular points inside
    /// the range, with real logarithms and as it is; then the values of the
    /// other regions (`_candidates`), offered in turn.
    fn candidates(&mut self, s: usize) -> PolyResult<()> {
        let values: Values = self.values(&self.states[s].region.samples[0].clone());
        let budget: Option<f64> = self.timed.budget(4.0);
        let found: Option<Basic> = if budget.is_some_and(|b| b <= 0.0) {
            None
        } else {
            crate::timeout::attempt_within(budget, || self.antiderivative(&values))?.flatten()
        };
        if let Some(big_f) = found {
            let condition: Basic = self.on_parameters(&self.space.condition(&[self.states[s].index], &[])?)?;
            let under: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&condition));
            let count: usize = self.states[s].inside.get(&0).map_or(0, Vec::len);
            if let Some(inside) = self.symbolic_inside(&under, &values, count)? {
                let mut forms: Vec<Basic> = vec![crate::integrals::antiderivative::real_logarithms(&big_f, &self.x)?];
                if !forms.contains(&big_f) {
                    forms.push(big_f.clone());
                }
                let mut bounds: Vec<(Basic, i32)> = vec![(self.a.clone(), 0)];
                bounds.extend(inside);
                bounds.push((self.b.clone(), 0));
                for form in forms {
                    let x: Basic = self.x.clone();
                    let total = self.timed.attempt(8.0, || between(&form, &x, &bounds, &under, Some(&values)))?.flatten();
                    if let Some(total) = total {
                        if self.offer(s, &total)? {
                            return Ok(());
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
                let (Some(above), Some(below)) = (above, below) else {
                    every = false;
                    continue;
                };
                let (Some(value), Some(other)) = (&above.value, &below.value) else {
                    every = false;
                    continue;
                };
                if value != other {
                    every = false;
                    continue;
                }
                let mut samples: Vec<Values> = above.region.samples.clone();
                samples.extend(below.region.samples.iter().cloned());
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
        Ok((verified, covered))
    }

    fn holds_on(&self, wall: &(Basic, Basic), signs: &[i32], value: &Basic, samples: &[Values]) -> PolyResult<bool> {
        let (q, g) = wall;
        let mut confirmed: usize = 0;
        let mut seen: Vec<Values> = Vec::new();
        for sample in samples {
            let mut moved: Values = sample.clone();
            let on_wall: Basic = xr(g, sample)?;
            for entry in moved.iter_mut() {
                if entry.0 == *q {
                    entry.1 = on_wall.clone();
                }
            }
            if seen.contains(&moved) || moved.iter().any(|(_, v)| !is_rational_number(v)) {
                continue;
            }
            seen.push(moved.clone());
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
            if at.as_slice() != signs {
                continue;
            }
            let values: Values = self.values(&moved);
            let mut points: Vec<Basic> = Vec::new();
            let g_at: Basic = xr(&self.f, &values)?;
            if has_nan_or_zoo(&g_at) {
                return Ok(false);
            }
            for polynomial in &self.space.polynomials {
                let u: Basic = xr(polynomial, &moved)?;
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
            let Some((closed, inside)) = points_in_range(&points, &self.a, &self.b)? else {
                return Ok(false);
            };
            let Some(expected) = quadrature_with(&g_at, &self.x, &self.a, &self.b, &inside, !closed.is_empty())? else {
                return Ok(false);
            };
            if agrees(value, expected, &values) != Some(true) {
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
            states.iter().filter(|s| this.states[**s].value.as_ref() == Some(value)).count()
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

    /// The integral on the walls on which a parameter is a polynomial in the
    /// others, each with its condition (`_walls`).
    fn walls(&self, valued: &BTreeSet<Vec<i32>>, covered: &[(Basic, Basic)]) -> PolyResult<Vec<(Basic, Basic)>> {
        let mut found: Vec<(Basic, Basic)> = Vec::new();
        let limit: Option<f64> = timeout();
        let mut walls: Vec<((Basic, Basic), i32)> = Vec::new();
        for wall in self.space.linear_walls()? {
            if covered.contains(&wall) {
                continue;
            }
            let mut key: i32 = 1;
            if let Some(position) = self.space.wall_position(&wall)? {
                for signs in valued {
                    let mut other: Vec<i32> = signs.clone();
                    other[position] = -signs[position];
                    if valued.contains(&other) {
                        key = 0;
                        break;
                    }
                }
            }
            walls.push((wall, key));
        }
        walls.sort_by_key(|(_, key)| *key);
        let false_b: Basic = crate::core::logic::false_();
        for ((q, g), _) in walls.into_iter().take(MAX_WALLS) {
            let p: Basic = lookup(&self.back, &q);
            let renamed: Values = self.space.parameters.iter().map(|other| (other.clone(), lookup(&self.back, other))).collect();
            let at: Basic = xr(&g, &renamed)?;
            let rule: Values = vec![(p.clone(), at.clone())];
            let substituted = (|| -> PolyResult<(Basic, Vec<Basic>)> {
                let h: Basic = xr(&self.f, &rule)?;
                let mut under: Vec<Basic> = Vec::new();
                for statement in &self.assumptions {
                    under.push(xr(statement, &rule)?);
                }
                Ok((h, under))
            })();
            let (h, under) = match substituted {
                Ok(found) => found,
                Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
                Err(PolyError::ZeroDivision(_)) | Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => continue,
                Err(e) => return Err(e),
            };
            if has_infinity(&h) || under.contains(&false_b) {
                continue;
            }
            let kept: Vec<Basic> = under.into_iter().filter(|statement| !is_true_b(statement)).collect();
            let value = crate::timeout::attempt_within(limit.map(|t| t / 2.0), || {
                on_the_wall(&h, &self.x, &self.a, &self.b, &kept)
            })?
            .flatten();
            let Some(value) = value else {
                continue;
            };
            if value.condition == false_b {
                continue;
            }
            // the cases of the wall are cases of the space, in their order (a branch which gives no value keeps
            // the points of its condition from the branches after it)
            let on_wall: Basic = crate::core::relational::eq(&p, &at)?;
            let negative_oo = |e: &Basic| has_head(e, &|h| matches!(h, Head::NegativeInfinity));
            if !matches!(value.value.head(), Head::Piecewise) {
                if gives_a_value(&value.value) && !negative_oo(&value.value) {
                    found.push((value.value.clone(), crate::core::logic::and_(&[on_wall, value.condition.clone()])));
                }
                continue;
            }
            let whole: Basic = value.condition.clone();
            let disjuncts: Vec<Basic> =
                if matches!(whole.head(), Head::Or) { whole.args().to_vec() } else { vec![whole.clone()] };
            let mut blocked: Vec<Basic> = Vec::new();
            for (branch, condition) in pairs(&value.value) {
                if !gives_a_value(&branch) || negative_oo(&branch) || has_piecewise(&branch) {
                    blocked.push(condition);
                    continue;
                }
                let mut parts_found: Vec<Basic> = vec![on_wall.clone(), condition.clone()];
                if !disjuncts.contains(&condition) {
                    // (the condition of the whole value, unless the branch is one of its cases)
                    parts_found.push(whole.clone());
                }
                parts_found.extend(blocked.iter().map(crate::core::logic::not_));
                found.push((branch, crate::core::logic::and_(&parts_found)));
            }
        }
        Ok(found)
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
        let convergent: Vec<usize> =
            (0..self.states.len()).filter(|s| self.states[*s].divergent == Some(false)).collect();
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
                    chosen.iter().any(|other| signs.iter().zip(other.iter()).filter(|(u, v)| u != v).count() == 1)
                })
                .cloned()
                .collect();
            let condition: Basic = self.on_parameters(&self.space.condition(indices, &between_cells)?)?;
            pairs_found.push((value.clone(), condition));
        }
        if pairs_found.len() == 1 {
            let (value, condition) = pairs_found.remove(0);
            return Ok(Some(ConditionalValue::new(value, condition)));
        }
        let conditions: Vec<Basic> = pairs_found.iter().map(|(_, c)| c.clone()).collect();
        Ok(Some(ConditionalValue::new(
            crate::functions::elementary::piecewise::piecewise(&pairs_found)?,
            crate::core::logic::or_(&conditions),
        )))
    }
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
/// time limit (`_parameter_regions`).
pub(super) fn parameter_regions(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ParameterRegions>> {
    let mut free: BTreeSet<Basic> = f.free_symbols();
    free.extend(a.free_symbols());
    free.extend(b.free_symbols());
    free.remove(x);
    let parameters: Vec<Basic> = sorted_symbols(free);
    if !(2..=MAX_PARAMETERS).contains(&parameters.len())
        || !f.has(x)
        || !a.free_symbols().is_empty()
        || !b.free_symbols().is_empty()
    {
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
        real.push(crate::assumptions::facts::element(&lookup(&plain, p), &crate::sets::sets::reals())?);
    }
    let statements: Vec<Basic> = crate::integrals::conditions::with_symbol_facts(assumptions, &parameters, &plain)?
        .into_iter()
        .filter(|statement| !real.contains(statement))
        .collect();
    let on_plain: Vec<Basic> = parameters.iter().map(|p| lookup(&plain, p)).collect();
    let g: Basic = if forward.is_empty() { f.clone() } else { xr(f, &forward)? };
    let decomposed = |refine: bool| -> PolyResult<Option<ParameterSpace>> {
        Ok(soft(parameter_space(&g, x, a, b, &on_plain, &statements, refine))?.flatten())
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
    if *point == Basic::oo() {
        // a sum of logarithms and arctangents with rational coefficients: the coefficients of log(x) cancel and
        // the constants are left; the signs it depends on are read at the sample of the cell
        let structural: Option<Basic> =
            crate::integrals::logarithmic::limit_at_infinity(big_f, x, sample.map(Vec::as_slice))?;
        if let Some(structural) = structural {
            if !has_infinity(&structural) {
                return Ok(Some(structural));
            }
        }
    }
    if let Some(sample) = sample {
        if !infinite(point) {
            // logarithms which cancel at a zero of their polynomials: at a singular point inside the range
            let structural: Option<Basic> =
                crate::integrals::logarithmic::limit_at_point(big_f, x, point, direction, Some(sample))?;
            if let Some(structural) = structural {
                if !has_infinity(&structural) {
                    return Ok(Some(structural));
                }
            }
        }
    }
    let value: Option<Basic> = crate::integrals::antiderivative::one_sided_limit(big_f, x, point, direction, assumptions)?;
    if value.is_some() || number || sign_ == 0 {
        return Ok(value);
    }
    let h: Basic = fresh("h", &[(Predicate::positive, true)]);
    let step: Basic = if (direction == "+") == (sign_ > 0) { h.clone() } else { crate::core::mul::neg(&h)? };
    let moved: Basic = crate::core::mul::mul(&[point.clone(), crate::core::add::add(&[Basic::one(), step])?])?;
    let shifted: Basic = crate::core::subs::subs(big_f, x, &moved)?;
    let found = crate::timeout::attempt_within(timeout(), || {
        crate::assumptions::limits::limit(&shifted, &h, &Basic::zero(), "+", assumptions, None)
    });
    let found: Option<Basic> = match found {
        Ok(found) => found,
        Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
        Err(PolyError::Value(_)) | Err(PolyError::Type(_)) | Err(PolyError::NotImplemented(_)) | Err(PolyError::Pole(_)) => {
            return Ok(None)
        }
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

/// Whether `|g(x)| * |x|` does not shrink as `x` grows in the `direction`:
/// `g` decays no faster than `1/x`, and is not integrable there
/// (`_decays_slowly`).
fn decays_slowly(g: &Basic, x: &Basic, direction: i64) -> PolyResult<bool> {
    let mut sizes: Vec<f64> = Vec::new();
    for k in [3u32, 5, 7] {
        let point: Basic = Basic::from_rational(Rat::from(crate::numbers::Int::from(direction) * crate::numbers::Int::from(10u8).pow(k as usize)));
        let Some(at) = soft(crate::core::subs::subs(g, x, &point))? else {
            return Ok(false);
        };
        let Some(value) = numeric_value(&at, crate::numeric::dps_to_prec(30)) else {
            return Ok(false);
        };
        let (re, im) = parts(&value);
        let (re, im) = (super::to_f64(&re), super::to_f64(&im));
        if !re.is_finite() || !im.is_finite() {
            return Ok(false);
        }
        sizes.push(re.hypot(im) * 10f64.powi(k as i32));
    }
    Ok(sizes[0] > 0.0 && sizes[1] >= 0.9 * sizes[0] && sizes[2] >= 0.9 * sizes[1])
}

/// The values of the branches of a value with cases (the value itself
/// without them), those which claim something (`_value_branches`).
fn value_branches(value: &Basic) -> PolyResult<Vec<Basic>> {
    if !has_piecewise(value) {
        return Ok(if gives_a_value(value) { vec![value.clone()] } else { Vec::new() });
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
