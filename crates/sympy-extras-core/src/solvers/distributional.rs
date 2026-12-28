//! Port of `sympy_extras/solvers/distributional.py`: functions with jumps and
//! point masses on the real line, the quadratures and the checks of linear
//! ODEs with discontinuous or distributional right-hand sides.
//!
//! A right-hand side built from `Heaviside`, `DiracDelta` (and its
//! derivatives), `sign`, `Abs`, `Min`, `Max` and `Piecewise` with conditions in
//! the variable `x` is, on the real line, a *step form* ([`StepForm`]): sorted
//! points `p_1 < ... < p_m`, a smooth expression `P_k` on each open interval
//! `(p_k, p_{k+1})` and point masses `c delta^(j)(x - q)` with constant
//! weights,
//!
//! `f = P_0 + sum_k theta(x - p_k) (P_k - P_{k-1}) + sum c delta^(j)(x - q)`.
//!
//! [`step_form`] builds it bottom-up: the sums, products and functions of step
//! forms piece by piece on the common refinement of their points, the points of
//! `Heaviside(u)`, `sign(u)`, `Abs(u)`, `Min`, `Max` and of the conditions of a
//! `Piecewise` the real roots of the arguments (the differences of the sides of
//! the relations) inside each interval, their values decided at a sample point
//! of each interval; a delta of a linear argument is a point mass,
//! `delta^(j)(c (x - q)) = c^-j |c|^-1 delta^(j)(x - q)`, and the product of a
//! smooth `g` with a point mass is `g delta^(j)(x - q) = sum_i (-1)^i
//! binom(j, i) g^(i)(q) delta^(j-i)(x - q)` (Gel'fand and Shilov, *Generalized
//! functions*, volume 1, 1964, chapter 1). The points must be ordered: numbers,
//! or symbols whose order the assumptions decide (one symbolic point is always
//! ordered).
//!
//! The antiderivative of a step form ([`step_antiderivative`]) is the
//! distributional one: an antiderivative `E_k` of each piece, the constants
//! chosen so that it is continuous at every point, a jump `c` at a mass
//! `c delta(x - q)`, and `c delta^(j-1)` for `c delta^(j)`. So variation of
//! parameters, whose particular solution is made of such antiderivatives, gives
//! the solution of the equation in the sense of distributions (Kanwal,
//! *Generalized functions: theory and applications*, 3rd edition, 2004, chapter
//! 4): `y, ..., y^(n-2)` continuous and `y^(n-1)` jumping by `c/a_n(q)` at a
//! mass `c delta(x - q)` of the right-hand side (Green's function). The answer
//! is written in the family of the right-hand side ([`in_family`]): `Heaviside`
//! (and `DiracDelta`) for a right-hand side with them; `Abs` for one with only
//! `sign` and `Abs` when every jump can be written so (the solution is `A +
//! sum_k sign(x - p_k) B_k`, and `sign(x - p) B(x)` is `B(p + Abs(x - p))` for
//! `B` odd about `p`, `Abs(x - p) B(x)/(x - p)` when `x - p` divides `B`);
//! `Piecewise` otherwise.
//!
//! [`distributional_check`] decides whether an explicit solution solves an
//! equation with steps in the sense of distributions: the solution is written
//! with `Heaviside` functions, differentiated (the derivative of a jump is a
//! delta), substituted, and the residual brought to a step form, whose pieces
//! and point masses must all vanish. A `Piecewise` solution which jumps where
//! the equation does not allow it (`y = C1*exp(-x) + Piecewise((1, x < 1), (0,
//! True))` for `y' + y = Piecewise((1, x < 1), (0, True))`) solves the equation
//! on each interval but not on the line, and is rejected.
//!
//! The variable `x` is taken real: these functions of `x` have no other meaning
//! as distributions. The value at a jump (`Heaviside(0) = 1/2`) is not part of a
//! step form, whose functions are defined almost everywhere.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, is_expr, is_integer_class};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::functions::special::delta_functions::{dirac_delta, heaviside};
use crate::solvers::kovacic::{coefficients as poly_coefficients, replaced};

type R = PolyResult<Basic>;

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
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn abs_(e: &Basic) -> R {
    crate::functions::elementary::complexes::abs_(e)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn is_piecewise(e: &Basic) -> bool {
    matches!(e.head(), Head::Piecewise)
}
/// The condition of a pair of a `Piecewise`.
fn condition_of(pair: &Basic) -> &Basic {
    &pair.args()[1]
}

/// What the polynomial routines and the evaluations raise on what they cannot
/// take (`_FAILURES`: `ValueError`, `TypeError`, `ZeroDivisionError`,
/// `NotImplementedError`, `ArithmeticError`).
pub(crate) fn failure(e: &PolyError) -> bool {
    match e {
        PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// The value, `None` for a [`failure`].
fn soft<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(value) => Ok(Some(value)),
        Err(e) if failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The point mass `weight * DiracDelta(x - point, order)`, the weight free of
/// `x` (`Mass`).
#[derive(Clone, Debug, PartialEq)]
pub struct Mass {
    pub point: Basic,
    pub order: u64,
    pub weight: Basic,
}

/// A function of the real `x` smooth between its sorted `points`: `pieces[k]`
/// on `(points[k - 1], points[k])` (`pieces[0]` left of the first point, the
/// last piece right of the last one), plus the point `masses` (`StepForm`).
#[derive(Clone, Debug, PartialEq)]
pub struct StepForm {
    pub x: Basic,
    pub points: Vec<Basic>,
    pub pieces: Vec<Basic>,
    pub masses: Vec<Mass>,
}

impl StepForm {
    /// `P_0 + sum Heaviside(x - p_k) (P_k - P_{k-1}) + masses`
    /// (`as_heaviside`).
    pub fn as_heaviside(&self) -> R {
        let mut terms: Vec<Basic> = vec![self.pieces[0].clone()];
        for (k, p) in self.points.iter().enumerate() {
            let difference: Basic = tidy(&sub(&self.pieces[k + 1], &self.pieces[k])?)?;
            if difference != Basic::zero() {
                terms.push(mul(&[difference, heaviside(&sub(&self.x, p)?, None)?])?);
            }
        }
        terms.extend(self.mass_terms()?);
        add(&terms)
    }

    /// `Piecewise((P_0, x < p_1), ..., (P_m, True)) + masses`, with the equal
    /// neighbouring pieces joined (`as_piecewise`).
    pub fn as_piecewise(&self) -> R {
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        for (k, piece) in self.pieces.iter().enumerate() {
            let condition: Basic = match self.points.get(k) {
                Some(p) => crate::core::relational::rel(RelOp::Lt, &self.x, p),
                None => crate::core::logic::true_(),
            };
            if let Some(last) = pairs.last_mut() {
                if zero(&sub(piece, &last.0)?)? {
                    last.1 = condition;
                    continue;
                }
            }
            pairs.push((piece.clone(), condition));
        }
        let value: Basic = if pairs.len() == 1 {
            pairs[0].0.clone()
        } else {
            crate::functions::elementary::piecewise::piecewise(&pairs)?
        };
        let mut terms: Vec<Basic> = vec![value];
        terms.extend(self.mass_terms()?);
        add(&terms)
    }

    /// The point masses as expressions (`_mass_terms`).
    fn mass_terms(&self) -> PolyResult<Vec<Basic>> {
        let mut terms: Vec<Basic> = Vec::new();
        for m in &self.masses {
            if m.weight == Basic::zero() {
                continue;
            }
            let at: Basic = sub(&self.x, &m.point)?;
            let delta: Basic = if m.order > 0 {
                dirac_delta(&at, Some(&Basic::integer(m.order.into())))?
            } else {
                dirac_delta(&at, None)?
            };
            terms.push(mul(&[m.weight.clone(), delta])?);
        }
        Ok(terms)
    }

    /// The form without its masses.
    fn regular(&self) -> StepForm {
        StepForm {
            masses: Vec::new(),
            ..self.clone()
        }
    }
}

// ---------------------------------------------------------------------------
// helpers

fn at(e: &Basic, x: &Basic, value: &Basic) -> R {
    replaced(e, &[(x.clone(), value.clone())])
}

/// Whether `e` has a `nan`, a `zoo` or an `oo` in it (`has(nan, zoo, oo)`).
fn has_infinity(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity | Head::Infinity))
}

/// `e` simplified within the time limit (a tenth of it) (`_tidy`).
pub(crate) fn tidy(e: &Basic) -> R {
    if *e == Basic::zero() {
        return Ok(e.clone());
    }
    let limit: Option<f64> = crate::settings::settings().timeout.map(|t| t / 10.0);
    let options = crate::simplify::simplify::Options::default();
    let found: Option<Basic> =
        crate::timeout::attempt_within(limit, || crate::simplify::simplify::simplify(e, &options))?;
    Ok(found.unwrap_or_else(|| e.clone()))
}

/// Whether `e` is proved zero (cheaply) (`_zero`).
fn zero(e: &Basic) -> PolyResult<bool> {
    if *e == Basic::zero() {
        return Ok(true);
    }
    match soft(expand(e))? {
        None => return Ok(false),
        Some(expanded) if expanded == Basic::zero() => return Ok(true),
        Some(_) => {}
    }
    crate::solvers::ode_cases::proved_identically_zero(e, 1.0)
}

/// The sign of `p - q` (`None` when it is not decided) (`_compare`).
pub(crate) fn compare(p: &Basic, q: &Basic) -> PolyResult<Option<i32>> {
    if p == q {
        return Ok(Some(0));
    }
    let Some(d) = soft(sub(p, q).and_then(|d| expand(&d)))? else {
        return Ok(None);
    };
    if d == Basic::zero() || is(&d, Predicate::zero) == Some(true) {
        return Ok(Some(0));
    }
    if is(&d, Predicate::positive) == Some(true) {
        return Ok(Some(1));
    }
    if is(&d, Predicate::negative) == Some(true) {
        return Ok(Some(-1));
    }
    if d.free_symbols().is_empty() {
        if let Some((real, imaginary)) = crate::numeric::reliable_complex(&d, 30, &[]) {
            if imaginary == 0.0 {
                return Ok(Some(if real == 0.0 {
                    0
                } else if real > 0.0 {
                    1
                } else {
                    -1
                }));
            }
        }
    }
    Ok(None)
}

/// The union of sorted point lists, sorted; `None` when two points are not
/// ordered (`_merged`).
fn merged(point_lists: &[&[Basic]]) -> PolyResult<Option<Vec<Basic>>> {
    let mut result: Vec<Basic> = Vec::new();
    for points in point_lists {
        for p in *points {
            let mut position: usize = 0;
            let mut known: bool = false;
            while position < result.len() {
                let Some(c) = compare(p, &result[position])? else {
                    return Ok(None);
                };
                if c == 0 {
                    known = true;
                    break;
                }
                if c < 0 {
                    break;
                }
                position += 1;
            }
            if !known {
                result.insert(position, p.clone());
            }
        }
    }
    Ok(Some(result))
}

/// The union of the points of the forms ([`merged`]).
fn merged_points(forms: &[&StepForm]) -> PolyResult<Option<Vec<Basic>>> {
    let lists: Vec<&[Basic]> = forms.iter().map(|f| f.points.as_slice()).collect();
    merged(&lists)
}

/// `form` on the finer `points` (a sorted superset of its own) (`_refined`).
fn refined(form: &StepForm, points: &[Basic]) -> PolyResult<StepForm> {
    if form.points == points {
        return Ok(form.clone());
    }
    let mut pieces: Vec<Basic> = Vec::new();
    let mut j: usize = 0;
    for i in 0..=points.len() {
        pieces.push(form.pieces[j].clone());
        if i < points.len() && j < form.points.len() && compare(&points[i], &form.points[j])? == Some(0) {
            j += 1;
        }
    }
    Ok(StepForm {
        x: form.x.clone(),
        points: points.to_vec(),
        pieces,
        masses: form.masses.clone(),
    })
}

/// A point inside the `i`-th interval (`_sample`).
fn sample(points: &[Basic], i: usize) -> R {
    let Some(last) = points.last() else {
        return Ok(Basic::zero());
    };
    if i == 0 {
        return sub(&points[0], &int(1));
    }
    if i == points.len() {
        return add(&[last.clone(), int(1)]);
    }
    div(&add(&[points[i - 1].clone(), points[i].clone()])?, &int(2))
}

/// The sign of the real `e` free of `x`, `None` when it is not decided or `e`
/// is not real (`_sign`).
fn sign(e: &Basic) -> PolyResult<Option<i32>> {
    compare(e, &Basic::zero())
}

/// Whether `r` is inside the open `i`-th interval (`_inside`).
fn inside(r: &Basic, points: &[Basic], i: usize) -> PolyResult<Option<bool>> {
    if i > 0 {
        match compare(r, &points[i - 1])? {
            None => return Ok(None),
            Some(c) if c <= 0 => return Ok(Some(false)),
            Some(_) => {}
        }
    }
    if i < points.len() {
        match compare(r, &points[i])? {
            None => return Ok(None),
            Some(c) if c >= 0 => return Ok(Some(false)),
            Some(_) => {}
        }
    }
    Ok(Some(true))
}

/// The real points where the rational function `u` of `x` may change its sign
/// (the real roots of its numerator and denominator); `None` for another `u` or
/// roots not found (`_real_roots`).
fn real_roots(u: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some((numerator, denominator)) = soft(cancel(u).and_then(|c| numer_denom(&c)))? else {
        return Ok(None);
    };
    let mut found: Vec<Basic> = Vec::new();
    for part in [numerator, denominator] {
        if !part.has(x) {
            continue;
        }
        let coefficients: BTreeMap<i64, Basic> = match poly_coefficients(&part, x) {
            Ok(c) => c,
            Err(PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let Some(degree) = coefficients.keys().next_back().copied() else {
            return Err(PolyError::Value("max() arg is an empty sequence".to_string()));
        };
        if degree == 1 {
            let constant: Basic = coefficients.get(&0).cloned().unwrap_or_else(Basic::zero);
            found.push(div(&neg(&constant)?, &coefficients[&1])?);
            continue;
        }
        if coefficients.values().any(|c| !c.free_symbols().is_empty()) {
            return Ok(None);
        }
        match soft(crate::polys::complexrootof::real_roots(&part, Some(x), true))? {
            Some(roots) => found.extend(roots),
            None => return Ok(None),
        }
    }
    Ok(Some(found))
}

/// The step forms of the expressions, `None` when one has none or has masses.
fn massless_forms(expressions: &[Basic], x: &Basic) -> PolyResult<Option<Vec<StepForm>>> {
    let mut forms: Vec<StepForm> = Vec::new();
    for e in expressions {
        match step_form(e, x)? {
            Some(found) if found.masses.is_empty() => forms.push(found),
            _ => return Ok(None),
        }
    }
    Ok(Some(forms))
}

/// The common refinement of the `forms` by the real roots of the pieces of each
/// step form of `arguments` inside their intervals: the points and the refined
/// forms (`forms` first, then those of the arguments) (`_with_roots`).
fn with_roots(forms: &[StepForm], arguments: &[Basic], x: &Basic) -> PolyResult<Option<(Vec<Basic>, Vec<StepForm>)>> {
    let Some(argument_forms) = massless_forms(arguments, x)? else {
        return Ok(None);
    };
    let all: Vec<&StepForm> = forms.iter().chain(&argument_forms).collect();
    let Some(points) = merged_points(&all)? else {
        return Ok(None);
    };
    let refined_arguments: Vec<StepForm> = argument_forms
        .iter()
        .map(|f| refined(f, &points))
        .collect::<PolyResult<_>>()?;
    let mut extra: Vec<Basic> = Vec::new();
    for f in &refined_arguments {
        for (i, piece) in f.pieces.iter().enumerate() {
            if !piece.has(x) {
                continue;
            }
            let Some(roots) = real_roots(piece, x)? else {
                return Ok(None);
            };
            for r in roots {
                match inside(&r, &points, i)? {
                    None => return Ok(None),
                    Some(true) => extra.push(r),
                    Some(false) => {}
                }
            }
        }
    }
    let Some(last) = merged(&[&points, &extra])? else {
        return Ok(None);
    };
    let result: Vec<StepForm> = all.iter().map(|f| refined(f, &last)).collect::<PolyResult<_>>()?;
    Ok(Some((last, result)))
}

/// The masses at the same point and of the same order added (`_masses`).
fn collected_masses(masses: &[Mass]) -> PolyResult<Vec<Mass>> {
    let mut result: Vec<Mass> = Vec::new();
    for m in masses {
        let mut known: bool = false;
        for n in result.iter_mut() {
            if n.order == m.order && compare(&n.point, &m.point)? == Some(0) {
                n.weight = add(&[n.weight.clone(), m.weight.clone()])?;
                known = true;
                break;
            }
        }
        if !known {
            result.push(m.clone());
        }
    }
    let mut kept: Vec<Mass> = Vec::new();
    for m in result {
        if !zero(&m.weight)? {
            kept.push(m);
        }
    }
    Ok(kept)
}

/// The binomial coefficient of small numbers (`math.comb`).
fn comb(n: u64, k: u64) -> crate::numbers::Int {
    let mut value = crate::numbers::Int::from(1u8);
    for i in 0..k {
        value = value * crate::numbers::Int::from(n - i) / crate::numbers::Int::from(i + 1);
    }
    value
}

/// `g * m`: `g` must be smooth enough at the point of the mass (its derivatives
/// up to the order of the mass continuous there) (`_times_mass`).
fn times_mass(g: &StepForm, m: &Mass) -> PolyResult<Option<Vec<Mass>>> {
    let x: &Basic = &g.x;
    let mut index: usize = 0;
    let mut on_point: bool = false;
    while index < g.points.len() {
        let Some(c) = compare(&m.point, &g.points[index])? else {
            return Ok(None);
        };
        if c == 0 {
            on_point = true;
            break;
        }
        if c < 0 {
            break;
        }
        index += 1;
    }
    let piece: &Basic = &g.pieces[index];
    if on_point {
        let difference: Basic = sub(&g.pieces[index + 1], piece)?;
        for j in 0..=m.order {
            if !zero(&at(&diff(&difference, x, j)?, x, &m.point)?)? {
                return Ok(None);
            }
        }
    }
    if !g.masses.is_empty() {
        return Ok(None);
    }
    let mut result: Vec<Mass> = Vec::new();
    for i in 0..=m.order {
        let value: Basic = at(&diff(piece, x, i)?, x, &m.point)?;
        if has_infinity(&value) {
            return Ok(None);
        }
        let mut coefficient: Basic = Basic::integer(comb(m.order, i));
        if i % 2 == 1 {
            coefficient = neg(&coefficient)?;
        }
        result.push(Mass {
            point: m.point.clone(),
            order: m.order - i,
            weight: mul(&[coefficient, value, m.weight.clone()])?,
        });
    }
    Ok(Some(result))
}

// ---------------------------------------------------------------------------
// the step forms

/// Whether the node is a `Heaviside`, `DiracDelta`, `sign`, `Abs`, `Max` or
/// `Min` (`_STEPS`).
fn is_step(node: &Basic) -> bool {
    matches!(
        node.head(),
        Head::Function(
            Function::Heaviside | Function::DiracDelta | Function::Sign | Function::Abs | Function::Max | Function::Min
        )
    )
}

/// Whether `e` has a step in `x`: a `Heaviside`, `DiracDelta`, `sign`, `Abs`,
/// `Min` or `Max` of an argument with `x`, or a `Piecewise` with `x` in a
/// condition (`has_steps`).
pub fn has_steps(e: &Basic, x: &Basic) -> bool {
    e.preorder().iter().any(|node| {
        (is_step(node) && node.has(x))
            || (is_piecewise(node) && node.args().iter().any(|pair| condition_of(pair).has(x)))
    })
}

fn smooth(e: &Basic, x: &Basic) -> StepForm {
    StepForm {
        x: x.clone(),
        points: Vec::new(),
        pieces: vec![e.clone()],
        masses: Vec::new(),
    }
}

/// The forms (without masses) combined piece by piece (`_combined`).
fn combined(forms: &[&StepForm], x: &Basic, rebuild: &dyn Fn(&[Basic]) -> R) -> PolyResult<Option<StepForm>> {
    let Some(points) = merged_points(forms)? else {
        return Ok(None);
    };
    let fine: Vec<StepForm> = forms.iter().map(|f| refined(f, &points)).collect::<PolyResult<_>>()?;
    let mut pieces: Vec<Basic> = Vec::new();
    for i in 0..=points.len() {
        let values: Vec<Basic> = fine.iter().map(|f| f.pieces[i].clone()).collect();
        pieces.push(rebuild(&values)?);
    }
    Ok(Some(StepForm {
        x: x.clone(),
        points,
        pieces,
        masses: Vec::new(),
    }))
}

/// The form whose piece on each interval is `choose` of the pieces of `forms`
/// there and a sample point of the interval (`_decided`).
fn decided(
    points: Vec<Basic>,
    forms: &[StepForm],
    x: &Basic,
    choose: &dyn Fn(&[Basic], &Basic) -> PolyResult<Option<Basic>>,
) -> PolyResult<Option<StepForm>> {
    let mut pieces: Vec<Basic> = Vec::new();
    for i in 0..=points.len() {
        let values: Vec<Basic> = forms.iter().map(|f| f.pieces[i].clone()).collect();
        let Some(found) = choose(&values, &sample(&points, i)?)? else {
            return Ok(None);
        };
        pieces.push(found);
    }
    Ok(Some(StepForm {
        x: x.clone(),
        points,
        pieces,
        masses: Vec::new(),
    }))
}

/// `Heaviside`, `sign` and `Abs` of an argument with `x` (`_heaviside_form`).
fn heaviside_form(e: &Basic, x: &Basic) -> PolyResult<Option<StepForm>> {
    let Some((points, forms)) = with_roots(&[], &e.args()[..1], x)? else {
        return Ok(None);
    };
    let choose = |values: &[Basic], point: &Basic| -> PolyResult<Option<Basic>> {
        let value: &Basic = &values[0];
        let s: i32 = if zero(value)? {
            0
        } else {
            match sign(&at(value, x, point)?)? {
                Some(s) => s,
                None => return Ok(None),
            }
        };
        if e.is_function(Function::Heaviside) {
            return Ok(Some(match s {
                0 => e.args().get(1).cloned().unwrap_or_else(Basic::half),
                s if s > 0 => Basic::one(),
                _ => Basic::zero(),
            }));
        }
        if e.is_function(Function::Sign) {
            return Ok(Some(int(s.into())));
        }
        Ok(Some(if s != 0 {
            mul(&[int(s.into()), value.clone()])?
        } else {
            Basic::zero()
        }))
    };
    decided(points, &forms, x, &choose)
}

/// `Max` and `Min`: the largest (smallest) argument on each interval, decided at
/// a sample point (`_extremum_form`).
fn extremum_form(e: &Basic, x: &Basic) -> PolyResult<Option<StepForm>> {
    let arguments: &[Basic] = e.args();
    let mut differences: Vec<Basic> = Vec::new();
    for (i, p) in arguments.iter().enumerate() {
        for q in &arguments[i + 1..] {
            differences.push(sub(p, q)?);
        }
    }
    let Some(forms) = massless_forms(arguments, x)? else {
        return Ok(None);
    };
    let Some((points, refined_forms)) = with_roots(&forms, &differences, x)? else {
        return Ok(None);
    };
    let largest: bool = e.is_function(Function::Max);
    let choose = |values: &[Basic], point: &Basic| -> PolyResult<Option<Basic>> {
        let mut best: &Basic = &values[0];
        for value in &values[1..arguments.len()] {
            let Some(s) = sign(&at(&sub(value, best)?, x, point)?)? else {
                return Ok(None);
            };
            if (s > 0) == largest && s != 0 {
                best = value;
            }
        }
        Ok(Some(best.clone()))
    };
    decided(points, &refined_forms, x, &choose)
}

/// The relations of a condition made of relations and connectives
/// (`_relations`).
fn relations(condition: &Basic) -> Option<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    let mut stack: Vec<Basic> = vec![condition.clone()];
    while let Some(node) = stack.pop() {
        match node.head() {
            Head::Relational(_) => found.push(node),
            Head::And | Head::Or | Head::Not => stack.extend(node.args().iter().cloned()),
            Head::BooleanTrue | Head::BooleanFalse => {}
            _ => return None,
        }
    }
    Some(found)
}

/// A `Piecewise`: with `x` in a condition, the first branch whose condition
/// holds at a sample point of each interval (the points the roots of the
/// differences of the relations); with conditions free of `x` (cases of the
/// parameters), the same cases on each piece (`_piecewise_form`).
fn piecewise_form(e: &Basic, x: &Basic) -> PolyResult<Option<StepForm>> {
    let expressions: Vec<Basic> = e.args().iter().map(|pair| pair.args()[0].clone()).collect();
    let Some(branches) = massless_forms(&expressions, x)? else {
        return Ok(None);
    };
    let conditions: Vec<Basic> = e.args().iter().map(|pair| condition_of(pair).clone()).collect();
    if !conditions.iter().any(|c| c.has(x)) {
        let all: Vec<&StepForm> = branches.iter().collect();
        return combined(&all, x, &|values: &[Basic]| {
            let pairs: Vec<(Basic, Basic)> = values.iter().cloned().zip(conditions.iter().cloned()).collect();
            crate::functions::elementary::piecewise::piecewise(&pairs)
        });
    }
    let mut differences: Vec<Basic> = Vec::new();
    for c in &conditions {
        let Some(found) = relations(c) else {
            return Ok(None);
        };
        for r in found.iter().filter(|r| r.has(x)) {
            differences.push(sub(&r.args()[0], &r.args()[1])?);
        }
    }
    let Some((points, refined_forms)) = with_roots(&branches, &differences, x)? else {
        return Ok(None);
    };
    let choose = |values: &[Basic], point: &Basic| -> PolyResult<Option<Basic>> {
        let rule: HashMap<Basic, Basic> = HashMap::from([(x.clone(), point.clone())]);
        for (value, condition) in values.iter().zip(&conditions) {
            let holds: Basic = crate::core::function::xreplace_evaluated(condition, &rule)?;
            match holds.head() {
                Head::BooleanTrue => return Ok(Some(value.clone())),
                Head::BooleanFalse => {}
                _ => return Ok(None),
            }
        }
        Ok(None)
    };
    decided(points, &refined_forms, x, &choose)
}

/// A delta of an argument linear in `x` (a point mass), or of a polynomial one
/// by its simple real roots (`_delta_form`).
fn delta_form(e: &Basic, x: &Basic) -> PolyResult<Option<StepForm>> {
    let u: &Basic = &e.args()[0];
    let order_: Basic = crate::functions::special::delta_functions::delta_order(e);
    let Some(order) = order_
        .as_rational()
        .filter(|_| is_integer_class(&order_))
        .and_then(|v| u64::try_from(&crate::numbers::numer(v)).ok())
    else {
        return Ok(None);
    };
    let slope: Basic = diff(u, x, 1)?;
    if slope.has(x) {
        if order > 0 {
            return Ok(None);
        }
        let expanded: Basic = crate::integrals::deltafunctions::expand_diracdelta(e, x)?;
        if expanded == *e {
            return Ok(None);
        }
        return step_form(&expanded, x);
    }
    if slope == Basic::zero() {
        return Ok(None);
    }
    let rest: Basic = sub(u, &mul(&[slope.clone(), x.clone()])?)?;
    let point: Basic = expand(&div(&neg(&rest)?, &slope)?)?;
    let scale: Basic = mul(&[pow(&slope, &Basic::integer(order.into()))?, abs_(&slope)?])?;
    let weight: Basic = div(&Basic::one(), &scale)?;
    Ok(Some(StepForm {
        x: x.clone(),
        points: Vec::new(),
        pieces: vec![Basic::zero()],
        masses: vec![Mass { point, order, weight }],
    }))
}

/// A product: the regular parts piece by piece, the point masses of one factor
/// times the value of the others at their points (`_product_form`).
fn product_form(factors: &[Basic], x: &Basic) -> PolyResult<Option<StepForm>> {
    let mut forms: Vec<StepForm> = Vec::new();
    for factor in factors {
        let Some(found) = step_form(factor, x)? else {
            return Ok(None);
        };
        forms.push(found);
    }
    let with_masses: Vec<usize> = (0..forms.len()).filter(|i| !forms[*i].masses.is_empty()).collect();
    if with_masses.len() > 1 {
        return Ok(None);
    }
    let Some(position) = with_masses.first().copied() else {
        let all: Vec<&StepForm> = forms.iter().collect();
        return combined(&all, x, &mul);
    };
    let massive: &StepForm = &forms[position];
    let others: Vec<&StepForm> = forms
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != position)
        .map(|(_, f)| f)
        .collect();
    let rest: StepForm = if others.is_empty() {
        smooth(&Basic::one(), x)
    } else {
        match combined(&others, x, &mul)? {
            Some(found) => found,
            None => return Ok(None),
        }
    };
    let Some(regular) = combined(&[&massive.regular(), &rest], x, &mul)? else {
        return Ok(None);
    };
    let mut masses: Vec<Mass> = Vec::new();
    for m in &massive.masses {
        let Some(found) = times_mass(&rest, m)? else {
            return Ok(None);
        };
        masses.extend(found);
    }
    Ok(Some(StepForm {
        masses: collected_masses(&masses)?,
        ..regular
    }))
}

/// The step form of `e` on the real line (see the module), `None` when its
/// points are not found or not ordered, or when it has a product of point
/// masses, a mass inside a function or where another factor jumps
/// (`step_form`).
pub fn step_form(e: &Basic, x: &Basic) -> PolyResult<Option<StepForm>> {
    if !has_steps(e, x) {
        return Ok(Some(smooth(e, x)));
    }
    if e.is_add() {
        let mut regular_parts: Vec<StepForm> = Vec::new();
        let mut masses: Vec<Mass> = Vec::new();
        for a in e.args() {
            let Some(found) = step_form(a, x)? else {
                return Ok(None);
            };
            regular_parts.push(found.regular());
            masses.extend(found.masses);
        }
        let all: Vec<&StepForm> = regular_parts.iter().collect();
        let Some(regular) = combined(&all, x, &add)? else {
            return Ok(None);
        };
        return Ok(Some(StepForm {
            masses: collected_masses(&masses)?,
            ..regular
        }));
    }
    if e.is_mul() {
        return product_form(e.args(), x);
    }
    match e.head() {
        Head::Function(Function::DiracDelta) => return delta_form(e, x),
        Head::Function(Function::Heaviside | Function::Sign | Function::Abs) => return heaviside_form(e, x),
        Head::Function(Function::Max | Function::Min) => return extremum_form(e, x),
        Head::Piecewise => return piecewise_form(e, x),
        // (an integral or a sum of a step form is no function of its pieces)
        Head::Derivative | Head::Undefined(_) | Head::Integral | Head::NonElementaryIntegral => return Ok(None),
        _ => {}
    }
    if e.args().is_empty() || !crate::core::traversal::bound_symbols(e).is_empty() {
        return Ok(None);
    }
    if e.is_pow() && is_integer_class(&e.args()[1]) && e.args()[1] == Basic::one() {
        return step_form(&e.args()[0], x);
    }
    // a function of step forms: piece by piece
    if !e.args().iter().all(is_expr) {
        return Ok(None);
    }
    let Some(forms) = massless_forms(e.args(), x)? else {
        return Ok(None);
    };
    let all: Vec<&StepForm> = forms.iter().collect();
    combined(&all, x, &|values: &[Basic]| {
        let value: Basic = crate::core::function::rebuild_evaluated(e, values.to_vec())?;
        if !is_expr(&value) {
            return Err(PolyError::Type(format!("{} is not an expression", value)));
        }
        Ok(value)
    })
}

// ---------------------------------------------------------------------------
// antiderivatives

fn piece_antiderivative(piece: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !piece.has(x) {
        return Ok(Some(mul(&[piece.clone(), x.clone()])?));
    }
    crate::integrals::indefinite::closed_antiderivative(piece, x, false, true, None)
}

/// The distributional antiderivative of a step form: continuous at its points,
/// jumping by `c` at a mass `c*DiracDelta(x - q)`, and `c*DiracDelta(x - q, j -
/// 1)` for `c*DiracDelta(x - q, j)`; `None` when a piece has no closed
/// antiderivative or one which is infinite at an end of its interval
/// (`form_antiderivative`).
pub fn form_antiderivative(form: &StepForm) -> PolyResult<Option<StepForm>> {
    let x: &Basic = &form.x;
    let mass_points: Vec<Basic> = form.masses.iter().map(|m| m.point.clone()).collect();
    let Some(points) = merged(&[&form.points, &mass_points])? else {
        return Ok(None);
    };
    let fine: StepForm = refined(form, &points)?;
    let mut antiderivatives: Vec<Basic> = Vec::new();
    for piece in &fine.pieces {
        let Some(found) = piece_antiderivative(piece, x)? else {
            return Ok(None);
        };
        antiderivatives.push(found);
    }
    let mut constant: Basic = Basic::zero();
    let mut pieces: Vec<Basic> = vec![add(&[antiderivatives[0].clone(), constant.clone()])?];
    for (k, p) in points.iter().enumerate() {
        let left: Basic = at(&antiderivatives[k], x, p)?;
        let right: Basic = at(&antiderivatives[k + 1], x, p)?;
        if has_infinity(&left) || has_infinity(&right) || left.has(x) || right.has(x) {
            return Ok(None);
        }
        let mut weights: Vec<Basic> = Vec::new();
        for m in form.masses.iter().filter(|m| m.order == 0) {
            if compare(&m.point, p)? == Some(0) {
                weights.push(m.weight.clone());
            }
        }
        let jump: Basic = add(&weights)?;
        let continuous: Basic = sub(&add(&[constant, left])?, &right)?;
        constant = tidy(&add(&[continuous, jump])?)?;
        pieces.push(add(&[antiderivatives[k + 1].clone(), constant.clone()])?);
    }
    let masses: Vec<Mass> = form
        .masses
        .iter()
        .filter(|m| m.order > 0)
        .map(|m| Mass {
            order: m.order - 1,
            ..m.clone()
        })
        .collect();
    Ok(Some(StepForm {
        x: x.clone(),
        points,
        pieces,
        masses,
    }))
}

/// The family of functions in which a solution is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Family {
    Heaviside,
    Abs,
    Piecewise,
}

impl Family {
    /// The name of the Python function.
    pub fn name(self) -> &'static str {
        match self {
            Family::Heaviside => "heaviside",
            Family::Abs => "abs",
            Family::Piecewise => "piecewise",
        }
    }
}

/// The family in which the solutions of an equation with the right-hand side
/// `e` are written: `Heaviside` (`e` has a `Heaviside` or a `DiracDelta`), `Abs`
/// (only `sign` and `Abs`) or `Piecewise` (`family`).
pub fn family(e: &Basic, x: &Basic) -> Family {
    let mut kinds: BTreeSet<Family> = BTreeSet::new();
    for node in e.preorder() {
        match node.head() {
            Head::Function(Function::Heaviside | Function::DiracDelta) if node.has(x) => {
                kinds.insert(Family::Heaviside);
            }
            Head::Function(Function::Sign | Function::Abs) if node.has(x) => {
                kinds.insert(Family::Abs);
            }
            Head::Function(Function::Max | Function::Min) if node.has(x) => {
                kinds.insert(Family::Piecewise);
            }
            Head::Piecewise if node.args().iter().any(|pair| condition_of(pair).has(x)) => {
                kinds.insert(Family::Piecewise);
            }
            _ => {}
        }
    }
    if kinds.contains(&Family::Heaviside) {
        Family::Heaviside
    } else if kinds.contains(&Family::Abs) && kinds.len() == 1 {
        Family::Abs
    } else {
        Family::Piecewise
    }
}

fn odd_about(b: &Basic, x: &Basic, p: &Basic) -> PolyResult<bool> {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    zero(&add(&[
        at(b, x, &add(&[p.clone(), t.clone()])?)?,
        at(b, x, &sub(p, &t)?)?,
    ])?)
}

/// `sign(x - p)*b` as `b(p + Abs(x - p))` for `b` odd about `p`, as `Abs(x -
/// p)*b/(x - p)` when `x - p` divides `b`; `None` otherwise (`_sign_term`).
fn sign_term(b: &Basic, x: &Basic, p: &Basic) -> PolyResult<Option<Basic>> {
    let shifted: Basic = sub(x, p)?;
    let distance: Basic = abs_(&shifted)?;
    if odd_about(b, x, p)? {
        return Ok(Some(tidy(&at(b, x, &add(&[p.clone(), distance])?)?)?));
    }
    let Some(quotient) = soft(div(b, &shifted).and_then(|q| cancel(&q)))? else {
        return Ok(None);
    };
    if zero(&at(&numer_denom(&quotient)?.1, x, p)?)? || has_infinity(&at(&quotient, x, p)?) {
        return Ok(None);
    }
    Ok(Some(mul(&[tidy(&quotient)?, distance])?))
}

/// `P_0 + sum (P_k - P_{k-1})/2 + sum sign(x - p_k) (P_k - P_{k-1})/2` with every
/// sign term written with `Abs` ([`sign_term`]); `None` when one of them is not
/// (`as_abs`).
pub fn as_abs(form: &StepForm) -> PolyResult<Option<Basic>> {
    let x: &Basic = &form.x;
    let mut smooth_parts: Vec<Basic> = vec![form.pieces[0].clone()];
    let mut terms: Vec<Basic> = Vec::new();
    for (k, p) in form.points.iter().enumerate() {
        let half: Basic = tidy(&div(&sub(&form.pieces[k + 1], &form.pieces[k])?, &int(2))?)?;
        if half == Basic::zero() {
            continue;
        }
        smooth_parts.push(half.clone());
        let Some(term) = sign_term(&half, x, p)? else {
            return Ok(None);
        };
        terms.push(term);
    }
    terms.extend(form.mass_terms()?);
    let mut all: Vec<Basic> = vec![tidy(&add(&smooth_parts)?)?];
    all.extend(terms);
    Ok(Some(add(&all)?))
}

fn tidied(form: &StepForm) -> PolyResult<StepForm> {
    Ok(StepForm {
        x: form.x.clone(),
        points: form.points.clone(),
        pieces: form.pieces.iter().map(tidy).collect::<PolyResult<_>>()?,
        masses: form.masses.clone(),
    })
}

/// The form written in the family (`_written`).
pub(crate) fn written(form: &StepForm, kind: Family) -> R {
    match kind {
        Family::Heaviside => return form.as_heaviside(),
        Family::Abs => {
            if let Some(found) = as_abs(form)? {
                return Ok(found);
            }
        }
        Family::Piecewise => {}
    }
    form.as_piecewise()
}

/// A distributional antiderivative of `e` (see the module), written in the
/// family of `e` (`Heaviside`, `Abs` or `Piecewise`, see [`family`]); `None`
/// when `e` has no step form or a piece has no closed antiderivative
/// (`step_antiderivative`).
pub fn step_antiderivative(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Some(form) = step_form(e, x)? else {
        return Ok(None);
    };
    let Some(found) = form_antiderivative(&form)? else {
        return Ok(None);
    };
    Ok(Some(written(&tidied(&found)?, family(e, x))?))
}

/// `e` with its pieces simplified, written in the family of `like` ([`family`]);
/// `None` when `e` has no step form (`in_family`).
pub fn in_family(e: &Basic, x: &Basic, like: &Basic) -> PolyResult<Option<Basic>> {
    let Some(form) = step_form(e, x)? else {
        return Ok(None);
    };
    Ok(Some(written(&tidied(&form)?, family(like, x))?))
}

// ---------------------------------------------------------------------------
// the check

/// Whether `e` has a reliable nonzero value at `x = point` with random values of
/// its other symbols (`_nonzero`).
fn nonzero(e: &Basic, x: &Basic, point: &Basic) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(false);
    }
    let mut symbols: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .chain(point.free_symbols())
        .collect::<BTreeSet<Basic>>()
        .into_iter()
        .filter(|s| s.is_symbol() && s != x)
        .collect();
    symbols.sort_by_key(crate::integrals::antiderivative::symbol_name);
    let mut generator = crate::random::PyRandom::from_int(&crate::numbers::int(17));
    for _ in 0..2 {
        let mut values: Vec<(Basic, Basic)> = Vec::new();
        for s in &symbols {
            let p: i64 = generator.randint(3, 19);
            let q: i64 = generator.randint(2, 7);
            values.push((s.clone(), Basic::from_rational(crate::numbers::rat(p, q))));
        }
        let moved: Basic = if values.is_empty() {
            point.clone()
        } else {
            replaced(point, &values)?
        };
        values.push((x.clone(), moved));
        if let Some((a, b)) = crate::numeric::reliable_complex(e, 15, &values) {
            let size: f64 = a.hypot(b);
            if size > 1e-10 * size.max(1.0) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether `f = solution` solves `equation = 0` in the sense of distributions on
/// the real line (see the module), or on `x > after` when `after` is given (the
/// solutions of [`crate::solvers::laplace_ode::dsolve_laplace`] hold for `t >
/// 0`): `true` when every piece and every point mass of the residual is proved
/// zero, `false` when one of them has a reliable nonzero value, `None` when
/// neither is shown, or when the solution or the residual has no step form
/// (`distributional_check`).
pub fn distributional_check(
    equation: &Basic,
    solution: &Basic,
    f: &Basic,
    after: Option<&Basic>,
) -> PolyResult<Option<bool>> {
    if f.args().len() != 1 || !f.args()[0].is_symbol() {
        return Ok(None);
    }
    let x: &Basic = &f.args()[0];
    if equation.preorder().iter().any(|node| is_step(node) && node.has(f)) {
        // a step of the unknown function: a nonlinear equation, not one with steps in x
        return Ok(None);
    }
    let Some(form) = step_form(solution, x)? else {
        return Ok(None);
    };
    let value: Basic = form.as_heaviside()?;
    let mut rule: Vec<(Basic, Basic)> = vec![(f.clone(), value.clone())];
    for d in equation.atoms(Some(&|t: &Basic| matches!(t.head(), Head::Derivative))) {
        if d.args()[0] == *f {
            let orders: Vec<(Basic, Basic)> = crate::core::function::derivative_orders(&d);
            let derivative: Basic = crate::core::function::diff_orders(&value, &orders)?;
            rule.push((d, derivative));
        }
    }
    let Some(residual) = soft(replaced(equation, &rule))? else {
        return Ok(None);
    };
    if residual.has(f) {
        return Ok(None);
    }
    let Some(reduced) = step_form(&residual, x)? else {
        return Ok(None);
    };
    let points: &[Basic] = &reduced.points;
    let mut undecided: bool = false;
    for (i, piece) in reduced.pieces.iter().enumerate() {
        if let (Some(after), Some(end)) = (after, points.get(i)) {
            match compare(end, after)? {
                None => return Ok(None),
                Some(right) if right <= 0 => continue,
                Some(_) => {}
            }
        }
        if zero(piece)? {
            continue;
        }
        if nonzero(piece, x, &sample(points, i)?)? {
            return Ok(Some(false));
        }
        undecided = true;
    }
    for m in &reduced.masses {
        if let Some(after) = after {
            match compare(&m.point, after)? {
                None => return Ok(None),
                Some(position) if position <= 0 => continue,
                Some(_) => {}
            }
        }
        if zero(&m.weight)? {
            continue;
        }
        if nonzero(&m.weight, x, &m.point)? {
            return Ok(Some(false));
        }
        undecided = true;
    }
    Ok(if undecided { None } else { Some(true) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    fn e(text: &str) -> Basic {
        parse(text, true).expect("an expression")
    }

    #[test]
    fn docstring_examples() {
        let x: Basic = e("x");
        let shown = |text: &str| -> String {
            step_antiderivative(&e(text), &x)
                .expect("no error")
                .expect("an antiderivative")
                .to_string()
        };
        assert_eq!(shown("cos(x)*DiracDelta(x - 1)"), "cos(1)*Heaviside(x - 1)");
        assert_eq!(shown("sign(x)"), "Abs(x)");
        assert_eq!(shown("Abs(x)"), "x*Abs(x)/2");
        assert_eq!(
            shown("sin(x)*DiracDelta(x - 2, 1)"),
            "sin(2)*DiracDelta(x - 2) - cos(2)*Heaviside(x - 2)"
        );
        let form: StepForm = step_form(&e("Max(x, 0) + exp(x)*DiracDelta(2*x - 2)"), &x)
            .expect("no error")
            .expect("a step form");
        assert_eq!(form.points, vec![e("0")]);
        assert_eq!(form.pieces, vec![e("0"), e("x")]);
        assert_eq!(
            form.masses,
            vec![Mass {
                point: e("1"),
                order: 0,
                weight: e("E/2")
            }]
        );
        let odd: Option<Basic> = in_family(&e("x**3*Heaviside(x) - x**3*Heaviside(-x)"), &x, &e("sign(x)")).unwrap();
        assert_eq!(odd, Some(e("Abs(x)**3")));
    }

    #[test]
    fn no_step_form() {
        let x: Basic = e("x");
        // points which are not ordered
        assert_eq!(step_form(&e("Heaviside(x - a)*Heaviside(x - b)"), &x).unwrap(), None);
        // a mass where another factor jumps
        assert_eq!(step_form(&e("Heaviside(x - 1)*DiracDelta(x - 1)"), &x).unwrap(), None);
        assert!(has_steps(&e("Heaviside(x - 1)"), &x) && !has_steps(&e("Abs(a)*x"), &x));
    }

    #[test]
    fn binomial_coefficients() {
        let row: Vec<String> = (0..=5).map(|k| comb(5, k).to_string()).collect();
        assert_eq!(row, ["1", "5", "10", "10", "5", "1"]);
    }
}
