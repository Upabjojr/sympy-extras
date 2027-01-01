//! Division of polynomials with parameters: the cases of the parameters (port
//! of `sympy_extras/polys/divisioncases.py`).
//!
//! [`div`](super::polytools::div), [`reduced`](super::polytools::reduced) and
//! [`groebner`](super::polytools::groebner) compute over the field of rational
//! functions in the parameters (the symbols of the coefficients), as SymPy's
//! do: their answer is the *generic* one, which holds for all values of the
//! parameters but those of a proper algebraic subset. `div(x**2, a*x + 1, x)` is
//! `(x/a - 1/a**2, a**(-2))`, undefined at `a = 0`, where the quotient is
//! `x**2`. The functions of this module give all the answers, as a list of pairs
//! `(condition, answer)`, in the manner of
//! [`parametric_cases`](crate::matrices::parametric): the conditions are
//! conjunctions of equations and inequations in the parameters, the isolated
//! values at which the answer changes have a case of their own, `Eq(a, 0)`, and
//! the generic case, whose condition is the inequations of all the others, comes
//! last.
//!
//! The algorithm
//! =============
//!
//! 1. **The generic answer** is computed by the function of the operation.
//!
//! 2. **The candidates** come from a trace of the computation: it is run again
//!    over the field of rational functions in the parameters, with a zero test
//!    which records every nonzero value it meets, and every divisor
//!    ([`RecordingField`]). The division algorithm (`reduced`), the recursive
//!    division (`div`) and the Gröbner basis algorithms (F4, Buchberger) only use
//!    the operations of the field and these zero tests: at values of the
//!    parameters where none of the numerators recorded vanishes, nor those of the
//!    coefficients of the data, nor their denominators, every decision of the
//!    algorithm (a coefficient zero or not, hence the leading terms, the pivots,
//!    when the recursive division stops) is the same as on the data with the
//!    values substituted, so that its answer there is the generic answer
//!    substituted. The numerators are factored, and each irreducible factor gives
//!    points `{p: v}` ([`special_points`]: a parameter solved for, as `a = b` or
//!    `a = 1/b`, or a real root of a polynomial in one parameter written with
//!    radicals). For `reduced` and the division in one generator the numerators
//!    of the leading coefficients of the divisors are enough: where none of them
//!    vanishes, a coefficient of the dividend which vanishes only makes a step
//!    which does nothing (a zero term divided or moved to the remainder).
//!
//! 3. **At each point** the operation is applied to the data with the point
//!    substituted, and its own cases are found in turn for the parameters left.
//!    The point is kept when the generic answer, substituted, is undefined there
//!    or is not the answer there (for the Gröbner bases: not the same leading
//!    monomials, or elements which are not proportional).
//!
//! 4. **The generic case** has the condition `Ne(p, v)` for each point kept, and
//!    `Ne(f, 0)` for each factor `f` whose zeros are no finite set of such points
//!    (`a**2 - b**3`, `a**2 + b**2 - 1`): on those the answer may change, and no
//!    case describes them.
//!
//! The parameters are real, as everywhere in the package: a factor without real
//! zeros, `a**2 + 1`, gives no case. A point at which the data are undefined (a
//! coefficient `1/a` at `a = 0`) gives no case, nor one at which a divisor is the
//! zero polynomial (`div(x, a*x, x)` at `a = 0`): the problem is not defined
//! there, and the generic condition excludes it. At most 24 points are looked at
//! for one computation; the others only have their inequation in the generic
//! condition. The coefficients must be rational functions of the parameters with
//! rational coefficients (`NotImplementedError` otherwise: `pi`, `sin(b)` or an
//! algebraic number among the coefficients); a point where the data take
//! algebraic values (`a = sqrt(2)`) and other parameters are left keeps its
//! inequation in the generic condition, with no case.
//!
//! References
//! ==========
//!
//! 1. V. Weispfenning, *Comprehensive Gröbner bases*, Journal of Symbolic
//!    Computation 14 (1992) 1-29 (the specialisation of a computation over the
//!    field of rational functions).
//! 2. D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*, 4th
//!    ed., Springer, 2015, Section 6.3 (Gröbner bases and specialisation).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use crate::core::basic::{Basic, Head};
use crate::core::function::expand_default;
use crate::core::logic::{and_, or_, true_};
use crate::core::mul::mul;
use crate::core::relational::{eq, ne};
use crate::core::symbol::name_key;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::{Int, Rat};
use crate::special_values::{algebraic_value, point_key, replaced, special_points, undefined_at, Point};

use super::domains::domain::Domain;
use super::polytools::{
    cancel, degree, div, factor_list, groebner, parallel_polys, param_field, recursive_division, reduced, FieldImage,
    GroebnerBasis, ParamField, ParamFraction, Poly, PolyOrExpr, RationalFunctionImage,
};
use super::rings::{Monomial, MonomialOrder, PolyElement, PolyRing, Terms};

/// The largest number of candidate points looked at for one computation
/// (`_MAX_POINTS`).
const MAX_POINTS: usize = 24;

/// The answers with their conditions.
pub type Cases<T> = Vec<(Basic, T)>;

/// The quotient and the remainder.
pub type Division = (Basic, Basic);

/// The quotients and the remainder.
pub type Reduction = (Vec<Basic>, Basic);

/// The numerators met, in order, each once.
#[derive(Debug, Default)]
struct Recorded {
    order: Vec<Terms<Rat>>,
    seen: BTreeSet<Terms<Rat>>,
}

/// The field of rational functions of `field`, whose zero test records the
/// numerator of every nonzero value it is asked about, and of every divisor: the
/// trace of a computation (`_RecordingField`).
#[derive(Debug, Clone)]
struct RecordingField {
    field: ParamField,
    recorded: Rc<RefCell<Recorded>>,
}

impl PartialEq for RecordingField {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.recorded, &other.recorded)
    }
}

impl RecordingField {
    fn new(field: ParamField) -> RecordingField {
        RecordingField {
            field,
            recorded: Rc::new(RefCell::new(Recorded::default())),
        }
    }

    /// Record the numerator of the nonzero `a` (not a number).
    fn note(&self, a: &ParamFraction) {
        if !a.numer.is_ground() {
            let mut recorded = self.recorded.borrow_mut();
            if recorded.seen.insert(a.numer.terms.clone()) {
                recorded.order.push(a.numer.terms.clone());
            }
        }
    }
}

impl Domain for RecordingField {
    type Elem = ParamFraction;

    fn name(&self) -> String {
        format!("trace of {}", self.field.name())
    }

    fn is_field(&self) -> bool {
        true
    }

    fn is_ordered(&self) -> bool {
        false
    }

    fn characteristic(&self) -> Int {
        Int::ZERO
    }

    fn zero(&self) -> ParamFraction {
        self.field.zero()
    }

    fn one(&self) -> ParamFraction {
        self.field.one()
    }

    fn is_zero(&self, a: &ParamFraction) -> bool {
        if self.field.is_zero(a) {
            return true;
        }
        self.note(a);
        false
    }

    fn is_one(&self, a: &ParamFraction) -> bool {
        self.field.is_one(a)
    }

    fn is_unit(&self, a: &ParamFraction) -> bool {
        !self.is_zero(a)
    }

    fn add(&self, a: &ParamFraction, b: &ParamFraction) -> ParamFraction {
        self.field.add(a, b)
    }

    fn sub(&self, a: &ParamFraction, b: &ParamFraction) -> ParamFraction {
        self.field.sub(a, b)
    }

    fn neg(&self, a: &ParamFraction) -> ParamFraction {
        self.field.neg(a)
    }

    fn mul(&self, a: &ParamFraction, b: &ParamFraction) -> ParamFraction {
        self.field.mul(a, b)
    }

    fn pow(&self, a: &ParamFraction, n: u64) -> ParamFraction {
        self.field.pow(a, n)
    }

    fn pow_signed(&self, a: &ParamFraction, n: i64) -> PolyResult<ParamFraction> {
        if n < 0 {
            self.note(a);
        }
        self.field.pow_signed(a, n)
    }

    fn exquo(&self, a: &ParamFraction, b: &ParamFraction) -> PolyResult<ParamFraction> {
        self.note(b);
        self.field.exquo(a, b)
    }

    fn quo(&self, a: &ParamFraction, b: &ParamFraction) -> PolyResult<ParamFraction> {
        self.note(b);
        self.field.quo(a, b)
    }

    fn rem(&self, a: &ParamFraction, b: &ParamFraction) -> PolyResult<ParamFraction> {
        self.field.rem(a, b)
    }

    fn invert(&self, a: &ParamFraction) -> PolyResult<ParamFraction> {
        self.note(a);
        self.field.invert(a)
    }

    fn gcd(&self, a: &ParamFraction, b: &ParamFraction) -> ParamFraction {
        self.field.gcd(a, b)
    }

    fn lcm(&self, a: &ParamFraction, b: &ParamFraction) -> ParamFraction {
        self.field.lcm(a, b)
    }

    fn gcdex(&self, a: &ParamFraction, b: &ParamFraction) -> PolyResult<(ParamFraction, ParamFraction, ParamFraction)> {
        self.field.gcdex(a, b)
    }

    fn canonical_unit(&self, a: &ParamFraction) -> ParamFraction {
        self.field.canonical_unit(a)
    }

    fn from_int(&self, n: i64) -> ParamFraction {
        self.field.from_int(n)
    }

    fn from_integer(&self, n: &Int) -> ParamFraction {
        self.field.from_integer(n)
    }

    fn to_expr(&self, a: &ParamFraction) -> PolyResult<Basic> {
        self.field.to_expr(a)
    }

    fn from_expr(&self, e: &Basic) -> PolyResult<ParamFraction> {
        self.field.from_expr(e)
    }

    fn to_str(&self, a: &ParamFraction) -> String {
        self.field.to_str(a)
    }

    fn size(&self, a: &ParamFraction) -> u64 {
        self.field.size(a)
    }
}

/// An operation on polynomials with parameters (`_Operation`).
trait Operation {
    type Answer: Clone;

    /// The generic answer of the data.
    fn compute(&self, data: &[Basic]) -> PolyResult<Self::Answer>;

    /// The polynomials in the parameters at whose zeros the answer may change.
    fn trace(&self, data: &[Basic]) -> PolyResult<Vec<Basic>>;

    /// The answer at a point, `None` when undefined there.
    fn substitute(&self, answer: &Self::Answer, point: &Point) -> PolyResult<Option<Self::Answer>>;

    /// Whether the generic answer, substituted, is the answer computed at the
    /// point.
    fn holds(&self, generic: &Self::Answer, computed: &Self::Answer) -> PolyResult<bool>;
}

/// Whether the error is Python's `NotImplementedError` (a part which is not
/// ported is an error of its own).
fn is_not_implemented(error: &PolyError) -> bool {
    matches!(error, PolyError::NotImplemented(m) if !m.starts_with(NOT_PORTED_PREFIX))
}

// ---------------------------------------------------------------------------
// the trace

fn expressions(data: &[Basic]) -> Vec<PolyOrExpr> {
    data.iter().cloned().map(PolyOrExpr::Expr).collect()
}

/// The data as polynomials over one domain, which must be one of rational
/// functions in symbols (`NotImplementedError` otherwise) (`_checked_polys`).
fn checked_polys(data: &[Basic], gens: &[Basic]) -> PolyResult<Vec<Poly>> {
    let polys: Vec<Poly> = parallel_polys(&expressions(data), gens, None, "cases")?;
    if let Some(template) = polys.first() {
        if template.is_ex() || template.is_algebraic() {
            return Err(PolyError::NotImplemented(format!(
                "the cases of coefficients which are not rational in the parameters: {}",
                template.to_str()?
            )));
        }
        if !template.domain.params.iter().all(Basic::is_symbol) {
            return Err(PolyError::NotImplemented(format!(
                "the cases of coefficients which are not rational in symbols: {}",
                template.to_str()?
            )));
        }
    }
    Ok(polys)
}

/// A computation run on the data over the recording field.
type Run<'a> = &'a dyn Fn(&[PolyElement<RecordingField>], &std::sync::Arc<PolyRing<RecordingField>>) -> PolyResult<()>;

/// The numerators recorded by `run` on the data over the recording field, with
/// those of the coefficients of the data, as expressions in the parameters
/// (`_traced`).
fn traced(data: &[Basic], gens: &[Basic], order: &MonomialOrder, run: Run) -> PolyResult<Vec<Basic>> {
    let polys: Vec<Poly> = checked_polys(data, gens)?;
    let template: &Poly = &polys[0];
    if template.domain.params.is_empty() {
        return Ok(Vec::new());
    }
    let field: RecordingField = RecordingField::new(param_field(template.domain.params.len()));
    let image: RationalFunctionImage<RecordingField> = RationalFunctionImage::new(template, order, field.clone())?;
    let elements: Vec<PolyElement<RecordingField>> = polys.iter().map(|p| image.image(p)).collect::<PolyResult<_>>()?;
    for e in &elements {
        for c in e.terms.values() {
            field.note(c);
        }
    }
    run(&elements, image.ring())?;
    let recorded = field.recorded.borrow();
    recorded
        .order
        .iter()
        .map(|numer| template.coefficient_expr(numer))
        .collect()
}

fn division_run(
    elements: &[PolyElement<RecordingField>],
    ring: &std::sync::Arc<PolyRing<RecordingField>>,
) -> PolyResult<()> {
    if !elements[1].terms.is_empty() {
        recursive_division(&elements[0].terms, &elements[1].terms, &ring.domain)?;
    }
    Ok(())
}

/// The term of the largest monomial.
fn largest_term(terms: Vec<(Monomial, Basic)>, order: &MonomialOrder) -> Option<(Monomial, Basic)> {
    terms.into_iter().max_by(|a, b| order.cmp(&a.0, &b.0))
}

/// The numerators of the leading coefficients of the polynomials in `order`, as
/// expressions in the parameters: the division algorithm (and the division in
/// one variable) takes the same steps at the values of the parameters where none
/// of them vanishes. A coefficient of what is left which vanishes there only
/// makes a step which does nothing (it divides or moves a zero term), so that the
/// answer is the generic one substituted (`_leading_coefficients`).
fn leading_coefficients(polys: &[Poly], order: &MonomialOrder) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for p in polys {
        if let Some((_, lead)) = largest_term(p.terms()?, order) {
            found.push(crate::core::expr::as_numer_denom(&lead)?.0);
        }
    }
    Ok(found)
}

fn groebner_run(
    elements: &[PolyElement<RecordingField>],
    ring: &std::sync::Arc<PolyRing<RecordingField>>,
) -> PolyResult<()> {
    let algorithm = crate::settings::settings().groebner_algorithm;
    super::modulargroebner::direct_groebner(elements, ring, algorithm)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// substitution and comparison

/// `e` at the point, `None` when it is undefined there (`_at`).
fn at_point(e: &Basic, point: &Point) -> PolyResult<Option<Basic>> {
    if undefined_at(e, point)? {
        return Ok(None);
    }
    Ok(Some(expand_default(&replaced(e, point)?)?))
}

/// The expressions at the point, `None` when one is undefined there
/// (`_all_at`).
fn all_at(exprs: &[Basic], point: &Point) -> PolyResult<Option<Vec<Basic>>> {
    exprs.iter().map(|e| at_point(e, point)).collect()
}

/// Whether `a` and `b` are proved equal (`_same`).
fn same(a: &Basic, b: &Basic) -> PolyResult<bool> {
    if a == b {
        return Ok(true);
    }
    let d: Basic = expand_default(&crate::core::add::sub(a, b)?)?;
    if d == Basic::zero() {
        return Ok(true);
    }
    match cancel(&d, &[]) {
        Ok(value) if value == Basic::zero() => return Ok(true),
        Ok(_) | Err(PolyError::Value(_)) | Err(PolyError::ZeroDivision(_)) => {}
        Err(e) if is_not_implemented(&e) => {}
        Err(e) => return Err(e),
    }
    Ok(crate::simplify::structure::is_zero(&d, &[])? == Some(true))
}

/// [`same`] for two lists (`_same_all`).
fn same_all(a: &[Basic], b: &[Basic]) -> PolyResult<bool> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (u, v) in a.iter().zip(b) {
        if !same(u, v)? {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// the points

/// The points of the irreducible factors of the `parts`, and the factors whose
/// zeros are not such points (`_factor_points`).
fn factor_points(parts: &[Basic], parameters: &[Basic]) -> PolyResult<(Vec<Point>, Vec<Basic>)> {
    let mut points: Vec<Point> = Vec::new();
    let mut unresolved: Vec<Basic> = Vec::new();
    let mut seen: BTreeSet<Basic> = BTreeSet::new();
    let mut looked_at: BTreeSet<Basic> = BTreeSet::new();
    for part in parts {
        if !looked_at.insert(part.clone()) {
            continue;
        }
        let free = part.free_symbols();
        if !parameters.iter().any(|s| free.contains(s)) {
            continue;
        }
        let factors: Vec<Basic> = match factor_list(part, &[]) {
            Ok((_, factors)) => factors.into_iter().map(|(f, _)| f).collect(),
            Err(PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_)) => vec![part.clone()],
            Err(e) if is_not_implemented(&e) => vec![part.clone()],
            Err(e) => return Err(e),
        };
        for g in factors {
            let free = g.free_symbols();
            let symbols: Vec<Basic> = parameters.iter().filter(|s| free.contains(*s)).cloned().collect();
            if symbols.is_empty() || !seen.insert(g.clone()) {
                continue;
            }
            let inverse: Basic = crate::core::power::pow(&g, &Basic::negative_one())?;
            let found: Vec<Point> = special_points(&inverse, &symbols, &[], None)?;
            let listed: usize = found.len();
            let kept: Vec<Point> = found
                .into_iter()
                .filter(|point| !point.iter().any(|(_, v)| algebraic_value(v)))
                .collect();
            for point in &kept {
                if !points.contains(point) {
                    points.push(point.clone());
                }
            }
            if kept.len() < listed || (kept.is_empty() && (symbols.len() > 1 || degree(&g, &symbols[0])? > 4)) {
                unresolved.push(g);
            }
        }
    }
    Ok((points, unresolved))
}

fn by_name(point: &Point) -> Vec<(Basic, Basic)> {
    let mut items: Vec<(Basic, Basic)> = point.to_vec();
    items.sort_by_key(|(p, _)| name_key(p));
    items
}

fn point_inequation(point: &Point) -> PolyResult<Basic> {
    let parts: Vec<Basic> = by_name(point)
        .iter()
        .map(|(p, v)| ne(p, v))
        .collect::<PolyResult<_>>()?;
    Ok(or_(&parts))
}

fn point_equation(point: &Point) -> PolyResult<Basic> {
    let parts: Vec<Basic> = by_name(point)
        .iter()
        .map(|(p, v)| eq(p, v))
        .collect::<PolyResult<_>>()?;
    Ok(and_(&parts))
}

/// The symbols of the data which are in no generator, by name (`_parameters`).
fn parameters_of(data: &[Basic], gens: &[Basic]) -> Vec<Basic> {
    let taken: BTreeSet<Basic> = gens.iter().flat_map(|g| g.free_symbols()).collect();
    let found: BTreeSet<Basic> = data
        .iter()
        .flat_map(|e| e.free_symbols())
        .filter(|s| s.is_symbol() && !taken.contains(s))
        .collect();
    let mut parameters: Vec<Basic> = found.into_iter().collect();
    parameters.sort_by_key(name_key);
    parameters
}

/// Whether the generic answer, substituted, is the answer at the point
/// (`_holds_at`).
fn holds_at<O: Operation>(operation: &O, generic: &O::Answer, point: &Point, computed: &O::Answer) -> PolyResult<bool> {
    let decided = || -> PolyResult<bool> {
        match operation.substitute(generic, point)? {
            None => Ok(false),
            Some(at) => operation.holds(&at, computed),
        }
    };
    match decided() {
        Err(PolyError::ZeroDivision(_)) | Err(PolyError::Value(_)) => Ok(false),
        Err(e) if is_not_implemented(&e) => Ok(false),
        other => other,
    }
}

/// The engine (`_cases`).
fn cases_of<O: Operation>(operation: &O, data: &[Basic], gens: &[Basic]) -> PolyResult<Cases<O::Answer>> {
    let generic: O::Answer = operation.compute(data)?;
    let parameters: Vec<Basic> = parameters_of(data, gens);
    if parameters.is_empty() {
        return Ok(vec![(true_(), generic)]);
    }
    let (mut points, unresolved) = factor_points(&operation.trace(data)?, &parameters)?;
    points.sort_by_cached_key(point_key);
    let mut cases: Cases<O::Answer> = Vec::new();
    let mut inequations: Vec<Basic> = Vec::new();
    for point in points.iter().take(MAX_POINTS) {
        let Some(at) = all_at(data, point)? else {
            // the data themselves are undefined there
            continue;
        };
        let inner: Cases<O::Answer> = match cases_of(operation, &at, gens) {
            Ok(inner) => inner,
            Err(e) if is_not_implemented(&e) || matches!(e, PolyError::ZeroDivision(_)) => {
                // no case: a division by the zero polynomial (the problem is
                // not defined there), or one not computed
                inequations.push(point_inequation(point)?);
                continue;
            }
            Err(e) => return Err(e),
        };
        if inner.len() == 1
            && matches!(inner[0].0.head(), Head::BooleanTrue)
            && holds_at(operation, &generic, point, &inner[0].1)?
        {
            continue;
        }
        inequations.push(point_inequation(point)?);
        let condition: Basic = point_equation(point)?;
        for (c, answer) in inner {
            let joined: Basic = and_(&[condition.clone(), c]);
            if cases.iter().all(|(known, _)| *known != joined) {
                cases.push((joined, answer));
            }
        }
    }
    for point in points.iter().skip(MAX_POINTS) {
        inequations.push(point_inequation(point)?);
    }
    for f in &unresolved {
        inequations.push(ne(f, &Basic::zero())?);
    }
    cases.push((and_(&inequations), generic));
    Ok(cases)
}

// ---------------------------------------------------------------------------
// the operations

/// The generators given, those of the first `Poly` among the data given, or
/// those of all the data together (then nothing is a parameter)
/// (`_generators`).
fn generators_of(given: &[PolyOrExpr], data: &[Basic], gens: &[Basic]) -> PolyResult<Vec<Basic>> {
    if !gens.is_empty() {
        return Ok(gens.to_vec());
    }
    for f in given {
        if let PolyOrExpr::Poly(p) = f {
            return Ok(p.gens.clone());
        }
    }
    let polys: Vec<Poly> = parallel_polys(&expressions(data), &[], None, "cases")?;
    Ok(polys[0].gens.clone())
}

fn plain(given: &[PolyOrExpr]) -> PolyResult<Vec<Basic>> {
    given.iter().map(PolyOrExpr::plain).collect()
}

struct DivisionOperation {
    gens: Vec<Basic>,
}

impl Operation for DivisionOperation {
    type Answer = Division;

    fn compute(&self, data: &[Basic]) -> PolyResult<Division> {
        let given: Vec<PolyOrExpr> = expressions(data);
        div(&given[0], &given[1], &self.gens, None, None)
    }

    fn trace(&self, data: &[Basic]) -> PolyResult<Vec<Basic>> {
        if self.gens.len() == 1 {
            return leading_coefficients(&checked_polys(&data[1..], &self.gens)?, &MonomialOrder::Lex);
        }
        traced(data, &self.gens, &MonomialOrder::Lex, &division_run)
    }

    fn substitute(&self, answer: &Division, point: &Point) -> PolyResult<Option<Division>> {
        let (Some(q), Some(r)) = (at_point(&answer.0, point)?, at_point(&answer.1, point)?) else {
            return Ok(None);
        };
        Ok(Some((q, r)))
    }

    fn holds(&self, generic: &Division, computed: &Division) -> PolyResult<bool> {
        Ok(same(&generic.0, &computed.0)? && same(&generic.1, &computed.1)?)
    }
}

/// The quotient and the remainder of [`div`](super::polytools::div) for all the
/// values of the parameters: pairs `(condition, (q, r))`, the generic answer last
/// (see the module documentation). The generators are those given, those of `f` or
/// `g` when it is a `Poly`, or all the symbols of `f` and `g` (then nothing is a
/// parameter). In one generator the quotient and the remainder are those of the
/// division of the polynomials with the values substituted; in several, those of
/// SymPy's recursive division, which stops at the first leading coefficient which
/// is not divisible (that changes at the values where a coefficient vanishes too)
/// (`division_cases`).
pub fn division_cases(f: &PolyOrExpr, g: &PolyOrExpr, gens: &[Basic]) -> PolyResult<Cases<Division>> {
    let given: [PolyOrExpr; 2] = [f.clone(), g.clone()];
    let data: Vec<Basic> = plain(&given)?;
    let gens: Vec<Basic> = generators_of(&given, &data, gens)?;
    cases_of(&DivisionOperation { gens: gens.clone() }, &data, &gens)
}

struct ReductionOperation {
    gens: Vec<Basic>,
    order: MonomialOrder,
}

impl Operation for ReductionOperation {
    type Answer = Reduction;

    fn compute(&self, data: &[Basic]) -> PolyResult<Reduction> {
        let given: Vec<PolyOrExpr> = expressions(data);
        reduced(&given[0], &given[1..], &self.gens, &self.order, None, None)
    }

    fn trace(&self, data: &[Basic]) -> PolyResult<Vec<Basic>> {
        leading_coefficients(&checked_polys(&data[1..], &self.gens)?, &self.order)
    }

    fn substitute(&self, answer: &Reduction, point: &Point) -> PolyResult<Option<Reduction>> {
        let (Some(quotients), Some(r)) = (all_at(&answer.0, point)?, at_point(&answer.1, point)?) else {
            return Ok(None);
        };
        Ok(Some((quotients, r)))
    }

    fn holds(&self, generic: &Reduction, computed: &Reduction) -> PolyResult<bool> {
        Ok(same_all(&generic.0, &computed.0)? && same(&generic.1, &computed.1)?)
    }
}

/// The reduction of [`reduced`](super::polytools::reduced) for all the values of
/// the parameters: pairs `(condition, (Q, r))`, the generic answer last (see the
/// module documentation). The generic answer holds where no leading coefficient of
/// `divisors` in the order vanishes: there the division algorithm takes the same
/// steps (`reduction_cases`).
pub fn reduction_cases(
    f: &PolyOrExpr,
    divisors: &[PolyOrExpr],
    gens: &[Basic],
    order: &MonomialOrder,
) -> PolyResult<Cases<Reduction>> {
    let mut given: Vec<PolyOrExpr> = vec![f.clone()];
    given.extend_from_slice(divisors);
    let data: Vec<Basic> = plain(&given)?;
    let gens: Vec<Basic> = generators_of(&given, &data, gens)?;
    let operation = ReductionOperation {
        gens: gens.clone(),
        order: order.clone(),
    };
    cases_of(&operation, &data, &gens)
}

/// The leading monomial and coefficient of `e` in `order`, `None` for zero
/// (`_leading_term`).
fn leading_term(e: &Basic, gens: &[Basic], order: &MonomialOrder) -> PolyResult<Option<(Monomial, Basic)>> {
    Ok(largest_term(Poly::new(e, gens)?.terms()?, order))
}

/// Whether two reduced Gröbner bases are the same up to the scalars: the same
/// leading monomials, the elements proportional (`_same_basis`).
pub fn same_basis(generic: &[Basic], computed: &[Basic], gens: &[Basic], order: &MonomialOrder) -> PolyResult<bool> {
    if generic.len() != computed.len() {
        return Ok(false);
    }
    for (g, h) in generic.iter().zip(computed) {
        let (Some((mg, cg)), Some((mh, ch))) = (leading_term(g, gens, order)?, leading_term(h, gens, order)?) else {
            return Ok(false);
        };
        if mg != mh || !same(&mul(&[g.clone(), ch])?, &mul(&[h.clone(), cg])?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

struct GroebnerOperation {
    gens: Vec<Basic>,
    order: MonomialOrder,
}

impl Operation for GroebnerOperation {
    type Answer = GroebnerBasis;

    fn compute(&self, data: &[Basic]) -> PolyResult<GroebnerBasis> {
        groebner(&expressions(data), &self.gens, &self.order, None, None)
    }

    fn trace(&self, data: &[Basic]) -> PolyResult<Vec<Basic>> {
        traced(data, &self.gens, &self.order, &groebner_run)
    }

    fn substitute(&self, answer: &GroebnerBasis, point: &Point) -> PolyResult<Option<GroebnerBasis>> {
        let Some(found) = all_at(&answer.exprs()?, point)? else {
            return Ok(None);
        };
        if found.contains(&Basic::zero()) {
            return Ok(None);
        }
        let polys: Vec<Poly> = found
            .iter()
            .map(|e| Poly::new(e, &self.gens))
            .collect::<PolyResult<_>>()?;
        let domain = polys.first().map_or(&answer.domain, |p| &p.domain).clone();
        Ok(Some(GroebnerBasis {
            polys,
            gens: self.gens.clone(),
            domain,
            order: self.order.clone(),
        }))
    }

    fn holds(&self, generic: &GroebnerBasis, computed: &GroebnerBasis) -> PolyResult<bool> {
        same_basis(&generic.exprs()?, &computed.exprs()?, &self.gens, &self.order)
    }
}

/// The reduced Gröbner basis of [`groebner`](super::polytools::groebner) for all
/// the values of the parameters: pairs `(condition, basis)`, the generic basis
/// last (see the module documentation), each basis that of the polynomials with
/// the values of its condition substituted (over the domain of their coefficients
/// there). This is a comprehensive Gröbner system whose every branch holds the
/// reduced basis: the generic basis holds outside the zeros of the pivots of the
/// computation and of the coefficients of the data, and each of their factors is
/// looked at (`groebner_cases`).
pub fn groebner_cases(polys: &[PolyOrExpr], gens: &[Basic], order: &MonomialOrder) -> PolyResult<Cases<GroebnerBasis>> {
    let data: Vec<Basic> = plain(polys)?;
    if data.is_empty() {
        return Ok(vec![(true_(), groebner(&[], gens, order, None, None)?)]);
    }
    let gens: Vec<Basic> = generators_of(polys, &data, gens)?;
    let operation = GroebnerOperation {
        gens: gens.clone(),
        order: order.clone(),
    };
    cases_of(&operation, &data, &gens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn symbol(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    /// `c*a**i*x**j`.
    fn term(c: i64, a: &Basic, i: i64, x: &Basic, j: i64) -> Basic {
        let power = |b: &Basic, n: i64| crate::core::power::pow(b, &Basic::int(n)).unwrap();
        mul(&[Basic::int(c), power(a, i), power(x, j)]).unwrap()
    }

    #[test]
    fn a_leading_coefficient_which_vanishes_has_a_case() {
        let (a, x) = (symbol("a"), symbol("x"));
        let f = PolyOrExpr::Expr(term(1, &a, 0, &x, 2));
        let g = PolyOrExpr::Expr(crate::core::add::add(&[term(1, &a, 1, &x, 1), Basic::one()]).unwrap());
        let cases = division_cases(&f, &g, &[x]).unwrap();
        let shown: Vec<String> = cases.iter().map(|(c, (q, r))| format!("{}: {}, {}", c, q, r)).collect();
        assert_eq!(shown, vec!["Eq(a, 0): x**2, 0", "Ne(a, 0): x/a - 1/a**2, a**(-2)"]);
    }

    #[test]
    fn the_trace_records_each_numerator_once() {
        let field = RecordingField::new(param_field(1));
        let p = field.field.gens()[0].clone();
        assert!(!field.is_zero(&p) && !field.is_zero(&field.one()) && field.is_zero(&field.zero()));
        field.exquo(&field.one(), &p).unwrap();
        assert_eq!(field.recorded.borrow().order.len(), 1);
    }
}
